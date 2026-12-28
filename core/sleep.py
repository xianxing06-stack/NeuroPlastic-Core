"""Dual-KL sleep consolidation and fixed-probe distributional/behavioral evaluation.

Sleep objective (Slow Plastic Layer only, `P_cur` evaluated in `slow_only` mode):
    L_sleep = L_reward_ce + 0.35 * KL(P_cur || P_prev_slow) + 0.15 * KL(P_cur || P_base)

After sleep consolidation:
- Gradient clipping `max_norm=1.0` applied to Slow parameters.
- Transient `prev_slow` snapshot is immediately discarded.
- Fast plastic layer is washed out (`x 0.20`).
- Fixed neutral probes are evaluated for entropy, `KL(P_base || P_cur)`, validation loss,
  repetition rate, and behavioral tendency metrics.
"""

from __future__ import annotations

import gc
import inspect
import math
import random
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F
from transformers import StoppingCriteriaList

from core.neuromod import (
    BatchEventStopCriteria,
    EventStopCriteria,
    ReplayItem,
    build_masked_utterance_tensors,
    compute_reward_ce_loss,
    extract_valid_shifted_logits_and_targets,
    sanitize_utterance,
)
from core.plastic_layer import ForwardMode, PlasticModelController


def exact_kl_divergence(
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    pos_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact KL(P || Q) = sum_v P(v) * (log P(v) - log Q(v)) in FP32 without 0*(-inf)."""
    lp = log_p.float()
    lq = log_q.float()
    p = torch.exp(lp)
    term = torch.where(p > 0.0, p * (lp - lq), torch.zeros_like(p))
    kl_per_pos = torch.sum(term, dim=-1)
    kl_per_pos = torch.clamp(kl_per_pos, min=0.0)
    if pos_weights is not None and pos_weights.numel() == kl_per_pos.numel():
        w = pos_weights.float().clamp(min=0.0)
        w_sum = w.sum()
        if float(w_sum.item()) > 1e-8:
            return (kl_per_pos * w).sum() / w_sum
    return kl_per_pos.mean()


def exact_entropy(log_p: torch.Tensor) -> torch.Tensor:
    """Compute exact Shannon entropy H(P) = -sum_v P(v) * log P(v) in FP32 without 0*(-inf)."""
    lp = log_p.float()
    p = torch.exp(lp)
    term = torch.where(p > 0.0, -p * lp, torch.zeros_like(p))
    ent_per_pos = torch.sum(term, dim=-1)
    ent_per_pos = torch.clamp(ent_per_pos, min=0.0)
    return ent_per_pos.mean()


def jensen_shannon_divergence(log_p: torch.Tensor, log_q: torch.Tensor) -> float:
    """Compute exact JS(P || Q) in nats between two [N, V] log-prob distributions."""
    lp = log_p.float()
    lq = log_q.float()
    p = torch.exp(lp)
    q = torch.exp(lq)
    m = 0.5 * (p + q)
    log_m = torch.log(torch.clamp(m, min=1e-12))
    kl_pm = torch.sum(torch.where(p > 0.0, p * (lp - log_m), torch.zeros_like(p)), dim=-1).clamp(min=0.0)
    kl_qm = torch.sum(torch.where(q > 0.0, q * (lq - log_m), torch.zeros_like(q)), dim=-1).clamp(min=0.0)
    js = 0.5 * (kl_pm + kl_qm)
    return float(js.mean().item())


def coarse_topk_kl_lower_bound(
    log_p_cur: torch.Tensor,
    top_idx: torch.Tensor,
    top_logq: torch.Tensor,
    pos_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Top-k + residual tail-mass coarse-grained KL lower bound in FP32.

    Projects both `P_cur` and reference `Q` onto the `(k + 1)`-bin coarse simplex
    (reference's top-k tokens + 1 residual tail bin). By the Data Processing Inequality
    this is a strict non-negative lower bound on exact full-vocab KL (`0 <= KL_topk <= KL_exact`)
    while cutting cache memory ~396x and KL tensor ops ~1,170x.
    Optional `pos_weights` boosts Base-KL anchoring at leading surface-format positions.
    """
    lp = log_p_cur.float()
    idx = top_idx.long()
    top_lp = lp.gather(dim=-1, index=idx)
    top_p = torch.exp(top_lp)
    sum_top_p = top_p.sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
    tail_p = (1.0 - sum_top_p).clamp(min=1e-7)
    p_vec = torch.cat([top_p, tail_p], dim=-1)
    p_vec = p_vec / p_vec.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    log_p_vec = torch.log(p_vec.clamp(min=1e-12))

    top_q = torch.exp(top_logq.float())
    sum_top_q = top_q.sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
    tail_q = (1.0 - sum_top_q).clamp(min=1e-7)
    q_vec = torch.cat([top_q, tail_q], dim=-1)
    q_vec = q_vec / q_vec.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    log_q_vec = torch.log(q_vec.clamp(min=1e-12))

    kl_per_pos = torch.sum(p_vec * (log_p_vec - log_q_vec), dim=-1).clamp(min=0.0)
    if pos_weights is not None and pos_weights.numel() == kl_per_pos.numel():
        w = pos_weights.float().clamp(min=0.0)
        w_sum = w.sum()
        if float(w_sum.item()) > 1e-8:
            return (kl_per_pos * w).sum() / w_sum
    return kl_per_pos.mean()


# Backward-compatible alias
exact_topk_kl_divergence = coarse_topk_kl_lower_bound


def compute_adaptive_kl_base_weight(
    base_weight: float,
    current_kl_base: float | None,
    kl_max_threshold: float = 2.0,
    min_weight: float = 0.05,
    max_weight: float = 1.50,
    aging_active: bool = False,
) -> float:
    """Dynamically modulate the Base KL anchor weight as a smooth brake vs KL headroom.

    - Far from `kl_max_threshold` (`u < 0.25`): relaxes anchor toward `min_weight` to
      preserve lifelong plasticity.
    - Mid-range (`0.25 <= u < 0.55`): smoothly ramps from `base_weight` to `0.50`.
    - High/danger range (`u >= 0.55`, i.e. `KL >= 1.10` for limit `2.0`): applies a
      strong quadratic brake (`^2.0`) up to `max_weight` (`1.50`) to absorb Top-k
      lower-bound attenuation (~71% capture) and prevent overshoot over 100+ cycles.
    - If non-lethal aging/stagnation is flagged while KL has headroom (`u < 0.50`),
      gently eases the anchor to restore plasticity.
    """
    if current_kl_base is None or not math.isfinite(float(current_kl_base)):
        return float(base_weight)
    u = max(0.0, min(1.0, float(current_kl_base) / max(1e-6, float(kl_max_threshold))))
    mid_high = max(float(base_weight), min(float(max_weight), 0.50))
    if u < 0.25:
        w = float(min_weight) + (float(base_weight) - float(min_weight)) * (u / 0.25)
    elif u < 0.55:
        w = float(base_weight) + (mid_high - float(base_weight)) * ((u - 0.25) / 0.30)
    else:
        w = mid_high + (float(max_weight) - mid_high) * (((u - 0.55) / 0.45) ** 2.0)

    if aging_active and u < 0.50:
        w = max(float(min_weight), w * 0.65)
    return float(max(min_weight, min(max_weight, w)))


def compute_effective_lr_slow(
    lr_slow: float,
    current_kl_base: float | None,
    kl_max_threshold: float = 2.0,
) -> float:
    """Automatically throttle `lr_slow` in high-KL danger zones to prevent 1-step overshoot death.

    - `u >= 0.85` (`KL >= 1.70` for limit `2.0`): `0.25x` learning rate.
    - `u >= 0.75` (`KL >= 1.50` for limit `2.0`): `0.50x` learning rate.
    - Below `0.75`: full `1.0x` learning rate.
    """
    base_lr = float(lr_slow)
    if current_kl_base is None or not math.isfinite(float(current_kl_base)) or kl_max_threshold <= 0.0:
        return base_lr
    u = max(0.0, float(current_kl_base) / max(1e-6, float(kl_max_threshold)))
    if u >= 0.85:
        return base_lr * 0.25
    if u >= 0.75:
        return base_lr * 0.50
    return base_lr


class _ImplicitInt(int):
    """Integer subclass equal to the public default (256 / 48) that marks an unset implicit default.

    Preserves full `int` compatibility (`==`, `isinstance(..., int)`, JSON serialization) AND
    survives `dataclasses.replace()`, `copy.copy()`, and `copy.deepcopy()` cleanly, whereas any
    explicit `int` passed to `SleepConfig(...)`, `dataclasses.replace(..., max_utterance_tokens=48)`,
    or assigned post-init (`sc.max_utterance_tokens = 48`) is a plain `int` (not `_ImplicitInt`).
    """


@dataclass
class SleepConfig:
    """Hyperparameters for dual-KL sleep consolidation."""

    lr_slow: float = 8e-5
    weight_decay: float = 0.0
    kl_prev_weight: float = 0.35
    kl_base_weight: float = 0.15
    max_grad_norm: float = 1.0
    epochs: int = 2
    max_replay_items: int = 24
    grad_accum_steps: int = 4
    neg_nll_cap: float = 6.0
    max_context_tokens: int = _ImplicitInt(256)
    max_utterance_tokens: int = _ImplicitInt(48)
    enable_kl_anchors: bool = True
    washout_factor: float = 0.20
    persist_optimizer: bool = True
    cache_anchor_logprobs: bool = True
    anchor_batch_size: int = 8
    kl_topk: int = 128  # Top-k + tail KL; set 0 for legacy full-vocab exact KL
    adaptive_kl_base: bool = True
    kl_base_min_weight: float = 0.05
    kl_base_max_weight: float = 1.50
    downweight_leading_format: bool = True
    leading_format_weight: float = 0.0
    leading_format_kl_boost: float = 2.5
    contrastive_pair_shuffle: bool = True
    # v2.0 backward-compatible extensions (0.0 disables for exact v1.0 behavior):
    contrastive_xy_pair_weight: float = 0.0
    contrastive_xy_margin: float = 0.25
    router_lb_weight: float = 0.0


class SleepConsolidator:
    """Consolidates salient replay memories into the Slow plastic layer with dual KL anchors.

    Maintains a persistent per-organism AdamW optimizer across sleep cycles, caches
    compact Top-k + tail reference distributions for `base` and `prev_slow`, applies
    adaptive KL braking as `KL(P_base || P_cur)` approaches the safety limit, and
    preserves contrastive `[pos, neg]` pairing across accumulation windows.
    """

    def __init__(self, config: SleepConfig | None = None) -> None:
        self.config = SleepConfig(**asdict(config)) if config is not None else SleepConfig()
        for fname in ("max_context_tokens", "max_utterance_tokens"):
            val = getattr(self.config, fname)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(
                    f"SleepConfig token limits must be positive integers "
                    f"(got {fname}={val!r})."
                )
            setattr(self.config, fname, int(val))
        self._optimizer: torch.optim.Optimizer | None = None
        self._optimizer_key: tuple[int, tuple[int, ...]] | None = None
        # Stores either full-vocab FP16 `[T, V]` (kl_topk==0) or compact `(top_idx[T,k] int32, top_logq[T,k] fp16)`.
        self._base_logp_cache: OrderedDict[tuple[str, str, int], Any] = OrderedDict()
        self._base_cache_max_items: int = 512

    def reset_optimizer(self) -> None:
        """Clear persistent optimizer momentum and cached base anchor distributions."""
        self._optimizer = None
        self._optimizer_key = None
        self._base_logp_cache.clear()

    def export_optimizer_state(self) -> dict[str, Any] | None:
        """Export CPU-cloned persistent AdamW state dict for checkpoint persistence."""
        if not self.config.persist_optimizer or self._optimizer is None:
            return None
        raw = self._optimizer.state_dict()
        cpu_state: dict[Any, Any] = {}
        for k, v in raw.get("state", {}).items():
            if isinstance(v, dict):
                cpu_state[k] = {
                    sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
            else:
                cpu_state[k] = v
        return {
            "state": cpu_state,
            "param_groups": [dict(g) for g in raw.get("param_groups", [])],
        }

    def load_optimizer_state(
        self,
        state_dict: dict[str, Any] | None,
        controller: PlasticModelController,
    ) -> None:
        """Restore persistent AdamW momentum state onto `controller.slow_parameters()`."""
        if not self.config.persist_optimizer or not isinstance(state_dict, dict):
            return
        slow_params = controller.slow_parameters()
        opt = self._get_or_create_optimizer(controller, slow_params)
        opt.load_state_dict(state_dict)
        # Ensure loaded momentum tensors reside on the same device as each parameter.
        for param, p_state in opt.state.items():
            if isinstance(p_state, dict):
                for sk, sv in list(p_state.items()):
                    if isinstance(sv, torch.Tensor):
                        target_dev = param.device if sk != "step" else sv.device
                        p_state[sk] = sv.to(device=target_dev)

    def _get_or_create_optimizer(
        self,
        controller: PlasticModelController,
        slow_params: list[torch.nn.Parameter],
        lr_override: float | None = None,
    ) -> torch.optim.Optimizer:
        cfg = self.config
        eff_lr = float(cfg.lr_slow if lr_override is None else lr_override)
        gen = int(getattr(controller, "_plastic_generation", 0))
        opt_key = (gen, tuple(id(p) for p in slow_params))
        if cfg.persist_optimizer and self._optimizer is not None and self._optimizer_key == opt_key:
            for group in self._optimizer.param_groups:
                group["lr"] = eff_lr
                group["weight_decay"] = cfg.weight_decay
            return self._optimizer
        opt = torch.optim.AdamW(slow_params, lr=eff_lr, weight_decay=cfg.weight_decay)
        if cfg.persist_optimizer:
            self._optimizer = opt
            self._optimizer_key = opt_key
        return opt

    @staticmethod
    @torch.no_grad()
    def _compute_slow_step_delta_norm(controller: PlasticModelController) -> float:
        """Measure ||DeltaW_slow - DeltaW_prev_slow||_F across all wrapped Slow adapters."""
        sq_sum = 0.0
        for mod in controller.wrapped_modules.values():
            if mod._prev_slow_A is None or mod._prev_slow_B is None:
                continue
            cur_delta = mod.slow_delta_matrix()
            prev_delta = (mod._prev_slow_B @ mod._prev_slow_A) * mod.slow_scaling
            diff = cur_delta - prev_delta
            sq_sum += float(torch.sum(diff * diff).item())
        return math.sqrt(max(0.0, sq_sum))

    @torch.inference_mode()
    def _compute_batched_anchor_distributions(
        self,
        controller: PlasticModelController,
        tokenizer: Any,
        prepared_batches: list[dict[str, torch.Tensor]],
        indices: list[int],
        mode: ForwardMode,
        batch_size: int,
        kl_topk: int,
    ) -> dict[int, Any]:
        """Compute valid-position anchor distributions in right-padded eval batches.

        When `kl_topk > 0`, returns compact CPU tuples `(top_idx[T,k] int32, top_logq[T,k] fp16)`
        (~390x smaller than full vocabulary). When `kl_topk == 0`, returns CPU FP16 `[T, V]`.
        """
        if not indices:
            return {}
        model = controller.model
        device = next(model.parameters()).device
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
        pad_id = int(pad_id)

        was_training = model.training
        model.eval()
        results: dict[int, Any] = {}
        bsz = max(1, int(batch_size))

        try:
            with controller.forward_mode(mode):
                for start in range(0, len(indices), bsz):
                    chunk_idx = indices[start : start + bsz]
                    seqs = [prepared_batches[i]["input_ids"][0] for i in chunk_idx]
                    lbls = [prepared_batches[i]["labels"][0] for i in chunk_idx]
                    max_len = max(int(s.shape[0]) for s in seqs)

                    in_ids = torch.full((len(chunk_idx), max_len), pad_id, dtype=torch.long)
                    attn = torch.zeros((len(chunk_idx), max_len), dtype=torch.long)
                    for row, seq in enumerate(seqs):
                        n = int(seq.shape[0])
                        in_ids[row, :n] = seq.cpu()
                        attn[row, :n] = 1

                    in_ids = in_ids.to(device)
                    attn = attn.to(device)
                    logits = model(input_ids=in_ids, attention_mask=attn).logits

                    for row, orig_i in enumerate(chunk_idx):
                        n = int(seqs[row].shape[0])
                        item_logits = logits[row : row + 1, :n, :]
                        item_labels = lbls[row].unsqueeze(0).to(device)
                        valid_logits, _ = extract_valid_shifted_logits_and_targets(
                            item_logits, item_labels
                        )
                        if valid_logits.shape[0] > 0:
                            lp = F.log_softmax(valid_logits.float(), dim=-1)
                            if kl_topk > 0:
                                k_eff = min(int(kl_topk), int(lp.shape[-1]))
                                top_vals, top_idx = torch.topk(lp, k=k_eff, dim=-1)
                                results[orig_i] = (
                                    top_idx.to(dtype=torch.int32, device="cpu").detach(),
                                    top_vals.clamp_min(-50.0).to(dtype=torch.float16, device="cpu").detach(),
                                )
                            else:
                                results[orig_i] = lp.clamp_min(-50.0).to(dtype=torch.float16, device="cpu").detach()
                    del logits, in_ids, attn
        finally:
            if was_training:
                model.train()
        return results

    @staticmethod
    def _build_epoch_order(
        replay_items: list[ReplayItem],
        rng: random.Random,
        preserve_pairs: bool,
    ) -> list[int]:
        """Shuffle replay items while preserving `[pos, neg]` contrastive pairs when aligned."""
        n = len(replay_items)
        if not preserve_pairs or n < 4 or (n % 2) != 0:
            order = list(range(n))
            rng.shuffle(order)
            return order
        is_interleaved = all(
            (replay_items[i].reward > 0.0) and (replay_items[i + 1].reward < 0.0)
            for i in range(0, n, 2)
        )
        if not is_interleaved:
            order = list(range(n))
            rng.shuffle(order)
            return order
        pairs = [(i, i + 1) for i in range(0, n, 2)]
        rng.shuffle(pairs)
        out: list[int] = []
        for a, b in pairs:
            out.append(a)
            out.append(b)
        return out

    def consolidate(
        self,
        controller: PlasticModelController,
        tokenizer: Any,
        replay_items: list[ReplayItem],
        seed: int = 42,
        washout_fast: bool = True,
        current_kl_base: float | None = None,
        kl_max_threshold: float = 2.0,
        aging_active: bool = False,
        regime_shift_score: float = 0.0,
    ) -> dict[str, Any]:
        """Run one sleep consolidation phase on the Slow layer and wash out Fast."""
        model = controller.model
        device = next(model.parameters()).device
        cfg = self.config

        eff_kl_base_w = (
            compute_adaptive_kl_base_weight(
                base_weight=cfg.kl_base_weight,
                current_kl_base=current_kl_base,
                kl_max_threshold=kl_max_threshold,
                min_weight=cfg.kl_base_min_weight,
                max_weight=cfg.kl_base_max_weight,
                aging_active=aging_active,
            )
            if cfg.adaptive_kl_base
            else float(cfg.kl_base_weight)
        )
        eff_kl_prev_w = float(cfg.kl_prev_weight) * (0.75 if (aging_active and cfg.adaptive_kl_base) else 1.0)
        if (
            cfg.adaptive_kl_base
            and float(regime_shift_score) > 0.25
            and (current_kl_base is None or float(current_kl_base) < 1.2)
        ):
            eff_kl_prev_w = min(eff_kl_prev_w, 0.18)

        eff_lr_slow = (
            compute_effective_lr_slow(
                lr_slow=cfg.lr_slow,
                current_kl_base=current_kl_base,
                kl_max_threshold=kl_max_threshold,
            )
            if (cfg.enable_kl_anchors and cfg.adaptive_kl_base)
            else float(cfg.lr_slow)
        )

        if not replay_items:
            if washout_fast:
                controller.washout_fast(cfg.washout_factor)
            return {
                "num_items": 0,
                "steps": 0,
                "sleep_loss": 0.0,
                "sleep_reward_ce": 0.0,
                "sleep_kl_prev": 0.0,
                "sleep_kl_base": 0.0,
                "max_grad_norm_seen": 0.0,
                "effective_kl_base_weight": eff_kl_base_w,
                "effective_kl_prev_weight": eff_kl_prev_w,
                "effective_lr_slow": eff_lr_slow,
                "slow_delta_norm": 0.0,
                "kl_topk": int(cfg.kl_topk),
                "nan_detected": False,
            }

        rng = random.Random(seed)
        total_loss = 0.0
        total_reward_ce = 0.0
        total_kl_prev = 0.0
        total_kl_base = 0.0
        n_updates = 0
        n_items_seen = 0
        max_grad_norm_seen = 0.0
        nan_detected = False
        completed_ok = False
        slow_delta_norm = 0.0

        was_training = model.training
        prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
        optimizer: torch.optim.Optimizer | None = None
        prepared_batches: list[dict[str, torch.Tensor]] = []
        cached_base_anchors: dict[int, Any] = {}
        cached_prev_anchors: dict[int, Any] = {}

        try:
            controller.snapshot_prev_slow()
            controller.set_trainable("sleep")
            slow_params = controller.slow_parameters()
            optimizer = self._get_or_create_optimizer(controller, slow_params, lr_override=eff_lr_slow)
            if prev_use_cache is not None:
                model.config.use_cache = False

            # Pre-tokenize all replay items once with continuous leading-format reward + KL weights.
            prepared_batches = [
                build_masked_utterance_tensors(
                    tokenizer=tokenizer,
                    context_text=item.context_text,
                    utterance_text=item.utterance_text,
                    device=device,
                    max_context_tokens=cfg.max_context_tokens,
                    max_utterance_tokens=cfg.max_utterance_tokens,
                    downweight_leading_format=cfg.downweight_leading_format,
                    leading_format_weight=cfg.leading_format_weight,
                    leading_format_kl_boost=cfg.leading_format_kl_boost,
                )
                for item in replay_items
            ]
            use_topk = int(cfg.kl_topk) > 0
            cache_k_tag = int(cfg.kl_topk) if use_topk else 0
            max_cache_cap = self._base_cache_max_items if use_topk else 96

            if cfg.enable_kl_anchors and cfg.cache_anchor_logprobs:
                missing_base_indices: list[int] = []
                item_keys: list[tuple[str, str, int]] = []
                for i, item in enumerate(replay_items):
                    key = (item.context_text, item.utterance_text, cache_k_tag)
                    item_keys.append(key)
                    if key in self._base_logp_cache:
                        self._base_logp_cache.move_to_end(key)
                        cached_base_anchors[i] = self._base_logp_cache[key]
                    else:
                        missing_base_indices.append(i)

                if missing_base_indices:
                    computed_base = self._compute_batched_anchor_distributions(
                        controller=controller,
                        tokenizer=tokenizer,
                        prepared_batches=prepared_batches,
                        indices=missing_base_indices,
                        mode="base",
                        batch_size=cfg.anchor_batch_size,
                        kl_topk=cache_k_tag,
                    )
                    for i, anchor_cpu in computed_base.items():
                        key = item_keys[i]
                        cached_base_anchors[i] = anchor_cpu
                        self._base_logp_cache[key] = anchor_cpu
                        self._base_logp_cache.move_to_end(key)
                        while len(self._base_logp_cache) > max_cache_cap:
                            self._base_logp_cache.popitem(last=False)

                cached_prev_anchors = self._compute_batched_anchor_distributions(
                    controller=controller,
                    tokenizer=tokenizer,
                    prepared_batches=prepared_batches,
                    indices=list(range(len(replay_items))),
                    mode="prev_slow",
                    batch_size=cfg.anchor_batch_size,
                    kl_topk=cache_k_tag,
                )

            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0
            # Track most recent opposite-valence mean log-prob per context_tag for v2.0 contrastive margin
            last_ctx_lp: dict[tuple[str, int], float] = {}

            for _epoch in range(cfg.epochs):
                epoch_order = self._build_epoch_order(
                    replay_items=replay_items,
                    rng=rng,
                    preserve_pairs=cfg.contrastive_pair_shuffle,
                )
                n_epoch = len(epoch_order)

                for idx, item_idx in enumerate(epoch_order):
                    item = replay_items[item_idx]
                    window_start = (idx // cfg.grad_accum_steps) * cfg.grad_accum_steps
                    window_size = min(cfg.grad_accum_steps, n_epoch - window_start)
                    batch = prepared_batches[item_idx]
                    input_ids = batch["input_ids"]
                    attention_mask = batch["attention_mask"]
                    labels = batch["labels"]
                    token_weights = batch.get("token_weights")
                    kl_token_weights = batch.get("kl_token_weights")
                    valid_kl_w = (
                        kl_token_weights[:, 1:][labels[:, 1:].ne(-100)]
                        if kl_token_weights is not None
                        else None
                    )

                    base_anchor: Any = None
                    prev_anchor: Any = None
                    if cfg.enable_kl_anchors:
                        if (
                            cfg.cache_anchor_logprobs
                            and item_idx in cached_base_anchors
                            and item_idx in cached_prev_anchors
                        ):
                            if use_topk:
                                b_idx, b_lp = cached_base_anchors[item_idx]
                                p_idx, p_lp = cached_prev_anchors[item_idx]
                                base_anchor = (b_idx.to(device=device), b_lp.to(device=device, dtype=torch.float32))
                                prev_anchor = (p_idx.to(device=device), p_lp.to(device=device, dtype=torch.float32))
                            else:
                                base_anchor = F.log_softmax(
                                    cached_base_anchors[item_idx].to(device=device, dtype=torch.float32),
                                    dim=-1,
                                )
                                prev_anchor = F.log_softmax(
                                    cached_prev_anchors[item_idx].to(device=device, dtype=torch.float32),
                                    dim=-1,
                                )
                        else:
                            with torch.no_grad():
                                with controller.forward_mode("base"):
                                    base_logits = model(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                    ).logits
                                    base_valid, _ = extract_valid_shifted_logits_and_targets(
                                        base_logits, labels
                                    )
                                    if base_valid.shape[0] > 0:
                                        lp_b = F.log_softmax(base_valid.float(), dim=-1).detach()
                                        if use_topk:
                                            k_eff = min(int(cfg.kl_topk), int(lp_b.shape[-1]))
                                            bv, bi = torch.topk(lp_b, k=k_eff, dim=-1)
                                            base_anchor = (bi, bv)
                                        else:
                                            base_anchor = lp_b
                                    del base_logits, base_valid

                                with controller.forward_mode("prev_slow"):
                                    prev_logits = model(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                    ).logits
                                    prev_valid, _ = extract_valid_shifted_logits_and_targets(
                                        prev_logits, labels
                                    )
                                    if prev_valid.shape[0] > 0:
                                        lp_p = F.log_softmax(prev_valid.float(), dim=-1).detach()
                                        if use_topk:
                                            k_eff = min(int(cfg.kl_topk), int(lp_p.shape[-1]))
                                            pv, pi = torch.topk(lp_p, k=k_eff, dim=-1)
                                            prev_anchor = (pi, pv)
                                        else:
                                            prev_anchor = lp_p
                                    del prev_logits, prev_valid

                    with controller.forward_mode("slow_only"):
                        cur_logits = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                        ).logits
                        reward_ce_loss, _ce_info = compute_reward_ce_loss(
                            logits=cur_logits,
                            labels=labels,
                            reward=item.reward,
                            neg_nll_cap=cfg.neg_nll_cap,
                            token_weights=token_weights,
                        )

                        if cfg.enable_kl_anchors and base_anchor is not None and prev_anchor is not None:
                            cur_valid, _ = extract_valid_shifted_logits_and_targets(
                                cur_logits, labels
                            )
                            if cur_valid.shape[0] > 0:
                                log_p_cur = F.log_softmax(cur_valid.float(), dim=-1)
                                if use_topk:
                                    kl_prev = exact_topk_kl_divergence(log_p_cur, prev_anchor[0], prev_anchor[1])
                                    kl_base = exact_topk_kl_divergence(
                                        log_p_cur, base_anchor[0], base_anchor[1], pos_weights=valid_kl_w
                                    )
                                else:
                                    kl_prev = exact_kl_divergence(log_p_cur, prev_anchor)
                                    kl_base = exact_kl_divergence(log_p_cur, base_anchor, pos_weights=valid_kl_w)
                                sleep_loss = (
                                    reward_ce_loss
                                    + eff_kl_prev_w * kl_prev
                                    + eff_kl_base_w * kl_base
                                )
                            else:
                                kl_prev = torch.tensor(0.0, device=device)
                                kl_base = torch.tensor(0.0, device=device)
                                sleep_loss = reward_ce_loss
                        else:
                            kl_prev = torch.tensor(0.0, device=device)
                            kl_base = torch.tensor(0.0, device=device)
                            sleep_loss = reward_ce_loss

                        # v2.0 optional router load-balance penalty (only active when slow_num_experts > 1).
                        if float(cfg.router_lb_weight) > 0.0:
                            lb_loss = controller.collect_router_load_balance_loss(clear=True)
                            if lb_loss is not None:
                                sleep_loss = sleep_loss + float(cfg.router_lb_weight) * lb_loss
                        else:
                            controller.collect_router_load_balance_loss(clear=True)

                        # v2.0 optional same-context contrastive valence margin loss (zero extra VRAM).
                        if (
                            float(cfg.contrastive_xy_pair_weight) > 0.0
                            and item.context_tag is not None
                            and str(item.context_tag).strip() != ""
                            and int(_ce_info.get("n_valid_tokens", 0)) > 0
                            and abs(float(item.reward)) > 1e-6
                        ):
                            tag_norm = str(item.context_tag).strip()
                            cur_sign = 1 if float(item.reward) > 0.0 else -1
                            opp_key = (tag_norm, -cur_sign)
                            # Compute differentiable weighted mean log-prob (-raw_ce) of current utterance
                            cur_lp_val = -float(_ce_info["raw_ce"])
                            if opp_key in last_ctx_lp:
                                ref_opp_lp = last_ctx_lp[opp_key]
                                # Exact differentiable mean NLL on valid tokens (soft-capped on negative sign
                                # to match compute_reward_ce_loss and prevent unbounded NLL blowup):
                                c_valid, t_valid = extract_valid_shifted_logits_and_targets(cur_logits, labels)
                                if t_valid.numel() > 0:
                                    tok_nll = F.cross_entropy(c_valid.float(), t_valid, reduction="none")
                                    if cur_sign < 0:
                                        cap = float(cfg.neg_nll_cap)
                                        tok_nll = cap - F.softplus(cap - tok_nll)
                                    if token_weights is not None:
                                        sw = token_weights[:, 1:][labels[:, 1:].ne(-100)].float().clamp(min=0.0)
                                        if float(sw.sum().item()) > 1e-8:
                                            cur_lp_t = -(tok_nll * (sw / sw.sum())).sum()
                                        else:
                                            cur_lp_t = None
                                    else:
                                        cur_lp_t = -tok_nll.mean()
                                    if cur_lp_t is not None:
                                        margin_gap = float(cur_sign) * (cur_lp_t - float(ref_opp_lp))
                                        pair_loss = F.softplus(float(cfg.contrastive_xy_margin) - margin_gap)
                                        sleep_loss = sleep_loss + float(cfg.contrastive_xy_pair_weight) * pair_loss
                            last_ctx_lp[(tag_norm, cur_sign)] = cur_lp_val

                        del cur_logits

                        if torch.isnan(sleep_loss) or torch.isinf(sleep_loss):
                            nan_detected = True
                            controller.clear_router_probs()
                            optimizer.zero_grad(set_to_none=True)
                            break

                        # Keep backward INSIDE forward_mode("slow_only") so gradient
                        # checkpointing recomputes the exact same slow_only graph.
                        (sleep_loss / float(window_size)).backward()
                        # Immediately release router tensors created during checkpoint recomputation.
                        controller.clear_router_probs()

                    accum_counter += 1
                    n_items_seen += 1

                    total_loss += float(sleep_loss.detach().item())
                    total_reward_ce += float(reward_ce_loss.detach().item())
                    total_kl_prev += float(kl_prev.detach().item())
                    total_kl_base += float(kl_base.detach().item())

                    del sleep_loss, reward_ce_loss, kl_prev, kl_base, base_anchor, prev_anchor

                    is_last = idx == n_epoch - 1
                    if accum_counter >= cfg.grad_accum_steps or is_last:
                        grads_finite = all(
                            torch.isfinite(p.grad).all().item()
                            for p in slow_params
                            if p.grad is not None
                        )
                        if not grads_finite:
                            nan_detected = True
                            optimizer.zero_grad(set_to_none=True)
                            break
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(slow_params, max_norm=cfg.max_grad_norm).item()
                        )
                        if not math.isfinite(grad_norm):
                            nan_detected = True
                            optimizer.zero_grad(set_to_none=True)
                            break
                        max_grad_norm_seen = max(max_grad_norm_seen, grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        accum_counter = 0
                        n_updates += 1

                if nan_detected:
                    break

            if not nan_detected:
                for p in slow_params:
                    if not torch.isfinite(p).all().item():
                        nan_detected = True
                        break
            completed_ok = not nan_detected
            if completed_ok:
                slow_delta_norm = self._compute_slow_step_delta_norm(controller)
        finally:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            if nan_detected:
                self.reset_optimizer()
            cached_prev_anchors.clear()
            cached_base_anchors.clear()
            prepared_batches.clear()
            controller.clear_router_probs()
            controller.clear_prev_slow()
            controller.set_trainable("none")
            if washout_fast and completed_ok and n_updates > 0:
                controller.washout_fast(cfg.washout_factor)
            if prev_use_cache is not None:
                model.config.use_cache = prev_use_cache
            if not was_training:
                model.eval()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        denom_items = max(1, n_items_seen)
        return {
            "num_items": len(replay_items),
            "steps": n_updates,
            "sleep_loss": total_loss / denom_items,
            "sleep_reward_ce": total_reward_ce / denom_items,
            "sleep_kl_prev": total_kl_prev / denom_items,
            "sleep_kl_base": total_kl_base / denom_items,
            "max_grad_norm_seen": max_grad_norm_seen,
            "effective_kl_base_weight": eff_kl_base_w,
            "effective_kl_prev_weight": eff_kl_prev_w,
            "effective_lr_slow": eff_lr_slow,
            "slow_delta_norm": slow_delta_norm,
            "kl_topk": int(cfg.kl_topk),
            "nan_detected": nan_detected,
        }


def compute_repetition_rate(text: str) -> float:
    """Compute bigram repetition rate in [0, 1] (0 = fully diverse, 1 = completely repetitive)."""
    tokens = text.lower().split()
    if len(tokens) < 3:
        return 0.0 if tokens else 1.0
    bigrams = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
    unique_ratio = len(set(bigrams)) / float(len(bigrams))
    return max(0.0, min(1.0, 1.0 - unique_ratio))


def _encode_padded_batch(
    tokenizer: Any,
    texts: list[str],
    device: torch.device | str,
    left_pad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Encode variable-length strings into a padded batch without mutating global tokenizer state."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    pad_id = int(pad_id)

    encoded = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    lengths = [len(seq) for seq in encoded]
    max_len = max(lengths) if lengths else 0
    batch_size = len(encoded)

    input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for row, seq in enumerate(encoded):
        n = len(seq)
        if n == 0:
            continue
        seq_t = torch.tensor(seq, dtype=torch.long)
        if left_pad:
            input_ids[row, max_len - n :] = seq_t
            attention_mask[row, max_len - n :] = 1
        else:
            input_ids[row, :n] = seq_t
            attention_mask[row, :n] = 1

    return input_ids.to(device), attention_mask.to(device), lengths


class ProbeEvaluator:
    """Evaluates organism distribution stability and behavioral tendencies on fixed neutral probes."""

    def __init__(
        self,
        probes: list[str],
        validation_texts: list[str],
        behavior_scorer: Callable[[str], dict[str, float]] | None = None,
        eval_batch_size: int = 8,
    ) -> None:
        self.probes = list(probes)
        self.validation_texts = list(validation_texts)
        self.behavior_scorer = behavior_scorer
        self.eval_batch_size = max(1, int(eval_batch_size))

    @torch.inference_mode()
    def evaluate(
        self,
        controller: PlasticModelController,
        tokenizer: Any,
        mode: ForwardMode = "slow_only",
        max_new_tokens: int = 28,
        generate_samples: bool = True,
        return_next_token_logprobs: bool = False,
    ) -> dict[str, Any]:
        """Measure entropy, KL(P_base || P_cur), val_loss, repetition, and behavioral scores."""
        model = controller.model
        device = next(model.parameters()).device
        was_training = model.training
        prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
        model.eval()

        entropies: list[float] = []
        kls_base_cur: list[float] = []
        next_logprobs_cpu: list[torch.Tensor] = []
        completions: list[dict[str, Any]] = []
        rep_rates: list[float] = []
        axis_scores: list[float] = []
        val_losses: list[float] = []
        nan_detected = False

        valid_probes = [p for p in self.probes if len(tokenizer.encode(p, add_special_tokens=False)) > 0]
        bsz = self.eval_batch_size

        try:
            supports_pos_ids = "position_ids" in inspect.signature(model.forward).parameters
            # 1. Batched fixed neutral probe distribution metrics: H(P_cur) and KL(P_base || P_cur).
            for start in range(0, len(valid_probes), bsz):
                chunk = valid_probes[start : start + bsz]
                input_ids, attention_mask, _ = _encode_padded_batch(
                    tokenizer, chunk, device=device, left_pad=True
                )
                fwd_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }
                if supports_pos_ids:
                    fwd_kwargs["position_ids"] = (
                        attention_mask.long().cumsum(-1).sub(1).clamp_min(0)
                    )

                with controller.forward_mode("base"):
                    base_logits = model(**fwd_kwargs).logits[:, -1, :].float()
                    log_p_base = F.log_softmax(base_logits, dim=-1)
                    del base_logits

                with controller.forward_mode(mode):
                    cur_logits = model(**fwd_kwargs).logits[:, -1, :].float()
                    if not torch.isfinite(cur_logits).all().item():
                        nan_detected = True
                        del cur_logits
                        break
                    log_p_cur = F.log_softmax(cur_logits, dim=-1)
                    del cur_logits

                p_cur = torch.exp(log_p_cur)
                ent_vec = torch.sum(
                    torch.where(p_cur > 0.0, -p_cur * log_p_cur, torch.zeros_like(p_cur)),
                    dim=-1,
                ).clamp(min=0.0)

                p_base = torch.exp(log_p_base)
                kl_vec = torch.sum(
                    torch.where(
                        p_base > 0.0,
                        p_base * (log_p_base - log_p_cur),
                        torch.zeros_like(p_base),
                    ),
                    dim=-1,
                ).clamp(min=0.0)

                if not (torch.isfinite(ent_vec).all().item() and torch.isfinite(kl_vec).all().item()):
                    nan_detected = True
                    break

                entropies.extend(float(v) for v in ent_vec.tolist())
                kls_base_cur.extend(float(v) for v in kl_vec.tolist())
                if return_next_token_logprobs:
                    lp_cpu = log_p_cur.to(dtype=torch.float16, device="cpu")
                    for row in range(lp_cpu.shape[0]):
                        next_logprobs_cpu.append(lp_cpu[row])

            # 2. Batched fixed validation language-modeling loss (exact per-sequence mean parity).
            valid_val_texts = [
                t for t in self.validation_texts if len(tokenizer.encode(t, add_special_tokens=False)) >= 2
            ]
            if not nan_detected and valid_val_texts:
                with controller.forward_mode(mode):
                    for start in range(0, len(valid_val_texts), bsz):
                        chunk = valid_val_texts[start : start + bsz]
                        input_ids, attention_mask, _ = _encode_padded_batch(
                            tokenizer, chunk, device=device, left_pad=False
                        )
                        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                        if not torch.isfinite(logits).all().item():
                            nan_detected = True
                            val_losses.append(float("nan"))
                            break
                        shift_logits = logits[:, :-1, :].float()
                        shift_labels = input_ids[:, 1:].masked_fill(attention_mask[:, 1:] == 0, -100)
                        per_tok_nll = F.cross_entropy(
                            shift_logits.reshape(-1, shift_logits.shape[-1]),
                            shift_labels.reshape(-1),
                            ignore_index=-100,
                            reduction="none",
                        ).view(shift_labels.shape)
                        valid_mask = shift_labels.ne(-100)
                        seq_counts = valid_mask.sum(dim=-1).clamp(min=1)
                        seq_losses = per_tok_nll.sum(dim=-1) / seq_counts
                        for lv in seq_losses.tolist():
                            if not math.isfinite(lv):
                                nan_detected = True
                                val_losses.append(float("nan"))
                                break
                            val_losses.append(float(lv))
                        if nan_detected:
                            break

            # 3. Left-padded batched probe completions for behavioral axis & repetition analysis.
            if generate_samples and not nan_detected and valid_probes:
                if prev_use_cache is not None:
                    model.config.use_cache = True
                with controller.forward_mode(mode):
                    for start in range(0, len(valid_probes), bsz):
                        chunk = valid_probes[start : start + bsz]
                        input_ids, attention_mask, _ = _encode_padded_batch(
                            tokenizer, chunk, device=device, left_pad=True
                        )
                        prompt_len = int(input_ids.shape[1])
                        batch_stop = BatchEventStopCriteria(
                            tokenizer,
                            prompt_length=prompt_len,
                            batch_size=len(chunk),
                            eos_token_id=tokenizer.eos_token_id,
                        )
                        stop_criteria = StoppingCriteriaList([batch_stop])
                        gen_ids = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            repetition_penalty=1.15,
                            use_cache=True,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                            stopping_criteria=stop_criteria,
                        )
                        for row_idx, probe in enumerate(chunk):
                            stop_end = batch_stop.stop_lengths[row_idx]
                            row_slice = (
                                gen_ids[row_idx, prompt_len:stop_end]
                                if stop_end is not None
                                else gen_ids[row_idx, prompt_len:]
                            )
                            raw_gen = tokenizer.decode(row_slice, skip_special_tokens=True)
                            utt = sanitize_utterance(raw_gen)
                            rep = compute_repetition_rate(utt)
                            rep_rates.append(rep)
                            b_info = (
                                self.behavior_scorer(utt) if self.behavior_scorer is not None else {}
                            )
                            if "axis_score" in b_info:
                                axis_scores.append(float(b_info["axis_score"]))
                            completions.append(
                                {
                                    "probe": probe.strip(),
                                    "utterance": utt,
                                    "repetition_rate": rep,
                                    "behavior": b_info,
                                }
                            )
        finally:
            if prev_use_cache is not None:
                model.config.use_cache = prev_use_cache
            if was_training:
                model.train()

        mean_entropy = sum(entropies) / len(entropies) if entropies else 0.0
        mean_kl = sum(kls_base_cur) / len(kls_base_cur) if kls_base_cur else float("inf")
        mean_val_loss = (
            float("nan")
            if nan_detected or not val_losses
            else sum(val_losses) / len(val_losses)
        )
        mean_rep = sum(rep_rates) / len(rep_rates) if rep_rates else 0.0
        mean_axis = sum(axis_scores) / len(axis_scores) if axis_scores else 0.0

        result: dict[str, Any] = {
            "entropy": mean_entropy,
            "kl_base_cur": mean_kl,
            "val_loss": mean_val_loss,
            "repetition_rate": mean_rep,
            "mean_axis_score": mean_axis,
            "per_probe_axis_scores": axis_scores,
            "nan_detected": nan_detected,
            "completions": completions,
            "num_probes": len(self.probes),
        }
        if return_next_token_logprobs and next_logprobs_cpu:
            result["next_token_logprobs"] = torch.stack(next_logprobs_cpu, dim=0)
        return result
