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
import math
import random
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F
from transformers import StoppingCriteriaList

from core.neuromod import (
    EventStopCriteria,
    ReplayItem,
    build_masked_utterance_tensors,
    compute_reward_ce_loss,
    extract_valid_shifted_logits_and_targets,
    sanitize_utterance,
)
from core.plastic_layer import ForwardMode, PlasticModelController


def exact_kl_divergence(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """Compute exact KL(P || Q) = sum_v P(v) * (log P(v) - log Q(v)) in FP32 without 0*(-inf)."""
    lp = log_p.float()
    lq = log_q.float()
    p = torch.exp(lp)
    term = torch.where(p > 0.0, p * (lp - lq), torch.zeros_like(p))
    kl_per_pos = torch.sum(term, dim=-1)
    kl_per_pos = torch.clamp(kl_per_pos, min=0.0)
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
    max_context_tokens: int = 256
    max_utterance_tokens: int = 64
    enable_kl_anchors: bool = True
    washout_factor: float = 0.20


class SleepConsolidator:
    """Consolidates salient replay memories into the Slow plastic layer with dual KL anchors."""

    def __init__(self, config: SleepConfig | None = None) -> None:
        self.config = config or SleepConfig()

    def consolidate(
        self,
        controller: PlasticModelController,
        tokenizer: Any,
        replay_items: list[ReplayItem],
        seed: int = 42,
        washout_fast: bool = True,
    ) -> dict[str, Any]:
        """Run one sleep consolidation phase on the Slow layer and wash out Fast."""
        model = controller.model
        device = next(model.parameters()).device
        cfg = self.config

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
                "nan_detected": False,
            }

        rng = random.Random(seed)
        controller.snapshot_prev_slow()
        controller.set_trainable("sleep")
        slow_params = controller.slow_parameters()
        optimizer = torch.optim.AdamW(
            slow_params, lr=cfg.lr_slow, weight_decay=cfg.weight_decay
        )

        total_loss = 0.0
        total_reward_ce = 0.0
        total_kl_prev = 0.0
        total_kl_base = 0.0
        n_updates = 0
        n_items_seen = 0
        max_grad_norm_seen = 0.0
        nan_detected = False
        completed_ok = False

        was_training = model.training
        prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
        if prev_use_cache is not None:
            model.config.use_cache = False
        model.train()

        try:
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0

            for _epoch in range(cfg.epochs):
                epoch_items = list(replay_items)
                rng.shuffle(epoch_items)
                n_epoch = len(epoch_items)

                for idx, item in enumerate(epoch_items):
                    window_start = (idx // cfg.grad_accum_steps) * cfg.grad_accum_steps
                    window_size = min(cfg.grad_accum_steps, n_epoch - window_start)
                    batch = build_masked_utterance_tensors(
                        tokenizer=tokenizer,
                        context_text=item.context_text,
                        utterance_text=item.utterance_text,
                        device=device,
                        max_context_tokens=cfg.max_context_tokens,
                        max_utterance_tokens=cfg.max_utterance_tokens,
                    )
                    input_ids = batch["input_ids"]
                    attention_mask = batch["attention_mask"]
                    labels = batch["labels"]

                    log_p_base: torch.Tensor | None = None
                    log_p_prev: torch.Tensor | None = None
                    if cfg.enable_kl_anchors:
                        with torch.no_grad():
                            with controller.forward_mode("base"):
                                base_logits = model(
                                    input_ids=input_ids,
                                    attention_mask=attention_mask,
                                ).logits
                                base_valid, _ = extract_valid_shifted_logits_and_targets(
                                    base_logits, labels
                                )
                                log_p_base = F.log_softmax(base_valid.float(), dim=-1).detach()
                                del base_logits, base_valid

                            with controller.forward_mode("prev_slow"):
                                prev_logits = model(
                                    input_ids=input_ids,
                                    attention_mask=attention_mask,
                                ).logits
                                prev_valid, _ = extract_valid_shifted_logits_and_targets(
                                    prev_logits, labels
                                )
                                log_p_prev = F.log_softmax(prev_valid.float(), dim=-1).detach()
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
                        )

                        if cfg.enable_kl_anchors and log_p_base is not None and log_p_prev is not None:
                            cur_valid, _ = extract_valid_shifted_logits_and_targets(
                                cur_logits, labels
                            )
                            log_p_cur = F.log_softmax(cur_valid.float(), dim=-1)
                            kl_prev = exact_kl_divergence(log_p_cur, log_p_prev)
                            kl_base = exact_kl_divergence(log_p_cur, log_p_base)
                            sleep_loss = (
                                reward_ce_loss
                                + cfg.kl_prev_weight * kl_prev
                                + cfg.kl_base_weight * kl_base
                            )
                        else:
                            kl_prev = torch.tensor(0.0, device=device)
                            kl_base = torch.tensor(0.0, device=device)
                            sleep_loss = reward_ce_loss

                        del cur_logits

                        if torch.isnan(sleep_loss) or torch.isinf(sleep_loss):
                            nan_detected = True
                            optimizer.zero_grad(set_to_none=True)
                            break

                        # Keep backward INSIDE forward_mode("slow_only") so gradient
                        # checkpointing recomputes the exact same slow_only graph.
                        (sleep_loss / float(window_size)).backward()

                    accum_counter += 1
                    n_items_seen += 1

                    total_loss += float(sleep_loss.detach().item())
                    total_reward_ce += float(reward_ce_loss.detach().item())
                    total_kl_prev += float(kl_prev.detach().item())
                    total_kl_base += float(kl_base.detach().item())

                    del sleep_loss, reward_ce_loss, kl_prev, kl_base, log_p_base, log_p_prev

                    is_last = idx == len(epoch_items) - 1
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
        finally:
            optimizer.zero_grad(set_to_none=True)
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


class ProbeEvaluator:
    """Evaluates organism distribution stability and behavioral tendencies on fixed neutral probes."""

    def __init__(
        self,
        probes: list[str],
        validation_texts: list[str],
        behavior_scorer: Callable[[str], dict[str, float]] | None = None,
    ) -> None:
        self.probes = list(probes)
        self.validation_texts = list(validation_texts)
        self.behavior_scorer = behavior_scorer

    @torch.no_grad()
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

        try:
            # 1. Fixed neutral probe distribution metrics: H(P_cur) and KL(P_base || P_cur).
            for probe in self.probes:
                enc = {
                    k: v.to(device)
                    for k, v in tokenizer(
                        probe, return_tensors="pt", add_special_tokens=False
                    ).items()
                }
                if enc["input_ids"].shape[1] == 0:
                    continue

                with controller.forward_mode("base"):
                    base_out = model(**enc).logits[:, -1, :].float()
                    log_p_base = F.log_softmax(base_out, dim=-1)

                with controller.forward_mode(mode):
                    cur_out = model(**enc).logits[:, -1, :].float()
                    if torch.isnan(cur_out).any() or torch.isinf(cur_out).any():
                        nan_detected = True
                        break
                    log_p_cur = F.log_softmax(cur_out, dim=-1)

                ent = float(exact_entropy(log_p_cur).item())
                kl_bc = float(exact_kl_divergence(log_p_base, log_p_cur).item())
                if math.isnan(ent) or math.isinf(ent) or math.isnan(kl_bc) or math.isinf(kl_bc):
                    nan_detected = True
                    break

                entropies.append(ent)
                kls_base_cur.append(kl_bc)
                if return_next_token_logprobs:
                    next_logprobs_cpu.append(log_p_cur.squeeze(0).to(dtype=torch.float16, device="cpu"))

            # 2. Fixed validation language-modeling loss (measures syntactic integrity & NaN).
            if not nan_detected:
                with controller.forward_mode(mode):
                    for text in self.validation_texts:
                        enc = {
                            k: v.to(device)
                            for k, v in tokenizer(
                                text, return_tensors="pt", add_special_tokens=False
                            ).items()
                        }
                        if enc["input_ids"].shape[1] < 2:
                            continue
                        val_labels = enc["input_ids"].clone()
                        if "attention_mask" in enc:
                            val_labels = val_labels.masked_fill(enc["attention_mask"] == 0, -100)
                        out = model(**enc, labels=val_labels)
                        loss_val = float(out.loss.item())
                        if math.isnan(loss_val) or math.isinf(loss_val):
                            nan_detected = True
                            val_losses.append(float("nan"))
                            break
                        val_losses.append(loss_val)

            # 3. Deterministic probe completions for behavioral axis & repetition analysis.
            if generate_samples and not nan_detected:
                if prev_use_cache is not None:
                    model.config.use_cache = True
                with controller.forward_mode(mode):
                    for probe in self.probes:
                        enc = {
                            k: v.to(device)
                            for k, v in tokenizer(
                                probe, return_tensors="pt", add_special_tokens=False
                            ).items()
                        }
                        prompt_len = int(enc["input_ids"].shape[1])
                        stop_criteria = StoppingCriteriaList(
                            [EventStopCriteria(tokenizer, prompt_length=prompt_len)]
                        )
                        gen_ids = model.generate(
                            **enc,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            repetition_penalty=1.15,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                            stopping_criteria=stop_criteria,
                        )
                        raw_gen = tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True)
                        utt = sanitize_utterance(raw_gen)
                        rep = compute_repetition_rate(utt)
                        rep_rates.append(rep)
                        b_info = self.behavior_scorer(utt) if self.behavior_scorer is not None else {}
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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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
