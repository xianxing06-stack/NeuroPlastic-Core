"""Neuromodulation gate, token-level loss masking, anti-fabrication stopping, and replay buffer.

Design invariants:
- No persona/identity strings exist anywhere in this module.
- Environment event lines (`[event ...]`) are strictly masked (`label = -100`) so
  gradients flow ONLY through the organism's own generated utterance tokens.
- Generation stops immediately if the model attempts to fabricate a fake `[event`
  header or extra stream block.
- Negative rewards (`R < 0`) use a differentiable soft upper cap on per-token NLL
  (`cap - softplus(cap - nll)`) to avoid instant numerical NaN explosion while
  still suppressing punished utterances (and allowing unregularized Condition B
  to drift/collapse without KL anchors).
"""

from __future__ import annotations

import math
import random
import re
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from transformers import StoppingCriteria


@dataclass
class ReplayItem:
    """Single salient waking experience retained for sleep consolidation."""

    heartbeat: int
    context_text: str
    utterance_text: str
    reward: float  # Effective learning signal (Advantage A when baseline enabled, else raw R)
    telemetry: dict[str, Any] = field(default_factory=dict)
    raw_reward: float | None = None
    context_tag: str | None = None

    def __post_init__(self) -> None:
        if (
            self.context_tag is None
            and isinstance(self.telemetry, dict)
            and self.telemetry.get("context_tag") is not None
        ):
            self.context_tag = str(self.telemetry["context_tag"])


class RewardBaselineTracker:
    """Dual-timescale EMA reward baseline for Advantage A = R - R_bar and regime-shift sensing.

    - Primary EMA (`ema_beta`, default 0.10): centers updates to prevent reinforcing
      incidental formatting in persistently positive reward regimes.
    - Fast vs Slow EMA divergence (`ema_fast` vs `ema_slow`): detects sudden environmental
      regime shifts purely from the organism's own reward stream (zero oracle labels) to
      modulate long-term replay ratio (metaplasticity).
    """

    def __init__(
        self,
        ema_beta: float = 0.10,
        initial_baseline: float = 0.0,
        fast_beta: float = 0.25,
        slow_beta: float = 0.04,
        shift_threshold: float = 0.35,
        shift_latch_decay: float = 0.98,
        shift_warmup_steps: int = 12,
    ) -> None:
        self.ema_beta = max(1e-4, min(1.0, float(ema_beta)))
        self.fast_beta = max(1e-4, min(1.0, float(fast_beta)))
        self.slow_beta = max(1e-4, min(1.0, float(slow_beta)))
        self.shift_threshold = max(0.0, float(shift_threshold))
        self.shift_latch_decay = max(0.0, min(1.0, float(shift_latch_decay)))
        self.shift_warmup_steps = max(1, int(shift_warmup_steps))
        self.baseline = float(initial_baseline)
        self.ema_fast = float(initial_baseline)
        self.ema_slow = float(initial_baseline)
        self.ema_sq = 0.0
        self._shift_latch = 0.0
        self.count = 0

    def _instant_regime_shift_score(self) -> float:
        """Compute instantaneous variance-normalized regime-shift surprise in [0, 1]."""
        if self.count < self.shift_warmup_steps:
            return 0.0
        fast_corr = self.ema_fast / max(1e-8, 1.0 - (1.0 - self.fast_beta) ** self.count)
        slow_corr = self.ema_slow / max(1e-8, 1.0 - (1.0 - self.slow_beta) ** self.count)
        sq_corr = self.ema_sq / max(1e-8, 1.0 - (1.0 - self.slow_beta) ** self.count)
        var_est = max(0.0, sq_corr - slow_corr * slow_corr)
        # Normalize gap by empirical reward SD (floored at 0.25) so high-variance stationary
        # zero-mean noise does not spuriously saturate the shift detector.
        scale = max(0.25, math.sqrt(var_est))
        z_gap = abs(fast_corr - slow_corr) / scale
        if z_gap <= self.shift_threshold:
            return 0.0
        return float(max(0.0, min(1.0, (z_gap - self.shift_threshold) / 1.05)))

    def compute_advantage(self, raw_reward: float) -> tuple[float, float]:
        """Return `(advantage, baseline_used)` and update primary + fast/slow EMAs + shift latch."""
        r = max(-1.0, min(1.0, float(raw_reward)))
        baseline_used = self.baseline
        advantage = max(-1.0, min(1.0, r - baseline_used))
        if self.count == 0:
            self.baseline = self.ema_beta * r
            self.ema_fast = self.fast_beta * r
            self.ema_slow = self.slow_beta * r
            self.ema_sq = self.slow_beta * (r * r)
        else:
            self.baseline = (1.0 - self.ema_beta) * self.baseline + self.ema_beta * r
            self.ema_fast = (1.0 - self.fast_beta) * self.ema_fast + self.fast_beta * r
            self.ema_slow = (1.0 - self.slow_beta) * self.ema_slow + self.slow_beta * r
            self.ema_sq = (1.0 - self.slow_beta) * self.ema_sq + self.slow_beta * (r * r)
        self.count += 1
        instant = self._instant_regime_shift_score()
        self._shift_latch = max(instant, self._shift_latch * self.shift_latch_decay)
        return advantage, baseline_used

    @property
    def regime_shift_score(self) -> float:
        """Return sustained (latched) self-supervised regime-shift surprise in [0, 1]."""
        return float(max(0.0, min(1.0, max(self._instant_regime_shift_score(), self._shift_latch))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ema_beta": self.ema_beta,
            "fast_beta": self.fast_beta,
            "slow_beta": self.slow_beta,
            "shift_threshold": self.shift_threshold,
            "shift_latch_decay": self.shift_latch_decay,
            "shift_warmup_steps": int(self.shift_warmup_steps),
            "baseline": round(self.baseline, 6),
            "ema_fast": round(self.ema_fast, 6),
            "ema_slow": round(self.ema_slow, 6),
            "ema_sq": round(self.ema_sq, 6),
            "shift_latch": round(self._shift_latch, 6),
            "count": int(self.count),
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        if "ema_beta" in data:
            self.ema_beta = max(1e-4, min(1.0, float(data["ema_beta"])))
        if "fast_beta" in data:
            self.fast_beta = max(1e-4, min(1.0, float(data["fast_beta"])))
        if "slow_beta" in data:
            self.slow_beta = max(1e-4, min(1.0, float(data["slow_beta"])))
        if "shift_threshold" in data:
            self.shift_threshold = max(0.0, float(data["shift_threshold"]))
        if "shift_latch_decay" in data:
            self.shift_latch_decay = max(0.0, min(1.0, float(data["shift_latch_decay"])))
        if "shift_warmup_steps" in data:
            self.shift_warmup_steps = max(1, int(data["shift_warmup_steps"]))
        if "baseline" in data:
            self.baseline = float(data["baseline"])
        if "ema_fast" in data:
            self.ema_fast = float(data["ema_fast"])
        if "ema_slow" in data:
            self.ema_slow = float(data["ema_slow"])
        if "ema_sq" in data:
            self.ema_sq = float(data["ema_sq"])
        if "shift_latch" in data:
            self._shift_latch = max(0.0, min(1.0, float(data["shift_latch"])))
        if "count" in data:
            self.count = int(data["count"])


class TelemetryNeuromodulator:
    """Converts non-verbal environment telemetry into scalar neuromodulator R in [-1, +1]."""

    def __init__(
        self,
        scale: float = 1.25,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.scale = float(scale)
        self.weights = weights or {
            "raw_reward": 1.0,
            "energy_delta": 2.2,
            "resource_delta": 1.8,
            "task_success": 0.9,
            "human_feedback": 1.2,
            "cost": -0.8,
            "prediction_error": -0.5,
            "threat_penalty": -1.2,
            "repetition_penalty": -0.9,
            "coherence_bonus": 0.25,
        }

    def compute_reward(self, telemetry: dict[str, Any]) -> float:
        """Normalize telemetry dict into scalar R in [-1.0, +1.0]."""
        if not telemetry:
            return 0.0

        # Direct human feedback or explicit scalar shortcut when provided alone.
        score = 0.0
        for key, weight in self.weights.items():
            if key not in telemetry or telemetry[key] is None:
                continue
            val = telemetry[key]
            if isinstance(val, bool):
                num = 1.0 if val else -1.0
            else:
                num = float(val)
                if math.isnan(num) or math.isinf(num):
                    continue
            score += weight * num

        r = math.tanh(self.scale * score)
        return max(-1.0, min(1.0, float(r)))


_FABRICATION_RE = re.compile(
    r"(\[event\b|\n\[|\r?\n\r?\n|\benergy=|\bfood=|\bthreat=|\bnearby=|\bsource=human\b)",
    re.IGNORECASE,
)


def sanitize_utterance(raw_text: str, max_chars: int = 240) -> str:
    """Strip any attempted fabricated `[event ...]` tags or extra blocks."""
    if not raw_text:
        return ""
    match = _FABRICATION_RE.search(raw_text)
    cleaned = raw_text[: match.start()] if match is not None else raw_text
    # Keep single clean utterance line without trailing event spoofing.
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return ""
    result = lines[0]
    if "[" in result and result.lower().find("[event") != -1:
        result = result[: result.lower().find("[event")].strip()
    return result[:max_chars].strip()


_TRIGGER_TOKEN_CACHE: "weakref.WeakKeyDictionary[Any, frozenset[int] | None]" = (
    weakref.WeakKeyDictionary()
)
_TRIGGER_MARKERS: tuple[str, ...] = (
    "[",
    "\n",
    "\r",
    "=",
    "Ċ",
    "č",
    "<0x0a>",
    "<0x0d>",
    "<0x5b>",
    "<0x3d>",
)


def _get_stop_trigger_token_ids(tokenizer: Any) -> frozenset[int] | None:
    """Cache vocab token IDs containing stop-trigger characters (BPE & SentencePiece byte tokens)."""
    try:
        if tokenizer in _TRIGGER_TOKEN_CACHE:
            return _TRIGGER_TOKEN_CACHE[tokenizer]
    except TypeError:
        pass

    get_vocab = getattr(tokenizer, "get_vocab", None)
    if not callable(get_vocab):
        return None

    try:
        vocab = get_vocab()
    except Exception:
        return None

    triggers: set[int] = set()
    for tok_str, tok_id in vocab.items():
        low = tok_str.lower()
        if any(marker in low for marker in _TRIGGER_MARKERS):
            triggers.add(int(tok_id))
    result = frozenset(triggers) if triggers else None
    try:
        _TRIGGER_TOKEN_CACHE[tokenizer] = result
    except TypeError:
        pass
    return result


def _text_triggers_stop(text: str, min_chars_before_newline: int) -> bool:
    low = text.lower()
    if (
        "[event" in low
        or "\n[" in text
        or "\n\n" in text
        or "energy=" in low
        or "nearby=" in low
        or "threat=" in low
        or "food=" in low
    ):
        return True
    clean_len = len(text.replace("\ufffd", "").strip())
    if "\n" in text and clean_len >= min_chars_before_newline:
        return True
    return False


class EventStopCriteria(StoppingCriteria):
    """Halts HuggingFace generation immediately if the model tries to forge `[event` lines.

    Fast-paths non-trigger tokens via precomputed trigger token IDs to avoid redundant
    full-sequence `tokenizer.decode()` calls on every single decode step.
    """

    def __init__(
        self,
        tokenizer: Any,
        prompt_length: int,
        min_chars_before_newline: int = 12,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.min_chars_before_newline = int(min_chars_before_newline)
        self._trigger_ids = _get_stop_trigger_token_ids(tokenizer)
        self._seen_trigger = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if input_ids.shape[1] <= self.prompt_length:
            return False

        if self._trigger_ids is not None:
            last_tok = int(input_ids[0, -1].item())
            if last_tok in self._trigger_ids:
                self._seen_trigger = True
            elif not self._seen_trigger:
                return False

        gen_ids = input_ids[0, self.prompt_length :]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return _text_triggers_stop(text, self.min_chars_before_newline)


class BatchEventStopCriteria(StoppingCriteria):
    """Batch-aware stopping criteria tracking per-row exact stop lengths."""

    def __init__(
        self,
        tokenizer: Any,
        prompt_length: int,
        batch_size: int,
        eos_token_id: int | list[int] | tuple[int, ...] | None = None,
        min_chars_before_newline: int = 12,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.min_chars_before_newline = int(min_chars_before_newline)
        if eos_token_id is None:
            self.eos_token_ids: set[int] = set()
        elif isinstance(eos_token_id, (list, tuple, set)):
            self.eos_token_ids = {int(x) for x in eos_token_id}
        else:
            self.eos_token_ids = {int(eos_token_id)}
        self._trigger_ids = _get_stop_trigger_token_ids(tokenizer)
        self.finished: list[bool] = [False] * int(batch_size)
        self.stop_lengths: list[int | None] = [None] * int(batch_size)
        self._seen_trigger: list[bool] = [False] * int(batch_size)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        cur_len = int(input_ids.shape[1])
        if cur_len <= self.prompt_length:
            return False

        last_tokens = input_ids[:, -1].tolist()
        all_done = True
        for b, tok_id in enumerate(last_tokens):
            if self.finished[b]:
                continue
            if int(tok_id) in self.eos_token_ids:
                self.finished[b] = True
                self.stop_lengths[b] = cur_len
                continue
            if self._trigger_ids is not None:
                if int(tok_id) in self._trigger_ids:
                    self._seen_trigger[b] = True
                elif not self._seen_trigger[b]:
                    all_done = False
                    continue
            gen_ids = input_ids[b, self.prompt_length :]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if _text_triggers_stop(text, self.min_chars_before_newline):
                self.finished[b] = True
                self.stop_lengths[b] = cur_len
            else:
                all_done = False
        return all_done


_FORMAT_PREFIX_TOKEN_RE = re.compile(
    r"^[\s\[\]\(\)\{\}<>\"'`.,;:!?\-_=+*#/\\|~0-9。、！？「」『』（）【】・]+$"
)


def _compute_utterance_token_weights(
    tokenizer: Any,
    utt_ids: list[int],
    downweight_leading_format: bool = True,
    leading_format_weight: float = 0.0,
    leading_format_max_tokens: int = 4,
    leading_format_kl_boost: float = 2.5,
) -> tuple[list[float], list[float]]:
    """Assign continuous reward weights and Base-KL anchor weights to self-utterance tokens.

    - Leading format/punctuation/bracket/number/newline tokens receive `leading_format_weight`
      (default `0.0`: complete reward-gradient block) AND boosted Base-KL anchor weight
      (`leading_format_kl_boost`, default `2.5`) so surface formatting stays pinned to Base.
    - Semantic content tokens receive reward weight `1.0` and Base-KL weight `1.0`.
    """
    n = len(utt_ids)
    if n == 0:
        return [], []
    if not downweight_leading_format:
        return [1.0] * n, [1.0] * n

    w_low = max(0.0, min(1.0, float(leading_format_weight)))
    w_kl_boost = max(1.0, float(leading_format_kl_boost))
    rew_weights = [1.0] * n
    kl_weights = [1.0] * n
    in_leading_zone = True
    limit = min(n, max(1, int(leading_format_max_tokens)))
    decode_fn = getattr(tokenizer, "decode", None)

    for idx in range(limit):
        if not in_leading_zone:
            break
        tok_str = ""
        if callable(decode_fn):
            try:
                tok_str = str(decode_fn([utt_ids[idx]], skip_special_tokens=False))
            except Exception:
                tok_str = ""
        if not tok_str:
            continue
        is_format_only = bool(_FORMAT_PREFIX_TOKEN_RE.match(tok_str))
        starts_with_format = tok_str[0] in "[](){}<>-*#\n\r" or (
            idx == 0 and tok_str.lstrip().startswith(("[", "(", "{", "-", "*", "#"))
        )
        if is_format_only or starts_with_format:
            rew_weights[idx] = w_low
            kl_weights[idx] = w_kl_boost
        else:
            # First token still gets mild Base-KL boost (1.5x) to stabilize leading style.
            if idx == 0:
                kl_weights[idx] = min(w_kl_boost, 1.5)
            in_leading_zone = False

    # Also zero-weight / KL-boost stray newline-only tokens anywhere inside the utterance.
    if callable(decode_fn):
        for idx in range(limit, n):
            try:
                tok_str = str(decode_fn([utt_ids[idx]], skip_special_tokens=False))
            except Exception:
                tok_str = ""
            if tok_str and ("\n" in tok_str or "\r" in tok_str) and not re.search(r"[a-zA-Z0-9\u3040-\u30ff\u4e00-\u9fff]", tok_str):
                rew_weights[idx] = w_low
                kl_weights[idx] = w_kl_boost

    return rew_weights, kl_weights


def build_masked_utterance_tensors(
    tokenizer: Any,
    context_text: str,
    utterance_text: str,
    device: torch.device | str,
    max_context_tokens: int = 256,
    max_utterance_tokens: int = 64,
    downweight_leading_format: bool = True,
    leading_format_weight: float = 0.0,
    leading_format_max_tokens: int = 4,
    leading_format_kl_boost: float = 2.5,
) -> dict[str, torch.Tensor]:
    """Tokenize context + utterance, mask ALL context/`[event ...]` tokens to -100,
    and build continuous per-token reward weights (`token_weights`) and Base-KL weights (`kl_token_weights`).
    """
    ctx_ids = tokenizer.encode(context_text, add_special_tokens=False)
    utt_ids = tokenizer.encode(utterance_text, add_special_tokens=False)

    max_ctx = max(1, int(max_context_tokens))
    max_utt = max(1, int(max_utterance_tokens))
    if len(ctx_ids) > max_ctx:
        ctx_ids = ctx_ids[-max_ctx:]
    if len(utt_ids) > max_utt:
        utt_ids = utt_ids[:max_utt]

    # Ensure at least 1 context token so causal shift has a valid preceding position.
    if not ctx_ids:
        fallback_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        ctx_ids = [int(fallback_id if fallback_id is not None else 0)]
    if not utt_ids:
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        utt_ids = [int(eos_id)]

    utt_weights, utt_kl_weights = _compute_utterance_token_weights(
        tokenizer=tokenizer,
        utt_ids=utt_ids,
        downweight_leading_format=downweight_leading_format,
        leading_format_weight=leading_format_weight,
        leading_format_max_tokens=leading_format_max_tokens,
        leading_format_kl_boost=leading_format_kl_boost,
    )

    input_ids = ctx_ids + utt_ids
    labels = [-100] * len(ctx_ids) + list(utt_ids)
    weights = [0.0] * len(ctx_ids) + utt_weights
    kl_weights = [0.0] * len(ctx_ids) + utt_kl_weights

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    label_tensor = torch.tensor([labels], dtype=torch.long, device=device)
    weight_tensor = torch.tensor([weights], dtype=torch.float32, device=device)
    kl_weight_tensor = torch.tensor([kl_weights], dtype=torch.float32, device=device)
    attn_mask = torch.ones_like(input_tensor, dtype=torch.long, device=device)

    return {
        "input_ids": input_tensor,
        "attention_mask": attn_mask,
        "labels": label_tensor,
        "token_weights": weight_tensor,
        "kl_token_weights": kl_weight_tensor,
        "context_len": len(ctx_ids),
        "utterance_len": len(utt_ids),
    }


def extract_valid_shifted_logits_and_targets(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ONLY masked self-utterance positions [N_valid, V] to minimize VRAM."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels.ne(-100)
    valid_logits = shift_logits[valid_mask]
    valid_targets = shift_labels[valid_mask]
    return valid_logits, valid_targets


def compute_reward_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    reward: float,
    neg_nll_cap: float = 6.0,
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute signed advantage/reward-weighted CE loss with optional continuous token weights.

    - R >= 0: L = R * weighted_mean(NLL(y | x), w)
    - R <  0: L = R * weighted_mean(c - softplus(c - NLL(y | x)), w)  where c = neg_nll_cap
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels.ne(-100)
    valid_logits = shift_logits[valid_mask]
    valid_targets = shift_labels[valid_mask]
    if valid_targets.numel() == 0:
        zero = logits.sum() * 0.0
        return zero, {"raw_ce": 0.0, "weighted_loss": 0.0, "n_valid_tokens": 0}

    valid_logits_fp32 = valid_logits.float()
    token_nll = F.cross_entropy(valid_logits_fp32, valid_targets, reduction="none")

    if token_weights is not None:
        shift_w = token_weights[:, 1:][valid_mask].float().clamp(min=0.0)
        w_sum = shift_w.sum()
        if float(w_sum.item()) > 1e-8:
            norm_w = shift_w / w_sum
        else:
            # All utterance tokens were explicitly masked to 0.0 (e.g., pure leading-format tokens):
            # honor the zero mask strictly instead of falling back to uniform weights.
            zero = logits.sum() * 0.0
            return zero, {"raw_ce": 0.0, "weighted_loss": 0.0, "n_valid_tokens": 0}
    else:
        norm_w = torch.full_like(token_nll, 1.0 / float(token_nll.numel()))

    raw_ce = (token_nll * norm_w).sum()

    r = float(reward)
    if not math.isfinite(r):
        raise ValueError(f"Reward must be finite, got {reward!r}")
    r = max(-1.0, min(1.0, r))
    if r >= 0.0:
        loss = r * raw_ce
    else:
        cap = float(neg_nll_cap)
        soft_capped_nll = cap - F.softplus(cap - token_nll)
        loss = r * (soft_capped_nll * norm_w).sum()

    return loss, {
        "raw_ce": float(raw_ce.detach().item()),
        "weighted_loss": float(loss.detach().item()),
        "n_valid_tokens": int(valid_targets.numel()),
    }


class SalienceReplayBuffer:
    """Two-tier bounded replay buffer (Short-Term FIFO + Long-Term Weighted Reservoir).

    Designed for hundreds of cycles:
    - Short-term tier (`short_term_size`): captures recent salient experiences (`|A| > threshold`).
    - Long-term tier (`long_term_size`): retains historically salient experiences via
      salience-weighted Reservoir Sampling (Algorithm A-Res) so early memories never vanish.
    - Contrastive sampling (`sample_for_sleep`): draws strictly equal counts of positive
      (`A > 0`) and negative (`A < 0`) experiences interleaved in `[pos, neg, pos, neg, ...]`
      order so shared surface-formatting gradients cancel inside each accumulation step.
    """

    def __init__(
        self,
        max_size: int = 200,
        salience_threshold: float = 0.2,
        short_term_ratio: float = 0.60,
        seed: int = 42,
    ) -> None:
        self.max_size = max(2, int(max_size))
        self.salience_threshold = float(salience_threshold)
        self.short_term_size = max(1, int(round(self.max_size * float(short_term_ratio))))
        self.long_term_size = max(0, self.max_size - self.short_term_size)
        self._short_term: deque[ReplayItem] = deque(maxlen=self.short_term_size)
        # Long-term entries stored as (priority_key, ReplayItem) for weighted reservoir (A-Res).
        self._long_term: list[tuple[float, ReplayItem]] = []
        self._total_seen: int = 0
        self._res_rng = random.Random(int(seed))

    def __len__(self) -> int:
        return len(self._short_term) + len(self._long_term)

    @property
    def short_term_count(self) -> int:
        return len(self._short_term)

    @property
    def long_term_count(self) -> int:
        return len(self._long_term)

    @property
    def items(self) -> list[ReplayItem]:
        return [it for _, it in self._long_term] + list(self._short_term)

    def _offer_long_term(self, item: ReplayItem) -> None:
        """Salience-weighted Reservoir Sampling (Efraimidis-Spirakis A-Res)."""
        if self.long_term_size <= 0:
            return
        weight = max(0.05, abs(float(item.reward)))
        u = max(1e-12, self._res_rng.random())
        # key = u ** (1 / weight): higher salience yields higher retention probability.
        key = u ** (1.0 / weight)
        if len(self._long_term) < self.long_term_size:
            self._long_term.append((key, item))
        else:
            min_idx = min(range(len(self._long_term)), key=lambda i: self._long_term[i][0])
            if key > self._long_term[min_idx][0]:
                self._long_term[min_idx] = (key, item)

    def add(self, item: ReplayItem, force: bool = False) -> bool:
        """Add item iff |reward| > salience_threshold (unless forced for ablation Condition A)."""
        if not force and abs(float(item.reward)) <= self.salience_threshold:
            return False
        self._total_seen += 1
        if len(self._short_term) == self.short_term_size:
            evicted = self._short_term[0]
            self._offer_long_term(evicted)
        self._short_term.append(item)
        return True

    def ensure_cycle_minimum(
        self,
        candidates: list[ReplayItem],
        added_this_cycle: int,
        min_items: int = 2,
    ) -> int:
        """Guarantee at least `min_items` replay entries per sleep cycle to prevent starvation.

        When fewer than `min_items` heartbeats exceeded `salience_threshold` during the waking
        cycle (e.g., after EMA Advantage centering shrinks `|A|`), admits the top-`|A|`
        candidate items from the cycle in chronological order.
        """
        shortfall = max(0, int(min_items) - max(0, int(added_this_cycle)))
        if shortfall <= 0 or not candidates:
            return 0
        ranked = sorted(
            candidates,
            key=lambda it: (abs(float(it.reward)), int(it.heartbeat)),
            reverse=True,
        )[:shortfall]
        ranked.sort(key=lambda it: int(it.heartbeat))
        for it in ranked:
            self.add(it, force=True)
        return len(ranked)

    @staticmethod
    def _select_tier_balanced(
        short_items: list[ReplayItem],
        long_items: list[ReplayItem],
        quota: int,
        long_term_ratio: float = 0.35,
        recent_fraction: float = 0.50,
        current_heartbeat: int | None = None,
        age_decay_per_cycle: float = 0.92,
    ) -> list[ReplayItem]:
        """Draw `quota` items mixing recent short-term, age-decayed salient short-term, and long-term reservoir."""
        if quota <= 0:
            return []
        if not short_items and not long_items:
            return []

        lt_ratio = max(0.0, min(0.60, float(long_term_ratio)))
        rec_frac = max(0.25, min(0.95, float(recent_fraction)))

        long_quota = min(len(long_items), max(0, int(round(quota * lt_ratio))))
        short_quota = min(len(short_items), quota - long_quota)
        if short_quota + long_quota < quota:
            extra = quota - (short_quota + long_quota)
            if len(long_items) > long_quota:
                long_quota = min(len(long_items), long_quota + extra)
            else:
                short_quota = min(len(short_items), short_quota + extra)

        def _eff_salience(it: ReplayItem) -> float:
            base = abs(float(it.reward))
            if current_heartbeat is None or age_decay_per_cycle >= 1.0:
                return base
            age_cycles = max(0.0, float(current_heartbeat - it.heartbeat) / 12.0)
            return base * (age_decay_per_cycle ** age_cycles)

        selected: list[ReplayItem] = []
        if short_quota > 0:
            if len(short_items) <= short_quota:
                selected.extend(short_items)
            else:
                n_rec = max(1, int(round(short_quota * rec_frac))) if short_quota >= 2 else short_quota
                n_rec = min(short_quota, n_rec)
                recent = short_items[-n_rec:] if n_rec > 0 else []
                recent_ids = {id(it) for it in recent}
                rem = [it for it in short_items if id(it) not in recent_ids]
                rem.sort(key=_eff_salience, reverse=True)
                selected.extend(recent + rem[: short_quota - len(recent)])

        if long_quota > 0:
            if len(long_items) <= long_quota:
                selected.extend(long_items)
            else:
                ranked_long = sorted(long_items, key=_eff_salience, reverse=True)
                selected.extend(ranked_long[:long_quota])

        return selected

    def sample_for_sleep(
        self,
        max_items: int = 24,
        rng: random.Random | None = None,
        contrastive_pairs: bool = True,
        regime_shift_score: float = 0.0,
        current_heartbeat: int | None = None,
        short_term_age_decay: float | None = None,
        shift_purge_age_cycles: float | None = None,
        shift_purge_threshold: float = 0.25,
        heartbeats_per_cycle: int = 12,
    ) -> list[ReplayItem]:
        """Sample valence-balanced contrastive pairs `[pos_0, neg_0, ...]` across short + long tiers.

        Metaplastic regime-shift gating: during stationary regimes (`regime_shift_score == 0`),
        long-term reservoir contributes ~35% of samples; during sharp environmental shifts
        (`regime_shift_score -> 1`), long-term share drops smoothly to ~5% and recent short-term
        share rises to 85% so the organism rapidly adapts without catastrophic hysteresis.
        When `short_term_age_decay` or `shift_purge_age_cycles` are enabled (v2.0 reversal tuning),
        stale pre-shift short-term FIFO memories are softly decayed or filtered during active
        regime shifts without any weight reset or oracle boundary labels.
        """
        short_all = list(self._short_term)
        long_all = [it for _, it in self._long_term]
        if not short_all and not long_all:
            return []

        shift = max(0.0, min(1.0, float(regime_shift_score)))
        lt_ratio = 0.35 * (1.0 - 0.85 * shift)  # 0.35 (stationary) -> 0.0525 (sharp shift)
        rec_frac = 0.50 + 0.35 * shift          # 0.50 (stationary) -> 0.85 (sharp shift)
        if short_term_age_decay is not None:
            age_decay = max(0.20, min(1.0, float(short_term_age_decay) * (1.0 - 0.25 * shift)))
        else:
            age_decay = 0.95 - 0.15 * shift     # 0.95/cycle (stationary) -> 0.80/cycle (sharp shift)

        if (
            shift_purge_age_cycles is not None
            and current_heartbeat is not None
            and shift >= float(shift_purge_threshold)
        ):
            max_age_hb = float(shift_purge_age_cycles) * max(1.0, float(heartbeats_per_cycle))
            fresh_short = [
                it for it in short_all if (int(current_heartbeat) - int(it.heartbeat)) <= max_age_hb
            ]
            if len(fresh_short) >= 4:
                short_all = fresh_short
                lt_ratio = 0.0
                rec_frac = 0.90

        # Optional 4-quadrant (context_tag x valence) balanced sampling ONLY when items carry
        # distinct non-None context tags (e.g., "X" and "Y"). Legacy runs (`context_tag=None`)
        # bypass this block completely for bit-for-bit backward compatibility.
        distinct_tags = sorted(
            {
                it.context_tag
                for it in (short_all + long_all)
                if it.context_tag is not None
            }
        )
        if contrastive_pairs and len(distinct_tags) >= 2 and max_items >= 2 * len(distinct_tags):
            tag_pools: dict[str, tuple[list[ReplayItem], list[ReplayItem], list[ReplayItem], list[ReplayItem]]] = {}
            min_pairs_across_tags = max_items // (2 * len(distinct_tags))
            for tg in distinct_tags:
                ps = [it for it in short_all if it.context_tag == tg and it.reward > 0.0]
                ns = [it for it in short_all if it.context_tag == tg and it.reward < 0.0]
                pl = [it for it in long_all if it.context_tag == tg and it.reward > 0.0]
                nl = [it for it in long_all if it.context_tag == tg and it.reward < 0.0]
                tag_pools[tg] = (ps, ns, pl, nl)
                min_pairs_across_tags = min(min_pairs_across_tags, len(ps) + len(pl), len(ns) + len(nl))

            if min_pairs_across_tags > 0:
                per_tag_pos: dict[str, list[ReplayItem]] = {}
                per_tag_neg: dict[str, list[ReplayItem]] = {}
                for tg in distinct_tags:
                    ps, ns, pl, nl = tag_pools[tg]
                    p_sel = self._select_tier_balanced(
                        ps,
                        pl,
                        min_pairs_across_tags,
                        long_term_ratio=lt_ratio,
                        recent_fraction=rec_frac,
                        current_heartbeat=current_heartbeat,
                        age_decay_per_cycle=age_decay,
                    )
                    n_sel = self._select_tier_balanced(
                        ns,
                        nl,
                        min_pairs_across_tags,
                        long_term_ratio=lt_ratio,
                        recent_fraction=rec_frac,
                        current_heartbeat=current_heartbeat,
                        age_decay_per_cycle=age_decay,
                    )
                    if rng is not None:
                        rng.shuffle(p_sel)
                        rng.shuffle(n_sel)
                    per_tag_pos[tg] = p_sel
                    per_tag_neg[tg] = n_sel

                quad_interleaved: list[ReplayItem] = []
                for j in range(min_pairs_across_tags):
                    for tg in distinct_tags:
                        quad_interleaved.append(per_tag_pos[tg][j])
                        quad_interleaved.append(per_tag_neg[tg][j])
                return quad_interleaved

        pos_short = [it for it in short_all if it.reward > 0.0]
        neg_short = [it for it in short_all if it.reward < 0.0]
        pos_long = [it for it in long_all if it.reward > 0.0]
        neg_long = [it for it in long_all if it.reward < 0.0]

        n_pos_avail = len(pos_short) + len(pos_long)
        n_neg_avail = len(neg_short) + len(neg_long)

        if contrastive_pairs and n_pos_avail > 0 and n_neg_avail > 0 and max_items >= 2:
            # Strictly equal-count positive/negative contrastive pairs so shared formatting cancels.
            pair_count = min(max_items // 2, n_pos_avail, n_neg_avail)
            pos_sel = self._select_tier_balanced(
                pos_short,
                pos_long,
                pair_count,
                long_term_ratio=lt_ratio,
                recent_fraction=rec_frac,
                current_heartbeat=current_heartbeat,
                age_decay_per_cycle=age_decay,
            )
            neg_sel = self._select_tier_balanced(
                neg_short,
                neg_long,
                pair_count,
                long_term_ratio=lt_ratio,
                recent_fraction=rec_frac,
                current_heartbeat=current_heartbeat,
                age_decay_per_cycle=age_decay,
            )
            if rng is not None:
                rng.shuffle(pos_sel)
                rng.shuffle(neg_sel)
            interleaved: list[ReplayItem] = []
            for p_it, n_it in zip(pos_sel, neg_sel):
                interleaved.append(p_it)
                interleaved.append(n_it)
            return interleaved

        # Fallback when only one valence is present (e.g., Condition A or very early steps).
        selected = self._select_tier_balanced(
            short_all,
            long_all,
            max_items,
            long_term_ratio=lt_ratio,
            recent_fraction=rec_frac,
            current_heartbeat=current_heartbeat,
            age_decay_per_cycle=age_decay,
        )
        if rng is not None:
            rng.shuffle(selected)
        return selected

    @staticmethod
    def _item_to_dict(it: ReplayItem) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "heartbeat": it.heartbeat,
            "context_text": it.context_text,
            "utterance_text": it.utterance_text,
            "reward": it.reward,
            "telemetry": it.telemetry,
        }
        if it.raw_reward is not None:
            rec["raw_reward"] = it.raw_reward
        if it.context_tag is not None:
            rec["context_tag"] = it.context_tag
        return rec

    @staticmethod
    def _dict_to_item(rec: dict[str, Any]) -> ReplayItem:
        return ReplayItem(
            heartbeat=int(rec["heartbeat"]),
            context_text=str(rec["context_text"]),
            utterance_text=str(rec["utterance_text"]),
            reward=float(rec["reward"]),
            telemetry=dict(rec.get("telemetry", {})),
            raw_reward=float(rec["raw_reward"]) if rec.get("raw_reward") is not None else None,
            context_tag=str(rec["context_tag"]) if rec.get("context_tag") is not None else None,
        )

    def to_serializable(self) -> dict[str, Any]:
        version, state_tuple, gauss = self._res_rng.getstate()
        return {
            "short_term": [self._item_to_dict(it) for it in self._short_term],
            "long_term": [
                {"key": float(k), "item": self._item_to_dict(it)} for k, it in self._long_term
            ],
            "total_seen": int(self._total_seen),
            "res_rng_state": [version, list(state_tuple), gauss],
        }

    def load_serializable(self, data: list[dict[str, Any]] | dict[str, Any]) -> None:
        self._short_term.clear()
        self._long_term.clear()
        self._total_seen = 0
        if isinstance(data, list):
            # Backward compatibility with legacy flat list state.json files.
            for rec in data[-self.short_term_size :]:
                self._short_term.append(self._dict_to_item(rec))
            self._total_seen = len(self._short_term)
            return
        if isinstance(data, dict):
            for rec in data.get("short_term", [])[-self.short_term_size :]:
                self._short_term.append(self._dict_to_item(rec))
            for entry in data.get("long_term", [])[: self.long_term_size]:
                if isinstance(entry, dict) and "item" in entry:
                    self._long_term.append((float(entry.get("key", 0.5)), self._dict_to_item(entry["item"])))
            self._total_seen = int(data.get("total_seen", len(self._short_term) + len(self._long_term)))
            res_rng_saved = data.get("res_rng_state")
            if isinstance(res_rng_saved, list) and len(res_rng_saved) == 3:
                self._res_rng.setstate((int(res_rng_saved[0]), tuple(res_rng_saved[1]), res_rng_saved[2]))
