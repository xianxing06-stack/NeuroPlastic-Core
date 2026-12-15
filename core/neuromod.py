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
    reward: float
    telemetry: dict[str, Any] = field(default_factory=dict)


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


def build_masked_utterance_tensors(
    tokenizer: Any,
    context_text: str,
    utterance_text: str,
    device: torch.device | str,
    max_context_tokens: int = 256,
    max_utterance_tokens: int = 64,
) -> dict[str, torch.Tensor]:
    """Tokenize context + utterance and mask ALL context/`[event ...]` tokens to -100.

    Returns dict with `input_ids`, `attention_mask`, `labels`, `context_len`, `utterance_len`.
    """
    ctx_ids = tokenizer.encode(context_text, add_special_tokens=False)
    utt_ids = tokenizer.encode(utterance_text, add_special_tokens=False)

    if len(ctx_ids) > max_context_tokens:
        ctx_ids = ctx_ids[-max_context_tokens:]
    if len(utt_ids) > max_utterance_tokens:
        utt_ids = utt_ids[:max_utterance_tokens]

    # Ensure at least 1 context token so causal shift has a valid preceding position.
    if not ctx_ids:
        fallback_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        ctx_ids = [int(fallback_id if fallback_id is not None else 0)]
    if not utt_ids:
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        utt_ids = [int(eos_id)]

    input_ids = ctx_ids + utt_ids
    labels = [-100] * len(ctx_ids) + list(utt_ids)

    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    label_tensor = torch.tensor([labels], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_tensor, dtype=torch.long, device=device)

    return {
        "input_ids": input_tensor,
        "attention_mask": attn_mask,
        "labels": label_tensor,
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
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute signed advantage-weighted CE loss with smooth penalty cap for R < 0.

    - R >= 0: L = R * mean(NLL(y | x))
    - R <  0: L = R * mean(c - softplus(c - NLL(y | x)))  where c = neg_nll_cap
    """
    valid_logits, valid_targets = extract_valid_shifted_logits_and_targets(logits, labels)
    if valid_targets.numel() == 0:
        zero = logits.sum() * 0.0
        return zero, {"raw_ce": 0.0, "weighted_loss": 0.0, "n_valid_tokens": 0}

    valid_logits_fp32 = valid_logits.float()
    token_nll = F.cross_entropy(valid_logits_fp32, valid_targets, reduction="none")
    raw_ce = token_nll.mean()

    r = float(reward)
    if not math.isfinite(r):
        raise ValueError(f"Reward must be finite, got {reward!r}")
    r = max(-1.0, min(1.0, r))
    if r >= 0.0:
        loss = r * raw_ce
    else:
        cap = float(neg_nll_cap)
        soft_capped_nll = cap - F.softplus(cap - token_nll)
        loss = r * soft_capped_nll.mean()

    return loss, {
        "raw_ce": float(raw_ce.detach().item()),
        "weighted_loss": float(loss.detach().item()),
        "n_valid_tokens": int(valid_targets.numel()),
    }


class SalienceReplayBuffer:
    """Bounded replay buffer storing high-salience experiences (|R| > 0.2, maxlen=200)."""

    def __init__(self, max_size: int = 200, salience_threshold: float = 0.2) -> None:
        self.max_size = int(max_size)
        self.salience_threshold = float(salience_threshold)
        self._items: deque[ReplayItem] = deque(maxlen=self.max_size)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def items(self) -> list[ReplayItem]:
        return list(self._items)

    def add(self, item: ReplayItem, force: bool = False) -> bool:
        """Add item iff |R| > salience_threshold (unless forced for ablation Condition A)."""
        if not force and abs(float(item.reward)) <= self.salience_threshold:
            return False
        self._items.append(item)
        return True

    @staticmethod
    def _select_recent_and_salient(items: list[ReplayItem], quota: int) -> list[ReplayItem]:
        if quota <= 0 or not items:
            return []
        if len(items) <= quota:
            return list(items)
        half = quota // 2
        recent = items[-half:] if half > 0 else []
        recent_ids = {id(it) for it in recent}
        remaining = [it for it in items if id(it) not in recent_ids]
        remaining.sort(key=lambda it: abs(it.reward), reverse=True)
        return recent + remaining[: quota - len(recent)]

    def sample_for_sleep(
        self,
        max_items: int = 24,
        rng: random.Random | None = None,
    ) -> list[ReplayItem]:
        """Mix valence-balanced (positive + negative) recent and top-salience memories without duplicates."""
        if not self._items:
            return []
        all_items = list(self._items)
        if len(all_items) <= max_items:
            selected = list(all_items)
        else:
            pos_items = [it for it in all_items if it.reward > 0.0]
            neg_items = [it for it in all_items if it.reward <= 0.0]
            if pos_items and neg_items:
                half = max_items // 2
                pos_quota = min(len(pos_items), half)
                neg_quota = min(len(neg_items), max_items - pos_quota)
                if pos_quota + neg_quota < max_items:
                    extra = max_items - (pos_quota + neg_quota)
                    if len(pos_items) > pos_quota:
                        pos_quota = min(len(pos_items), pos_quota + extra)
                    else:
                        neg_quota = min(len(neg_items), neg_quota + extra)
                selected = self._select_recent_and_salient(pos_items, pos_quota) + self._select_recent_and_salient(
                    neg_items, neg_quota
                )
            else:
                selected = self._select_recent_and_salient(all_items, max_items)

        if rng is not None:
            rng.shuffle(selected)
        return selected

    def to_serializable(self) -> list[dict[str, Any]]:
        return [
            {
                "heartbeat": it.heartbeat,
                "context_text": it.context_text,
                "utterance_text": it.utterance_text,
                "reward": it.reward,
                "telemetry": it.telemetry,
            }
            for it in self._items
        ]

    def load_serializable(self, records: list[dict[str, Any]]) -> None:
        self._items.clear()
        for rec in records[-self.max_size :]:
            self._items.append(
                ReplayItem(
                    heartbeat=int(rec["heartbeat"]),
                    context_text=str(rec["context_text"]),
                    utterance_text=str(rec["utterance_text"]),
                    reward=float(rec["reward"]),
                    telemetry=dict(rec.get("telemetry", {})),
                )
            )
