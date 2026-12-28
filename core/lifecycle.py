"""Irreversible organism lifecycle: birth, awake loop, sleep consolidation, and permanent death.

Design invariants:
- No identity or persona prompts are ever injected into the context stream.
- Slow plastic weights are persisted by irreversible overwrite (`plastic_weights.pt`,
  no backups, no rollback API).
- Death is strictly permanent: once `val_loss` is NaN/Inf, `KL(P_base || P_cur)`
  exceeds `kl_max_threshold`, or `entropy < 0.50 * initial_entropy`, `state.json`
  is written with `"status": "dead"` and all subsequent ticks raise `OrganismDeadError`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import re
import shutil
import tempfile
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import StoppingCriteriaList

from core.neuromod import (
    EventStopCriteria,
    ReplayItem,
    RewardBaselineTracker,
    SalienceReplayBuffer,
    TelemetryNeuromodulator,
    build_masked_utterance_tensors,
    compute_reward_ce_loss,
    sanitize_utterance,
)
from core.plastic_layer import PlasticModelController, atomic_replace
from core.sleep import ProbeEvaluator, SleepConfig, SleepConsolidator, _ImplicitInt
from envs.base_env import BaseEnv


class OrganismDeadError(RuntimeError):
    """Raised when attempting to wake, step, or sleep an irreversibly dead organism."""


@dataclass
class PendingTurn:
    """Public handle representing an observed event and proposed utterance awaiting feedback."""

    event_text: str
    obs_telemetry: dict[str, Any]
    context_text: str
    utterance: str
    empty_fallback: bool = False


@dataclass
class OrganismConfig:
    """Configuration for a single NeuroPlastic-Core organism."""

    agent_id: str
    run_dir: str
    seed: int = 42
    lr_fast: float = 5e-4
    fast_grad_clip: float = 1.0
    fast_decay: float = 0.90
    sleep_interval: int = 12
    kl_max_threshold: float = 2.0
    min_entropy_ratio: float = 0.50
    max_context_turns: int = 4
    max_context_tokens: int = 256
    max_utterance_tokens: int = 48
    max_new_tokens: int = 36
    temperature: float = 0.95
    top_p: float = 0.95
    repetition_penalty: float = 1.10
    neg_nll_cap: float = 6.0
    replay_max_size: int = 200
    replay_salience_threshold: float = 0.20
    min_replay_per_cycle: int = 2
    neuromod_enabled: bool = True  # Set False ONLY for Ablation Condition A
    kl_anchors_enabled: bool = True  # Set False ONLY for Ablation Condition B
    generate_probe_samples_on_sleep: bool = True
    use_advantage_baseline: bool = True
    advantage_ema_beta: float = 0.10
    downweight_leading_format: bool = True
    leading_format_weight: float = 0.0
    leading_format_kl_boost: float = 2.5
    aging_window_cycles: int = 5
    aging_min_delta_norm: float = 1e-4
    # v2.0 optional reversal-agility controls (defaults preserve v1.0 bit-for-bit):
    shift_threshold: float = 0.35
    shift_warmup_steps: int = 12
    short_term_age_decay: float | None = None
    shift_purge_age_cycles: float | None = None
    # When True, persists a crash-safe copy-on-write Fast sidecar (`fast_state_hb{hb}.pt`)
    # plus `state.json` on every awake heartbeat. When False, defers ALL checkpoint writes
    # (`plastic_weights.pt` + `state.json`) to birth, sleep boundaries, and death so ultra-long
    # runs avoid gigabytes of mid-cycle I/O (unexpected mid-cycle crashes roll back up to 1 cycle
    # to the last completed sleep boundary with zero split-brain).
    checkpoint_every_heartbeat: bool = True
    provenance: dict[str, Any] = field(default_factory=dict)
    sleep_config: SleepConfig = field(default_factory=SleepConfig)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def resolve_sleep_config(config: OrganismConfig) -> SleepConfig:
    """Pure helper resolving `SleepConfig` defaults/synchronization from `OrganismConfig`."""
    for fname in ("max_context_tokens", "max_utterance_tokens"):
        val = getattr(config, fname)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(
                f"OrganismConfig token limits must be positive integers (got {fname}={val!r})."
            )
    src_ctx = config.sleep_config.max_context_tokens
    src_utt = config.sleep_config.max_utterance_tokens
    sleep_cfg = SleepConfig(**asdict(config.sleep_config))
    sleep_cfg.enable_kl_anchors = bool(config.kl_anchors_enabled)
    sleep_cfg.neg_nll_cap = float(config.neg_nll_cap)
    # Inherit OrganismConfig token limits iff SleepConfig still holds the implicit default sentinel
    # (`_ImplicitInt`); any explicit int (via constructor, `dataclasses.replace`, or post-init
    # assignment) is preserved verbatim.
    sleep_cfg.max_context_tokens = (
        int(config.max_context_tokens)
        if isinstance(src_ctx, _ImplicitInt)
        else (int(src_ctx) if (isinstance(src_ctx, int) and not isinstance(src_ctx, bool)) else src_ctx)
    )
    sleep_cfg.max_utterance_tokens = (
        int(config.max_utterance_tokens)
        if isinstance(src_utt, _ImplicitInt)
        else (int(src_utt) if (isinstance(src_utt, int) and not isinstance(src_utt, bool)) else src_utt)
    )
    sleep_cfg.downweight_leading_format = bool(config.downweight_leading_format)
    sleep_cfg.leading_format_weight = float(config.leading_format_weight)
    sleep_cfg.leading_format_kl_boost = float(config.leading_format_kl_boost)
    return sleep_cfg


def _values_equal(sv: Any, cv: Any) -> bool:
    if isinstance(sv, bool) or isinstance(cv, bool):
        return isinstance(sv, bool) and isinstance(cv, bool) and sv == cv
    if isinstance(sv, (int, float)) and isinstance(cv, (int, float)):
        return math.isclose(float(sv), float(cv), rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(sv, (list, tuple)) and isinstance(cv, (list, tuple)):
        return len(sv) == len(cv) and all(_values_equal(a, b) for a, b in zip(sv, cv))
    return bool(sv == cv)


def diff_config_dicts(
    saved: dict[str, Any],
    current: dict[str, Any],
    *,
    ignore_keys: frozenset[str] = frozenset(),
    strict_keys: bool = False,
    defaults: dict[str, Any] | None = None,
    prefix: str = "",
) -> list[str]:
    """Recursively compare two serialized config/provenance dicts and return mismatch descriptions.

    - Handles bool vs int distinction strictly (`True` != `1`) even inside lists/tuples.
    - Compares numeric values (`int`/`float`) with `math.isclose(rel_tol=1e-9, abs_tol=1e-12)`.
    - When `strict_keys=True`, missing keys on either side are reported as mismatches.
    - When `strict_keys=False` and `defaults` is provided, keys absent from a legacy `saved`
      dict are tolerated ONLY when `current[k]` equals `defaults[k]`.
    """
    mismatches: list[str] = []
    saved_norm = dict(saved)
    if not prefix and "persist_fast_on_heartbeat" in saved_norm:
        legacy_val = saved_norm.pop("persist_fast_on_heartbeat")
        if "checkpoint_every_heartbeat" in saved_norm:
            if not _values_equal(legacy_val, saved_norm["checkpoint_every_heartbeat"]):
                mismatches.append(
                    f"conflicting keys persist_fast_on_heartbeat={legacy_val!r} vs "
                    f"checkpoint_every_heartbeat={saved_norm['checkpoint_every_heartbeat']!r}"
                )
        else:
            saved_norm["checkpoint_every_heartbeat"] = legacy_val

    keys = (set(saved_norm.keys()) | set(current.keys())) if (strict_keys or defaults is not None) else set(saved_norm.keys())
    for k in sorted(keys):
        if not prefix and k in ignore_keys:
            continue
        full_key = f"{prefix}{k}"
        if k not in saved_norm:
            if strict_keys:
                mismatches.append(f"{full_key} missing in saved (current={current[k]!r})")
            elif defaults is not None and k in defaults and not _values_equal(current[k], defaults[k]):
                mismatches.append(
                    f"{full_key} missing in legacy saved but current={current[k]!r} != default={defaults[k]!r}"
                )
            continue
        if k not in current:
            mismatches.append(f"{full_key} missing in current (saved={saved_norm[k]!r})")
            continue
        sv = saved_norm[k]
        cv = current[k]
        if isinstance(sv, dict) and isinstance(cv, dict):
            sub_defaults = defaults.get(k) if isinstance(defaults, dict) and isinstance(defaults.get(k), dict) else None
            mismatches.extend(
                diff_config_dicts(
                    sv,
                    cv,
                    strict_keys=strict_keys,
                    defaults=sub_defaults,
                    prefix=f"{full_key}.",
                )
            )
        elif not _values_equal(sv, cv):
            mismatches.append(f"{full_key} saved={sv!r} != current={cv!r}")
    return mismatches


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NeuroPlasticOrganism:
    """Full lifecycle controller for one irreversible NeuroPlastic-Core organism."""

    def __init__(
        self,
        controller: PlasticModelController,
        tokenizer: Any,
        probe_evaluator: ProbeEvaluator,
        config: OrganismConfig,
        neuromodulator: TelemetryNeuromodulator | None = None,
    ) -> None:
        self.controller = controller
        self.tokenizer = tokenizer
        self.probe_evaluator = probe_evaluator
        self.config = config
        self.neuromod = neuromodulator or TelemetryNeuromodulator()

        sleep_cfg = resolve_sleep_config(config)
        self.sleep_consolidator = SleepConsolidator(config=sleep_cfg)
        # Keep resolved sleep_config synchronized inside config for accurate serialization & validation.
        self.config.sleep_config = sleep_cfg

        self.run_dir = Path(config.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "state.json"
        self.weights_path = self.run_dir / "plastic_weights.pt"
        self.fast_weights_path = self.run_dir / "fast_state.pt"

        self.replay_buffer = SalienceReplayBuffer(
            max_size=config.replay_max_size,
            salience_threshold=config.replay_salience_threshold,
            seed=config.seed,
        )
        self.reward_baseline = RewardBaselineTracker(
            ema_beta=config.advantage_ema_beta,
            shift_threshold=config.shift_threshold,
            shift_warmup_steps=config.shift_warmup_steps,
        )
        self.stream_turns: deque[tuple[str, str]] = deque(maxlen=config.max_context_turns)
        self._cycle_replay_added: int = 0
        self._cycle_candidates: list[ReplayItem] = []
        self._rng = random.Random(config.seed)
        self._fast_optimizer = torch.optim.SGD(
            self.controller.fast_parameters(), lr=config.lr_fast
        )

        self.state: dict[str, Any] = {}
        self._initialize_or_resume()

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _serialize_rng_state(self) -> list[Any]:
        version, state_tuple, gauss = self._rng.getstate()
        return [version, list(state_tuple), gauss]

    def _restore_rng_state(self, saved: list[Any]) -> None:
        if isinstance(saved, list) and len(saved) == 3:
            self._rng.setstate((int(saved[0]), tuple(saved[1]), saved[2]))

    def _save_state_json(self) -> None:
        self.state["stream_turns"] = [[ev, utt] for ev, utt in self.stream_turns]
        self.state["rng_state"] = self._serialize_rng_state()
        self.state["reward_baseline"] = self.reward_baseline.to_dict()
        self.state["cycle_replay_added"] = int(self._cycle_replay_added)
        self.state["cycle_candidates"] = [
            SalienceReplayBuffer._item_to_dict(it) for it in self._cycle_candidates
        ]
        tmp_path = self.state_path.with_name(f".state.{os.getpid()}.json.tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            atomic_replace(tmp_path, self.state_path)
        finally:
            if tmp_path.exists():
                with contextlib.suppress(OSError):
                    tmp_path.unlink()

    def _fast_sidecar_path(self, heartbeat: int) -> Path:
        return self.run_dir / f"fast_state_hb{int(heartbeat)}.pt"

    def _cleanup_stale_fast_sidecars(self, keep_heartbeat: int | None = None) -> None:
        """Remove obsolete or uncommitted mid-cycle fast sidecar files."""
        keep_name = self._fast_sidecar_path(keep_heartbeat).name if keep_heartbeat is not None else None
        for p in self.run_dir.glob("fast_state*.pt"):
            if keep_name is not None and p.name == keep_name:
                continue
            with contextlib.suppress(OSError):
                p.unlink()

    def _save_plastic_checkpoint(self, sleep_cycle: int, heartbeat: int) -> None:
        """Persist full Fast/Slow weights + AdamW momentum + Torch RNG on birth/sleep (no backups)."""
        meta: dict[str, Any] = {
            "agent_id": self.config.agent_id,
            "sleep_cycle": int(sleep_cycle),
            "heartbeat": int(heartbeat),
            "torch_rng_state": torch.get_rng_state().cpu(),
        }
        if torch.cuda.is_available():
            meta["cuda_rng_state"] = torch.cuda.get_rng_state().cpu()
        opt_state = self.sleep_consolidator.export_optimizer_state()
        if opt_state is not None:
            meta["sleep_optimizer_state"] = opt_state
        self.controller.save_plastic_state(self.weights_path, metadata=meta)

    def _save_fast_checkpoint(self, sleep_cycle: int, heartbeat: int) -> Path:
        """Crash-safe copy-on-write mid-cycle save of Fast weights + Torch RNG only."""
        meta: dict[str, Any] = {
            "agent_id": self.config.agent_id,
            "sleep_cycle": int(sleep_cycle),
            "heartbeat": int(heartbeat),
            "torch_rng_state": torch.get_rng_state().cpu(),
        }
        if torch.cuda.is_available():
            meta["cuda_rng_state"] = torch.cuda.get_rng_state().cpu()
        target = self._fast_sidecar_path(heartbeat)
        return self.controller.save_fast_state(target, metadata=meta)

    def _build_provenance(self) -> dict[str, Any]:
        """Build canonical provenance dict stamped at birth and verified symmetrically on resume."""
        prov = dict(self.config.provenance)
        model_name_attr = getattr(getattr(self.controller.model, "config", None), "_name_or_path", None)
        if model_name_attr and "model_name" not in prov:
            prov["model_name"] = str(model_name_attr)
        prov.setdefault("plastic_config", self.controller.config.to_dict())
        return prov

    def _validate_resume_config(self) -> None:
        """Strictly verify ALL OrganismConfig, SleepConfig, and provenance fields match `state.json` on resume."""
        saved_agent = self.state.get("agent_id")
        if saved_agent is not None and str(saved_agent) != str(self.config.agent_id):
            raise ValueError(
                f"Resume config mismatch: agent_id saved={saved_agent!r} != current={self.config.agent_id!r}."
            )
        saved_seed = self.state.get("seed")
        if saved_seed is not None and int(saved_seed) != int(self.config.seed):
            raise ValueError(
                f"Resume config mismatch for '{self.config.agent_id}': seed saved={saved_seed} != current={self.config.seed}."
            )
        saved_cfg = self.state.get("config")
        if not isinstance(saved_cfg, dict) or not saved_cfg:
            raise ValueError(
                f"Resume config invalid for '{self.config.agent_id}': missing or empty config block in state.json."
            )
        if not isinstance(saved_cfg.get("sleep_config"), dict) or not saved_cfg["sleep_config"]:
            raise ValueError(
                f"Resume config invalid for '{self.config.agent_id}': missing or empty sleep_config block in state.json."
            )
        cur_cfg = self.config.to_dict()
        default_cfg = OrganismConfig(agent_id=self.config.agent_id, run_dir=self.config.run_dir).to_dict()
        cfg_diffs = diff_config_dicts(
            saved_cfg,
            cur_cfg,
            ignore_keys=frozenset({"run_dir", "provenance"}),
            strict_keys=False,
            defaults=default_cfg,
        )
        if cfg_diffs:
            raise ValueError(
                f"Resume config mismatch for '{self.config.agent_id}': {'; '.join(cfg_diffs)}"
            )

        saved_prov = self.state.get("provenance")
        if not isinstance(saved_prov, dict):
            raise ValueError(
                f"Resume provenance invalid for '{self.config.agent_id}': missing or non-dict provenance block in state.json."
            )
        cur_prov = self._build_provenance()
        prov_diffs = diff_config_dicts(saved_prov, cur_prov, strict_keys=True)
        if prov_diffs:
            raise ValueError(
                f"Resume provenance mismatch for '{self.config.agent_id}': {'; '.join(prov_diffs)}"
            )

    def _initialize_or_resume(self) -> None:
        if self.state_path.exists():
            with self.state_path.open("r", encoding="utf-8") as f:
                self.state = json.load(f)
            if self.state.get("status") == "dead":
                raise OrganismDeadError(
                    f"Organism '{self.config.agent_id}' is permanently dead "
                    f"(reason={self.state.get('death_reason')}). Rollback is disabled."
                )
            self._validate_resume_config()
            state_hb = int(self.state.get("heartbeat", 0))
            state_sc = int(self.state.get("sleep_cycle", 0))
            if self.weights_path.exists():
                loaded_meta = self.controller.load_plastic_state(self.weights_path)
                if "sleep_cycle" in loaded_meta and int(loaded_meta["sleep_cycle"]) != state_sc:
                    raise RuntimeError(
                        f"Checkpoint split-brain mismatch for '{self.config.agent_id}': "
                        f"weights sleep_cycle={loaded_meta['sleep_cycle']} != state.json sleep_cycle={state_sc}."
                    )
                if "sleep_optimizer_state" in loaded_meta:
                    self.sleep_consolidator.load_optimizer_state(
                        loaded_meta["sleep_optimizer_state"], self.controller
                    )
                weights_hb = int(loaded_meta.get("heartbeat", state_hb))
                rng_source_meta = loaded_meta
                if state_hb != weights_hb:
                    # Look up the exact heartbeat-keyed sidecar first (crash-safe copy-on-write),
                    # falling back to legacy `fast_state.pt` if present.
                    hb_sidecar = self._fast_sidecar_path(state_hb)
                    sidecar_path = hb_sidecar if hb_sidecar.exists() else (
                        self.fast_weights_path if self.fast_weights_path.exists() else None
                    )
                    if sidecar_path is not None:
                        fast_meta = self.controller.load_fast_state(sidecar_path)
                        fast_agent = fast_meta.get("agent_id")
                        if fast_agent is not None and str(fast_agent) != str(self.config.agent_id):
                            raise RuntimeError(
                                f"Checkpoint split-brain mismatch for '{self.config.agent_id}': "
                                f"fast_state agent_id={fast_agent!r} != {self.config.agent_id!r}."
                            )
                        if int(fast_meta.get("heartbeat", -1)) != state_hb or int(fast_meta.get("sleep_cycle", -1)) != state_sc:
                            raise RuntimeError(
                                f"Checkpoint split-brain mismatch for '{self.config.agent_id}': "
                                f"fast_state (hb={fast_meta.get('heartbeat')}, sc={fast_meta.get('sleep_cycle')}) "
                                f"!= state.json (hb={state_hb}, sc={state_sc})."
                            )
                        rng_source_meta = fast_meta
                        # Crash-safe legacy migration: atomically promote legacy `fast_state.pt` to
                        # `fast_state_hb{state_hb}.pt` BEFORE cleaning up stale sidecars so an
                        # immediate post-resume crash remains 100% recoverable.
                        if sidecar_path == self.fast_weights_path and not hb_sidecar.exists():
                            tmp_promote: Path | None = None
                            try:
                                with tempfile.NamedTemporaryFile(
                                    mode="wb",
                                    dir=str(self.run_dir),
                                    prefix=f".{hb_sidecar.name}.",
                                    suffix=".tmp",
                                    delete=False,
                                ) as dst_f:
                                    tmp_promote = Path(dst_f.name)
                                    with sidecar_path.open("rb") as src_f:
                                        shutil.copyfileobj(src_f, dst_f)
                                    dst_f.flush()
                                    os.fsync(dst_f.fileno())
                                atomic_replace(tmp_promote, hb_sidecar)
                            finally:
                                if tmp_promote is not None and tmp_promote.exists():
                                    with contextlib.suppress(OSError):
                                        tmp_promote.unlink()
                        self._cleanup_stale_fast_sidecars(keep_heartbeat=state_hb)
                    else:
                        raise RuntimeError(
                            f"Checkpoint split-brain mismatch for '{self.config.agent_id}': "
                            f"weights heartbeat={weights_hb} != state.json heartbeat={state_hb} (no matching fast_state sidecar)."
                        )
                else:
                    # Clean any orphaned uncommitted mid-cycle sidecars if state.json matches plastic_weights.pt.
                    self._cleanup_stale_fast_sidecars(keep_heartbeat=None)
                if isinstance(rng_source_meta.get("torch_rng_state"), torch.Tensor):
                    torch.set_rng_state(rng_source_meta["torch_rng_state"].to(dtype=torch.uint8, device="cpu"))
                if torch.cuda.is_available() and isinstance(rng_source_meta.get("cuda_rng_state"), torch.Tensor):
                    torch.cuda.set_rng_state(rng_source_meta["cuda_rng_state"].to(dtype=torch.uint8, device="cpu"))
            elif state_hb > 0 or state_sc > 0:
                raise FileNotFoundError(
                    f"Organism '{self.config.agent_id}' has live state.json "
                    f"(hb={state_hb}, sleep={state_sc}) "
                    f"but missing plastic weights at '{self.weights_path}'. Refusing silent reset."
                )
            if "replay_items" in self.state:
                self.replay_buffer.load_serializable(self.state["replay_items"])
            if "stream_turns" in self.state:
                self.stream_turns.clear()
                for pair in self.state["stream_turns"][-self.config.max_context_turns :]:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        self.stream_turns.append((str(pair[0]), str(pair[1])))
            if "rng_state" in self.state:
                self._restore_rng_state(self.state["rng_state"])
            if "reward_baseline" in self.state:
                self.reward_baseline.load_dict(self.state["reward_baseline"])
            self._cycle_replay_added = int(self.state.get("cycle_replay_added", 0))
            self._cycle_candidates = [
                SalienceReplayBuffer._dict_to_item(rec)
                for rec in self.state.get("cycle_candidates", [])
                if isinstance(rec, dict)
            ]
            return

        # Fresh birth: record baseline probe metrics at t=0 (exact Base distribution).
        set_global_seed(self.config.seed)
        init_probe = self.probe_evaluator.evaluate(
            controller=self.controller,
            tokenizer=self.tokenizer,
            mode="slow_only",
            max_new_tokens=self.config.max_new_tokens,
            generate_samples=False,
        )
        initial_entropy = float(init_probe["entropy"])
        provenance = self._build_provenance()
        self.state = {
            "agent_id": self.config.agent_id,
            "seed": self.config.seed,
            "status": "alive",
            "death_reason": None,
            "born_at": self._now_iso(),
            "updated_at": self._now_iso(),
            "heartbeat": 0,
            "sleep_cycle": 0,
            "initial_entropy": initial_entropy,
            "initial_val_loss": float(init_probe["val_loss"]),
            "provenance": provenance,
            "config": self.config.to_dict(),
            "latest_metrics": {
                "entropy": initial_entropy,
                "entropy_ratio": 1.0,
                "kl_base_cur": float(init_probe["kl_base_cur"]),
                "val_loss": float(init_probe["val_loss"]),
                "slow_delta_norm": 0.0,
                "rolling_slow_delta_mean": 0.0,
                "stagnation_cycles": 0,
                "aging_warning": False,
            },
            "cycle_history": [],
            "reward_history": [],
            "advantage_history": [],
            "slow_delta_history": [],
            "stagnation_cycles": 0,
            "aging_warning": False,
            "replay_items": self.replay_buffer.to_serializable(),
        }
        self._save_plastic_checkpoint(sleep_cycle=0, heartbeat=0)
        self._save_state_json()

    @property
    def is_alive(self) -> bool:
        return self.state.get("status") == "alive"

    def _require_alive(self) -> None:
        if not self.is_alive:
            raise OrganismDeadError(
                f"Organism '{self.config.agent_id}' is permanently dead "
                f"(reason={self.state.get('death_reason')})."
            )

    def _mark_dead(self, reason: str, metrics: dict[str, Any] | None = None) -> None:
        self.state["status"] = "dead"
        self.state["death_reason"] = reason
        self.state["died_at"] = self._now_iso()
        self.state["updated_at"] = self._now_iso()
        if metrics:
            self.state["latest_metrics"] = metrics
        self._save_state_json()

    def _build_stream_context(self, current_event: str) -> str:
        """Assemble pure event+self stream context (STRICTLY zero identity/roleplay text)."""
        parts: list[str] = []
        for ev, utt in self.stream_turns:
            parts.append(f"{ev.strip()}\n{utt.strip()}")
        parts.append(f"{current_event.strip()}\n")
        return "\n".join(parts)

    @torch.inference_mode()
    def _generate_utterance(self, context_text: str) -> tuple[str, bool]:
        model = self.controller.model
        device = next(model.parameters()).device
        was_training = model.training
        prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
        model.eval()
        if prev_use_cache is not None:
            model.config.use_cache = True

        try:
            for p in self.controller.fast_parameters():
                if not torch.isfinite(p).all().item():
                    raise RuntimeError("Non-finite Fast plastic parameter detected before generation.")
            ctx_ids = self.tokenizer.encode(context_text, add_special_tokens=False)
            max_ctx = max(1, int(self.config.max_context_tokens))
            if len(ctx_ids) > max_ctx:
                # Preserve the TAIL (newest event + recent turns), matching build_masked_utterance_tensors.
                ctx_ids = ctx_ids[-max_ctx:]
            if not ctx_ids:
                fallback_id = (
                    self.tokenizer.bos_token_id
                    if getattr(self.tokenizer, "bos_token_id", None) is not None
                    else getattr(self.tokenizer, "eos_token_id", 0)
                )
                ctx_ids = [int(fallback_id if fallback_id is not None else 0)]
            input_ids = torch.tensor([ctx_ids], dtype=torch.long, device=device)
            enc = {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids, dtype=torch.long, device=device),
            }
            prompt_len = int(input_ids.shape[1])
            stop_criteria = StoppingCriteriaList(
                [EventStopCriteria(self.tokenizer, prompt_length=prompt_len)]
            )
            with self.controller.forward_mode("active"):
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=self.config.temperature > 0.0,
                    temperature=max(1e-5, self.config.temperature),
                    top_p=self.config.top_p,
                    repetition_penalty=self.config.repetition_penalty,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    stopping_criteria=stop_criteria,
                )
            raw_text = self.tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=True)
            utt = sanitize_utterance(raw_text)
            if not utt or not re.search(r"[a-zA-Z0-9\u3040-\u30ff\u4e00-\u9fff]", utt):
                return ".", True
            return utt, False
        finally:
            self.controller.clear_router_probs()
            if prev_use_cache is not None:
                model.config.use_cache = prev_use_cache
            if was_training:
                model.train()

    def _update_fast_layer(
        self, context_text: str, utterance_text: str, reward: float
    ) -> dict[str, Any]:
        """Online 1-heartbeat update of Fast Plastic Layer only, followed by 0.90 decay."""
        model = self.controller.model
        device = next(model.parameters()).device
        was_training = model.training
        prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
        if prev_use_cache is not None:
            model.config.use_cache = False

        self.controller.set_trainable("awake")
        model.train()
        nan_detected = False
        step_succeeded = False
        loss_info: dict[str, float] = {"raw_ce": 0.0, "weighted_loss": 0.0, "n_valid_tokens": 0}
        grad_norm = 0.0

        try:
            batch = build_masked_utterance_tensors(
                tokenizer=self.tokenizer,
                context_text=context_text,
                utterance_text=utterance_text,
                device=device,
                max_context_tokens=self.config.max_context_tokens,
                max_utterance_tokens=self.config.max_utterance_tokens,
                downweight_leading_format=self.config.downweight_leading_format,
                leading_format_weight=self.config.leading_format_weight,
            )
            self._fast_optimizer.zero_grad(set_to_none=True)
            with self.controller.forward_mode("active"):
                logits = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                ).logits
                loss, loss_info = compute_reward_ce_loss(
                    logits=logits,
                    labels=batch["labels"],
                    reward=reward,
                    neg_nll_cap=self.config.neg_nll_cap,
                    token_weights=batch.get("token_weights"),
                )
                del logits

                if not torch.isfinite(loss).item():
                    nan_detected = True
                else:
                    # Keep backward INSIDE forward_mode("active") for gradient checkpointing.
                    loss.backward()

            if not nan_detected:
                fast_params = self.controller.fast_parameters()
                grads_finite = all(
                    torch.isfinite(p.grad).all().item()
                    for p in fast_params
                    if p.grad is not None
                )
                if not grads_finite:
                    nan_detected = True
                else:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            fast_params, max_norm=self.config.fast_grad_clip
                        ).item()
                    )
                    if not math.isfinite(grad_norm):
                        nan_detected = True
                    else:
                        self._fast_optimizer.step()
                        step_succeeded = True

            if not nan_detected:
                for p in self.controller.fast_parameters():
                    if not torch.isfinite(p).all().item():
                        nan_detected = True
                        step_succeeded = False
                        break
        finally:
            self._fast_optimizer.zero_grad(set_to_none=True)
            self.controller.clear_router_probs()
            self.controller.set_trainable("none")
            if step_succeeded and not nan_detected:
                self.controller.decay_fast(self.config.fast_decay)
            if prev_use_cache is not None:
                model.config.use_cache = prev_use_cache
            if not was_training:
                model.eval()

        return {
            **loss_info,
            "fast_grad_norm": grad_norm,
            "nan_detected": nan_detected,
        }

    def check_vital_signs(self, probe_metrics: dict[str, Any], sleep_nan: bool = False) -> str | None:
        """Evaluate irreversible death rules; returns death_reason or None if healthy."""
        val_loss = float(probe_metrics.get("val_loss", float("nan")))
        kl_base_cur = float(probe_metrics.get("kl_base_cur", float("inf")))
        entropy = float(probe_metrics.get("entropy", float("nan")))
        init_ent = max(1e-6, float(self.state["initial_entropy"]))

        if sleep_nan or probe_metrics.get("nan_detected") or not math.isfinite(val_loss):
            return "val_loss_nan"
        if not math.isfinite(kl_base_cur) or kl_base_cur > self.config.kl_max_threshold:
            return f"kl_exceeded({kl_base_cur:.4f}>{self.config.kl_max_threshold:.2f})"
        if not math.isfinite(entropy) or entropy < self.config.min_entropy_ratio * init_ent:
            return f"entropy_collapse({entropy:.4f}<{self.config.min_entropy_ratio * init_ent:.4f})"
        return None

    def status_summary(self) -> dict[str, Any]:
        """Return public vital-signs summary for CLI/telemetry consumers."""
        latest = self.state.get("latest_metrics", {})
        norms = self.controller.plastic_norms()
        return {
            "agent_id": self.config.agent_id,
            "alive": self.is_alive,
            "death_reason": self.state.get("death_reason"),
            "heartbeat": int(self.state.get("heartbeat", 0)),
            "sleep_cycle": int(self.state.get("sleep_cycle", 0)),
            "replay_size": len(self.replay_buffer),
            "replay_short_term": self.replay_buffer.short_term_count,
            "replay_long_term": self.replay_buffer.long_term_count,
            "initial_entropy": float(self.state.get("initial_entropy", 0.0)),
            "entropy": float(latest.get("entropy", 0.0)),
            "kl_base_cur": float(latest.get("kl_base_cur", 0.0)),
            "val_loss": float(latest.get("val_loss", 0.0)),
            "fast_fro_norm": norms["fast_fro_norm"],
            "slow_fro_norm": norms["slow_fro_norm"],
            "slow_delta_norm": float(latest.get("slow_delta_norm", 0.0)),
            "rolling_slow_delta_mean": float(latest.get("rolling_slow_delta_mean", 0.0)),
            "stagnation_cycles": int(self.state.get("stagnation_cycles", 0)),
            "aging_warning": bool(self.state.get("aging_warning", False)),
        }

    def propose_turn(self, env: BaseEnv) -> PendingTurn:
        """Observe `env` and generate a candidate utterance without updating weights yet."""
        self._require_alive()
        event_text, obs_telemetry = env.observe()
        context_text = self._build_stream_context(event_text)
        utterance, empty_fallback = self._generate_utterance(context_text)
        return PendingTurn(
            event_text=event_text,
            obs_telemetry=obs_telemetry,
            context_text=context_text,
            utterance=utterance,
            empty_fallback=empty_fallback,
        )

    def commit_turn(
        self,
        turn: PendingTurn,
        env: BaseEnv,
        auto_sleep: bool = True,
        generate_probe_samples: bool = True,
    ) -> dict[str, Any]:
        """Commit `env.step(turn.utterance)`, run Fast update + decay, and optional sleep."""
        self._require_alive()
        _next_event, reward_telemetry = env.step(turn.utterance)

        if self.config.neuromod_enabled:
            raw_reward = self.neuromod.compute_reward(reward_telemetry)
            if self.config.use_advantage_baseline:
                learning_signal, baseline_used = self.reward_baseline.compute_advantage(raw_reward)
            else:
                learning_signal, baseline_used = raw_reward, 0.0
        else:
            raw_reward = 1.0
            learning_signal = 1.0
            baseline_used = 0.0

        if turn.empty_fallback:
            fast_stats = {
                "raw_ce": 0.0,
                "weighted_loss": 0.0,
                "n_valid_tokens": 0,
                "fast_grad_norm": 0.0,
                "nan_detected": False,
            }
            self.controller.decay_fast(self.config.fast_decay)
        else:
            fast_stats = self._update_fast_layer(turn.context_text, turn.utterance, learning_signal)

        self.state["heartbeat"] = int(self.state["heartbeat"]) + 1
        hb = int(self.state["heartbeat"])
        self.state["updated_at"] = self._now_iso()
        self.state["reward_history"].append(round(float(raw_reward), 4))
        self.state.setdefault("advantage_history", []).append(round(float(learning_signal), 4))
        if not turn.empty_fallback:
            self.stream_turns.append((turn.event_text, turn.utterance))

        added_to_replay = False
        if not turn.empty_fallback:
            replay_item = ReplayItem(
                heartbeat=hb,
                context_text=turn.context_text,
                utterance_text=turn.utterance,
                reward=learning_signal,
                telemetry=reward_telemetry,
                raw_reward=raw_reward,
            )
            added_to_replay = self.replay_buffer.add(
                replay_item,
                force=not self.config.neuromod_enabled,
            )
            if added_to_replay:
                self._cycle_replay_added += 1
            else:
                self._cycle_candidates.append(replay_item)

        result: dict[str, Any] = {
            "heartbeat": hb,
            "event_text": turn.event_text,
            "utterance": turn.utterance,
            "obs_telemetry": turn.obs_telemetry,
            "reward_telemetry": reward_telemetry,
            "reward": raw_reward,
            "advantage": learning_signal,
            "reward_baseline": baseline_used,
            "added_to_replay": added_to_replay,
            "replay_size": len(self.replay_buffer),
            "fast_stats": fast_stats,
            "sleep_report": None,
            "alive": True,
        }

        if fast_stats["nan_detected"]:
            self._mark_dead("fast_update_nan", {"heartbeat": hb, "val_loss": float("nan")})
            result["alive"] = False
            return result

        if auto_sleep and hb % self.config.sleep_interval == 0:
            sleep_report = self.sleep(generate_probe_samples=generate_probe_samples)
            result["sleep_report"] = sleep_report
            result["alive"] = self.is_alive
        else:
            self.state["replay_items"] = self.replay_buffer.to_serializable()
            if self.config.checkpoint_every_heartbeat:
                self._save_fast_checkpoint(
                    sleep_cycle=int(self.state["sleep_cycle"]),
                    heartbeat=hb,
                )
                self._save_state_json()
                self._cleanup_stale_fast_sidecars(keep_heartbeat=hb)

        return result

    def heartbeat(self, env: BaseEnv, auto_sleep: bool = True) -> dict[str, Any]:
        """Run one full awake heartbeat: propose_turn -> commit_turn."""
        turn = self.propose_turn(env)
        return self.commit_turn(
            turn,
            env,
            auto_sleep=auto_sleep,
            generate_probe_samples=self.config.generate_probe_samples_on_sleep,
        )

    def sleep(self, generate_probe_samples: bool = True) -> dict[str, Any]:
        """Run dual-KL sleep consolidation, vital-sign audit, then irreversible persistence."""
        self._require_alive()

        cycle_idx = int(self.state["sleep_cycle"]) + 1
        if self.config.neuromod_enabled and self.config.min_replay_per_cycle > 0:
            self.replay_buffer.ensure_cycle_minimum(
                candidates=self._cycle_candidates,
                added_this_cycle=self._cycle_replay_added,
                min_items=self.config.min_replay_per_cycle,
            )
        self._cycle_replay_added = 0
        self._cycle_candidates.clear()

        shift_score = self.reward_baseline.regime_shift_score if self.config.use_advantage_baseline else 0.0
        cur_hb = int(self.state["heartbeat"])
        selected = self.replay_buffer.sample_for_sleep(
            max_items=self.sleep_consolidator.config.max_replay_items,
            rng=self._rng,
            contrastive_pairs=bool(self.config.neuromod_enabled),
            regime_shift_score=shift_score,
            current_heartbeat=cur_hb,
            short_term_age_decay=self.config.short_term_age_decay,
            shift_purge_age_cycles=self.config.shift_purge_age_cycles,
            heartbeats_per_cycle=self.config.sleep_interval,
        )
        prev_kl_base = float(self.state.get("latest_metrics", {}).get("kl_base_cur", 0.0))
        prev_aging = bool(self.state.get("aging_warning", False))
        sleep_stats = self.sleep_consolidator.consolidate(
            controller=self.controller,
            tokenizer=self.tokenizer,
            replay_items=selected,
            seed=self.config.seed + cycle_idx * 1009,
            washout_fast=True,
            current_kl_base=prev_kl_base,
            kl_max_threshold=self.config.kl_max_threshold,
            aging_active=prev_aging,
            regime_shift_score=shift_score,
        )

        # Evaluate vital signs BEFORE committing weights to disk to prevent Split-Brain
        # corruption if sleep produced NaN or probe evaluation aborts.
        probe_metrics = self.probe_evaluator.evaluate(
            controller=self.controller,
            tokenizer=self.tokenizer,
            mode="slow_only",
            max_new_tokens=self.config.max_new_tokens,
            generate_samples=generate_probe_samples,
        )

        init_ent = max(1e-6, float(self.state["initial_entropy"]))
        ent_ratio = float(probe_metrics["entropy"]) / init_ent
        norms = self.controller.plastic_norms()

        # Non-lethal aging / plasticity-exhaustion monitor over rolling slow_delta_norm window.
        slow_delta_norm = float(sleep_stats.get("slow_delta_norm", 0.0))
        delta_hist: list[float] = self.state.setdefault("slow_delta_history", [])
        delta_hist.append(round(slow_delta_norm, 6))
        win = max(1, int(self.config.aging_window_cycles))
        recent_deltas = delta_hist[-win:]
        rolling_delta_mean = sum(recent_deltas) / float(len(recent_deltas))
        if len(delta_hist) >= win and rolling_delta_mean < float(self.config.aging_min_delta_norm):
            stagnation_cycles = int(self.state.get("stagnation_cycles", 0)) + 1
            aging_warning = True
        else:
            stagnation_cycles = 0
            aging_warning = False
        self.state["stagnation_cycles"] = stagnation_cycles
        self.state["aging_warning"] = aging_warning

        summary = {
            "sleep_cycle": cycle_idx,
            "heartbeat": int(self.state["heartbeat"]),
            "entropy": float(probe_metrics["entropy"]),
            "entropy_ratio": ent_ratio,
            "kl_base_cur": float(probe_metrics["kl_base_cur"]),
            "val_loss": float(probe_metrics["val_loss"]),
            "repetition_rate": float(probe_metrics["repetition_rate"]),
            "mean_axis_score": float(probe_metrics["mean_axis_score"]),
            "slow_delta_norm": slow_delta_norm,
            "rolling_slow_delta_mean": rolling_delta_mean,
            "stagnation_cycles": stagnation_cycles,
            "aging_warning": aging_warning,
            "effective_kl_base_weight": float(sleep_stats.get("effective_kl_base_weight", 0.15)),
            "effective_kl_prev_weight": float(sleep_stats.get("effective_kl_prev_weight", 0.35)),
            "effective_lr_slow": float(
                sleep_stats.get("effective_lr_slow", self.sleep_consolidator.config.lr_slow)
            ),
            "regime_shift_score": round(float(shift_score), 4),
            "replay_short_term": self.replay_buffer.short_term_count,
            "replay_long_term": self.replay_buffer.long_term_count,
            "sleep_stats": sleep_stats,
            "plastic_norms": norms,
        }

        self.state["sleep_cycle"] = cycle_idx
        self.state["latest_metrics"] = {
            "entropy": summary["entropy"],
            "entropy_ratio": ent_ratio,
            "kl_base_cur": summary["kl_base_cur"],
            "val_loss": summary["val_loss"],
            "repetition_rate": summary["repetition_rate"],
            "mean_axis_score": summary["mean_axis_score"],
            "slow_delta_norm": slow_delta_norm,
            "rolling_slow_delta_mean": rolling_delta_mean,
            "stagnation_cycles": stagnation_cycles,
            "aging_warning": aging_warning,
        }
        self.state["cycle_history"].append(summary)
        self.state["replay_items"] = self.replay_buffer.to_serializable()

        death_reason = self.check_vital_signs(
            probe_metrics, sleep_nan=bool(sleep_stats["nan_detected"])
        )
        if death_reason is not None:
            summary["death_reason"] = death_reason
            self._mark_dead(death_reason, self.state["latest_metrics"])
        else:
            # Alive: irreversibly overwrite plastic weights in place (no backups), then state.json.
            self._save_plastic_checkpoint(
                sleep_cycle=cycle_idx,
                heartbeat=int(self.state["heartbeat"]),
            )
            summary["death_reason"] = None
            self.state["updated_at"] = self._now_iso()
            self._save_state_json()
            # Clear mid-cycle fast sidecars ONLY after both plastic_weights.pt and state.json are committed.
            self._cleanup_stale_fast_sidecars(keep_heartbeat=None)

        return {
            **summary,
            "alive": self.is_alive,
            "probe_completions": probe_metrics.get("completions", []),
        }
