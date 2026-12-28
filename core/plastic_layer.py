"""Frozen base model wrapper with two-timescale (Fast/Slow) plastic layers.

Architectural invariants:
- The underlying base model (default: Qwen/Qwen3-1.7B-Base, RLHF-free) is strictly
  frozen (`requires_grad=False`) across all parameters.
- Only transformer layers 10..25 (16 middle-to-late layers) have `self_attn.o_proj`
  and `mlp.down_proj` wrapped with additive low-rank Fast (r=16) and Slow (r=32)
  plastic projections (`alpha/r = 2.0`). Early layers (0..9), late syntax/head layers
  (26..27), embeddings, norms, and lm_head remain completely untouched.
- Fast layer adapts online per heartbeat and decays exponentially (`gamma=0.90` per
  heartbeat, `0.20` post-sleep washout) by scaling `fast_B` so effective
  `DeltaW_fast = (alpha/r) * fast_B @ fast_A` decays by exact `gamma` without
  collapsing `fast_A` gradients.
- Slow layer updates only during sleep consolidation and is persisted by irreversible
  in-place overwrite (no backup files, no rollback API).
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.util
import inspect
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

ForwardMode = Literal["active", "slow_only", "base", "prev_slow"]
TrainStage = Literal["awake", "sleep", "none"]


def get_git_commit_short() -> str:
    """Return short HEAD commit SHA (suffixed with '-dirty' on tracked edits or untracked code/config files), or 'unknown'."""
    try:
        repo_root = Path(__file__).resolve().parent.parent
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        if not sha:
            return "unknown"
        status_out = subprocess.check_output(
            ["git", "-c", "core.quotepath=false", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=all"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        )
        code_exts = (".py", ".toml", ".yml", ".yaml")
        is_dirty = False
        for line in status_out.splitlines():
            if not line.strip():
                continue
            if line.startswith("?? "):
                rel = line[3:].strip().strip('"').lower()
                if rel.startswith(("runs/", "pytest-of-")):
                    continue
                if rel.endswith(code_exts):
                    is_dirty = True
                    break
            else:
                is_dirty = True
                break
        return f"{sha}-dirty" if is_dirty else sha
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class PlasticConfig:
    """Hyperparameters governing the dual-timescale plastic layers."""

    target_layer_start: int = 10
    target_layer_end: int = 25  # inclusive -> 16 layers (10..25)
    target_modules: tuple[str, ...] = ("self_attn.o_proj", "mlp.down_proj")
    fast_rank: int = 16
    fast_alpha: float = 32.0  # alpha / r = 2.0
    fast_decay: float = 0.90
    fast_washout: float = 0.20
    slow_rank: int = 32
    slow_alpha: float = 64.0  # alpha / r = 2.0
    # v2.0 backward-compatible extensions (defaults reproduce v1.0 bit-for-bit):
    slow_num_experts: int = 1  # >1 enables Input-Gated Multi-Expert Slow (r_e = slow_rank // E)
    slow_router_temp: float = 1.0
    target_layer_start_ratio: float | None = None  # optional relative layer range for cross-model porting
    target_layer_end_ratio: float | None = None
    skip_missing_target_modules: bool = False  # True skips missing projections (e.g. MoE down_proj)

    def __post_init__(self) -> None:
        if int(self.slow_num_experts) < 1:
            raise ValueError(f"slow_num_experts must be >= 1, got {self.slow_num_experts!r}")
        if int(self.slow_rank) % int(self.slow_num_experts) != 0:
            raise ValueError(
                f"slow_rank ({self.slow_rank}) must be divisible by slow_num_experts ({self.slow_num_experts})."
            )
        if float(self.slow_router_temp) <= 0.0:
            raise ValueError(f"slow_router_temp must be > 0, got {self.slow_router_temp!r}")

    @property
    def fast_scaling(self) -> float:
        return self.fast_alpha / float(self.fast_rank)

    @property
    def slow_scaling(self) -> float:
        return self.slow_alpha / float(self.slow_rank)

    @property
    def slow_expert_rank(self) -> int:
        return int(self.slow_rank) // int(self.slow_num_experts)

    @property
    def num_target_layers(self) -> int:
        return self.target_layer_end - self.target_layer_start + 1

    def resolve_layer_bounds(self, num_layers: int) -> tuple[int, int]:
        """Resolve inclusive [start, end] layer indices from explicit bounds or relative ratios."""
        if int(num_layers) < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers!r}")
        if self.target_layer_start_ratio is not None or self.target_layer_end_ratio is not None:
            r_start = 0.35 if self.target_layer_start_ratio is None else float(self.target_layer_start_ratio)
            r_end = 0.90 if self.target_layer_end_ratio is None else float(self.target_layer_end_ratio)
            if not (0.0 <= r_start < r_end <= 1.0):
                raise ValueError(f"Invalid layer ratios (require 0.0 <= start < end <= 1.0): [{r_start}, {r_end}]")
            start = max(0, min(num_layers - 1, int(math.floor(r_start * num_layers))))
            end = max(start, min(num_layers - 1, int(math.ceil(r_end * num_layers)) - 1))
            return start, end
        return int(self.target_layer_start), int(self.target_layer_end)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlasticConfig":
        payload = dict(data)
        if "target_modules" in payload:
            payload["target_modules"] = tuple(payload["target_modules"])
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in payload.items() if k in valid_fields}
        return cls(**filtered)


def _infer_linear_dims_and_device(layer: nn.Module) -> tuple[int, int, torch.device]:
    """Extract (in_features, out_features, device) for nn.Linear or Linear4bit."""
    in_features = getattr(layer, "in_features", None)
    out_features = getattr(layer, "out_features", None)
    if in_features is None or out_features is None:
        weight = getattr(layer, "weight", None)
        if weight is None or weight.ndim != 2:
            raise TypeError(f"Unsupported base layer for plastic wrapping: {type(layer)!r}")
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])

    weight = getattr(layer, "weight", None)
    if weight is not None:
        device = weight.device
    else:
        first_param = next(layer.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
    return int(in_features), int(out_features), device


class DualPlasticLinear(nn.Module):
    """Wraps a frozen linear projection with additive Fast and Slow low-rank adapters."""

    def __init__(self, base_layer: nn.Module, config: PlasticConfig) -> None:
        super().__init__()
        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad = False

        in_features, out_features, device = _infer_linear_dims_and_device(base_layer)
        self.in_features = in_features
        self.out_features = out_features
        self.config = config
        self.fast_scaling = config.fast_scaling
        self.slow_scaling = config.slow_scaling
        self.slow_num_experts = int(config.slow_num_experts)
        self.slow_router_temp = float(config.slow_router_temp)
        self.mode: ForwardMode = "active"

        # Adapters live in FP32 for numerical stability across BF16 / 4-bit NF4 bases.
        self.fast_A = nn.Parameter(
            torch.empty((config.fast_rank, in_features), dtype=torch.float32, device=device)
        )
        self.fast_B = nn.Parameter(
            torch.zeros((out_features, config.fast_rank), dtype=torch.float32, device=device)
        )
        self.slow_A = nn.Parameter(
            torch.empty((config.slow_rank, in_features), dtype=torch.float32, device=device)
        )
        self.slow_B = nn.Parameter(
            torch.zeros((out_features, config.slow_rank), dtype=torch.float32, device=device)
        )

        # Optional lightweight input-dependent router for Multi-Expert Slow (v2.0).
        if self.slow_num_experts > 1:
            self.slow_router: nn.Linear | None = nn.Linear(
                in_features, self.slow_num_experts, bias=True, dtype=torch.float32, device=device
            )
            nn.init.normal_(self.slow_router.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.slow_router.bias)
        else:
            self.slow_router = None

        # Kaiming init on A; zero init on B guarantees exact Base equivalence at birth (t=0).
        nn.init.kaiming_uniform_(self.fast_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.slow_A, a=math.sqrt(5))
        nn.init.zeros_(self.fast_B)
        nn.init.zeros_(self.slow_B)

        # Transient in-memory pre-sleep Slow snapshot (never serialized to disk).
        self._prev_slow_A: torch.Tensor | None = None
        self._prev_slow_B: torch.Tensor | None = None
        self._prev_slow_router_w: torch.Tensor | None = None
        self._prev_slow_router_b: torch.Tensor | None = None
        self._last_router_probs: torch.Tensor | None = None

        # Auto-invalidating native-dtype fused inference cache (used ONLY when grad is disabled).
        self._infer_cache_key: tuple[Any, ...] | None = None
        self._infer_cache_A: torch.Tensor | None = None
        self._infer_cache_B: torch.Tensor | None = None
        self._infer_cache_is_zero: bool = False

    def clear_inference_cache(self) -> None:
        """Release cached inference adapter tensors (e.g. before training)."""
        self._infer_cache_key = None
        self._infer_cache_A = None
        self._infer_cache_B = None
        self._infer_cache_is_zero = False

    def _apply(self, fn: Any, recurse: bool = True) -> "DualPlasticLinear":
        self.clear_inference_cache()
        return super()._apply(fn, recurse=recurse)

    def _get_fused_inference_factors(
        self, mode: ForwardMode, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
        """Return device/version/ptr/scaling-validated native-dtype fused (A, scaled_B, is_zero)."""
        if mode == "active":
            key = (
                mode,
                device,
                dtype,
                float(self.fast_scaling),
                float(self.slow_scaling),
                self.fast_A.data_ptr(),
                self.fast_A._version,
                self.fast_B.data_ptr(),
                self.fast_B._version,
                self.slow_A.data_ptr(),
                self.slow_A._version,
                self.slow_B.data_ptr(),
                self.slow_B._version,
            )
            if self._infer_cache_key == key:
                return self._infer_cache_A, self._infer_cache_B, self._infer_cache_is_zero

            fast_zero = self.fast_scaling == 0.0 or bool(torch.count_nonzero(self.fast_B).item() == 0)
            slow_zero = self.slow_scaling == 0.0 or bool(torch.count_nonzero(self.slow_B).item() == 0)
            if fast_zero and slow_zero:
                a_fused, b_fused, is_zero = None, None, True
            elif fast_zero:
                a_fused = self.slow_A.detach().to(device=device, dtype=dtype)
                b_fused = (self.slow_B.detach() * self.slow_scaling).to(device=device, dtype=dtype)
                is_zero = False
            elif slow_zero:
                a_fused = self.fast_A.detach().to(device=device, dtype=dtype)
                b_fused = (self.fast_B.detach() * self.fast_scaling).to(device=device, dtype=dtype)
                is_zero = False
            else:
                # Fuse Fast (r=16) + Slow (r=32) into one rank-48 native-dtype projection.
                a_fused = torch.cat([self.fast_A.detach(), self.slow_A.detach()], dim=0).to(
                    device=device, dtype=dtype
                )
                b_fused = torch.cat(
                    [
                        self.fast_B.detach() * self.fast_scaling,
                        self.slow_B.detach() * self.slow_scaling,
                    ],
                    dim=1,
                ).to(device=device, dtype=dtype)
                is_zero = False

            self._infer_cache_key = key
            self._infer_cache_A = a_fused
            self._infer_cache_B = b_fused
            self._infer_cache_is_zero = is_zero
            return a_fused, b_fused, is_zero

        if mode == "slow_only":
            key = (
                mode,
                device,
                dtype,
                float(self.slow_scaling),
                self.slow_A.data_ptr(),
                self.slow_A._version,
                self.slow_B.data_ptr(),
                self.slow_B._version,
            )
            if self._infer_cache_key == key:
                return self._infer_cache_A, self._infer_cache_B, self._infer_cache_is_zero

            if self.slow_scaling == 0.0 or bool(torch.count_nonzero(self.slow_B).item() == 0):
                a_fused, b_fused, is_zero = None, None, True
            else:
                a_fused = self.slow_A.detach().to(device=device, dtype=dtype)
                b_fused = (self.slow_B.detach() * self.slow_scaling).to(device=device, dtype=dtype)
                is_zero = False

            self._infer_cache_key = key
            self._infer_cache_A = a_fused
            self._infer_cache_B = b_fused
            self._infer_cache_is_zero = is_zero
            return a_fused, b_fused, is_zero

        return None, None, False

    def _low_rank_delta(
        self, x_fp32: torch.Tensor, mat_a: torch.Tensor, mat_b: torch.Tensor, scaling: float
    ) -> torch.Tensor:
        return F.linear(F.linear(x_fp32, mat_a), mat_b) * scaling

    def _gated_slow_delta(
        self,
        x_fp32: torch.Tensor,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        router_w: torch.Tensor,
        router_b: torch.Tensor | None,
        *,
        record_stats: bool = False,
    ) -> torch.Tensor:
        """Input-gated Multi-Expert Slow projection with exact uniform-scale parity to E=1."""
        num_e = self.slow_num_experts
        rank_total = int(mat_a.shape[0])
        r_e = rank_total // num_e
        logits = F.linear(x_fp32, router_w, router_b) / self.slow_router_temp
        gates = F.softmax(logits, dim=-1)  # (..., E)
        if record_stats:
            probs = gates.reshape(-1, num_e).mean(dim=0)
            # Only retain autograd graph when router is actively trainable under grad;
            # detach during awake/eval passes to prevent dangling VRAM graph leaks.
            if not (torch.is_grad_enabled() and router_w.requires_grad):
                probs = probs.detach()
            self._last_router_probs = probs
        h = F.linear(x_fp32, mat_a)  # (..., slow_rank)
        prefix = h.shape[:-1]
        h_e = h.reshape(*prefix, num_e, r_e)
        h_gated = (h_e * (gates * float(num_e)).unsqueeze(-1)).reshape(*prefix, rank_total)
        return F.linear(h_gated, mat_b) * self.slow_scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.mode == "base":
            return base_out

        # Fast fused inference path for E=1 when autograd is disabled (zero Base weight/output mutation).
        if (
            self.slow_num_experts == 1
            and not torch.is_grad_enabled()
            and self.mode in ("active", "slow_only")
        ):
            a_fused, b_fused, is_zero = self._get_fused_inference_factors(
                self.mode, x.device, x.dtype
            )
            if is_zero:
                return base_out
            if a_fused is not None and b_fused is not None:
                delta = F.linear(F.linear(x, a_fused), b_fused)
                if delta.dtype == base_out.dtype:
                    return base_out + delta
                return base_out + delta.to(dtype=base_out.dtype)

        x_fp32 = x.to(dtype=torch.float32)
        if self.mode == "active":
            fast_d = self._low_rank_delta(x_fp32, self.fast_A, self.fast_B, self.fast_scaling)
            if self.slow_router is not None:
                slow_d = self._gated_slow_delta(
                    x_fp32,
                    self.slow_A,
                    self.slow_B,
                    self.slow_router.weight,
                    self.slow_router.bias,
                    record_stats=True,
                )
            else:
                slow_d = self._low_rank_delta(x_fp32, self.slow_A, self.slow_B, self.slow_scaling)
            return base_out + (fast_d + slow_d).to(dtype=base_out.dtype)

        if self.mode == "slow_only":
            if self.slow_router is not None:
                delta = self._gated_slow_delta(
                    x_fp32,
                    self.slow_A,
                    self.slow_B,
                    self.slow_router.weight,
                    self.slow_router.bias,
                    record_stats=True,
                )
            else:
                delta = self._low_rank_delta(x_fp32, self.slow_A, self.slow_B, self.slow_scaling)
            return base_out + delta.to(dtype=base_out.dtype)

        if self.mode == "prev_slow":
            if self._prev_slow_A is None or self._prev_slow_B is None:
                raise RuntimeError(
                    "prev_slow forward mode requested without an active pre-sleep snapshot."
                )
            if self.slow_router is not None:
                if self._prev_slow_router_w is None:
                    raise RuntimeError(
                        "prev_slow forward mode requested without a pre-sleep router snapshot."
                    )
                delta = self._gated_slow_delta(
                    x_fp32,
                    self._prev_slow_A,
                    self._prev_slow_B,
                    self._prev_slow_router_w,
                    self._prev_slow_router_b,
                    record_stats=False,
                )
            else:
                delta = self._low_rank_delta(
                    x_fp32, self._prev_slow_A, self._prev_slow_B, self.slow_scaling
                )
            return base_out + delta.to(dtype=base_out.dtype)

        raise ValueError(f"Unsupported forward mode: {self.mode!r}")

    @torch.no_grad()
    def decay_fast(self, gamma: float | None = None) -> None:
        """Decay effective Fast perturbation DeltaW_fast by exact factor `gamma`."""
        factor = self.config.fast_decay if gamma is None else float(gamma)
        self.fast_B.mul_(factor)

    @torch.no_grad()
    def washout_fast(self, factor: float | None = None) -> None:
        """Post-sleep washout of Fast layer (default 0.20x)."""
        scale = self.config.fast_washout if factor is None else float(factor)
        self.fast_B.mul_(scale)

    @torch.no_grad()
    def snapshot_prev_slow(self) -> None:
        """Capture transient in-memory Slow snapshot for sleep trust-region KL."""
        self._prev_slow_A = self.slow_A.detach().clone()
        self._prev_slow_B = self.slow_B.detach().clone()
        if self.slow_router is not None:
            self._prev_slow_router_w = self.slow_router.weight.detach().clone()
            self._prev_slow_router_b = (
                self.slow_router.bias.detach().clone() if self.slow_router.bias is not None else None
            )

    @torch.no_grad()
    def clear_prev_slow(self) -> None:
        """Release transient pre-sleep Slow snapshot immediately after sleep."""
        self._prev_slow_A = None
        self._prev_slow_B = None
        self._prev_slow_router_w = None
        self._prev_slow_router_b = None
        self._last_router_probs = None

    @torch.no_grad()
    def fast_delta_matrix(self) -> torch.Tensor:
        """Materialize effective Fast delta matrix (alpha/r) * (B @ A) for diagnostics/tests."""
        return (self.fast_B @ self.fast_A) * self.fast_scaling

    @torch.no_grad()
    def slow_delta_matrix(self) -> torch.Tensor:
        """Materialize effective Slow delta matrix (alpha/r) * (B @ A) for diagnostics/tests."""
        return (self.slow_B @ self.slow_A) * self.slow_scaling


def _resolve_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer decoder layer list across CausalLM and MultimodalLM architectures."""
    candidate_paths = (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
        ("transformer", "h"),
    )
    for path in candidate_paths:
        cur: Any = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur  # type: ignore[return-value]
    raise AttributeError(
        "Could not locate transformer layers (`model.layers`, `language_model.layers`, or `transformer.h`)."
    )


def _get_parent_and_attr(root: nn.Module, dotted_path: str) -> tuple[nn.Module, str]:
    parts = dotted_path.split(".")
    parent = root
    for part in parts[:-1]:
        if not hasattr(parent, part):
            raise AttributeError(f"Module {parent!r} has no attribute {part!r} in {dotted_path!r}")
        parent = getattr(parent, part)
    attr = parts[-1]
    if not hasattr(parent, attr):
        raise AttributeError(f"Module {parent!r} has no attribute {attr!r} in {dotted_path!r}")
    return parent, attr


def atomic_replace(src: Path, dst: Path, retries: int = 5) -> None:
    """Replace `dst` with `src` safely on Windows/POSIX with backoff on transient locks."""
    last_err: OSError | None = None
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            last_err = exc
            winerr = getattr(exc, "winerror", None)
            if isinstance(exc, PermissionError) or winerr in (5, 32):
                time.sleep(0.02 * (2**attempt))
                continue
            raise
    if last_err is not None:
        raise last_err


class PlasticModelController:
    """Controls freezing, wrapping, mode switching, decay, and irreversible persistence."""

    def __init__(self, model: nn.Module, config: PlasticConfig | None = None) -> None:
        self.model = model
        self.config = config or PlasticConfig()
        self.wrapped_modules: dict[str, DualPlasticLinear] = {}

        # Step 1: Strictly freeze every original base parameter.
        for param in self.model.parameters():
            param.requires_grad = False

        # Step 2: Wrap ONLY target_layer_start..target_layer_end target projections.
        layers = _resolve_transformer_layers(self.model)
        num_layers = len(layers)
        layer_start, layer_end = self.config.resolve_layer_bounds(num_layers)
        if not (0 <= layer_start <= layer_end < num_layers):
            raise ValueError(
                f"Target layer range [{layer_start}, {layer_end}] invalid for model with {num_layers} layers."
            )
        self.resolved_layer_start = int(layer_start)
        self.resolved_layer_end = int(layer_end)

        for layer_idx in range(layer_start, layer_end + 1):
            layer_mod = layers[layer_idx]
            for rel_path in self.config.target_modules:
                try:
                    parent, attr = _get_parent_and_attr(layer_mod, rel_path)
                except AttributeError:
                    if self.config.skip_missing_target_modules:
                        continue
                    raise
                existing = getattr(parent, attr)
                if isinstance(existing, DualPlasticLinear):
                    wrapped = existing
                else:
                    wrapped = DualPlasticLinear(existing, self.config)
                    setattr(parent, attr, wrapped)
                key = f"layers.{layer_idx}.{rel_path}"
                self.wrapped_modules[key] = wrapped

        if not self.wrapped_modules:
            raise RuntimeError(
                f"No target modules matched {self.config.target_modules!r} in layers [{layer_start}, {layer_end}]."
            )

        self._plastic_param_ids: set[int] = {
            id(p) for p in (*self.fast_parameters(), *self.slow_parameters())
        }
        self.set_trainable("none")

    def fast_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in self.wrapped_modules.values():
            params.extend([mod.fast_A, mod.fast_B])
        return params

    def slow_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in self.wrapped_modules.values():
            params.extend([mod.slow_A, mod.slow_B])
            if mod.slow_router is not None:
                params.append(mod.slow_router.weight)
                if mod.slow_router.bias is not None:
                    params.append(mod.slow_router.bias)
        return params

    def clear_router_probs(self) -> None:
        """Release cached per-forward router probabilities (prevents checkpoint recompute graph leaks)."""
        for mod in self.wrapped_modules.values():
            mod._last_router_probs = None

    def collect_router_load_balance_loss(self, clear: bool = True) -> torch.Tensor | None:
        """Compute differentiable load-balance penalty `mean(E * sum(p_e^2) - 1)` across gated modules."""
        losses: list[torch.Tensor] = []
        for mod in self.wrapped_modules.values():
            probs = mod._last_router_probs
            if probs is not None and mod.slow_num_experts > 1:
                num_e = float(mod.slow_num_experts)
                losses.append(num_e * torch.sum(probs * probs) - 1.0)
            if clear:
                mod._last_router_probs = None
        if not losses:
            return None
        return torch.stack(losses).mean()

    @torch.no_grad()
    def collect_router_gate_stats(self, clear: bool = True) -> dict[str, list[float]]:
        """Return per-module mean expert routing probabilities from the most recent forward pass."""
        stats: dict[str, list[float]] = {}
        for k, mod in self.wrapped_modules.items():
            probs = mod._last_router_probs
            if probs is not None and mod.slow_num_experts > 1:
                stats[k] = [float(x) for x in probs.detach().cpu().tolist()]
            if clear:
                mod._last_router_probs = None
        return stats

    def base_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [
            (name, p)
            for name, p in self.model.named_parameters()
            if id(p) not in self._plastic_param_ids
        ]

    def set_trainable(self, stage: TrainStage) -> None:
        """Enforce strict gradient isolation between Base, Fast, and Slow parameters."""
        if stage not in ("awake", "sleep", "none"):
            raise ValueError(f"Unknown train stage: {stage!r}")

        for _, p in self.base_parameters():
            p.requires_grad = False

        fast_grad = stage == "awake"
        slow_grad = stage == "sleep"
        for p in self.fast_parameters():
            p.requires_grad = fast_grad
        for p in self.slow_parameters():
            p.requires_grad = slow_grad
        if stage in ("awake", "sleep"):
            self.clear_inference_cache()

    def clear_inference_cache(self) -> None:
        """Release cached inference adapter tensors across all wrapped projections."""
        for mod in self.wrapped_modules.values():
            mod.clear_inference_cache()

    def set_forward_mode(self, mode: ForwardMode) -> None:
        if mode not in ("active", "slow_only", "base", "prev_slow"):
            raise ValueError(f"Unknown forward mode: {mode!r}")
        for mod in self.wrapped_modules.values():
            mod.mode = mode

    @contextlib.contextmanager
    def forward_mode(self, mode: ForwardMode) -> Iterator[None]:
        prev_modes = {k: mod.mode for k, mod in self.wrapped_modules.items()}
        self.set_forward_mode(mode)
        try:
            yield
        finally:
            for k, prev in prev_modes.items():
                self.wrapped_modules[k].mode = prev

    def decay_fast(self, gamma: float | None = None) -> None:
        for mod in self.wrapped_modules.values():
            mod.decay_fast(gamma=gamma)

    def washout_fast(self, factor: float | None = None) -> None:
        for mod in self.wrapped_modules.values():
            mod.washout_fast(factor=factor)

    def snapshot_prev_slow(self) -> None:
        for mod in self.wrapped_modules.values():
            mod.snapshot_prev_slow()

    def clear_prev_slow(self) -> None:
        for mod in self.wrapped_modules.values():
            mod.clear_prev_slow()

    @torch.no_grad()
    def reset_plastic_layers(self, seed: int | None = None) -> None:
        """Reset Fast/Slow adapters to fresh birth state (used ONLY for spawning a new twin)."""
        self._plastic_generation = getattr(self, "_plastic_generation", 0) + 1
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        for mod in self.wrapped_modules.values():
            nn.init.kaiming_uniform_(mod.fast_A, a=math.sqrt(5))
            nn.init.kaiming_uniform_(mod.slow_A, a=math.sqrt(5))
            nn.init.zeros_(mod.fast_B)
            nn.init.zeros_(mod.slow_B)
            if mod.slow_router is not None:
                nn.init.normal_(mod.slow_router.weight, mean=0.0, std=0.02)
                if mod.slow_router.bias is not None:
                    nn.init.zeros_(mod.slow_router.bias)
            mod.clear_prev_slow()

    @torch.no_grad()
    def save_plastic_state(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Irreversibly overwrite plastic weights at `path` (NO backups, NO rollback history)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": self.config.to_dict(),
            "metadata": dict(metadata or {}),
            "fast": {
                k: {
                    "A": mod.fast_A.detach().cpu().clone(),
                    "B": mod.fast_B.detach().cpu().clone(),
                }
                for k, mod in self.wrapped_modules.items()
            },
            "slow": {
                k: {
                    "A": mod.slow_A.detach().cpu().clone(),
                    "B": mod.slow_B.detach().cpu().clone(),
                }
                for k, mod in self.wrapped_modules.items()
            },
        }
        if any(mod.slow_router is not None for mod in self.wrapped_modules.values()):
            payload["slow_router"] = {
                k: {
                    "weight": mod.slow_router.weight.detach().cpu().clone(),
                    "bias": (
                        mod.slow_router.bias.detach().cpu().clone()
                        if mod.slow_router.bias is not None
                        else None
                    ),
                }
                for k, mod in self.wrapped_modules.items()
                if mod.slow_router is not None
            }
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            with tmp_path.open("wb") as f:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())
            atomic_replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
        return target

    @torch.no_grad()
    def load_plastic_state(self, path: str | Path) -> dict[str, Any]:
        """Load persisted Fast/Slow plastic weights into existing wrapped projections."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        fast_state = payload["fast"]
        slow_state = payload["slow"]
        router_state = payload.get("slow_router")
        if set(fast_state.keys()) != set(self.wrapped_modules.keys()):
            raise KeyError("Saved plastic state keys do not match wrapped modules.")
        for k, mod in self.wrapped_modules.items():
            mod.fast_A.copy_(fast_state[k]["A"].to(device=mod.fast_A.device, dtype=torch.float32))
            mod.fast_B.copy_(fast_state[k]["B"].to(device=mod.fast_B.device, dtype=torch.float32))
            mod.slow_A.copy_(slow_state[k]["A"].to(device=mod.slow_A.device, dtype=torch.float32))
            mod.slow_B.copy_(slow_state[k]["B"].to(device=mod.slow_B.device, dtype=torch.float32))
            if mod.slow_router is not None:
                if not isinstance(router_state, dict) or k not in router_state:
                    raise KeyError(f"Saved plastic state missing `slow_router` entry for {k!r}.")
                mod.slow_router.weight.copy_(
                    router_state[k]["weight"].to(device=mod.slow_router.weight.device, dtype=torch.float32)
                )
                if mod.slow_router.bias is not None and router_state[k].get("bias") is not None:
                    mod.slow_router.bias.copy_(
                        router_state[k]["bias"].to(device=mod.slow_router.bias.device, dtype=torch.float32)
                    )
        self.clear_inference_cache()
        return dict(payload.get("metadata", {}))

    @torch.no_grad()
    def save_fast_state(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Persist ONLY Fast plastic weights + metadata (lightweight mid-cycle checkpoint, no Slow/AdamW I/O)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": dict(metadata or {}),
            "fast": {
                k: {
                    "A": mod.fast_A.detach().cpu().clone(),
                    "B": mod.fast_B.detach().cpu().clone(),
                }
                for k, mod in self.wrapped_modules.items()
            },
        }
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            with tmp_path.open("wb") as f:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())
            atomic_replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
        return target

    @torch.no_grad()
    def load_fast_state(self, path: str | Path) -> dict[str, Any]:
        """Load lightweight mid-cycle Fast plastic weights into wrapped projections."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        fast_state = payload["fast"]
        if set(fast_state.keys()) != set(self.wrapped_modules.keys()):
            raise KeyError("Saved fast state keys do not match wrapped modules.")
        for k, mod in self.wrapped_modules.items():
            mod.fast_A.copy_(fast_state[k]["A"].to(device=mod.fast_A.device, dtype=torch.float32))
            mod.fast_B.copy_(fast_state[k]["B"].to(device=mod.fast_B.device, dtype=torch.float32))
        return dict(payload.get("metadata", {}))

    @torch.no_grad()
    def base_weight_hashes(self) -> dict[str, str]:
        """Compute exact bit-level SHA-256 hashes of all frozen Base parameters."""
        hashes: dict[str, str] = {}
        for name, param in self.base_parameters():
            raw_bytes = (
                param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
            hashes[name] = hashlib.sha256(raw_bytes).hexdigest()
        return hashes

    @torch.no_grad()
    def plastic_norms(self) -> dict[str, float]:
        """Return Frobenius & max-abs summary norms for Fast and Slow effective deltas."""
        fast_sq = 0.0
        slow_sq = 0.0
        fast_max = 0.0
        slow_max = 0.0
        for mod in self.wrapped_modules.values():
            f_delta = mod.fast_delta_matrix()
            s_delta = mod.slow_delta_matrix()
            fast_sq += float(torch.sum(f_delta * f_delta).item())
            slow_sq += float(torch.sum(s_delta * s_delta).item())
            fast_max = max(fast_max, float(torch.max(torch.abs(f_delta)).item()))
            slow_max = max(slow_max, float(torch.max(torch.abs(s_delta)).item()))
        return {
            "fast_fro_norm": math.sqrt(fast_sq),
            "slow_fro_norm": math.sqrt(slow_sq),
            "fast_max_abs": fast_max,
            "slow_max_abs": slow_max,
        }

    def parameter_counts(self) -> dict[str, int]:
        base_count = sum(p.numel() for _, p in self.base_parameters())
        fast_count = sum(p.numel() for p in self.fast_parameters())
        slow_count = sum(p.numel() for p in self.slow_parameters())
        return {
            "base_frozen": base_count,
            "fast_plastic": fast_count,
            "slow_plastic": slow_count,
            "total": base_count + fast_count + slow_count,
            "wrapped_projections": len(self.wrapped_modules),
        }


def _from_pretrained_dtype_kwarg(fn: Any) -> str:
    """Use `dtype` on transformers>=5 and `torch_dtype` on older releases."""
    import transformers

    major = int(str(transformers.__version__).split(".", 1)[0])
    if major >= 5:
        return "dtype"
    sig = inspect.signature(fn)
    if "dtype" in sig.parameters:
        return "dtype"
    return "torch_dtype"


def _extra_from_pretrained_kwargs() -> dict[str, Any]:
    """Disable Triton-dependent hub kernels on platforms without triton (e.g. Windows)."""
    import transformers

    major = int(str(transformers.__version__).split(".", 1)[0])
    if major >= 5 and importlib.util.find_spec("triton") is None:
        return {"use_kernels": False}
    return {}


def _enable_checkpointing_for_frozen_base(model: nn.Module) -> None:
    """Enable activation/gradient checkpointing while preserving gradient flow past frozen early layers."""
    if hasattr(model, "activation_checkpointing_enable"):
        try:
            model.activation_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.activation_checkpointing_enable()
    elif hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        if emb is not None:
            def _require_grad_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                if isinstance(output, torch.Tensor):
                    output.requires_grad_(True)
                return output
            emb.register_forward_hook(_require_grad_hook)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False


def _resolve_target_device(device: str | torch.device | None) -> tuple[bool, int]:
    """Resolve optional device specifier into `(use_cuda, cuda_index)` with ordinal validation."""
    if device is None:
        return (torch.cuda.is_available(), 0)
    dev = torch.device(device)
    if dev.type == "cpu":
        return (False, 0)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return (False, 0)
        idx = int(dev.index) if dev.index is not None else 0
        n_gpus = int(torch.cuda.device_count())
        if idx < 0 or idx >= n_gpus:
            raise ValueError(
                f"Requested CUDA device '{dev}' is out of range (available CUDA devices: {n_gpus})."
            )
        return (True, idx)
    raise ValueError(f"Unsupported device type: {device!r}")


def load_base_model_and_tokenizer(
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    load_in_4bit: bool = False,
    prefer_bf16: bool = True,
    gradient_checkpointing: bool = True,
    device: str | torch.device | None = None,
    trust_remote_code: bool = False,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load RLHF-free base model with BF16-first + automatic 4-bit OOM fallback + MultimodalLM/CPU support."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_kwargs: dict[str, Any] = {}
    if trust_remote_code:
        tok_kwargs["trust_remote_code"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)
    except Exception:
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(model_name, **tok_kwargs)
        tokenizer = getattr(proc, "tokenizer", proc)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _from_pretrained_auto(**kwargs: Any) -> nn.Module:
        if trust_remote_code:
            kwargs["trust_remote_code"] = True
        candidates: list[Any] = [AutoModelForCausalLM]
        for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
            cls = getattr(transformers, cls_name, None)
            if cls is not None:
                candidates.append(cls)
        last_exc: Exception | None = None
        for cls in candidates:
            try:
                return cls.from_pretrained(model_name, **kwargs)
            except (ValueError, KeyError, TypeError, NotImplementedError) as exc:
                msg = str(exc).lower()
                if (
                    kwargs.get("attn_implementation") == "sdpa"
                    and ("attn_implementation" in msg or "scaled_dot_product_attention" in msg or "sdpa" in msg)
                ):
                    retry_kwargs = dict(kwargs)
                    retry_kwargs["attn_implementation"] = "eager"
                    try:
                        return cls.from_pretrained(model_name, **retry_kwargs)
                    except (ValueError, KeyError, TypeError, NotImplementedError) as exc2:
                        last_exc = exc2
                        continue
                last_exc = exc
                continue
        assert last_exc is not None
        raise last_exc

    use_cuda, cuda_idx = _resolve_target_device(device)
    runtime_info: dict[str, Any] = {
        "model_name": model_name,
        "git_commit": get_git_commit_short(),
        "device": f"cuda:{cuda_idx}" if use_cuda else "cpu",
        "dtype": "float32",
        "quantized_4bit": False,
        "fallback_triggered": False,
        "gradient_checkpointing": bool(gradient_checkpointing),
    }

    dtype_key = _from_pretrained_dtype_kwarg(AutoModelForCausalLM.from_pretrained)
    extra_kwargs = _extra_from_pretrained_kwargs()

    if not use_cuda:
        model = _from_pretrained_auto(
            **{dtype_key: torch.float32},
            **extra_kwargs,
            low_cpu_mem_usage=True,
        )
        model.to("cpu")
        if gradient_checkpointing:
            _enable_checkpointing_for_frozen_base(model)
        return model, tokenizer, runtime_info

    # Enable Ampere+ TF32 for faster FP32 adapter/logit projections without precision loss.
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True

    extra_kwargs = dict(extra_kwargs)
    extra_kwargs.setdefault("attn_implementation", "sdpa")

    bf16_ok = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if (prefer_bf16 and bf16_ok) else torch.float16

    def _load_4bit() -> nn.Module:
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        return _from_pretrained_auto(
            quantization_config=bnb_config,
            device_map={"": cuda_idx},
            low_cpu_mem_usage=True,
            **extra_kwargs,
        )

    if load_in_4bit:
        model = _load_4bit()
        runtime_info["dtype"] = f"nf4({str(compute_dtype).split('.')[-1]})"
        runtime_info["quantized_4bit"] = True
    else:
        oom_fallback = False
        try:
            model = _from_pretrained_auto(
                **{dtype_key: compute_dtype},
                device_map={"": cuda_idx},
                low_cpu_mem_usage=True,
                **extra_kwargs,
            )
            runtime_info["dtype"] = str(compute_dtype).split(".")[-1]
        except (RuntimeError, ValueError) as exc:
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
                "out of memory" in str(exc).lower()
            )
            if not is_oom:
                raise
            oom_fallback = True

        if oom_fallback:
            # Release exception traceback frames BEFORE reclaiming VRAM for 4-bit fallback.
            gc.collect()
            torch.cuda.empty_cache()
            model = _load_4bit()
            runtime_info["dtype"] = f"nf4({str(compute_dtype).split('.')[-1]})"
            runtime_info["quantized_4bit"] = True
            runtime_info["fallback_triggered"] = True

    if gradient_checkpointing:
        _enable_checkpointing_for_frozen_base(model)

    return model, tokenizer, runtime_info
