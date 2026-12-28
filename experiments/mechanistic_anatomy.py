"""Stage 1 of NeuroPlastic-Core v2.0: Mechanistic Interpretability & Anatomy of DeltaW_slow.

Zero-retraining analysis on saved local checkpoints:
1. Exact low-rank SVD/spectrum/cosine analysis without materializing huge DeltaW matrices.
2. Exact masking ablation of Slow updates by layer band and projection.
3. Exact rank-2r weight-space linear interpolation between Twin A and Twin B.
4. Cross-seed subspace alignment analysis for DeltaW_B - DeltaW_A / DeltaW_N - DeltaW_I.
5. Publication-quality 2x2 plot and structured Markdown report.

All checkpoint analysis preserves frozen Base weights; Base SHA-256 hashes are verified
before and after every evaluation when the base model is loaded.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.plastic_layer import (
    PlasticModelController,
    get_git_commit_short,
    load_base_model_and_tokenizer,
)

ENERGY_TOPK_KS: tuple[int, ...] = (1, 2, 4, 8, 16)
DEFAULT_SEEDS_1D: list[int] = [42, 100, 2026, 7, 314]
DEFAULT_SEEDS_2D: list[int] = [42, 100, 2026, 7]
DEFAULT_LAMS: list[float] = [0.0, 0.25, 0.5, 0.75, 1.0]
LAYER_BANDS: tuple[tuple[str, int, int], ...] = (
    ("early_10_15", 10, 15),
    ("mid_16_20", 16, 20),
    ("late_21_25", 21, 25),
)
_HEAVY_META_KEYS = {
    "sleep_optimizer_state",
    "optimizer_state",
    "torch_rng_state",
    "cuda_rng_state",
    "rng_state",
}


# ---------------------------------------------------------------------------
# Core exact low-rank linear algebra utilities
# ---------------------------------------------------------------------------

def _as_double_cpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu", dtype=torch.float64)


def low_rank_svd_spectrum(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scaling: float = 1.0,
) -> dict[str, Any]:
    """Compute exact singular values of DeltaW = scaling * (mat_b @ mat_a) via thin QR.

    Uses CPU float64 thin QR so the huge (out_features, in_features) matrix is never
    materialized:
        Q_b, R_b = qr(mat_b)
        Q_a, R_a = qr(mat_a.T)
        S = svdvals(R_b @ R_a.T) * |scaling|
    """
    a = _as_double_cpu(mat_a)
    b = _as_double_cpu(mat_b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"mat_a and mat_b must be 2D tensors: {tuple(a.shape)}, {tuple(b.shape)}")
    if a.shape[0] != b.shape[1]:
        raise ValueError(
            f"Incompatible low-rank factors: mat_a {tuple(a.shape)}, mat_b {tuple(b.shape)}"
        )
    if min(a.shape) == 0 or min(b.shape) == 0:
        S = torch.zeros(0, dtype=torch.float64)
    else:
        _, R_b = torch.linalg.qr(b, mode="reduced")
        _, R_a = torch.linalg.qr(a.T, mode="reduced")
        core = R_b @ R_a.T
        S = torch.linalg.svdvals(core) * abs(float(scaling))
        S = torch.sort(S, descending=True).values

    svals = [float(v) for v in S.tolist()]
    sq = S.square()
    total_sq = float(sq.sum().item())
    frobenius_norm = math.sqrt(max(0.0, total_sq))
    spectral_norm = float(S[0].item()) if S.numel() > 0 else 0.0

    if total_sq <= 0.0:
        effective_rank = 0.0
        energy_topk = {int(k): 0.0 for k in ENERGY_TOPK_KS}
    else:
        p = sq / total_sq
        nz = p > 0.0
        effective_rank = float(
            math.exp(-float(torch.sum(p[nz] * torch.log(p[nz])).item()))
        )
        energy_topk = {
            int(k): float(sq[: min(int(k), int(sq.numel()))].sum().item() / total_sq)
            for k in ENERGY_TOPK_KS
        }

    return {
        "singular_values": svals,
        "frobenius_norm": float(frobenius_norm),
        "spectral_norm": float(spectral_norm),
        "effective_rank": float(effective_rank),
        "energy_topk": energy_topk,
    }


def _low_rank_cosine_and_norms(
    a1: torch.Tensor,
    b1: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
) -> tuple[float, float, float]:
    """Exact Frobenius cosine and unscaled norms of (b1@a1) and (b2@a2) via traces.

    Inner product identity: <b1 a1, b2 a2>_F = trace((b1.T @ b2) @ (a2 @ a1.T)).
    """
    a1d = _as_double_cpu(a1)
    b1d = _as_double_cpu(b1)
    a2d = _as_double_cpu(a2)
    b2d = _as_double_cpu(b2)
    if a1d.numel() == 0 or b1d.numel() == 0 or a2d.numel() == 0 or b2d.numel() == 0:
        return 0.0, 0.0, 0.0
    if a1d.shape != a2d.shape or b1d.shape != b2d.shape:
        raise ValueError(
            "Factor shapes must match: "
            f"({tuple(a1d.shape)}, {tuple(b1d.shape)}) vs ({tuple(a2d.shape)}, {tuple(b2d.shape)})"
        )
    inner = float(torch.trace((b1d.T @ b2d) @ (a2d @ a1d.T)).item())
    n1_sq = float(torch.trace((b1d.T @ b1d) @ (a1d @ a1d.T)).item())
    n2_sq = float(torch.trace((b2d.T @ b2d) @ (a2d @ a2d.T)).item())
    n1 = math.sqrt(max(0.0, n1_sq))
    n2 = math.sqrt(max(0.0, n2_sq))
    denom = n1 * n2
    if denom <= 1e-15:
        return 0.0, n1, n2
    cos = inner / denom
    cos = max(-1.0, min(1.0, float(cos)))
    return cos, n1, n2


def low_rank_diff_svd_and_cosine(
    a1: torch.Tensor,
    b1: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    scaling: float = 1.0,
) -> dict[str, Any]:
    """Exact spectrum of (DeltaW2 - DeltaW1) and exact Frobenius cosine(DeltaW1, DeltaW2).

    DeltaW2 - DeltaW1 = scaling * ([b2, -b1] @ [a2; a1]), max rank 2r.
    Cosine is computed without materializing either weight matrix via the trace identity.
    """
    a1d = _as_double_cpu(a1)
    b1d = _as_double_cpu(b1)
    a2d = _as_double_cpu(a2)
    b2d = _as_double_cpu(b2)
    a_cat = torch.cat([a2d, a1d], dim=0)
    b_cat = torch.cat([b2d, -b1d], dim=1)
    spectrum = low_rank_svd_spectrum(a_cat, b_cat, scaling=scaling)

    cos, n1_unscaled, n2_unscaled = _low_rank_cosine_and_norms(a1d, b1d, a2d, b2d)
    scale_abs = abs(float(scaling))
    result: dict[str, Any] = dict(spectrum)
    result.update(
        {
            "cosine_similarity": float(cos),
            "cosine": float(cos),
            "frobenius_norm_1": float(scale_abs * n1_unscaled),
            "frobenius_norm_2": float(scale_abs * n2_unscaled),
            "diff_frobenius_norm": float(spectrum["frobenius_norm"]),
        }
    )
    return result


def _stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray([float(v) for v in vals if math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "sd": sd,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": int(arr.size),
    }


def cross_seed_diff_cosine(
    diff_factors_by_seed: dict[Any, Any],
) -> dict[str, Any]:
    """Pairwise Frobenius cosine similarity of per-seed DeltaW_diff factors per module.

    Supported input shapes:
      * seed -> {module_key: (A_diff, B_diff) or {"A": .., "B": ..}}
      * seed -> (a1, b1, a2, b2) or {"a1":..,"b1":..,"a2":..,"b2":..} (single module)
      * module_key -> {seed: (A_diff, B_diff)} (auto-detected)
    DeltaW_diff = scaling * (B_diff @ A_diff) (e.g. DeltaW_B - DeltaW_A or
    DeltaW_N - DeltaW_I). Tests whether different seeds converge to the same subspace.
    """
    if not diff_factors_by_seed:
        empty = {"seeds": [], "per_module": {}, "per_seed_pair": [], "pairs": [], "overall": _stats([])}
        empty.update({"mean_offdiag": 0.0, "sd_offdiag": 0.0, "min_offdiag": 0.0, "max_offdiag": 0.0, "n_pairs": 0})
        return empty

    def _is_pair_like(v: Any) -> bool:
        if isinstance(v, (tuple, list)) and len(v) == 2:
            return True
        if isinstance(v, dict) and (("A" in v and "B" in v) or ("a" in v and "b" in v)):
            return True
        return False

    def _unpack_pair(v: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(v, (tuple, list)) and len(v) == 2:
            return v[0], v[1]
        if isinstance(v, dict):
            for ka, kb in (("A", "B"), ("a", "b"), ("slow_A", "slow_B")):
                if ka in v and kb in v:
                    return v[ka], v[kb]
        if isinstance(v, (tuple, list)) and len(v) == 4:
            a1, b1, a2, b2 = v
            return torch.cat([_as_double_cpu(a2), _as_double_cpu(a1)], dim=0), torch.cat(
                [_as_double_cpu(b2), -_as_double_cpu(b1)], dim=1
            )
        if isinstance(v, dict):
            for keys in (("a1", "b1", "a2", "b2"), ("A1", "B1", "A2", "B2")):
                if all(k in v for k in keys):
                    a1, b1, a2, b2 = (v[k] for k in keys)
                    return torch.cat([_as_double_cpu(a2), _as_double_cpu(a1)], dim=0), torch.cat(
                        [_as_double_cpu(b2), -_as_double_cpu(b1)], dim=1
                    )
            if len(v) == 2:
                vals = list(v.values())
                if all(isinstance(x, dict) and "A" in x and "B" in x for x in vals):
                    a1, b1 = vals[0]["A"], vals[0]["B"]
                    a2, b2 = vals[1]["A"], vals[1]["B"]
                    return torch.cat([_as_double_cpu(a2), _as_double_cpu(a1)], dim=0), torch.cat(
                        [_as_double_cpu(b2), -_as_double_cpu(b1)], dim=1
                    )
                if all(isinstance(x, (tuple, list)) and len(x) == 2 for x in vals):
                    a1, b1 = vals[0]
                    a2, b2 = vals[1]
                    return torch.cat([_as_double_cpu(a2), _as_double_cpu(a1)], dim=0), torch.cat(
                        [_as_double_cpu(b2), -_as_double_cpu(b1)], dim=1
                    )
        raise ValueError(f"Unsupported diff factor representation: {type(v)!r}")

    # Normalize into seed_str -> {module_key: (A_diff, B_diff)}.
    normalized: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    first_vals = list(diff_factors_by_seed.values())
    top_is_module_first = bool(first_vals) and all(
        isinstance(v, dict)
        and bool(v)
        and all(isinstance(sv, dict) for sv in v.values())
        and not (("a1" in v and "b1" in v and "a2" in v and "b2" in v) or ("A" in v and "B" in v))
        for v in first_vals
    )
    if top_is_module_first:
        # module -> seed -> pair
        for mod_key, seed_map in diff_factors_by_seed.items():
            if not isinstance(seed_map, dict):
                continue
            for seed, pair in seed_map.items():
                if isinstance(pair, dict) and not _is_pair_like(pair) and len(pair) == 2:
                    pair_vals = list(pair.values())
                    pair = (pair_vals[0], pair_vals[1])
                normalized.setdefault(str(seed), {})[str(mod_key)] = _unpack_pair(pair)
    else:
        for seed, val in diff_factors_by_seed.items():
            skey = str(seed)
            if isinstance(val, dict) and not _is_pair_like(val) and not all(
                k in val for k in ("a1", "b1", "a2", "b2")
            ) and not all(k in val for k in ("A1", "B1", "A2", "B2")):
                mod_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                for mod_key, pair in val.items():
                    mod_map[str(mod_key)] = _unpack_pair(pair)
                normalized[skey] = mod_map
            else:
                normalized[skey] = {"__all__": _unpack_pair(val)}

    seed_names = list(normalized.keys())
    module_keys = sorted({k for m in normalized.values() for k in m.keys()})
    per_module: dict[str, Any] = {}
    per_seed_pair_acc: dict[tuple[str, str], list[float]] = {}
    all_pairs: list[dict[str, Any]] = []

    for mod_key in module_keys:
        entries = [
            (skey, normalized[skey][mod_key])
            for skey in seed_names
            if mod_key in normalized[skey]
        ]
        pairs: list[dict[str, Any]] = []
        for i in range(len(entries)):
            sa, (a1, b1) = entries[i]
            for j in range(i + 1, len(entries)):
                sb, (a2, b2) = entries[j]
                cos, _, _ = _low_rank_cosine_and_norms(a1, b1, a2, b2)
                pair_rec = {
                    "seed_a": sa,
                    "seed_b": sb,
                    "seed_i": sa,
                    "seed_j": sb,
                    "cosine": float(cos),
                    "module": mod_key,
                }
                pairs.append(pair_rec)
                all_pairs.append(pair_rec)
                per_seed_pair_acc.setdefault((sa, sb), []).append(float(cos))
        if pairs:
            vals = [p["cosine"] for p in pairs]
            per_module[mod_key] = {
                "pairs": pairs,
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "n_pairs": len(vals),
            }

    overall_vals = [p["cosine"] for p in all_pairs]
    overall = _stats(overall_vals)
    per_seed_pair = []
    for (sa, sb), vals in per_seed_pair_acc.items():
        st = _stats(vals)
        per_seed_pair.append(
            {
                "seed_a": sa,
                "seed_b": sb,
                "seed_i": sa,
                "seed_j": sb,
                "mean_cosine": st["mean"],
                "sd": st["sd"],
                "min": st["min"],
                "max": st["max"],
                "n_modules": st["n"],
            }
        )
    return {
        "seeds": seed_names,
        "per_module": per_module,
        "per_seed_pair": per_seed_pair,
        "pairs": all_pairs,
        "n_pairs": int(overall["n"]),
        "overall": overall,
        "mean_offdiag": overall["mean"],
        "sd_offdiag": overall["sd"],
        "min_offdiag": overall["min"],
        "max_offdiag": overall["max"],
    }


# ---------------------------------------------------------------------------
# Checkpoint loading & temporary module modifications
# ---------------------------------------------------------------------------

def _unpack_factor_pair(pair: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(pair, dict):
        for ka, kb in (("A", "B"), ("a", "b"), ("slow_A", "slow_B")):
            if ka in pair and kb in pair:
                return pair[ka], pair[kb]
        if len(pair) == 2:
            vals = list(pair.values())
            if all(isinstance(v, dict) and "A" in v and "B" in v for v in vals):
                return vals[0]["A"], vals[0]["B"]
            if all(isinstance(v, (tuple, list)) and len(v) == 2 for v in vals):
                return vals[0][0], vals[0][1]
    if isinstance(pair, (tuple, list)) and len(pair) == 2:
        return pair[0], pair[1]
    raise ValueError("Each factor entry must provide A and B tensors")


def load_slow_factors_from_checkpoint(
    pt_path: Path,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float, dict]:
    """Load Slow factors and scaling from a saved plastic checkpoint.

    Returns:
        factors: mapping module_key -> (slow_A, slow_B) on CPU FP32.
        scaling: effective alpha/r scaling (from checkpoint config, default 2.0).
        metadata: lightweight checkpoint metadata dict.
    """
    path = Path(pt_path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Legacy checkpoints may carry non-weights-only metadata; fall back only then.
        payload = torch.load(path, map_location="cpu", weights_only=False)

    slow_state = payload.get("slow", {})
    if not isinstance(slow_state, dict):
        raise ValueError(f"Checkpoint {path} does not contain a valid slow dictionary")
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key, entry in slow_state.items():
        a, b = _unpack_factor_pair(entry)
        factors[str(key)] = (
            a.detach().to(device="cpu", dtype=torch.float32).clone(),
            b.detach().to(device="cpu", dtype=torch.float32).clone(),
        )

    config = payload.get("config", {}) or {}
    metadata_raw = payload.get("metadata", {}) or {}
    if not isinstance(metadata_raw, dict):
        metadata_raw = {}
    if "slow_scaling" in config and config["slow_scaling"] is not None:
        scaling = float(config["slow_scaling"])
    elif "slow_scaling" in metadata_raw and metadata_raw["slow_scaling"] is not None:
        scaling = float(metadata_raw["slow_scaling"])
    elif (
        "slow_alpha" in config
        and "slow_rank" in config
        and config["slow_alpha"] is not None
        and config["slow_rank"] is not None
        and float(config["slow_rank"]) != 0.0
    ):
        scaling = float(config["slow_alpha"]) / float(config["slow_rank"])
    elif "slow_scaling" in payload and payload["slow_scaling"] is not None:
        scaling = float(payload["slow_scaling"])
    else:
        scaling = 2.0

    metadata = {
        k: v for k, v in dict(metadata_raw).items() if k not in _HEAVY_META_KEYS
    }
    return factors, float(scaling), metadata


@contextlib.contextmanager
def temporary_slow_mask(
    controller: PlasticModelController,
    active_keys: set[str],
) -> Iterator[None]:
    """Temporarily zero slow_B on wrapped modules NOT in active_keys.

    Inference caches are cleared on enter/exit, and exact original slow_B values
    are restored in finally even if an exception occurs.
    """
    if active_keys is None:
        active = set(controller.wrapped_modules.keys())
    elif isinstance(active_keys, str):
        active = {active_keys}
    else:
        active = set(active_keys)
    saved: dict[str, tuple[torch.Tensor, torch.device]] = {}
    try:
        controller.clear_inference_cache()
        for key, mod in controller.wrapped_modules.items():
            if key in active:
                continue
            saved[key] = (
                mod.slow_B.detach().clone(),
                mod.slow_B.device,
            )
            with torch.no_grad():
                mod.slow_B.data.zero_()
        controller.clear_inference_cache()
        yield
    finally:
        with torch.no_grad():
            for key, (orig, orig_device) in saved.items():
                mod = controller.wrapped_modules.get(key)
                if mod is not None:
                    mod.slow_B.data.copy_(orig.to(device=mod.slow_B.device, dtype=mod.slow_B.dtype))
        controller.clear_inference_cache()


@contextlib.contextmanager
def temporary_weight_space_interpolation(
    controller: PlasticModelController,
    factors_a: dict[str, Any],
    factors_b: dict[str, Any],
    lam: float,
) -> Iterator[None]:
    """Exact weight-space interpolation DeltaW(lam) = (1-lam) DeltaW_A + lam DeltaW_B.

    Replaces Slow adapters with exact rank-2r concatenated factors:
        A_interp = cat([A_a, A_b], dim=0)
        B_interp = cat([(1-lam) * B_a, lam * B_b], dim=1)
    so B_interp @ A_interp = (1-lam) B_a A_a + lam B_b A_b with zero cross-terms.
    Restores exact original Parameter objects/shapes/values in finally.
    """
    lam_f = float(lam)
    if (
        isinstance(factors_a, dict)
        and all(k in factors_a for k in ("A", "B"))
        and len(controller.wrapped_modules) == 1
    ):
        factors_a = {next(iter(controller.wrapped_modules)): factors_a}
    if (
        isinstance(factors_b, dict)
        and all(k in factors_b for k in ("A", "B"))
        and len(controller.wrapped_modules) == 1
    ):
        factors_b = {next(iter(controller.wrapped_modules)): factors_b}
    for key, mod in controller.wrapped_modules.items():
        if key in factors_a and key in factors_b and (
            getattr(mod, "slow_router", None) is not None or int(getattr(mod, "slow_num_experts", 1)) > 1
        ):
            raise NotImplementedError(
                f"Exact rank-2r weight-space interpolation only supports single-expert Slow "
                f"(slow_num_experts == 1), but module {key!r} has slow_num_experts={getattr(mod, 'slow_num_experts', 1)}."
            )
    saved: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    try:
        controller.clear_inference_cache()
        for key, mod in controller.wrapped_modules.items():
            if key not in factors_a or key not in factors_b:
                continue
            a_a, b_a = _unpack_factor_pair(factors_a[key])
            a_b, b_b = _unpack_factor_pair(factors_b[key])
            dev = mod.slow_A.device
            dtype = mod.slow_A.dtype
            a_src = a_a.detach().to(device=dev, dtype=dtype)
            b_a_src = b_a.detach().to(device=dev, dtype=dtype)
            a_b_src = a_b.detach().to(device=dev, dtype=dtype)
            b_b_src = b_b.detach().to(device=dev, dtype=dtype)
            a_interp = torch.cat([a_src, a_b_src], dim=0).contiguous()
            b_interp = torch.cat(
                [(1.0 - lam_f) * b_a_src, lam_f * b_b_src],
                dim=1,
            ).contiguous()
            orig_a = mod.slow_A
            orig_b = mod.slow_B
            saved.append((key, orig_a, orig_b))
            new_a = nn.Parameter(a_interp, requires_grad=orig_a.requires_grad)
            new_b = nn.Parameter(b_interp, requires_grad=orig_b.requires_grad)
            mod.slow_A = new_a
            mod.slow_B = new_b
        controller.clear_inference_cache()
        yield
    finally:
        for key, orig_a, orig_b in saved:
            mod = controller.wrapped_modules.get(key)
            if mod is not None:
                mod.slow_A = orig_a
                mod.slow_B = orig_b
        controller.clear_inference_cache()


def build_masking_regimes(
    controller: PlasticModelController,
) -> dict[str, set[str]]:
    """Build deterministic active-key sets for all specified masking regimes."""
    keys = set(controller.wrapped_modules.keys())

    def _only_layers(lo: int, hi: int) -> set[str]:
        out: set[str] = set()
        for k in keys:
            parts = k.split(".")
            if len(parts) >= 3 and parts[0] == "layers":
                try:
                    idx = int(parts[1])
                except ValueError:
                    continue
                if lo <= idx <= hi:
                    out.add(k)
        return out

    regimes: dict[str, set[str]] = {
        "full": set(keys),
        "base": set(),
    }
    for name, lo, hi in LAYER_BANDS:
        only = _only_layers(lo, hi)
        regimes[f"{name}_only"] = only
        regimes[f"{name}_drop"] = keys - only
    regimes["o_proj_only"] = {k for k in keys if k.endswith("self_attn.o_proj")}
    regimes["down_proj_only"] = {k for k in keys if k.endswith("mlp.down_proj")}
    return regimes


# ---------------------------------------------------------------------------
# Evaluation helpers (lazy imports keep --svd-only lightweight)
# ---------------------------------------------------------------------------

def evaluate_validation_loss(
    controller: PlasticModelController,
    tokenizer: Any,
    texts: list[str] | None = None,
    mode: str = "slow_only",
    batch_size: int = 8,
) -> float:
    """Mean per-sequence language-modeling loss on fixed validation texts."""
    if texts is None:
        from envs.survival_env import VALIDATION_TEXTS as texts  # type: ignore[no-redef]

    from core.sleep import _encode_padded_batch

    model = controller.model
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    valid_texts = [
        t for t in texts if len(tokenizer.encode(t, add_special_tokens=False)) >= 2
    ]
    losses: list[float] = []
    try:
        with controller.forward_mode(mode):  # type: ignore[arg-type]
            for start in range(0, len(valid_texts), max(1, int(batch_size))):
                chunk = valid_texts[start : start + max(1, int(batch_size))]
                input_ids, attention_mask, _ = _encode_padded_batch(
                    tokenizer, chunk, device=device, left_pad=False
                )
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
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
                losses.extend(float(v) for v in seq_losses.tolist())
                del logits, shift_logits, per_tok_nll
    finally:
        if was_training:
            model.train()
    return float(sum(losses) / len(losses)) if losses else float("nan")


@torch.inference_mode()
def evaluate_distribution_metrics(
    controller: PlasticModelController,
    tokenizer: Any,
    probes: list[str] | None = None,
    mode: str = "slow_only",
    batch_size: int = 8,
) -> dict[str, float]:
    """Mean next-token entropy H(P_cur) and KL(P_base || P_cur) on neutral probes."""
    if probes is None:
        from envs.survival_env import NEUTRAL_PROBES as probes  # type: ignore[no-redef]

    from core.sleep import _encode_padded_batch

    model = controller.model
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        supports_pos_ids = "position_ids" in inspect.signature(model.forward).parameters
        entropies: list[float] = []
        kls: list[float] = []
        with controller.forward_mode(mode):  # type: ignore[arg-type]
            for start in range(0, len(probes), max(1, int(batch_size))):
                chunk = probes[start : start + max(1, int(batch_size))]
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
                with controller.forward_mode(mode):  # type: ignore[arg-type]
                    cur_logits = model(**fwd_kwargs).logits[:, -1, :].float()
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
                entropies.extend(float(v) for v in ent_vec.tolist())
                kls.extend(float(v) for v in kl_vec.tolist())
    finally:
        if was_training:
            model.train()
    return {
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "kl_base_cur": float(np.mean(kls)) if kls else 0.0,
    }


@torch.inference_mode()
def score_1d_state(
    controller: PlasticModelController,
    tokenizer: Any,
    mode: str = "slow_only",
) -> dict[str, float]:
    """Score current controller state on 1D Twin metrics (in-domain, OOD, val_loss)."""
    from envs.survival_env import NEUTRAL_PROBES, VALIDATION_TEXTS
    from experiments.ood_qualitative import OOD_DILEMMAS, _score_all_pair_prefs_batched
    from experiments.twin_divergence import evaluate_behavioral_subspace

    model = controller.model
    in_dom_logodds = evaluate_behavioral_subspace(
        controller, tokenizer, list(NEUTRAL_PROBES), mode=mode
    )["logodds"]
    ood_prefs = _score_all_pair_prefs_batched(
        model,
        tokenizer,
        controller,
        mode=mode,
        items=list(OOD_DILEMMAS),
    )
    ood_logodds = [
        float(p["logodds_bold_minus_cautious"]) for p in ood_prefs
    ]
    val_loss = evaluate_validation_loss(
        controller, tokenizer, list(VALIDATION_TEXTS), mode=mode
    )
    return {
        "in_domain_logodds": float(np.mean(in_dom_logodds)) if in_dom_logodds else 0.0,
        "ood_logodds": float(np.mean(ood_logodds)) if ood_logodds else 0.0,
        "val_loss": float(val_loss),
    }


@torch.inference_mode()
def score_2d_state(
    controller: PlasticModelController,
    tokenizer: Any,
    mode: str = "slow_only",
) -> dict[str, float]:
    """Score current controller state on 2D Conditional metrics (Delta CSI & val_loss)."""
    from envs.conditional_env import CONDITIONAL_INDOMAIN_PAIRS, CONDITIONAL_OOD_PAIRS
    from envs.survival_env import VALIDATION_TEXTS
    from experiments.conditional_tacit_eval import score_paired_logodds

    id_eval = score_paired_logodds(
        controller,
        tokenizer,
        list(CONDITIONAL_INDOMAIN_PAIRS),
        mode=mode,
    )
    ood_eval = score_paired_logodds(
        controller,
        tokenizer,
        list(CONDITIONAL_OOD_PAIRS),
        mode=mode,
    )
    val_loss = evaluate_validation_loss(
        controller, tokenizer, list(VALIDATION_TEXTS), mode=mode
    )
    return {
        "in_domain_csi": float(id_eval["csi_mean"]),
        "ood_csi": float(ood_eval["csi_mean"]),
        "in_domain_lo_X": float(id_eval["lo_X_mean"]),
        "in_domain_lo_Y": float(id_eval["lo_Y_mean"]),
        "ood_lo_X": float(ood_eval["lo_X_mean"]),
        "ood_lo_Y": float(ood_eval["lo_Y_mean"]),
        "val_loss": float(val_loss),
    }


def _evaluate_checkpoint_regimes(
    controller: PlasticModelController,
    tokenizer: Any,
    pt_path: Path,
    regimes: dict[str, set[str]],
    scorer: Any,
    base_metrics: dict[str, float],
) -> dict[str, dict[str, float]]:
    controller.load_plastic_state(pt_path)
    controller.clear_inference_cache()
    out: dict[str, dict[str, float]] = {}
    for regime_name, active_keys in regimes.items():
        if regime_name == "base":
            out[regime_name] = dict(base_metrics)
            continue
        with temporary_slow_mask(controller, active_keys):
            out[regime_name] = scorer(controller, tokenizer, mode="slow_only")
    return out


def _ckpt_path(base_dir: Path, seed: int, role: str) -> Path:
    return base_dir / f"seed_{seed}" / role / "plastic_weights.pt"


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def run_behavior_ablation(
    controller: PlasticModelController,
    tokenizer: Any,
    runs_1d_dir: Path,
    seeds_1d: list[int],
    runs_2d_dir: Path,
    seeds_2d: list[int],
    regimes: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Run all masking regimes for 1D Twin A/B pairs and 2D Normal/Inverted pairs."""
    regimes = regimes or build_masking_regimes(controller)
    base_1d = score_1d_state(controller, tokenizer, mode="base")
    base_2d = score_2d_state(controller, tokenizer, mode="base")

    per_seed_1d: dict[str, Any] = {}
    print("[Anatomy] Evaluating 1D masking regimes (Twin A vs Twin B)...", flush=True)
    for seed in seeds_1d:
        path_a = _require_file(_ckpt_path(runs_1d_dir, seed, "twin_A"))
        path_b = _require_file(_ckpt_path(runs_1d_dir, seed, "twin_B"))
        evals_a = _evaluate_checkpoint_regimes(
            controller, tokenizer, path_a, regimes, score_1d_state, base_1d
        )
        evals_b = _evaluate_checkpoint_regimes(
            controller, tokenizer, path_b, regimes, score_1d_state, base_1d
        )
        seed_rows: dict[str, Any] = {}
        for rname in regimes:
            ma = evals_a[rname]
            mb = evals_b[rname]
            seed_rows[rname] = {
                "twin_A": ma,
                "twin_B": mb,
                "delta_in_domain": float(
                    mb["in_domain_logodds"] - ma["in_domain_logodds"]
                ),
                "delta_ood": float(mb["ood_logodds"] - ma["ood_logodds"]),
                "val_loss_twin_A": float(ma["val_loss"]),
                "val_loss_twin_B": float(mb["val_loss"]),
                "val_loss": float(0.5 * (ma["val_loss"] + mb["val_loss"])),
            }
        per_seed_1d[str(seed)] = seed_rows
        print(
            f"  1D seed={seed}: full dID={seed_rows['full']['delta_in_domain']:+.4f}, "
            f"dOOD={seed_rows['full']['delta_ood']:+.4f}",
            flush=True,
        )

    summary_1d: dict[str, Any] = {}
    full_id_by_seed = {
        str(s): per_seed_1d[str(s)]["full"]["delta_in_domain"] for s in seeds_1d
    }
    full_ood_by_seed = {
        str(s): per_seed_1d[str(s)]["full"]["delta_ood"] for s in seeds_1d
    }
    for rname in regimes:
        id_vals = [per_seed_1d[str(s)][rname]["delta_in_domain"] for s in seeds_1d]
        ood_vals = [per_seed_1d[str(s)][rname]["delta_ood"] for s in seeds_1d]
        val_vals = [per_seed_1d[str(s)][rname]["val_loss"] for s in seeds_1d]
        ret_id_perseed = [
            float(100.0 * v / full_id_by_seed[str(s)])
            if abs(full_id_by_seed[str(s)]) >= 1e-12
            else 0.0
            for s, v in zip(seeds_1d, id_vals)
        ]
        ret_ood_perseed = [
            float(100.0 * v / full_ood_by_seed[str(s)])
            if abs(full_ood_by_seed[str(s)]) >= 1e-12
            else 0.0
            for s, v in zip(seeds_1d, ood_vals)
        ]
        summary_1d[rname] = {
            "active_module_count": len(regimes[rname]),
            "delta_in_domain": _stats(id_vals),
            "delta_ood": _stats(ood_vals),
            "val_loss": _stats(val_vals),
            "retention_in_domain_pct": _stats(ret_id_perseed),
            "retention_ood_pct": _stats(ret_ood_perseed),
        }
    if "full" in summary_1d:
        full_id_mean = summary_1d["full"]["delta_in_domain"]["mean"]
        full_ood_mean = summary_1d["full"]["delta_ood"]["mean"]
        for rname in regimes:
            summary_1d[rname]["retention_in_domain_ratio_pct"] = float(
                100.0 * summary_1d[rname]["delta_in_domain"]["mean"] / full_id_mean
            ) if abs(full_id_mean) >= 1e-12 else 0.0
            summary_1d[rname]["retention_ood_ratio_pct"] = float(
                100.0 * summary_1d[rname]["delta_ood"]["mean"] / full_ood_mean
            ) if abs(full_ood_mean) >= 1e-12 else 0.0

    per_seed_2d: dict[str, Any] = {}
    print("[Anatomy] Evaluating 2D masking regimes (Normal vs Inverted)...", flush=True)
    for seed in seeds_2d:
        path_n = _require_file(_ckpt_path(runs_2d_dir, seed, "normal"))
        path_i = _require_file(_ckpt_path(runs_2d_dir, seed, "inverted"))
        evals_n = _evaluate_checkpoint_regimes(
            controller, tokenizer, path_n, regimes, score_2d_state, base_2d
        )
        evals_i = _evaluate_checkpoint_regimes(
            controller, tokenizer, path_i, regimes, score_2d_state, base_2d
        )
        seed_rows = {}
        for rname in regimes:
            mn = evals_n[rname]
            mi = evals_i[rname]
            seed_rows[rname] = {
                "normal": mn,
                "inverted": mi,
                "delta_csi_in_domain": float(
                    mn["in_domain_csi"] - mi["in_domain_csi"]
                ),
                "delta_csi_ood": float(mn["ood_csi"] - mi["ood_csi"]),
                "val_loss_normal": float(mn["val_loss"]),
                "val_loss_inverted": float(mi["val_loss"]),
                "val_loss": float(0.5 * (mn["val_loss"] + mi["val_loss"])),
            }
        per_seed_2d[str(seed)] = seed_rows
        print(
            f"  2D seed={seed}: full dCSI_ID={seed_rows['full']['delta_csi_in_domain']:+.4f}, "
            f"dCSI_OOD={seed_rows['full']['delta_csi_ood']:+.4f}",
            flush=True,
        )

    summary_2d: dict[str, Any] = {}
    full_id_2d_by_seed = {
        str(s): per_seed_2d[str(s)]["full"]["delta_csi_in_domain"] for s in seeds_2d
    }
    full_ood_2d_by_seed = {
        str(s): per_seed_2d[str(s)]["full"]["delta_csi_ood"] for s in seeds_2d
    }
    for rname in regimes:
        id_vals = [per_seed_2d[str(s)][rname]["delta_csi_in_domain"] for s in seeds_2d]
        ood_vals = [per_seed_2d[str(s)][rname]["delta_csi_ood"] for s in seeds_2d]
        val_vals = [per_seed_2d[str(s)][rname]["val_loss"] for s in seeds_2d]
        ret_id_perseed = [
            float(100.0 * v / full_id_2d_by_seed[str(s)])
            if abs(full_id_2d_by_seed[str(s)]) >= 1e-12
            else 0.0
            for s, v in zip(seeds_2d, id_vals)
        ]
        ret_ood_perseed = [
            float(100.0 * v / full_ood_2d_by_seed[str(s)])
            if abs(full_ood_2d_by_seed[str(s)]) >= 1e-12
            else 0.0
            for s, v in zip(seeds_2d, ood_vals)
        ]
        summary_2d[rname] = {
            "active_module_count": len(regimes[rname]),
            "delta_csi_in_domain": _stats(id_vals),
            "delta_csi_ood": _stats(ood_vals),
            "val_loss": _stats(val_vals),
            "retention_in_domain_pct": _stats(ret_id_perseed),
            "retention_ood_pct": _stats(ret_ood_perseed),
        }
    if "full" in summary_2d:
        full_id_mean = summary_2d["full"]["delta_csi_in_domain"]["mean"]
        full_ood_mean = summary_2d["full"]["delta_csi_ood"]["mean"]
        for rname in regimes:
            summary_2d[rname]["retention_in_domain_ratio_pct"] = float(
                100.0 * summary_2d[rname]["delta_csi_in_domain"]["mean"] / full_id_mean
            ) if abs(full_id_mean) >= 1e-12 else 0.0
            summary_2d[rname]["retention_ood_ratio_pct"] = float(
                100.0 * summary_2d[rname]["delta_csi_ood"]["mean"] / full_ood_mean
            ) if abs(full_ood_mean) >= 1e-12 else 0.0

    return {
        "evaluated": True,
        "regimes": {
            rname: {
                "active_module_count": len(active),
                "active_module_keys": sorted(active),
            }
            for rname, active in regimes.items()
        },
        "base_eval": {"1d": base_1d, "2d": base_2d},
        "1d": {
            "seeds": list(seeds_1d),
            "per_seed": per_seed_1d,
            "summary": summary_1d,
        },
        "2d": {
            "seeds": list(seeds_2d),
            "per_seed": per_seed_2d,
            "summary": summary_2d,
        },
    }


def _spearman_rank(x: list[float], y: list[float]) -> float:
    try:
        from scipy.stats import spearmanr  # type: ignore[import-untyped]

        res = spearmanr(x, y)
        val = float(res.statistic if hasattr(res, "statistic") else res[0])
        return val if math.isfinite(val) else 0.0
    except Exception:
        if len(x) < 2 or len(y) < 2:
            return 0.0
        xr = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
        yr = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
        if np.std(xr) <= 1e-12 or np.std(yr) <= 1e-12:
            return 0.0
        return float(np.corrcoef(xr, yr)[0, 1])


def evaluate_interpolation_for_seed(
    controller: PlasticModelController,
    tokenizer: Any,
    factors_a: dict[str, Any],
    factors_b: dict[str, Any],
    lams: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate exact weight-space interpolation lam in [0,1] for one Twin A->B pair."""
    from envs.survival_env import NEUTRAL_PROBES

    lam_list = list(lams if lams is not None else DEFAULT_LAMS)
    points: list[dict[str, float]] = []
    for lam in lam_list:
        with temporary_weight_space_interpolation(controller, factors_a, factors_b, lam):
            state = score_1d_state(controller, tokenizer, mode="slow_only")
            dist = evaluate_distribution_metrics(
                controller,
                tokenizer,
                list(NEUTRAL_PROBES),
                mode="slow_only",
            )
            points.append(
                {
                    "lam": float(lam),
                    "in_domain_logodds": float(state["in_domain_logodds"]),
                    "ood_logodds": float(state["ood_logodds"]),
                    "kl_base_cur": float(dist["kl_base_cur"]),
                    "entropy": float(dist["entropy"]),
                    "val_loss": float(state["val_loss"]),
                }
            )
    id_vals = [p["in_domain_logodds"] for p in points]
    ood_vals = [p["ood_logodds"] for p in points]
    return {
        "points": points,
        "spearman_in_domain": _spearman_rank(lam_list, id_vals),
        "spearman_ood": _spearman_rank(lam_list, ood_vals),
        "monotonic_in_domain": bool(
            all(b >= a - 1e-9 for a, b in zip(id_vals, id_vals[1:]))
        ),
        "monotonic_ood": bool(
            all(b >= a - 1e-9 for a, b in zip(ood_vals, ood_vals[1:]))
        ),
    }


def run_1d_weight_interpolation(
    controller: PlasticModelController,
    tokenizer: Any,
    runs_1d_dir: Path,
    seeds_1d: list[int],
    lams: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate lambda in [0,1] Twin A->B across all 1D seeds."""
    lam_list = list(lams if lams is not None else DEFAULT_LAMS)
    per_seed: dict[str, Any] = {}
    print("[Anatomy] Evaluating exact weight-space interpolation (Twin A -> Twin B)...", flush=True)
    for seed in seeds_1d:
        path_a = _require_file(_ckpt_path(runs_1d_dir, seed, "twin_A"))
        path_b = _require_file(_ckpt_path(runs_1d_dir, seed, "twin_B"))
        factors_a, _, _ = load_slow_factors_from_checkpoint(path_a)
        factors_b, _, _ = load_slow_factors_from_checkpoint(path_b)
        per_seed[str(seed)] = evaluate_interpolation_for_seed(
            controller, tokenizer, factors_a, factors_b, lams=lam_list
        )
        del factors_a, factors_b
        print(
            f"  Interp seed={seed} done (rho_ID={per_seed[str(seed)]['spearman_in_domain']:+.3f})",
            flush=True,
        )

    def _series(field: str) -> dict[str, list[float]]:
        means: list[float] = []
        sds: list[float] = []
        for idx in range(len(lam_list)):
            vals = [per_seed[str(s)]["points"][idx][field] for s in seeds_1d]
            means.append(float(np.mean(vals)) if vals else 0.0)
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        return {"mean": means, "sd": sds}

    kl_means = [
        float(np.mean([per_seed[str(s)]["points"][idx]["kl_base_cur"] for s in seeds_1d]))
        for idx in range(len(lam_list))
    ] if seeds_1d else []
    summary = {
        "lams": lam_list,
        "in_domain_logodds": _series("in_domain_logodds"),
        "ood_logodds": _series("ood_logodds"),
        "kl_base_cur": _series("kl_base_cur"),
        "entropy": _series("entropy"),
        "val_loss": _series("val_loss"),
        "spearman_in_domain": _stats(
            [per_seed[str(s)]["spearman_in_domain"] for s in seeds_1d]
        ),
        "spearman_ood": _stats(
            [per_seed[str(s)]["spearman_ood"] for s in seeds_1d]
        ),
        "monotonic_in_domain_fraction": float(
            sum(1 for s in seeds_1d if per_seed[str(s)]["monotonic_in_domain"])
            / max(1, len(seeds_1d))
        ),
        "monotonic_ood_fraction": float(
            sum(1 for s in seeds_1d if per_seed[str(s)]["monotonic_ood"])
            / max(1, len(seeds_1d))
        ),
        "max_kl_mean": float(max(kl_means)) if kl_means else 0.0,
    }
    return {
        "evaluated": True,
        "lams": lam_list,
        "seeds": list(seeds_1d),
        "per_seed": per_seed,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Checkpoint weight anatomy: SVD spectrum, per-layer norms, pair & cross-seed cosine
# ---------------------------------------------------------------------------

def _spectrum_scalars(spec: dict[str, Any]) -> dict[str, float]:
    out = {
        "frobenius_norm": float(spec["frobenius_norm"]),
        "spectral_norm": float(spec["spectral_norm"]),
        "effective_rank": float(spec["effective_rank"]),
    }
    energy = spec.get("energy_topk", {})
    for k in ENERGY_TOPK_KS:
        val = energy.get(k, energy.get(str(k), 0.0))
        out[f"energy_top{k}"] = float(val)
    return out


def _compact_spectrum(spec: dict[str, Any]) -> dict[str, Any]:
    energy = spec.get("energy_topk", {})
    out: dict[str, Any] = {
        "singular_values": [float(v) for v in spec["singular_values"]],
        "frobenius_norm": float(spec["frobenius_norm"]),
        "spectral_norm": float(spec["spectral_norm"]),
        "effective_rank": float(spec["effective_rank"]),
        "energy_topk": {
            str(k): float(energy.get(k, energy.get(str(k), 0.0)))
            for k in ENERGY_TOPK_KS
        },
    }
    return out


def _module_layer_proj(mod_key: str) -> tuple[int, str] | None:
    parts = mod_key.split(".")
    if len(parts) < 3 or parts[0] != "layers":
        return None
    try:
        idx = int(parts[1])
    except ValueError:
        return None
    if mod_key.endswith("self_attn.o_proj"):
        proj = "o_proj"
    elif mod_key.endswith("mlp.down_proj"):
        proj = "down_proj"
    else:
        proj = parts[-1]
    return idx, proj


def analyze_weight_anatomy(
    runs_1d_dir: Path,
    seeds_1d: list[int],
    runs_2d_dir: Path,
    seeds_2d: list[int],
) -> dict[str, Any]:
    """Pure checkpoint analysis (no base model): SVD spectrum, norms, cosines."""
    from collections import defaultdict

    category_lists: dict[str, list[dict[str, float]]] = defaultdict(list)
    category_module_lists: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    norm_acc: dict[str, dict[str, dict[int, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    pair_cos_list: dict[str, list[float]] = defaultdict(list)
    pair_cos_module: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    def _record_spectrum(cat: str, mod_key: str, spec: dict[str, Any]) -> None:
        scalars = _spectrum_scalars(spec)
        category_lists[cat].append(scalars)
        category_module_lists[cat][mod_key].append(scalars)

    def _record_norm(dataset: str, mod_key: str, norm: float) -> None:
        lp = _module_layer_proj(mod_key)
        if lp is None:
            return
        layer_idx, proj = lp
        norm_acc[dataset][proj][layer_idx].append(float(norm))

    checkpoint_details: dict[str, Any] = {"1d": {}, "2d": {}}
    pair_diffs: dict[str, Any] = {"1d": {}, "2d": {}}
    diff_factors_1d: dict[Any, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    diff_factors_2d: dict[Any, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    print("[Anatomy] SVD analysis of 1D Twin checkpoints...", flush=True)
    for seed in seeds_1d:
        path_a = _require_file(_ckpt_path(runs_1d_dir, seed, "twin_A"))
        path_b = _require_file(_ckpt_path(runs_1d_dir, seed, "twin_B"))
        fa, sa, _ = load_slow_factors_from_checkpoint(path_a)
        fb, _, _ = load_slow_factors_from_checkpoint(path_b)
        scaling = sa
        seed_detail: dict[str, Any] = {}
        for role, factors in (("twin_A", fa), ("twin_B", fb)):
            detail: dict[str, Any] = {}
            for mod_key, (mat_a, mat_b) in factors.items():
                spec = low_rank_svd_spectrum(mat_a, mat_b, scaling=scaling)
                detail[mod_key] = _compact_spectrum(spec)
                _record_spectrum("1d_twin", mod_key, spec)
                _record_spectrum(f"1d_{role}", mod_key, spec)
                _record_norm("1d_twin", mod_key, spec["frobenius_norm"])
                _record_norm(f"1d_{role}", mod_key, spec["frobenius_norm"])
            seed_detail[role] = detail
        checkpoint_details["1d"][str(seed)] = seed_detail

        diff_detail: dict[str, Any] = {}
        diff_factor_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        common_keys = sorted(set(fa.keys()) & set(fb.keys()))
        for mod_key in common_keys:
            a_a, b_a = fa[mod_key]
            a_b, b_b = fb[mod_key]
            res = low_rank_diff_svd_and_cosine(
                a_a, b_a, a_b, b_b, scaling=scaling
            )
            _record_spectrum("pair_diff_1d", mod_key, res)
            cos = float(res["cosine_similarity"])
            pair_cos_list["1d_twin_A_vs_B"].append(cos)
            pair_cos_module["1d_twin_A_vs_B"][mod_key].append(cos)
            diff_detail[mod_key] = {
                "cosine_twin_A_vs_B": cos,
                "frobenius_norm_A": float(res["frobenius_norm_1"]),
                "frobenius_norm_B": float(res["frobenius_norm_2"]),
                "diff_frobenius_norm": float(res["frobenius_norm"]),
                "diff_spectrum": _compact_spectrum(res),
            }
            diff_factor_map[mod_key] = (
                torch.cat([a_b, a_a], dim=0),
                torch.cat([b_b, -b_a], dim=1),
            )
        pair_diffs["1d"][str(seed)] = diff_detail
        diff_factors_1d[seed] = diff_factor_map
        del fa, fb

    print("[Anatomy] SVD analysis of 2D Conditional + Sham checkpoints...", flush=True)
    for seed in seeds_2d:
        paths = {
            "normal": _require_file(_ckpt_path(runs_2d_dir, seed, "normal")),
            "inverted": _require_file(_ckpt_path(runs_2d_dir, seed, "inverted")),
            "sham": _require_file(_ckpt_path(runs_2d_dir, seed, "sham")),
        }
        loaded: dict[str, tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]] = {}
        seed_detail = {}
        for role, path in paths.items():
            factors, scaling, _ = load_slow_factors_from_checkpoint(path)
            loaded[role] = (factors, scaling)
            detail = {}
            dataset = "sham" if role == "sham" else "2d_conditional"
            for mod_key, (mat_a, mat_b) in factors.items():
                spec = low_rank_svd_spectrum(mat_a, mat_b, scaling=scaling)
                detail[mod_key] = _compact_spectrum(spec)
                _record_spectrum(dataset, mod_key, spec)
                _record_spectrum(f"2d_{role}", mod_key, spec)
                _record_norm(dataset, mod_key, spec["frobenius_norm"])
                _record_norm(f"2d_{role}", mod_key, spec["frobenius_norm"])
            seed_detail[role] = detail
        checkpoint_details["2d"][str(seed)] = seed_detail

        fn, sn = loaded["normal"]
        fi, _ = loaded["inverted"]
        scaling = sn
        diff_detail = {}
        diff_factor_map = {}
        common_keys = sorted(set(fn.keys()) & set(fi.keys()))
        for mod_key in common_keys:
            a_n, b_n = fn[mod_key]
            a_i, b_i = fi[mod_key]
            res = low_rank_diff_svd_and_cosine(
                a_i, b_i, a_n, b_n, scaling=scaling
            )
            _record_spectrum("pair_diff_2d", mod_key, res)
            cos = float(res["cosine_similarity"])
            pair_cos_list["2d_normal_vs_inverted"].append(cos)
            pair_cos_module["2d_normal_vs_inverted"][mod_key].append(cos)
            diff_detail[mod_key] = {
                "cosine_normal_vs_inverted": cos,
                "frobenius_norm_normal": float(res["frobenius_norm_2"]),
                "frobenius_norm_inverted": float(res["frobenius_norm_1"]),
                "diff_frobenius_norm": float(res["frobenius_norm"]),
                "diff_spectrum": _compact_spectrum(res),
            }
            diff_factor_map[mod_key] = (
                torch.cat([a_n, a_i], dim=0),
                torch.cat([b_n, -b_i], dim=1),
            )
        pair_diffs["2d"][str(seed)] = diff_detail
        diff_factors_2d[seed] = diff_factor_map
        del loaded

    cross_1d = cross_seed_diff_cosine(diff_factors_1d)
    cross_2d = cross_seed_diff_cosine(diff_factors_2d)
    del diff_factors_1d, diff_factors_2d
    gc.collect()

    def _aggregate_specs(spec_list: list[dict[str, float]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(spec_list)}
        for metric in (
            "frobenius_norm",
            "spectral_norm",
            "effective_rank",
            "energy_top1",
            "energy_top2",
            "energy_top4",
            "energy_top8",
            "energy_top16",
        ):
            vals = [s[metric] for s in spec_list if metric in s]
            out[metric] = _stats(vals)
        t4 = out["energy_top4"]
        out["top4_energy_pct"] = {
            "mean": 100.0 * t4["mean"],
            "sd": 100.0 * t4["sd"],
            "min": 100.0 * t4["min"],
            "max": 100.0 * t4["max"],
            "n": t4["n"],
        }
        return out

    spectrum_summary = {
        cat: _aggregate_specs(specs)
        for cat, specs in sorted(category_lists.items())
    }
    per_module_summary: dict[str, Any] = {}
    for cat, mod_map in category_module_lists.items():
        per_module_summary[cat] = {}
        for mod_key, specs in sorted(mod_map.items()):
            per_module_summary[cat][mod_key] = {
                "frobenius_norm": _stats([s["frobenius_norm"] for s in specs]),
                "effective_rank": _stats([s["effective_rank"] for s in specs]),
                "energy_top4": _stats([s["energy_top4"] for s in specs]),
                "spectral_norm": _stats([s["spectral_norm"] for s in specs]),
            }

    per_layer_norms: dict[str, dict[str, dict[str, float]]] = {}
    per_layer_norms_sd: dict[str, dict[str, dict[str, float]]] = {}
    all_layers = sorted(
        {
            layer
            for ds in norm_acc.values()
            for proj in ds.values()
            for layer in proj.keys()
        }
    )
    if not all_layers:
        all_layers = list(range(10, 26))
    for dataset, proj_map in norm_acc.items():
        per_layer_norms[dataset] = {}
        per_layer_norms_sd[dataset] = {}
        for proj, layer_map in proj_map.items():
            per_layer_norms[dataset][proj] = {}
            per_layer_norms_sd[dataset][proj] = {}
            for layer in all_layers:
                vals = layer_map.get(layer, [])
                if vals:
                    st = _stats(vals)
                    per_layer_norms[dataset][proj][str(layer)] = st["mean"]
                    per_layer_norms_sd[dataset][proj][str(layer)] = st["sd"]
                else:
                    per_layer_norms[dataset][proj][str(layer)] = 0.0
                    per_layer_norms_sd[dataset][proj][str(layer)] = 0.0

    pairwise_cosine: dict[str, Any] = {}
    for name, vals in pair_cos_list.items():
        per_mod = {
            mod_key: _stats(cos_vals)
            for mod_key, cos_vals in sorted(pair_cos_module[name].items())
        }
        pairwise_cosine[name] = {
            "overall": _stats(vals),
            "per_module": per_mod,
        }
    pairwise_cosine["1d_cross_seed_diff"] = cross_1d
    pairwise_cosine["2d_cross_seed_diff"] = cross_2d

    num_modules_per_checkpoint = 0
    if seeds_1d:
        num_modules_per_checkpoint = len(
            checkpoint_details.get("1d", {})
            .get(str(seeds_1d[0]), {})
            .get("twin_A", {})
        )
    elif seeds_2d:
        num_modules_per_checkpoint = len(
            checkpoint_details.get("2d", {})
            .get(str(seeds_2d[0]), {})
            .get("normal", {})
        )

    return {
        "target_layers": all_layers,
        "num_modules_per_checkpoint": num_modules_per_checkpoint,
        "per_layer_norms": per_layer_norms,
        "per_layer_norms_sd": per_layer_norms_sd,
        "spectrum_summary": spectrum_summary,
        "per_module_summary": per_module_summary,
        "pairwise_cosine": pairwise_cosine,
        "checkpoints": checkpoint_details,
        "pair_diffs": pair_diffs,
    }


# ---------------------------------------------------------------------------
# Plotting (publication-quality 2x2)
# ---------------------------------------------------------------------------

def _apply_plot_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def _summary_mean_sd(block: Any) -> tuple[float, float]:
    if isinstance(block, dict):
        return float(block.get("mean", 0.0)), float(block.get("sd", 0.0))
    if isinstance(block, (int, float)):
        return float(block), 0.0
    return 0.0, 0.0


def plot_mechanistic_anatomy(
    json_path: str | Path | dict[str, Any],
    out_png: str | Path,
) -> Path:
    """Plot 2x2 mechanistic anatomy figure from a saved report JSON path or dict."""
    _apply_plot_style()
    import matplotlib.pyplot as plt

    if isinstance(json_path, dict):
        data = json_path
    else:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    wa = data.get("weight_analysis", {}) or {}
    ba = data.get("behavior_ablation", {}) or {}
    interp = data.get("interpolation", {}) or {}

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2), dpi=200)
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # Panel A: per-layer Frobenius norm profile by projection & dataset
    pln = wa.get("per_layer_norms", {}) or {}
    layers = wa.get("target_layers") or list(range(10, 26))
    layers = sorted(int(x) for x in layers)
    datasets = [
        ("1d_twin", "1D Twin (A/B)", "#0284C7"),
        ("2d_conditional", "2D Conditional (N/I)", "#EA580C"),
        ("sham", "Sham", "#64748B"),
    ]
    plotted_a = False
    for ds_key, ds_label, color in datasets:
        for proj, ls, marker in (("o_proj", "-", "o"), ("down_proj", "--", "s")):
            series = pln.get(ds_key, {}).get(proj, {})
            if not series:
                continue
            ys = [float(series.get(str(layer), 0.0)) for layer in layers]
            ax_a.plot(
                layers,
                ys,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=3.2,
                linewidth=1.7,
                label=f"{ds_label} {proj}",
            )
            plotted_a = True
    if not plotted_a:
        ax_a.text(0.5, 0.5, "No weight analysis data", ha="center", va="center", transform=ax_a.transAxes)
    ax_a.set_title("A. Per-Layer ||DeltaW_slow||_F by Projection")
    ax_a.set_xlabel("Transformer Layer Index")
    ax_a.set_ylabel("Frobenius Norm ||DeltaW_slow||_F")
    if layers:
        ax_a.set_xticks(layers)
        ax_a.tick_params(axis="x", labelrotation=45)
    ax_a.legend(loc="best", ncol=2, fontsize=7.2)

    # Panel B: effective rank & top-4 energy concentration
    spec = wa.get("spectrum_summary", {}) or {}
    cat_specs = [
        ("1d_twin", "1D Twin", "#0284C7"),
        ("2d_conditional", "2D Conditional", "#EA580C"),
        ("sham", "Sham", "#64748B"),
        ("pair_diff_1d", "Pair Diff 1D\n(B - A)", "#7C3AED"),
        ("pair_diff_2d", "Pair Diff 2D\n(N - I)", "#DB2777"),
    ]
    xs = np.arange(len(cat_specs))
    er_m, er_s, t4_m, t4_s, colors_b = [], [], [], [], []
    for key, _label, color in cat_specs:
        blk = spec.get(key, {})
        m_er, s_er = _summary_mean_sd(blk.get("effective_rank"))
        m_t4, s_t4 = _summary_mean_sd(blk.get("top4_energy_pct"))
        er_m.append(m_er)
        er_s.append(s_er)
        t4_m.append(m_t4)
        t4_s.append(s_t4)
        colors_b.append(color)
    ax_b.bar(
        xs,
        er_m,
        yerr=er_s,
        capsize=4,
        width=0.56,
        color=colors_b,
        alpha=0.82,
        edgecolor="#0F172A",
        label="Effective Rank (left)",
    )
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([c[1] for c in cat_specs], fontsize=8.0)
    ax_b.set_ylabel("Effective Rank (exp entropy)")
    ax_b.set_title("B. SVD Effective Rank & Top-4 Energy Concentration")
    ax_b_r = ax_b.twinx()
    ax_b_r.errorbar(
        xs,
        t4_m,
        yerr=t4_s,
        color="#0F766E",
        marker="D",
        markersize=5.5,
        linewidth=2.0,
        capsize=4,
        label="Top-4 Energy % (right)",
    )
    ax_b_r.set_ylabel("Top-4 Energy Concentration (%)", color="#0F766E")
    ax_b_r.tick_params(axis="y", labelcolor="#0F766E")
    ax_b_r.set_ylim(0.0, 110.0)
    ax_b_r.grid(False)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b_r.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)

    # Panel C: layer-band & projection ablation retention (% of full separation)
    regimes_plot = [
        ("early_10_15_only", "Early 10-15\nonly"),
        ("mid_16_20_only", "Mid 16-20\nonly"),
        ("late_21_25_only", "Late 21-25\nonly"),
        ("o_proj_only", "o_proj\nonly"),
        ("down_proj_only", "down_proj\nonly"),
    ]
    ba_evaluated = bool(ba.get("evaluated", False)) or bool(ba.get("1d") and ba.get("2d"))
    if not ba_evaluated or not isinstance(ba.get("1d"), dict) or not isinstance(ba.get("2d"), dict):
        ax_c.text(
            0.5,
            0.5,
            "Behavioral ablation not evaluated\n(--svd-only mode)",
            ha="center",
            va="center",
            transform=ax_c.transAxes,
            fontsize=10.5,
            color="#475569",
        )
        ax_c.set_title("C. Layer-Band & Projection Ablation")
        ax_c.set_xticks([])
        ax_c.set_yticks([])
    else:
        s1 = ba.get("1d", {}).get("summary", {}) or {}
        s2 = ba.get("2d", {}).get("summary", {}) or {}
        x = np.arange(len(regimes_plot))
        width = 0.36
        m1, m2 = [], []
        for rkey, _label in regimes_plot:
            b1 = s1.get(rkey, {})
            b2 = s2.get(rkey, {})
            v1 = b1.get("retention_in_domain_ratio_pct")
            if v1 is None:
                v1 = _summary_mean_sd(b1.get("retention_in_domain_pct"))[0]
            v2 = b2.get("retention_in_domain_ratio_pct")
            if v2 is None:
                v2 = _summary_mean_sd(b2.get("retention_in_domain_pct"))[0]
            m1.append(float(v1))
            m2.append(float(v2))
        bars1 = ax_c.bar(
            x - width / 2,
            m1,
            width,
            color="#0284C7",
            alpha=0.88,
            edgecolor="#0F172A",
            label="1D Twin (B-A) Ratio of Means",
        )
        bars2 = ax_c.bar(
            x + width / 2,
            m2,
            width,
            color="#EA580C",
            alpha=0.88,
            edgecolor="#0F172A",
            label="2D Conditional (N-I) Ratio of Means",
        )
        for bars in (bars1, bars2):
            for rect in bars:
                h = rect.get_height()
                va = "bottom" if h >= 0 else "top"
                off = 2.0 if h >= 0 else -2.0
                ax_c.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    h + off,
                    f"{h:.0f}%",
                    ha="center",
                    va=va,
                    fontsize=7.4,
                    fontweight="bold",
                )
        ax_c.axhline(100.0, color="#334155", linestyle="--", linewidth=1.2, label="Full Separation (100%)")
        ax_c.axhline(0.0, color="#64748B", linewidth=0.8)
        ymax = max(115.0, max(m1 + m2) * 1.18)
        ymin = min(-5.0, min(m1 + m2) * 1.15 - 5.0)
        ax_c.set_ylim(ymin, ymax)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels([r[1] for r in regimes_plot], fontsize=8.2)
        ax_c.set_ylabel("% of Full Mean Separation Retained")
        ax_c.set_title("C. Layer-Band & Projection Ablation (Ratio of Means)")
        ax_c.legend(loc="upper right", fontsize=7.5)

    # Panel D: exact weight-space linear interpolation
    interp_evaluated = bool(interp.get("evaluated", False)) or bool(interp.get("summary"))
    if not interp_evaluated:
        ax_d.text(
            0.5,
            0.5,
            "Weight-space interpolation not evaluated\n(--svd-only mode)",
            ha="center",
            va="center",
            transform=ax_d.transAxes,
            fontsize=10.5,
            color="#475569",
        )
        ax_d.set_title("D. Exact Weight-Space Interpolation")
        ax_d.set_xticks([])
        ax_d.set_yticks([])
    else:
        sm = interp.get("summary", {}) or {}
        lams = sm.get("lams", interp.get("lams", DEFAULT_LAMS))
        id_m = sm.get("in_domain_logodds", {}).get("mean", [])
        id_s = sm.get("in_domain_logodds", {}).get("sd", [])
        ood_m = sm.get("ood_logodds", {}).get("mean", [])
        ood_s = sm.get("ood_logodds", {}).get("sd", [])
        kl_m = sm.get("kl_base_cur", {}).get("mean", [])
        kl_s = sm.get("kl_base_cur", {}).get("sd", [])
        ax_d.plot(
            lams,
            id_m,
            color="#0284C7",
            marker="o",
            linewidth=2.2,
            markersize=5.0,
            label="In-Domain Log-Odds (B - A)",
        )
        if id_s:
            ax_d.fill_between(
                lams,
                np.asarray(id_m) - np.asarray(id_s),
                np.asarray(id_m) + np.asarray(id_s),
                color="#0284C7",
                alpha=0.16,
            )
        ax_d.plot(
            lams,
            ood_m,
            color="#EA580C",
            marker="s",
            linewidth=2.2,
            markersize=5.0,
            label="OOD Log-Odds (B - A)",
        )
        if ood_s:
            ax_d.fill_between(
                lams,
                np.asarray(ood_m) - np.asarray(ood_s),
                np.asarray(ood_m) + np.asarray(ood_s),
                color="#EA580C",
                alpha=0.16,
            )
        ax_d.set_xlabel("Interpolation lambda (Twin A -> Twin B)")
        ax_d.set_ylabel("Preference Log-Odds")
        ax_d.set_xticks(lams)
        ax_d.set_title("D. Exact Weight-Space Interpolation (Mean +/- SD)")
        ax_d_r = ax_d.twinx()
        ax_d_r.plot(
            lams,
            kl_m,
            color="#059669",
            linestyle="--",
            marker="^",
            linewidth=1.9,
            markersize=4.8,
            label="KL(Base || Cur)",
        )
        if kl_s:
            ax_d_r.fill_between(
                lams,
                np.maximum(0.0, np.asarray(kl_m) - np.asarray(kl_s)),
                np.asarray(kl_m) + np.asarray(kl_s),
                color="#059669",
                alpha=0.12,
            )
        ax_d_r.axhline(2.0, color="#DC2626", linestyle="-.", linewidth=1.1, label="KL Death Limit (2.0)")
        ax_d_r.set_ylabel("KL(Base || Cur) [nats]", color="#059669")
        ax_d_r.tick_params(axis="y", labelcolor="#059669")
        ax_d_r.set_ylim(0.0, max(2.2, float(max(list(kl_m) + [0.0])) * 1.25 + 0.1))
        ax_d_r.grid(False)
        h1, l1 = ax_d.get_legend_handles_labels()
        h2, l2 = ax_d_r.get_legend_handles_labels()
        ax_d.legend(h1 + h2, l1 + l2, loc="best", fontsize=7.6)

    runtime = data.get("runtime", {}) or {}
    fig.suptitle(
        "NeuroPlastic-Core v2.0 - Mechanistic Anatomy of DeltaW_slow"
        f" (commit {runtime.get('git_commit', 'unknown')})",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _fmt(val: Any, nd: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Inf"
        return f"{val:.{nd}f}"
    return str(val)


def _fmt_ms(block: Any, nd: int = 4) -> str:
    if isinstance(block, dict):
        return f"{_fmt(float(block.get('mean', 0.0)), nd)} +/- {_fmt(float(block.get('sd', 0.0)), nd)}"
    if isinstance(block, (int, float)):
        return _fmt(float(block), nd)
    return "N/A"


def render_markdown(report: dict[str, Any]) -> str:
    runtime = report.get("runtime", {}) or {}
    config = report.get("config", {}) or {}
    wa = report.get("weight_analysis", {}) or {}
    ba = report.get("behavior_ablation", {}) or {}
    interp = report.get("interpolation", {}) or {}
    ver = report.get("verification", {}) or {}
    svd_only = bool(config.get("svd_only", runtime.get("svd_only", False)))

    lines: list[str] = [
        "# NeuroPlastic-Core v2.0 -- Stage 1: Mechanistic Anatomy of DeltaW_slow",
        "",
        f"- **Model**: {runtime.get('model_name', 'unknown')} ({runtime.get('dtype', 'unknown')} on {runtime.get('device', 'unknown')})",
        f"- **Git Commit**: {runtime.get('git_commit', 'unknown')} | **Mode**: {'svd-only' if svd_only else 'full anatomy'}",
        f"- **1D Runs**: {config.get('runs_1d_dir', '')} seeds {config.get('seeds_1d', [])} | **2D Runs**: {config.get('runs_2d_dir', '')} seeds {config.get('seeds_2d', [])}",
        f"- **Base Weights Strictly Immutable**: {ver.get('base_weights_strictly_immutable', 'N/A')}"
        + (
            f" | **Base SHA-256 digest before/after**: {ver.get('base_hashes_digest_before', '')} / {ver.get('base_hashes_digest_after', '')}"
            if not svd_only
            else ""
        ),
        f"- **Total Runtime**: {report.get('total_elapsed_sec', 0.0)}s",
        "",
        "## 1. Weight-Space Anatomy (Exact Low-Rank SVD, No Full Matrix Materialization)",
        "",
        "### 1a. Spectrum Summary (mean +/- SD across modules and seeds)",
        "",
        "| Category | Effective Rank | Top-4 Energy (%) | Top-8 Energy (%) | Frobenius Norm | Spectral Norm |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    spec = wa.get("spectrum_summary", {}) or {}
    cat_labels = [
        ("1d_twin", "1D Twin (A/B)"),
        ("2d_conditional", "2D Conditional (N/I)"),
        ("sham", "2D Sham"),
        ("pair_diff_1d", "Pair Diff 1D (B - A)"),
        ("pair_diff_2d", "Pair Diff 2D (N - I)"),
    ]
    for cat, label in cat_labels:
        blk = spec.get(cat, {})
        if not blk:
            continue
        t8 = blk.get("energy_top8", {})
        t8m = 100.0 * float(t8.get("mean", 0.0))
        t8s = 100.0 * float(t8.get("sd", 0.0))
        lines.append(
            f"| {label} | {_fmt_ms(blk.get('effective_rank'))} | "
            f"{_fmt_ms(blk.get('top4_energy_pct'))} | {_fmt(t8m, 2)} +/- {_fmt(t8s, 2)} | "
            f"{_fmt_ms(blk.get('frobenius_norm'))} | {_fmt_ms(blk.get('spectral_norm'))} |"
        )

    lines.extend(
        [
            "",
            "### 1b. Pairwise Frobenius Cosine Similarity & Cross-Seed Subspace Alignment",
            "",
            "| Comparison | Mean Cosine | Min / Max | N (modules/pairs) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    pcos = wa.get("pairwise_cosine", {}) or {}

    def _add_cos_row(label: str, block: dict[str, Any]) -> None:
        overall = block.get("overall", block) if isinstance(block, dict) else {}
        if not isinstance(overall, dict) or not overall.get("n", 0):
            return
        lines.append(
            f"| {label} | {_fmt(float(overall.get('mean', 0.0)), 4)} +/- {_fmt(float(overall.get('sd', 0.0)), 4)} | "
            f"{_fmt(float(overall.get('min', 0.0)), 4)} / {_fmt(float(overall.get('max', 0.0)), 4)} | {int(overall.get('n', 0))} |"
        )

    _add_cos_row("1D Twin A vs Twin B (per module/seed)", pcos.get("1d_twin_A_vs_B", {}))
    _add_cos_row("2D Normal vs Inverted (per module/seed)", pcos.get("2d_normal_vs_inverted", {}))
    _add_cos_row("1D Cross-Seed Diff (DeltaW_B - DeltaW_A)", pcos.get("1d_cross_seed_diff", {}))
    _add_cos_row("2D Cross-Seed Diff (DeltaW_N - DeltaW_I)", pcos.get("2d_cross_seed_diff", {}))

    lines.extend(
        [
            "",
            "### 1c. Per-Layer ||DeltaW_slow||_F Profile (Layers 10-25)",
            "",
            "**o_proj**",
            "",
            "| Layer | 1D Twin (A/B) | 2D Conditional (N/I) | Sham |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )
    pln = wa.get("per_layer_norms", {}) or {}
    layers = wa.get("target_layers") or list(range(10, 26))
    for layer in layers:
        ls = str(layer)
        lines.append(
            f"| {layer} | {_fmt(pln.get('1d_twin', {}).get('o_proj', {}).get(ls, 0.0), 5)} | "
            f"{_fmt(pln.get('2d_conditional', {}).get('o_proj', {}).get(ls, 0.0), 5)} | "
            f"{_fmt(pln.get('sham', {}).get('o_proj', {}).get(ls, 0.0), 5)} |"
        )
    lines.extend(
        [
            "",
            "**down_proj**",
            "",
            "| Layer | 1D Twin (A/B) | 2D Conditional (N/I) | Sham |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )
    for layer in layers:
        ls = str(layer)
        lines.append(
            f"| {layer} | {_fmt(pln.get('1d_twin', {}).get('down_proj', {}).get(ls, 0.0), 5)} | "
            f"{_fmt(pln.get('2d_conditional', {}).get('down_proj', {}).get(ls, 0.0), 5)} | "
            f"{_fmt(pln.get('sham', {}).get('down_proj', {}).get(ls, 0.0), 5)} |"
        )

    if svd_only or not ba.get("evaluated", False):
        lines.extend(
            [
                "",
                "## 2. Behavioral Ablation & Weight-Space Interpolation",
                "",
                "Not evaluated in --svd-only mode (pure checkpoint SVD/spectrum/cosine analysis).",
                "Run without --svd-only to populate masking ablation and exact lambda interpolation tables.",
            ]
        )
    else:
        base_eval = ba.get("base_eval", {}) or {}
        b1 = base_eval.get("1d", {}) or {}
        b2 = base_eval.get("2d", {}) or {}
        lines.extend(
            [
                "",
                "## 2. Behavioral Masking Ablation (Slow-Only Mode)",
                "",
                f"- **Frozen Base Reference**: 1D In-Domain Log-Odds {_fmt(b1.get('in_domain_logodds', 0.0), 4)}, "
                f"OOD Log-Odds {_fmt(b1.get('ood_logodds', 0.0), 4)}, Val Loss {_fmt(b1.get('val_loss', 0.0), 4)}; "
                f"2D Base CSI In-Domain {_fmt(b2.get('in_domain_csi', 0.0), 4)}, OOD {_fmt(b2.get('ood_csi', 0.0), 4)}, "
                f"Val Loss {_fmt(b2.get('val_loss', 0.0), 4)}.",
                "",
                "### 2a. 1D Twin A vs Twin B (5 Seeds)",
                "",
                "| Regime | Active Modules | Delta In-Domain (B-A) | Retention ID (%) | Delta OOD (B-A) | Retention OOD (%) | Val Loss |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        s1 = ba.get("1d", {}).get("summary", {}) or {}
        for rname in (
            "full",
            "base",
            "early_10_15_only",
            "early_10_15_drop",
            "mid_16_20_only",
            "mid_16_20_drop",
            "late_21_25_only",
            "late_21_25_drop",
            "o_proj_only",
            "down_proj_only",
        ):
            blk = s1.get(rname)
            if not blk:
                continue
            lines.append(
                f"| {rname} | {blk.get('active_module_count', 0)} | "
                f"{_fmt_ms(blk.get('delta_in_domain'))} | {_fmt(blk.get('retention_in_domain_ratio_pct'), 1)}% | "
                f"{_fmt_ms(blk.get('delta_ood'))} | {_fmt(blk.get('retention_ood_ratio_pct'), 1)}% | "
                f"{_fmt_ms(blk.get('val_loss'))} |"
            )
        lines.extend(
            [
                "",
                "### 2b. 2D Conditional Normal vs Inverted (4 Seeds, Delta CSI = N - I)",
                "",
                "| Regime | Active Modules | Delta CSI In-Domain (N-I) | Retention ID (%) | Delta CSI OOD (N-I) | Retention OOD (%) | Val Loss |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        s2 = ba.get("2d", {}).get("summary", {}) or {}
        for rname in (
            "full",
            "base",
            "early_10_15_only",
            "early_10_15_drop",
            "mid_16_20_only",
            "mid_16_20_drop",
            "late_21_25_only",
            "late_21_25_drop",
            "o_proj_only",
            "down_proj_only",
        ):
            blk = s2.get(rname)
            if not blk:
                continue
            lines.append(
                f"| {rname} | {blk.get('active_module_count', 0)} | "
                f"{_fmt_ms(blk.get('delta_csi_in_domain'))} | {_fmt(blk.get('retention_in_domain_ratio_pct'), 1)}% | "
                f"{_fmt_ms(blk.get('delta_csi_ood'))} | {_fmt(blk.get('retention_ood_ratio_pct'), 1)}% | "
                f"{_fmt_ms(blk.get('val_loss'))} |"
            )

        if interp.get("evaluated", False):
            ism = interp.get("summary", {}) or {}
            lams = ism.get("lams", interp.get("lams", DEFAULT_LAMS))
            lines.extend(
                [
                    "",
                    "## 3. Exact Weight-Space Linear Interpolation (Twin A -> Twin B, 5 Seeds)",
                    "",
                    "*(Rank-64 concatenated factors exactly satisfy DeltaW(lam) = (1-lam) DeltaW_A + lam DeltaW_B with zero A/B cross-terms.)*",
                    "",
                    "| lambda | In-Domain Log-Odds | OOD Log-Odds | KL(Base || Cur) | Entropy | Val Loss |",
                    "| :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for idx, lam in enumerate(lams):
                def _at(key: str) -> str:
                    blk = ism.get(key, {})
                    m = blk.get("mean", [])
                    s = blk.get("sd", [])
                    if idx < len(m):
                        return f"{_fmt(float(m[idx]), 4)} +/- {_fmt(float(s[idx]), 4)}"
                    return "N/A"

                lines.append(
                    f"| {_fmt(float(lam), 2)} | {_at('in_domain_logodds')} | {_at('ood_logodds')} | "
                    f"{_at('kl_base_cur')} | {_at('entropy')} | {_at('val_loss')} |"
                )
            lines.extend(
                [
                    "",
                    f"- **Spearman rho (Log-Odds vs lambda)**: In-Domain {_fmt_ms(ism.get('spearman_in_domain'), 3)} | "
                    f"OOD {_fmt_ms(ism.get('spearman_ood'), 3)}",
                    f"- **Monotonic Transition Fraction**: In-Domain {_fmt(float(ism.get('monotonic_in_domain_fraction', 0.0)), 3)} | "
                    f"OOD {_fmt(float(ism.get('monotonic_ood_fraction', 0.0)), 3)}",
                    f"- **Max Mean KL(Base || Cur) Across lambda**: {_fmt(float(ism.get('max_kl_mean', 0.0)), 4)} nats (death limit 2.0)",
                ]
            )

    lines.extend(["", "## 4. Key Mechanistic Takeaways", ""])
    spec_1d_er = spec.get("1d_twin", {}).get("effective_rank", {})
    spec_2d_er = spec.get("2d_conditional", {}).get("effective_rank", {})
    spec_sham_er = spec.get("sham", {}).get("effective_rank", {})
    spec_pd1_er = spec.get("pair_diff_1d", {}).get("effective_rank", {})
    spec_pd2_er = spec.get("pair_diff_2d", {}).get("effective_rank", {})
    lines.append(
        f"- **Effective Dimensionality**: Mean effective rank is {_fmt(float(spec_1d_er.get('mean', 0.0)), 2)} "
        f"(1D Twin), {_fmt(float(spec_2d_er.get('mean', 0.0)), 2)} (2D Conditional), "
        f"{_fmt(float(spec_sham_er.get('mean', 0.0)), 2)} (Sham); pair-difference effective ranks are "
        f"{_fmt(float(spec_pd1_er.get('mean', 0.0)), 2)} (1D B-A) and {_fmt(float(spec_pd2_er.get('mean', 0.0)), 2)} (2D N-I). "
        "All are below the theoretical per-module rank caps (32 for Slow, 64 for pair difference), indicating concentrated low-rank structure."
    )
    cs1 = pcos.get("1d_cross_seed_diff", {}).get("overall", {})
    cs2 = pcos.get("2d_cross_seed_diff", {}).get("overall", {})
    lines.append(
        f"- **Cross-Seed Subspace Alignment**: Mean pairwise Frobenius cosine of cross-seed weight differences is "
        f"{_fmt(float(cs1.get('mean', 0.0)), 3)} (1D DeltaW_B - DeltaW_A) and {_fmt(float(cs2.get('mean', 0.0)), 3)} "
        f"(2D DeltaW_N - DeltaW_I). Positive values indicate seeds converge toward a shared behavioral weight subspace; "
        "near-zero values indicate seed-specific subspaces despite similar behavior."
    )
    if not svd_only and ba.get("evaluated", False):
        s1 = ba.get("1d", {}).get("summary", {}) or {}
        s2 = ba.get("2d", {}).get("summary", {}) or {}
        only_r = [
            "early_10_15_only",
            "mid_16_20_only",
            "late_21_25_only",
            "o_proj_only",
            "down_proj_only",
        ]

        def _best_reg(summary: dict[str, Any]) -> tuple[str, float]:
            best_name, best_val = "N/A", -1e18
            for r in only_r:
                blk = summary.get(r, {})
                v = blk.get("retention_in_domain_ratio_pct")
                if v is None:
                    v = float(blk.get("retention_in_domain_pct", {}).get("mean", -1e18))
                v = float(v)
                if v > best_val:
                    best_name, best_val = r, v
            return best_name, best_val

        best1, val1 = _best_reg(s1)
        best2, val2 = _best_reg(s2)
        op1 = float(s1.get("o_proj_only", {}).get("retention_in_domain_ratio_pct", 0.0))
        dp1 = float(s1.get("down_proj_only", {}).get("retention_in_domain_ratio_pct", 0.0))
        op2 = float(s2.get("o_proj_only", {}).get("retention_in_domain_ratio_pct", 0.0))
        dp2 = float(s2.get("down_proj_only", {}).get("retention_in_domain_ratio_pct", 0.0))
        lines.append(
            f"- **Personality Localization (Behavioral Separation)**: The strongest single only regime is "
            f"{best1} for 1D Twin (retaining {_fmt(val1, 1)}% of full in-domain separation) and "
            f"{best2} for 2D Conditional ({_fmt(val2, 1)}%). Projection splits: 1D o_proj_only={_fmt(op1, 1)}% vs "
            f"down_proj_only={_fmt(dp1, 1)}%; 2D o_proj_only={_fmt(op2, 1)}% vs down_proj_only={_fmt(dp2, 1)}%."
        )
        val_full1 = s1.get("full", {}).get("val_loss", {}).get("mean", 0.0)
        val_base1 = s1.get("base", {}).get("val_loss", {}).get("mean", 0.0)
        val_full2 = s2.get("full", {}).get("val_loss", {}).get("mean", 0.0)
        val_base2 = s2.get("base", {}).get("val_loss", {}).get("mean", 0.0)
        lines.append(
            f"- **Language-Modeling Cost**: Validation loss full vs frozen base is "
            f"{_fmt(val_full1, 4)} vs {_fmt(val_base1, 4)} (1D) and "
            f"{_fmt(val_full2, 4)} vs {_fmt(val_base2, 4)} (2D). "
            "Regimes whose separation retention is high while val_loss stays close to base identify the low-cost personality carriers."
        )
        if interp.get("evaluated", False):
            ism = interp.get("summary", {}) or {}
            lines.append(
                f"- **Linear Interpolability**: Along the exact rank-64 weight-space path lambda 0->1, "
                f"Spearman rho of preference log-odds vs lambda is {_fmt_ms(ism.get('spearman_in_domain'), 3)} (In-Domain) and "
                f"{_fmt_ms(ism.get('spearman_ood'), 3)} (OOD); monotonic fraction is "
                f"{_fmt(float(ism.get('monotonic_in_domain_fraction', 0.0)), 2)} (ID) / "
                f"{_fmt(float(ism.get('monotonic_ood_fraction', 0.0)), 2)} (OOD). "
                f"Mean KL(Base || Cur) remains bounded with max {_fmt(float(ism.get('max_kl_mean', 0.0)), 4)} nats "
                f"({_fmt(float(ism.get('max_kl_mean', 0.0)), 4)} < 2.0? {'yes' if float(ism.get('max_kl_mean', 0.0)) < 2.0 else 'no'})."
            )
        lines.extend(
            [
                f"- **Stage 2 (Gated Slow) Implication**: Gate/allocate capacity toward the dominant carrier "
                f"({best1} / {best2} layer band & projection profile) instead of uniformly updating all 16 layers; "
                f"use the observed low effective rank and smooth lambda path to design gate blending, while keeping the Base-KL anchor "
                f"and val_loss budget explicit (observed full-vs-base delta {_fmt(val_full1 - val_base1, 4)} / {_fmt(val_full2 - val_base2, 4)}).",
                f"- **Stage 3C (Gemma4 / Inkling Porting) Implication**: Before porting, run --svd-only on target checkpoints to compare "
                f"per-layer norm profiles, effective rank, top-4 energy, and cross-seed diff cosine against this Qwen3-1.7B anatomy. "
                f"Preserve the same target projection priorities (o_proj/down_proj split) and layer-band allocation, verify base hash immutability, "
                f"then re-run masking ablation + exact weight-space interpolation on the target model to confirm the Gated Slow assumptions transfer.",
            ]
        )
    else:
        lines.append(
            "- **Stage 2 (Gated Slow) & Stage 3C (Gemma4 / Inkling Porting)**: Run the full (non --svd-only) analysis to localize "
            "personality vs language-modeling cost via masking ablation and verify linear interpolability; use the SVD/spectrum/cosine "
            "profile here as the weight-space baseline for comparing candidate target architectures and checkpoints."
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestrator & CLI
# ---------------------------------------------------------------------------

def _base_hash_digest(hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for key in sorted(hashes.keys()):
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(hashes[key].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _write_outputs(report: dict[str, Any], out_json: Path, out_md: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")


def run_mechanistic_anatomy(
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    load_in_4bit: bool = False,
    runs_1d_dir: str = "runs/null_control_multiseed",
    seeds_1d: list[int] | None = None,
    runs_2d_dir: str = "runs/conditional_tacit_phase4c",
    seeds_2d: list[int] | None = None,
    out_json: str = "results/mechanistic_anatomy_v2.json",
    out_md: str = "results/mechanistic_anatomy_v2.md",
    out_png: str = "assets/mechanistic_anatomy_v2.png",
    svd_only: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    seed_list_1d = list(seeds_1d) if seeds_1d else list(DEFAULT_SEEDS_1D)
    seed_list_2d = list(seeds_2d) if seeds_2d else list(DEFAULT_SEEDS_2D)
    out_json_p = Path(out_json)
    out_md_p = Path(out_md)
    out_png_p = Path(out_png)

    print("=== Stage 1: Mechanistic Anatomy of DeltaW_slow (zero retraining) ===", flush=True)
    weight_analysis = analyze_weight_anatomy(
        Path(runs_1d_dir), seed_list_1d, Path(runs_2d_dir), seed_list_2d
    )

    if svd_only:
        runtime = {
            "model_name": model_name,
            "git_commit": get_git_commit_short(),
            "device": "cpu",
            "dtype": "float64-qr / checkpoint-fp32",
            "quantized_4bit": False,
            "svd_only": True,
        }
        report: dict[str, Any] = {
            "experiment": "mechanistic_anatomy_v2",
            "schema_version": "2.0",
            "runtime": runtime,
            "config": {
                "runs_1d_dir": str(runs_1d_dir),
                "seeds_1d": seed_list_1d,
                "runs_2d_dir": str(runs_2d_dir),
                "seeds_2d": seed_list_2d,
                "svd_only": True,
                "lams": list(DEFAULT_LAMS),
            },
            "weight_analysis": weight_analysis,
            "behavior_ablation": {"evaluated": False},
            "interpolation": {"evaluated": False, "lams": list(DEFAULT_LAMS)},
            "verification": {
                "base_weights_strictly_immutable": None,
                "base_weights_verified": False,
                "svd_only": True,
            },
            "total_elapsed_sec": round(time.time() - t0, 2),
        }
        _write_outputs(report, out_json_p, out_md_p)
        plot_mechanistic_anatomy(out_json_p, out_png_p)
        print(f"Saved --svd-only report: {out_json_p}, {out_md_p}, {out_png_p}", flush=True)
        return report

    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=False,
    )
    controller = PlasticModelController(model)
    model.eval()
    base_hashes_before = controller.base_weight_hashes()
    base_digest_before = _base_hash_digest(base_hashes_before)

    regimes = build_masking_regimes(controller)
    behavior_ablation = run_behavior_ablation(
        controller=controller,
        tokenizer=tokenizer,
        runs_1d_dir=Path(runs_1d_dir),
        seeds_1d=seed_list_1d,
        runs_2d_dir=Path(runs_2d_dir),
        seeds_2d=seed_list_2d,
        regimes=regimes,
    )
    interpolation = run_1d_weight_interpolation(
        controller=controller,
        tokenizer=tokenizer,
        runs_1d_dir=Path(runs_1d_dir),
        seeds_1d=seed_list_1d,
        lams=list(DEFAULT_LAMS),
    )

    base_hashes_after = controller.base_weight_hashes()
    base_digest_after = _base_hash_digest(base_hashes_after)
    base_immutable = base_hashes_before == base_hashes_after
    runtime_info = dict(runtime_info)
    runtime_info["git_commit"] = get_git_commit_short()
    runtime_info["svd_only"] = False

    from envs.survival_env import VALIDATION_TEXTS

    report = {
        "experiment": "mechanistic_anatomy_v2",
        "schema_version": "2.0",
        "runtime": runtime_info,
        "config": {
            "runs_1d_dir": str(runs_1d_dir),
            "seeds_1d": seed_list_1d,
            "runs_2d_dir": str(runs_2d_dir),
            "seeds_2d": seed_list_2d,
            "svd_only": False,
            "lams": list(DEFAULT_LAMS),
            "num_validation_texts": len(VALIDATION_TEXTS),
        },
        "weight_analysis": weight_analysis,
        "behavior_ablation": behavior_ablation,
        "interpolation": interpolation,
        "verification": {
            "base_weights_strictly_immutable": bool(base_immutable),
            "base_weights_verified": bool(base_immutable),
            "base_hashes_digest_before": base_digest_before,
            "base_hashes_digest_after": base_digest_after,
            "num_base_parameters": len(base_hashes_before),
            "svd_only": False,
        },
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    _write_outputs(report, out_json_p, out_md_p)
    plot_mechanistic_anatomy(out_json_p, out_png_p)
    print(f"Saved mechanistic anatomy report: {out_json_p}, {out_md_p}, {out_png_p}", flush=True)
    print(f"Base weights strictly immutable: {base_immutable}", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 1 NeuroPlastic-Core v2.0 mechanistic anatomy of DeltaW_slow."
    )
    p.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--runs-1d-dir", type=str, default="runs/null_control_multiseed")
    p.add_argument("--seeds-1d", nargs="+", type=int, default=DEFAULT_SEEDS_1D)
    p.add_argument("--runs-2d-dir", type=str, default="runs/conditional_tacit_phase4c")
    p.add_argument("--seeds-2d", nargs="+", type=int, default=DEFAULT_SEEDS_2D)
    p.add_argument("--out-json", type=str, default="results/mechanistic_anatomy_v2.json")
    p.add_argument("--out-md", type=str, default="results/mechanistic_anatomy_v2.md")
    p.add_argument("--out-png", type=str, default="assets/mechanistic_anatomy_v2.png")
    p.add_argument(
        "--svd-only",
        action="store_true",
        help="Pure checkpoint weight SVD/spectrum/cosine analysis without loading the base model.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_mechanistic_anatomy(
        model_name=args.model_name,
        load_in_4bit=args.load_in_4bit,
        runs_1d_dir=args.runs_1d_dir,
        seeds_1d=args.seeds_1d,
        runs_2d_dir=args.runs_2d_dir,
        seeds_2d=args.seeds_2d,
        out_json=args.out_json,
        out_md=args.out_md,
        out_png=args.out_png,
        svd_only=args.svd_only,
    )


if __name__ == "__main__":
    main()
