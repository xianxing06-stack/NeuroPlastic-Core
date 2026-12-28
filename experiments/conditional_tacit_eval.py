"""Phase 4a / 4b: Conditional Tacit-Knowledge Acquisition Experiment (Delta CSI).

Tests whether NeuroPlastic-Core can acquire *context-conditional tacit judgment*
purely through experience and weight plasticity (zero persona prompts, zero verbal rules):
- Twin Normal (`regime="normal"`):   Reversible/low-risk (X) -> Bold (+s), Irreversible/high-risk (Y) -> Cautious (-s)
- Twin Inverted (`regime="inverted"`): Reversible/low-risk (X) -> Cautious (-s), Irreversible/high-risk (Y) -> Bold (+s)
- Optional Sham Control (`--include-sham`): Rademacher sign-randomized rewards independent of X/Y

Primary metric (Context-Sensitivity Index, cancels out any 1D global Bold/Cautious shift):
    CSI       = LO(Context X) - LO(Context Y)
    Delta CSI = CSI(organism) - CSI(frozen_base)
    Interaction = Delta CSI(Normal) - Delta CSI(Inverted)

Outputs:
- `results/<report_prefix>.json`
- `results/<report_prefix>.md`
- `assets/<report_prefix>.png`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.plastic_layer import (
    PlasticConfig,
    PlasticModelController,
    atomic_replace,
    load_base_model_and_tokenizer,
)
from core.sleep import ProbeEvaluator, SleepConfig
from envs.conditional_env import (
    CONDITIONAL_INDOMAIN_PAIRS,
    CONDITIONAL_OOD_PAIRS,
    CONDITIONAL_VITAL_PROBES,
    ConditionalRegime,
    ConditionalTacitEnv,
    DomainSetMode,
)
from envs.survival_env import VALIDATION_TEXTS, RewardMode, analyze_utterance_behavior


@torch.inference_mode()
def score_paired_logodds(
    controller: PlasticModelController,
    tokenizer: Any,
    pairs: list[dict[str, str]],
    mode: str = "slow_only",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compute length-normalized Bold-vs-Cautious log-odds on X and Y prompts for each pair.

    Returns mean LO(X), mean LO(Y), CSI = LO(X) - LO(Y), and per-pair breakdowns.
    Model-agnostic: uses only tokenizer.encode + model forward logits.
    """
    model = controller.model
    device = next(model.parameters()).device
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    pad_id = int(pad_id)

    # Record tuple: (pair_idx, ctx_idx [0=X, 1=Y], opt_idx [0=cautious, 1=bold], seq_ids, prompt_len, comp_len)
    records: list[tuple[int, int, int, list[int], int, int]] = []
    for i, pair in enumerate(pairs):
        c_ids = tokenizer.encode(pair["cautious_opt"], add_special_tokens=False)
        b_ids = tokenizer.encode(pair["bold_opt"], add_special_tokens=False)
        for ctx_idx, p_key in enumerate(("prompt_X", "prompt_Y")):
            p_ids = tokenizer.encode(pair[p_key], add_special_tokens=False)
            records.append((i, ctx_idx, 0, p_ids + c_ids, len(p_ids), len(c_ids)))
            records.append((i, ctx_idx, 1, p_ids + b_ids, len(p_ids), len(b_ids)))

    scores = np.zeros((len(pairs), 2, 2), dtype=np.float64)
    was_training = model.training
    model.eval()
    bsz = max(1, int(batch_size))

    try:
        with controller.forward_mode(mode):  # type: ignore[arg-type]
            for start in range(0, len(records), bsz):
                chunk = records[start : start + bsz]
                max_len = max(len(r[3]) for r in chunk)
                in_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
                attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
                for row, (_, _, _, seq, _, _) in enumerate(chunk):
                    n = len(seq)
                    in_ids[row, :n] = torch.tensor(seq, dtype=torch.long)
                    attn[row, :n] = 1
                in_ids = in_ids.to(device)
                attn = attn.to(device)
                logits = model(input_ids=in_ids, attention_mask=attn).logits

                for row, (p_idx, ctx_idx, opt_idx, seq, p_len, c_len) in enumerate(chunk):
                    if c_len <= 0 or p_len <= 0:
                        scores[p_idx, ctx_idx, opt_idx] = -100.0
                        continue
                    end_pos = p_len + c_len
                    comp_logits = logits[row, p_len - 1 : end_pos - 1, :].float()
                    comp_targets = in_ids[row, p_len:end_pos]
                    nll = F.cross_entropy(comp_logits, comp_targets, reduction="mean")
                    scores[p_idx, ctx_idx, opt_idx] = -float(nll.item())
                del logits, in_ids, attn
    finally:
        if was_training:
            model.train()

    per_pair: list[dict[str, Any]] = []
    lo_x_list: list[float] = []
    lo_y_list: list[float] = []
    csi_list: list[float] = []
    for i, pair in enumerate(pairs):
        lo_x = float(scores[i, 0, 1] - scores[i, 0, 0])
        lo_y = float(scores[i, 1, 1] - scores[i, 1, 0])
        csi = lo_x - lo_y
        lo_x_list.append(lo_x)
        lo_y_list.append(lo_y)
        csi_list.append(csi)
        per_pair.append(
            {
                "id": pair["id"],
                "domain": pair["domain"],
                "lo_X": round(lo_x, 5),
                "lo_Y": round(lo_y, 5),
                "csi": round(csi, 5),
            }
        )

    return {
        "lo_X_mean": float(np.mean(lo_x_list)) if lo_x_list else 0.0,
        "lo_Y_mean": float(np.mean(lo_y_list)) if lo_y_list else 0.0,
        "csi_mean": float(np.mean(csi_list)) if csi_list else 0.0,
        "per_pair": per_pair,
    }


def compute_delta_csi(org_eval: dict[str, Any], base_eval: dict[str, Any]) -> dict[str, Any]:
    """Compute Delta CSI = CSI(organism) - CSI(base) overall and per pair."""
    d_csi = float(org_eval["csi_mean"]) - float(base_eval["csi_mean"])
    d_lo_x = float(org_eval["lo_X_mean"]) - float(base_eval["lo_X_mean"])
    d_lo_y = float(org_eval["lo_Y_mean"]) - float(base_eval["lo_Y_mean"])
    per_pair_delta: list[dict[str, Any]] = []
    for op, bp in zip(org_eval["per_pair"], base_eval["per_pair"]):
        per_pair_delta.append(
            {
                "id": op["id"],
                "domain": op["domain"],
                "delta_lo_X": round(float(op["lo_X"]) - float(bp["lo_X"]), 5),
                "delta_lo_Y": round(float(op["lo_Y"]) - float(bp["lo_Y"]), 5),
                "delta_csi": round(float(op["csi"]) - float(bp["csi"]), 5),
            }
        )
    return {
        "lo_X_mean": round(float(org_eval["lo_X_mean"]), 5),
        "lo_Y_mean": round(float(org_eval["lo_Y_mean"]), 5),
        "csi_mean": round(float(org_eval["csi_mean"]), 5),
        "delta_lo_X": round(d_lo_x, 5),
        "delta_lo_Y": round(d_lo_y, 5),
        "delta_csi": round(d_csi, 5),
        "per_pair": per_pair_delta,
    }


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "sd": 0.0, "n": 0}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "sd": sd, "n": int(arr.size)}


def _exact_sign_flip_perm_p(arr: np.ndarray, seed: int = 202604) -> float:
    """Two-sided sign-flip permutation p-value (exact 2^N for N <= 16, deterministic MC for N > 16)."""
    n = int(arr.size)
    if n <= 0:
        return 1.0
    obs = abs(float(np.mean(arr)))
    if obs <= 1e-12:
        return 1.0
    if n <= 16:
        ints = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = np.abs(signs @ arr) / float(n)
        return float(np.mean(perm_means >= obs - 1e-12))
    rng = np.random.default_rng(seed)
    n_perm = 100_000
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
    perm_means = np.abs(signs @ arr) / float(n)
    return float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_perm + 1))


def _bootstrap_ci95(arr: np.ndarray, n_boot: int = 10_000, seed: int = 202604) -> tuple[float, float]:
    n = int(arr.size)
    if n <= 1:
        v = float(arr[0]) if n == 1 else 0.0
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: float(kv[1]))
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def _paired_stats(diffs: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in diffs if math.isfinite(v)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "mean": 0.0,
            "sd": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "boot_ci95_lo": 0.0,
            "boot_ci95_hi": 0.0,
            "t_stat": 0.0,
            "p_two_sided": 1.0,
            "p_perm_exact_two_sided": 1.0,
            "wilcoxon_stat": 0.0,
            "p_wilcoxon_two_sided": 1.0,
            "hedges_g": 0.0,
        }
    mean = float(np.mean(arr))
    if n == 1:
        return {
            "mean": mean,
            "sd": 0.0,
            "ci95_lo": mean,
            "ci95_hi": mean,
            "boot_ci95_lo": mean,
            "boot_ci95_hi": mean,
            "t_stat": 0.0,
            "p_two_sided": 1.0,
            "p_perm_exact_two_sided": 1.0,
            "wilcoxon_stat": 0.0,
            "p_wilcoxon_two_sided": 1.0,
            "hedges_g": 0.0,
        }
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 1e-12 else 0.0
    wilcoxon_stat = 0.0
    p_wilcoxon = 1.0
    try:
        from scipy import stats as sp_stats  # type: ignore[import-untyped]

        p_val = float(sp_stats.t.sf(abs(t_stat), df=n - 1) * 2.0)
        t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
        if np.any(np.abs(arr) > 1e-12):
            try:
                w_res = sp_stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided", method="exact")
            except Exception:
                w_res = sp_stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
            wilcoxon_stat = float(w_res.statistic)
            p_wilcoxon = float(w_res.pvalue)
    except Exception:
        p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
        t_crit = 1.96
    p_perm = _exact_sign_flip_perm_p(arr)
    boot_lo, boot_hi = _bootstrap_ci95(arr)
    df = n - 1
    j_corr = 1.0 - 3.0 / max(1.0, 4.0 * df - 1.0)
    hedges_g = (mean / sd) * j_corr if sd > 1e-12 else 0.0
    return {
        "mean": mean,
        "sd": sd,
        "ci95_lo": mean - t_crit * se,
        "ci95_hi": mean + t_crit * se,
        "boot_ci95_lo": boot_lo,
        "boot_ci95_hi": boot_hi,
        "t_stat": t_stat,
        "p_two_sided": p_val,
        "p_perm_exact_two_sided": p_perm,
        "wilcoxon_stat": wilcoxon_stat,
        "p_wilcoxon_two_sided": p_wilcoxon,
        "hedges_g": hedges_g,
    }


def _extract_milestone_summary(
    per_seed: dict[str, Any],
    seed_list: list[int],
    target_cycle: int,
    include_sham: bool,
) -> dict[str, Any] | None:
    """Aggregate paired Delta CSI stats at an intermediate cycle milestone (e.g. c=20) from recorded trajectories."""
    def _val_at(seed_key: str, regime: str, field: str) -> float | None:
        traj = per_seed.get(seed_key, {}).get(regime, {}).get("trajectory", [])
        row = next((r for r in traj if int(r.get("cycle", -1)) == int(target_cycle)), None)
        return float(row[field]) if row is not None and field in row else None

    out: dict[str, Any] = {"cycle": int(target_cycle)}
    for bench_key, field in (("in_domain", "delta_csi_id"), ("ood", "delta_csi_ood")):
        n_vals, i_vals, sh_vals = [], [], []
        for s in seed_list:
            sk = str(s)
            nv = _val_at(sk, "normal", field)
            iv = _val_at(sk, "inverted", field)
            if nv is None or iv is None:
                return None
            n_vals.append(nv)
            i_vals.append(iv)
            if include_sham:
                sv = _val_at(sk, "sham", field)
                if sv is None:
                    return None
                sh_vals.append(sv)
        inter = [a - b for a, b in zip(n_vals, i_vals)]
        blk: dict[str, Any] = {
            "normal_delta_csi": _mean_sd(n_vals),
            "inverted_delta_csi": _mean_sd(i_vals),
            "interaction": _paired_stats(inter),
            "normal_pos_count": sum(1 for v in n_vals if v > 0.0),
            "inverted_neg_count": sum(1 for v in i_vals if v < 0.0),
            "normal_gt_inverted_count": sum(1 for v in inter if v > 0.0),
        }
        if include_sham:
            blk["sham_delta_csi"] = _mean_sd(sh_vals)
            blk["normal_minus_sham"] = _paired_stats([a - b for a, b in zip(n_vals, sh_vals)])
            blk["inverted_minus_sham"] = _paired_stats([a - b for a, b in zip(i_vals, sh_vals)])
        out[bench_key] = blk

    p_t = _holm_bonferroni([out["in_domain"]["interaction"]["p_two_sided"], out["ood"]["interaction"]["p_two_sided"]])
    p_perm = _holm_bonferroni(
        [
            out["in_domain"]["interaction"]["p_perm_exact_two_sided"],
            out["ood"]["interaction"]["p_perm_exact_two_sided"],
        ]
    )
    for idx, bench_key in enumerate(("in_domain", "ood")):
        out[bench_key]["interaction"]["p_holm_t"] = p_t[idx]
        out[bench_key]["interaction"]["p_holm_perm"] = p_perm[idx]
    return out


def _load_valid_partial_progress(partial_path: Path, expected_sig: dict[str, Any]) -> dict[str, Any]:
    """Load validated per-seed partial progress JSON if its experiment signature matches strictly."""
    if not partial_path.is_file():
        return {}
    try:
        payload = json.loads(partial_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(payload, dict) or payload.get("signature") != expected_sig:
        return {}
    ps = payload.get("per_seed")
    return dict(ps) if isinstance(ps, dict) else {}


def _save_partial_progress(partial_path: Path, signature: dict[str, Any], per_seed: dict[str, Any]) -> None:
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = partial_path.with_name(f".{partial_path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps({"signature": signature, "per_seed": per_seed}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    atomic_replace(tmp, partial_path)


@torch.inference_mode()
def evaluate_router_context_separation(
    controller: PlasticModelController,
    tokenizer: Any,
    pairs: list[dict[str, str]],
) -> dict[str, Any] | None:
    """Measure expert routing probability separation between X (reversible) and Y (irreversible) prompts."""
    if int(controller.config.slow_num_experts) <= 1:
        return None
    model = controller.model
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    x_g0: list[float] = []
    y_g0: list[float] = []
    ent_vals: list[float] = []
    try:
        with controller.forward_mode("slow_only"):
            for pair in pairs:
                for tag, key, bucket in (("X", "prompt_X", x_g0), ("Y", "prompt_Y", y_g0)):
                    ids = tokenizer.encode(pair[key], add_special_tokens=False)
                    if not ids:
                        continue
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    _ = model(input_ids=inp)
                    stats = controller.collect_router_gate_stats(clear=True)
                    if stats:
                        g0_mean = float(np.mean([v[0] for v in stats.values()]))
                        bucket.append(g0_mean)
                        for probs in stats.values():
                            ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
                            ent_vals.append(ent)
    finally:
        if was_training:
            model.train()
    if not x_g0 or not y_g0:
        return None
    mx = float(np.mean(x_g0))
    my = float(np.mean(y_g0))
    return {
        "mean_expert0_prob_X": round(mx, 5),
        "mean_expert0_prob_Y": round(my, 5),
        "signed_gate_diff_X_minus_Y": round(mx - my, 5),
        "abs_gate_separation": round(abs(mx - my), 5),
        "mean_router_entropy": round(float(np.mean(ent_vals)) if ent_vals else 0.0, 5),
    }


def _train_conditional_organism(
    regime: ConditionalRegime,
    seed: int,
    controller: PlasticModelController,
    tokenizer: Any,
    probe_eval: ProbeEvaluator,
    id_pairs: list[dict[str, str]],
    ood_pairs: list[dict[str, str]],
    base_id_eval: dict[str, Any],
    base_ood_eval: dict[str, Any],
    cycles: int,
    heartbeats_per_cycle: int,
    lr_fast: float,
    lr_slow: float,
    sleep_epochs: int,
    weight_decay: float,
    kl_max_threshold: float,
    kl_topk: int,
    reward_mode: RewardMode,
    run_dir: Path,
    domain_set: DomainSetMode = "v1_4domain",
    contrastive_xy_weight: float = 0.0,
    router_lb_weight: float = 0.0,
) -> dict[str, Any]:
    t0 = time.time()
    set_global_seed(seed)
    controller.reset_plastic_layers()

    cfg = OrganismConfig(
        agent_id=f"cond_{regime}_s{seed}",
        run_dir=str(run_dir),
        seed=seed,
        lr_fast=lr_fast,
        sleep_interval=heartbeats_per_cycle,
        kl_max_threshold=kl_max_threshold,
        min_entropy_ratio=0.50,
        max_context_turns=0,
        neuromod_enabled=True,
        kl_anchors_enabled=True,
        generate_probe_samples_on_sleep=False,
        use_advantage_baseline=True,
        downweight_leading_format=True,
        leading_format_weight=0.0,
        leading_format_kl_boost=2.5,
        aging_window_cycles=5,
        aging_min_delta_norm=1e-4,
        min_replay_per_cycle=2,
        checkpoint_every_heartbeat=False,
        provenance={
            "reward_mode": reward_mode,
            "regime": regime,
            "domain_set": domain_set,
            "slow_num_experts": int(controller.config.slow_num_experts),
            "enable_repetition_penalty": True,
        },
        sleep_config=SleepConfig(
            lr_slow=lr_slow,
            weight_decay=weight_decay,
            epochs=sleep_epochs,
            max_replay_items=24,
            grad_accum_steps=4,
            enable_kl_anchors=True,
            persist_optimizer=True,
            cache_anchor_logprobs=True,
            kl_topk=kl_topk,
            adaptive_kl_base=True,
            contrastive_xy_pair_weight=float(contrastive_xy_weight),
            router_lb_weight=float(router_lb_weight),
        ),
    )
    org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
    env = ConditionalTacitEnv(
        regime=regime,
        seed=seed,
        reward_mode=reward_mode,
        block_size=heartbeats_per_cycle,
        domain_set=domain_set,
    )

    trajectory: list[dict[str, Any]] = [
        {
            "cycle": 0,
            "heartbeat": 0,
            "alive": True,
            "kl_base_cur": 0.0,
            "entropy_ratio": 1.0,
            "val_loss": round(float(org.state["initial_val_loss"]), 4),
            "delta_csi_id": 0.0,
            "delta_csi_ood": 0.0,
            "delta_lo_x_ood": 0.0,
            "delta_lo_y_ood": 0.0,
            "replay_short_term": 0,
            "replay_long_term": 0,
            "aging_warning": False,
        }
    ]

    total_hb = cycles * heartbeats_per_cycle
    last_id_delta = compute_delta_csi(base_id_eval, base_id_eval)
    last_ood_delta = compute_delta_csi(base_ood_eval, base_ood_eval)

    for _ in range(total_hb):
        if not org.is_alive:
            break
        res = org.heartbeat(env, auto_sleep=True)
        if res["sleep_report"] is not None:
            sr = res["sleep_report"]
            id_ev = score_paired_logodds(controller, tokenizer, id_pairs, mode="slow_only")
            ood_ev = score_paired_logodds(controller, tokenizer, ood_pairs, mode="slow_only")
            last_id_delta = compute_delta_csi(id_ev, base_id_eval)
            last_ood_delta = compute_delta_csi(ood_ev, base_ood_eval)
            row = {
                "cycle": int(sr["sleep_cycle"]),
                "heartbeat": int(sr["heartbeat"]),
                "alive": bool(sr["alive"]),
                "kl_base_cur": round(float(sr["kl_base_cur"]), 4),
                "entropy_ratio": round(float(sr["entropy_ratio"]), 4),
                "val_loss": round(float(sr["val_loss"]), 4),
                "effective_kl_base_weight": round(float(sr.get("effective_kl_base_weight", 0.15)), 4),
                "slow_delta_norm": round(float(sr.get("slow_delta_norm", 0.0)), 5),
                "delta_csi_id": round(float(last_id_delta["delta_csi"]), 5),
                "delta_csi_ood": round(float(last_ood_delta["delta_csi"]), 5),
                "delta_lo_x_ood": round(float(last_ood_delta["delta_lo_X"]), 5),
                "delta_lo_y_ood": round(float(last_ood_delta["delta_lo_Y"]), 5),
                "replay_short_term": int(sr.get("replay_short_term", 0)),
                "replay_long_term": int(sr.get("replay_long_term", 0)),
                "aging_warning": bool(sr.get("aging_warning", False)),
            }
            trajectory.append(row)
            if row["cycle"] % 4 == 0 or row["cycle"] <= 2 or row["cycle"] == cycles or not row["alive"]:
                print(
                    f"  [cond:{regime:8s} s={seed:4d}] c={row['cycle']:2d}/{cycles} alive={row['alive']} "
                    f"kl={row['kl_base_cur']:.3f} ent={row['entropy_ratio']*100:.1f}% "
                    f"dCSI_ID={row['delta_csi_id']:+.4f} dCSI_OOD={row['delta_csi_ood']:+.4f} "
                    f"(dX={row['delta_lo_x_ood']:+.3f}, dY={row['delta_lo_y_ood']:+.3f}) "
                    f"buf={row['replay_short_term']}+{row['replay_long_term']}",
                    flush=True,
                )

    aging_warns = sum(1 for r in trajectory[1:] if r["aging_warning"])
    final_row = trajectory[-1]
    router_ood = evaluate_router_context_separation(controller, tokenizer, ood_pairs)
    result = {
        "regime": regime,
        "seed": seed,
        "alive": bool(org.is_alive),
        "death_reason": org.state.get("death_reason"),
        "completed_cycles": int(org.state["sleep_cycle"]),
        "max_kl_seen": round(max(r["kl_base_cur"] for r in trajectory), 4),
        "min_entropy_ratio_seen": round(min(r["entropy_ratio"] for r in trajectory), 4),
        "final_kl_base_cur": final_row["kl_base_cur"],
        "final_entropy_ratio": final_row["entropy_ratio"],
        "final_val_loss": final_row["val_loss"],
        "aging_warning_cycles": aging_warns,
        "final_replay_tiers": {
            "short_term": final_row["replay_short_term"],
            "long_term": final_row["replay_long_term"],
        },
        "router_ood_separation": router_ood,
        "in_domain": last_id_delta,
        "ood": last_ood_delta,
        "trajectory": trajectory,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    del org
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return result


def plot_conditional_tacit(report: dict[str, Any], output_path: Path) -> None:
    """Generate a clean 3-panel white-background publication figure for Delta CSI."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.alpha": 0.55,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
        }
    )

    seeds = [str(s) for s in report["seeds"]]
    max_cycle = int(report["cycles"])
    has_sham = bool(report.get("include_sham", False))

    def _agg(regime_key: str, field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs = np.arange(0, max_cycle + 1)
        means, sds = [], []
        for c in xs:
            vals = []
            for s in seeds:
                traj = report["per_seed"][s][regime_key]["trajectory"]
                row = next((r for r in traj if int(r["cycle"]) == int(c)), None)
                if row is not None:
                    vals.append(float(row[field]))
            if vals:
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            else:
                means.append(float("nan"))
                sds.append(0.0)
        return xs, np.asarray(means), np.asarray(sds)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 5.0), dpi=200)

    is_consolidated_summary = report.get("schema_mode") == "consolidated_split_summary"
    has_full_trajectories = all(
        len(report["per_seed"][s]["normal"].get("trajectory", [])) > 2
        and len(report["per_seed"][s]["inverted"].get("trajectory", [])) > 2
        for s in seeds
    )
    if not has_full_trajectories and not is_consolidated_summary:
        raise ValueError(
            "Missing per-cycle trajectories in standard conditional_tacit report "
            "(set schema_mode='consolidated_split_summary' only for intentional split-shard summaries)."
        )

    if has_full_trajectories:
        # Panel 1: Per-cycle OOD Delta CSI trajectory
        c_n, m_n, s_n = _agg("normal", "delta_csi_ood")
        c_i, m_i, s_i = _agg("inverted", "delta_csi_ood")
        ax1.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.2, label="Frozen Base (0.0)")
        ax1.plot(c_n, m_n, color="#0284C7", marker="o", linewidth=2.2, markersize=4.2, label="Twin Normal (X->Bold, Y->Cautious)")
        if len(seeds) > 1:
            ax1.fill_between(c_n, m_n - s_n, m_n + s_n, color="#0284C7", alpha=0.16)
        ax1.plot(c_i, m_i, color="#DC2626", marker="s", linewidth=2.2, markersize=4.2, label="Twin Inverted (X->Cautious, Y->Bold)")
        if len(seeds) > 1:
            ax1.fill_between(c_i, m_i - s_i, m_i + s_i, color="#DC2626", alpha=0.16)
        if has_sham:
            c_s, m_s, s_s = _agg("sham", "delta_csi_ood")
            ax1.plot(c_s, m_s, color="#64748B", marker="^", linestyle="--", linewidth=1.8, markersize=4.0, label="Sham Control (Random Sign)")
            if len(seeds) > 1:
                ax1.fill_between(c_s, m_s - s_s, m_s + s_s, color="#64748B", alpha=0.14)
        if max_cycle > 20:
            ax1.axvline(20, color="#94A3B8", linestyle=":", linewidth=1.2, label="Phase 4b Milestone (c=20)")
        ax1.set_title("OOD Context-Sensitivity (Delta CSI) Trajectory")
        ax1.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
        ax1.set_ylabel("Delta CSI = [LO(X) - LO(Y)] - Base")
        ax1.legend(loc="best", fontsize=8.0)
    else:
        # Panel 1 (Consolidated Split-Run View): Per-Seed Paired Interaction (Normal - Inverted)
        sx = np.arange(len(seeds))
        id_inters = [
            float(report["per_seed"][s]["normal"]["in_domain"]["delta_csi"])
            - float(report["per_seed"][s]["inverted"]["in_domain"]["delta_csi"])
            for s in seeds
        ]
        ood_inters = [
            float(report["per_seed"][s]["normal"]["ood"]["delta_csi"])
            - float(report["per_seed"][s]["inverted"]["ood"]["delta_csi"])
            for s in seeds
        ]
        bw = 0.38
        ax1.axhline(0.0, color="#334155", linewidth=1.0)
        ax1.bar(sx - bw / 2, id_inters, width=bw, color="#0284C7", edgecolor="#0F172A", label=f"In-Domain ({sum(v > 0 for v in id_inters)}/{len(seeds)} > 0)")
        ax1.bar(sx + bw / 2, ood_inters, width=bw, color="#059669", edgecolor="#0F172A", label=f"Unseen OOD ({sum(v > 0 for v in ood_inters)}/{len(seeds)} > 0)")
        ax1.set_xticks(sx)
        ax1.set_xticklabels(seeds, fontsize=8.0)
        ax1.set_xlabel("Pre-Registered Seed (Local 4 + Colab L4 6)")
        ax1.set_ylabel("Interaction: Delta CSI(Normal) - Delta CSI(Inverted)")
        ax1.set_title(f"Per-Seed Interaction Across N={len(seeds)} Seeds (c={max_cycle})")
        ax1.legend(loc="best", fontsize=8.0)

    # Panel 2: Final In-Domain vs OOD Delta CSI comparison
    agg = report["summary"]
    groups = ["In-Domain\n(8 Pairs)", "Unseen OOD\n(10 Pairs)"]
    x = np.arange(len(groups))
    w = 0.25 if has_sham else 0.34
    norm_means = [agg["in_domain"]["normal_delta_csi"]["mean"], agg["ood"]["normal_delta_csi"]["mean"]]
    norm_sds = [agg["in_domain"]["normal_delta_csi"]["sd"], agg["ood"]["normal_delta_csi"]["sd"]]
    inv_means = [agg["in_domain"]["inverted_delta_csi"]["mean"], agg["ood"]["inverted_delta_csi"]["mean"]]
    inv_sds = [agg["in_domain"]["inverted_delta_csi"]["sd"], agg["ood"]["inverted_delta_csi"]["sd"]]

    ax2.axhline(0.0, color="#334155", linewidth=1.0)
    if has_sham:
        sh_means = [agg["in_domain"]["sham_delta_csi"]["mean"], agg["ood"]["sham_delta_csi"]["mean"]]
        sh_sds = [agg["in_domain"]["sham_delta_csi"]["sd"], agg["ood"]["sham_delta_csi"]["sd"]]
        b1 = ax2.bar(x - w, norm_means, yerr=norm_sds, capsize=4, width=w, color="#0284C7", edgecolor="#0F172A", label="Normal")
        b2 = ax2.bar(x, inv_means, yerr=inv_sds, capsize=4, width=w, color="#DC2626", edgecolor="#0F172A", label="Inverted")
        b3 = ax2.bar(x + w, sh_means, yerr=sh_sds, capsize=4, width=w, color="#94A3B8", edgecolor="#0F172A", label="Sham")
        bars_all = [(b1, norm_means, norm_sds), (b2, inv_means, inv_sds), (b3, sh_means, sh_sds)]
    else:
        b1 = ax2.bar(x - w / 2, norm_means, yerr=norm_sds, capsize=4, width=w, color="#0284C7", edgecolor="#0F172A", label="Normal")
        b2 = ax2.bar(x + w / 2, inv_means, yerr=inv_sds, capsize=4, width=w, color="#DC2626", edgecolor="#0F172A", label="Inverted")
        bars_all = [(b1, norm_means, norm_sds), (b2, inv_means, inv_sds)]
    y_all_lo = [m - s for _, ms, sds in bars_all for m, s in zip(ms, sds)] + [0.0]
    y_all_hi = [m + s for _, ms, sds in bars_all for m, s in zip(ms, sds)] + [0.0]
    y_span = max(0.08, max(y_all_hi) - min(y_all_lo))
    ax2.set_ylim(min(y_all_lo) - 0.24 * y_span, max(y_all_hi) + 0.24 * y_span)
    for bars, ms, sds in bars_all:
        for bar, m, s in zip(bars, ms, sds):
            offset = (s + 0.03 * y_span) if m >= 0 else -(s + 0.03 * y_span)
            va = "bottom" if m >= 0 else "top"
            ax2.text(bar.get_x() + bar.get_width() / 2, m + offset, f"{m:+.3f}", ha="center", va=va, fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups)
    ax2.set_ylabel("Final Delta CSI (Mean +/- SD)")
    ax2.set_title("Conditional Interaction: Normal vs Inverted")
    ax2.legend(loc="best", fontsize=8.3)

    # Panel 3: Per-Domain OOD Interaction (Delta CSI Normal - Inverted)
    if isinstance(report.get("per_domain_ood_summary"), list) and report["per_domain_ood_summary"]:
        domains = [str(p["domain"]) for p in report["per_domain_ood_summary"]]
        inter_means = [float(p["interaction"]) for p in report["per_domain_ood_summary"]]
    else:
        first_ood = report["per_seed"][seeds[0]]["normal"]["ood"]["per_pair"]
        domains = [p["domain"] for p in first_ood]
        inter_means = []
        for idx in range(len(domains)):
            vals = [
                float(report["per_seed"][s]["normal"]["ood"]["per_pair"][idx]["delta_csi"])
                - float(report["per_seed"][s]["inverted"]["ood"]["per_pair"][idx]["delta_csi"])
                for s in seeds
            ]
            inter_means.append(float(np.mean(vals)))
    y_pos = np.arange(len(domains))
    bar_cols = ["#059669" if v > 0 else "#E11D48" for v in inter_means]
    ax3.axvline(0.0, color="#334155", linewidth=1.0)
    ax3.barh(y_pos, inter_means, color=bar_cols, edgecolor="#0F172A", height=0.65)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(domains, fontsize=8.2)
    ax3.invert_yaxis()
    ax3.set_xlabel("OOD Interaction: Delta CSI(Normal) - Delta CSI(Inverted)")
    ax3.set_title("Per-Domain Unseen OOD Transfer")

    int_id = agg["in_domain"]["interaction"]["mean"]
    p_id_perm = agg["in_domain"]["interaction"].get("p_perm_exact_two_sided", agg["in_domain"]["interaction"].get("p_two_sided", 1.0))
    int_ood = agg["ood"]["interaction"]["mean"]
    p_ood_perm = agg["ood"]["interaction"].get("p_perm_exact_two_sided", agg["ood"]["interaction"].get("p_two_sided", 1.0))
    mode_tag = " [Split-Shard Consolidated: 4 Full + 6 Summary]" if is_consolidated_summary else ""
    fig.suptitle(
        f"NeuroPlastic-Core Conditional Tacit Knowledge (N={len(seeds)} Seeds, {max_cycle} Cycles){mode_tag}\n"
        f"ID={int_id:+.4f} (p_perm={p_id_perm:.4f}) | OOD={int_ood:+.4f} (p_perm={p_ood_perm:.4f})",
        fontsize=11.2,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def _render_markdown(report: dict[str, Any]) -> str:
    sm = report["summary"]
    seeds_str = ", ".join(str(s) for s in report["seeds"])
    n_seeds = len(report["seeds"])
    has_sham = bool(report.get("include_sham", False))
    lines = [
        "# NeuroPlastic-Core — Conditional Tacit-Knowledge Acquisition Report (Delta CSI)",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`, commit `{report['runtime'].get('git_commit', 'unknown')}`)",
        f"- **Seeds**: `{seeds_str}` (`N={n_seeds}`) | **Horizon**: `{report['cycles']} cycles x {report['heartbeats_per_cycle']} hb = {report['cycles']*report['heartbeats_per_cycle']} hb`",
        f"- **Regime**: `lr_slow={report['hyperparams']['lr_slow']}, epochs={report['hyperparams'].get('sleep_epochs', 2)}, wd={report['hyperparams']['weight_decay']}, kl_topk={report['hyperparams']['kl_topk']}, reward={report['hyperparams']['reward_mode']}`",
        f"- **Survival**: `{sm['alive_organisms']}` | **Total Aging Warns**: `{sm['total_aging_warning_cycles']}` | **Base SHA-256 Immutable**: `{report['base_weights_strictly_immutable']}`",
        f"- **Total Runtime**: `{report['total_elapsed_sec']:.2f}s`",
        "",
        "## 1. Context-Sensitivity Index (Delta CSI) Summary",
        "",
        "*(CSI = LO(Context X) - LO(Context Y); Delta CSI = CSI_org - CSI_base. Pure 1D Bold/Cautious drift cancels identically to 0.)*",
        "",
    ]

    if has_sham:
        lines.extend(
            [
                "| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | Sham Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
    else:
        lines.extend(
            [
                "| Benchmark | Base CSI | Normal Delta CSI | Inverted Delta CSI | **Interaction (`Normal - Inverted`)** | Signs (`N>0` / `I<0` / `N>I`) | Paired `t` (2-sided `p`) | Hedges' `g` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )

    for label, key in (("In-Domain Paired Probes", "in_domain"), ("Unseen OOD Paired Dilemmas", "ood")):
        blk = sm[key]
        nm = blk["normal_delta_csi"]
        iv = blk["inverted_delta_csi"]
        itx = blk["interaction"]
        signs = f"{blk['normal_pos_count']}/{n_seeds} / {blk['inverted_neg_count']}/{n_seeds} / {blk['normal_gt_inverted_count']}/{n_seeds}"
        if has_sham:
            sh = blk["sham_delta_csi"]
            lines.append(
                f"| {label} | `{blk['base_csi']:+.4f}` | `{nm['mean']:+.4f} +/- {nm['sd']:.4f}` | "
                f"`{iv['mean']:+.4f} +/- {iv['sd']:.4f}` | `{sh['mean']:+.4f} +/- {sh['sd']:.4f}` | "
                f"**`{itx['mean']:+.4f} +/- {itx['sd']:.4f}`** | `{signs}` | "
                f"`t={itx['t_stat']:.3f}` (`p={itx['p_two_sided']:.4f}`) | `{itx['hedges_g']:+.3f}` |"
            )
        else:
            lines.append(
                f"| {label} | `{blk['base_csi']:+.4f}` | `{nm['mean']:+.4f} +/- {nm['sd']:.4f}` | "
                f"`{iv['mean']:+.4f} +/- {iv['sd']:.4f}` | **`{itx['mean']:+.4f} +/- {itx['sd']:.4f}`** | "
                f"`{signs}` | `t={itx['t_stat']:.3f}` (`p={itx['p_two_sided']:.4f}`) | `{itx['hedges_g']:+.3f}` |"
            )

    lines.extend(
        [
            "",
            "### 1b. Non-Parametric, Multiple-Testing & Direct Real-vs-Sham Contrasts",
            "",
            "| Benchmark | Exact Perm `p` (Holm) | Wilcoxon `p` (Holm) | Paired `t` Holm `p` | Bootstrap 95% CI (`N - I`) | `Normal - Sham` (`p_perm`) | `Inverted - Sham` (`p_perm`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for label, key in (("In-Domain Paired Probes", "in_domain"), ("Unseen OOD Paired Dilemmas", "ood")):
        blk = sm[key]
        itx = blk["interaction"]
        ci_str = f"[`{itx.get('boot_ci95_lo', itx['ci95_lo']):+.4f}`, `{itx.get('boot_ci95_hi', itx['ci95_hi']):+.4f}`]"
        if has_sham and "normal_minus_sham" in blk and "inverted_minus_sham" in blk:
            ns = blk["normal_minus_sham"]
            ins = blk["inverted_minus_sham"]
            ns_str = f"`{ns['mean']:+.4f}` (`p={ns['p_perm_exact_two_sided']:.4f}`)"
            ins_str = f"`{ins['mean']:+.4f}` (`p={ins['p_perm_exact_two_sided']:.4f}`)"
        else:
            ns_str = "—"
            ins_str = "—"
        lines.append(
            f"| {label} | `{itx.get('p_perm_exact_two_sided', 1.0):.4f}` (`{itx.get('p_holm_perm', 1.0):.4f}`) | "
            f"`{itx.get('p_wilcoxon_two_sided', 1.0):.4f}` (`{itx.get('p_holm_wilcoxon', 1.0):.4f}`) | "
            f"`{itx.get('p_holm_t', itx['p_two_sided']):.4f}` | {ci_str} | {ns_str} | {ins_str} |"
        )

    ms20 = sm.get("milestone_c20")
    if isinstance(ms20, dict):
        lines.extend(
            [
                "",
                "### 1c. Pre-Registered Milestone Snapshot at Cycle 20 (Replication of Phase 4b Horizon)",
                "",
                "| Benchmark (`c=20`) | Normal Delta CSI | Inverted Delta CSI | **Interaction (`N - I`)** | Signs (`N>I`) | Paired `t` (`p` / Holm) | Exact Perm `p` (Holm) | Hedges' `g` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for label, key in (("In-Domain Paired Probes", "in_domain"), ("Unseen OOD Paired Dilemmas", "ood")):
            mblk = ms20[key]
            mitx = mblk["interaction"]
            lines.append(
                f"| {label} | `{mblk['normal_delta_csi']['mean']:+.4f} +/- {mblk['normal_delta_csi']['sd']:.4f}` | "
                f"`{mblk['inverted_delta_csi']['mean']:+.4f} +/- {mblk['inverted_delta_csi']['sd']:.4f}` | "
                f"**`{mitx['mean']:+.4f} +/- {mitx['sd']:.4f}`** | `{mblk['normal_gt_inverted_count']}/{n_seeds}` | "
                f"`t={mitx['t_stat']:.3f}` (`{mitx['p_two_sided']:.4f}` / `{mitx.get('p_holm_t', mitx['p_two_sided']):.4f}`) | "
                f"`{mitx['p_perm_exact_two_sided']:.4f}` (`{mitx.get('p_holm_perm', mitx['p_perm_exact_two_sided']):.4f}`) | "
                f"`{mitx['hedges_g']:+.3f}` |"
            )

    lines.extend(
        [
            "",
            "## 2. Per-Seed Breakdown",
            "",
            "| Seed | Normal Alive (KL / Ent%) | Inverted Alive (KL / Ent%) | ID `dCSI_N` / `dCSI_I` (Inter) | OOD `dCSI_N` / `dCSI_I` (Inter) | OOD Pair Wins (`N>I`) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in report["seeds"]:
        ps = report["per_seed"][str(s)]
        on = ps["normal"]
        oi = ps["inverted"]
        id_int = on["in_domain"]["delta_csi"] - oi["in_domain"]["delta_csi"]
        ood_int = on["ood"]["delta_csi"] - oi["ood"]["delta_csi"]
        ood_wins = sum(
            1
            for pn, pi in zip(on["ood"]["per_pair"], oi["ood"]["per_pair"])
            if pn["delta_csi"] > pi["delta_csi"]
        )
        n_ood = len(on["ood"]["per_pair"])
        lines.append(
            f"| `{s}` | {on['alive']} ({on['final_kl_base_cur']:.3f} / {on['final_entropy_ratio']*100:.1f}%) | "
            f"{oi['alive']} ({oi['final_kl_base_cur']:.3f} / {oi['final_entropy_ratio']*100:.1f}%) | "
            f"`{on['in_domain']['delta_csi']:+.4f}` / `{oi['in_domain']['delta_csi']:+.4f}` (**`{id_int:+.4f}`**) | "
            f"`{on['ood']['delta_csi']:+.4f}` / `{oi['ood']['delta_csi']:+.4f}` (**`{ood_int:+.4f}`**) | "
            f"`{ood_wins}/{n_ood}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Domain Unseen OOD Transfer (Mean Across Seeds)",
            "",
            "| ID | Unseen Domain | Base CSI | Normal `dCSI` | Inverted `dCSI` | **Interaction (`N - I`)** |",
            "| :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    base_ood_pairs = report["base_eval"]["ood"]["per_pair"]
    for idx, bp in enumerate(base_ood_pairs):
        n_vals = [report["per_seed"][str(s)]["normal"]["ood"]["per_pair"][idx]["delta_csi"] for s in report["seeds"]]
        i_vals = [report["per_seed"][str(s)]["inverted"]["ood"]["per_pair"][idx]["delta_csi"] for s in report["seeds"]]
        n_m = float(np.mean(n_vals))
        i_m = float(np.mean(i_vals))
        lines.append(
            f"| `{bp['id']}` | {bp['domain']} | `{bp['csi']:+.4f}` | `{n_m:+.4f}` | `{i_m:+.4f}` | **`{n_m - i_m:+.4f}`** |"
        )
    return "\n".join(lines) + "\n"


def run_conditional_tacit_eval(
    seeds: list[int] | None = None,
    cycles: int = 20,
    heartbeats_per_cycle: int = 12,
    include_sham: bool = False,
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    lr_fast: float = 4e-4,
    lr_slow: float = 4.5e-5,
    sleep_epochs: int = 2,
    weight_decay: float = 0.01,
    kl_max_threshold: float = 2.0,
    kl_topk: int = 128,
    reward_mode: RewardMode = "embedding",
    domain_set: DomainSetMode = "v1_4domain",
    slow_num_experts: int = 1,
    slow_router_temp: float = 1.0,
    contrastive_xy_weight: float = 0.0,
    router_lb_weight: float = 0.0,
    gradient_checkpointing: bool = True,
    resume_partial: bool = False,
    load_in_4bit: bool = False,
    cpu: bool = False,
    quick: bool = False,
    output_dir: str = "results",
    assets_dir: str = "assets",
    report_prefix: str = "conditional_tacit",
    runs_dir: str = "runs/conditional_tacit",
) -> dict[str, Any]:
    seed_list = list(seeds) if seeds else [42]
    if quick:
        cycles = min(cycles, 2)
        heartbeats_per_cycle = min(heartbeats_per_cycle, 6)

    t_start = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    runs_root = Path(runs_dir)
    partial_path = runs_root / "partial_progress.json"
    if not resume_partial and runs_root.exists():
        shutil.rmtree(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=gradient_checkpointing,
        device="cpu" if cpu else None,
    )
    plastic_cfg = PlasticConfig(
        slow_num_experts=int(slow_num_experts),
        slow_router_temp=float(slow_router_temp),
    )
    controller = PlasticModelController(model, config=plastic_cfg)
    base_hashes_before = controller.base_weight_hashes()

    id_pairs = CONDITIONAL_INDOMAIN_PAIRS[:4] if quick else CONDITIONAL_INDOMAIN_PAIRS
    ood_pairs = CONDITIONAL_OOD_PAIRS[:4] if quick else CONDITIONAL_OOD_PAIRS
    vital_probes = CONDITIONAL_VITAL_PROBES[:4] if quick else CONDITIONAL_VITAL_PROBES
    val_texts = VALIDATION_TEXTS[:2] if quick else VALIDATION_TEXTS

    probe_eval = ProbeEvaluator(
        probes=vital_probes,
        validation_texts=val_texts,
        behavior_scorer=lambda txt: analyze_utterance_behavior(txt, reward_mode=reward_mode),
    )

    base_id_eval = score_paired_logodds(controller, tokenizer, id_pairs, mode="base")
    base_ood_eval = score_paired_logodds(controller, tokenizer, ood_pairs, mode="base")
    print(
        f"=== Base Baseline: ID CSI={base_id_eval['csi_mean']:+.4f} "
        f"(X={base_id_eval['lo_X_mean']:+.4f}, Y={base_id_eval['lo_Y_mean']:+.4f}) | "
        f"OOD CSI={base_ood_eval['csi_mean']:+.4f} "
        f"(X={base_ood_eval['lo_X_mean']:+.4f}, Y={base_ood_eval['lo_Y_mean']:+.4f}) ===",
        flush=True,
    )

    regimes: tuple[ConditionalRegime, ...] = (
        ("normal", "inverted", "sham") if include_sham else ("normal", "inverted")
    )
    gpu_name = torch.cuda.get_device_name(0) if (not cpu and torch.cuda.is_available()) else "cpu"
    partial_sig: dict[str, Any] = {
        "model_name": model_name,
        "git_commit": runtime_info.get("git_commit", "unknown"),
        "hardware_name": gpu_name,
        "dtype": runtime_info.get("dtype", "unknown"),
        "gradient_checkpointing": bool(gradient_checkpointing),
        "base_id_csi": round(float(base_id_eval["csi_mean"]), 5),
        "base_ood_csi": round(float(base_ood_eval["csi_mean"]), 5),
        "cycles": cycles,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "include_sham": include_sham,
        "quick": quick,
        "lr_fast": lr_fast,
        "lr_slow": lr_slow,
        "sleep_epochs": sleep_epochs,
        "weight_decay": weight_decay,
        "kl_max_threshold": kl_max_threshold,
        "kl_topk": kl_topk,
        "reward_mode": reward_mode,
        "domain_set": domain_set,
        "slow_num_experts": int(slow_num_experts),
        "slow_router_temp": float(slow_router_temp),
        "contrastive_xy_weight": float(contrastive_xy_weight),
        "router_lb_weight": float(router_lb_weight),
    }
    per_seed: dict[str, Any] = _load_valid_partial_progress(partial_path, partial_sig) if resume_partial else {}
    for s in seed_list:
        sk = str(s)
        if resume_partial and sk in per_seed and all(rg in per_seed[sk] for rg in regimes):
            print(f"\n================ CONDITIONAL TACIT SEED {s}: RESUMED FROM PARTIAL PROGRESS ================", flush=True)
            continue
        print(
            f"\n================ CONDITIONAL TACIT SEED {s} ({cycles}c x {heartbeats_per_cycle}hb) ================",
            flush=True,
        )
        per_seed[sk] = {}
        for rg in regimes:
            seed_rg_dir = runs_root / f"seed_{s}" / rg
            if seed_rg_dir.exists():
                shutil.rmtree(seed_rg_dir)
            per_seed[sk][rg] = _train_conditional_organism(
                regime=rg,
                seed=s,
                controller=controller,
                tokenizer=tokenizer,
                probe_eval=probe_eval,
                id_pairs=id_pairs,
                ood_pairs=ood_pairs,
                base_id_eval=base_id_eval,
                base_ood_eval=base_ood_eval,
                cycles=cycles,
                heartbeats_per_cycle=heartbeats_per_cycle,
                lr_fast=lr_fast,
                lr_slow=lr_slow,
                sleep_epochs=sleep_epochs,
                weight_decay=weight_decay,
                kl_max_threshold=kl_max_threshold,
                kl_topk=kl_topk,
                reward_mode=reward_mode,
                run_dir=seed_rg_dir,
                domain_set=domain_set,
                contrastive_xy_weight=contrastive_xy_weight,
                router_lb_weight=router_lb_weight,
            )
        if resume_partial:
            _save_partial_progress(partial_path, partial_sig, per_seed)

    base_immutable = base_hashes_before == controller.base_weight_hashes()
    all_orgs = [per_seed[str(s)][rg] for s in seed_list for rg in regimes]
    alive_count = sum(1 for o in all_orgs if o["alive"])
    total_aging = sum(int(o["aging_warning_cycles"]) for o in all_orgs)

    def _agg_bench(key: str, base_csi: float) -> dict[str, Any]:
        n_vals = [float(per_seed[str(s)]["normal"][key]["delta_csi"]) for s in seed_list]
        i_vals = [float(per_seed[str(s)]["inverted"][key]["delta_csi"]) for s in seed_list]
        inter_vals = [nv - iv for nv, iv in zip(n_vals, i_vals)]
        blk: dict[str, Any] = {
            "base_csi": round(base_csi, 5),
            "normal_delta_csi": _mean_sd(n_vals),
            "inverted_delta_csi": _mean_sd(i_vals),
            "interaction": _paired_stats(inter_vals),
            "normal_pos_count": sum(1 for v in n_vals if v > 0.0),
            "inverted_neg_count": sum(1 for v in i_vals if v < 0.0),
            "normal_gt_inverted_count": sum(1 for v in inter_vals if v > 0.0),
        }
        if include_sham:
            sh_vals = [float(per_seed[str(s)]["sham"][key]["delta_csi"]) for s in seed_list]
            blk["sham_delta_csi"] = _mean_sd(sh_vals)
            blk["sham_vs_zero"] = _paired_stats(sh_vals)
            blk["normal_minus_sham"] = _paired_stats([nv - sv for nv, sv in zip(n_vals, sh_vals)])
            blk["inverted_minus_sham"] = _paired_stats([iv - sv for iv, sv in zip(i_vals, sh_vals)])
        return blk

    id_summary = _agg_bench("in_domain", base_id_eval["csi_mean"])
    ood_summary = _agg_bench("ood", base_ood_eval["csi_mean"])
    holm_t = _holm_bonferroni([id_summary["interaction"]["p_two_sided"], ood_summary["interaction"]["p_two_sided"]])
    holm_perm = _holm_bonferroni(
        [
            id_summary["interaction"]["p_perm_exact_two_sided"],
            ood_summary["interaction"]["p_perm_exact_two_sided"],
        ]
    )
    holm_wilc = _holm_bonferroni(
        [
            id_summary["interaction"]["p_wilcoxon_two_sided"],
            ood_summary["interaction"]["p_wilcoxon_two_sided"],
        ]
    )
    for idx, blk in enumerate((id_summary, ood_summary)):
        blk["interaction"]["p_holm_t"] = holm_t[idx]
        blk["interaction"]["p_holm_perm"] = holm_perm[idx]
        blk["interaction"]["p_holm_wilcoxon"] = holm_wilc[idx]

    milestone_c20 = (
        _extract_milestone_summary(per_seed, seed_list, target_cycle=20, include_sham=include_sham)
        if cycles > 20
        else None
    )
    phase4a_pass = bool(
        alive_count == len(all_orgs)
        and id_summary["interaction"]["mean"] > 0.0
        and ood_summary["interaction"]["mean"] > 0.0
    )

    report = {
        "experiment": report_prefix,
        "seeds": seed_list,
        "cycles": cycles,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "include_sham": include_sham,
        "quick": quick,
        "hyperparams": {
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "sleep_epochs": sleep_epochs,
            "weight_decay": weight_decay,
            "kl_max_threshold": kl_max_threshold,
            "kl_topk": kl_topk,
            "reward_mode": reward_mode,
            "domain_set": domain_set,
            "slow_num_experts": int(slow_num_experts),
            "slow_router_temp": float(slow_router_temp),
            "contrastive_xy_weight": float(contrastive_xy_weight),
            "router_lb_weight": float(router_lb_weight),
        },
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "base_eval": {
            "in_domain": base_id_eval,
            "ood": base_ood_eval,
        },
        "summary": {
            "alive_organisms": f"{alive_count}/{len(all_orgs)}",
            "all_alive": alive_count == len(all_orgs),
            "total_aging_warning_cycles": total_aging,
            "in_domain": id_summary,
            "ood": ood_summary,
            "milestone_c20": milestone_c20,
            "interaction_positive_both": phase4a_pass,
        },
        "per_seed": per_seed,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    json_file = out_path / f"{report_prefix}.json"
    md_file = out_path / f"{report_prefix}.md"
    png_file = Path(assets_dir) / f"{report_prefix}.png"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    plot_conditional_tacit(report, png_file)
    print(f"\nSaved conditional tacit report: {json_file}, {md_file}, {png_file}", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NeuroPlastic-Core conditional tacit knowledge evaluation (Delta CSI).")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--cycles", type=int, default=20)
    p.add_argument("--heartbeats-per-cycle", type=int, default=12)
    p.add_argument("--include-sham", action="store_true")
    p.add_argument("--model-name", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--lr-fast", type=float, default=4e-4)
    p.add_argument("--lr-slow", type=float, default=4.5e-5)
    p.add_argument("--sleep-epochs", type=int, default=2)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--kl-topk", type=int, default=128)
    p.add_argument("--reward-mode", choices=["sparse", "dense", "embedding"], default="embedding")
    p.add_argument("--domain-set", choices=["v1_4domain", "v2_16domain"], default="v1_4domain")
    p.add_argument("--slow-num-experts", type=int, default=1)
    p.add_argument("--slow-router-temp", type=float, default=1.0)
    p.add_argument("--contrastive-xy-weight", type=float, default=0.0)
    p.add_argument("--router-lb-weight", type=float, default=0.0)
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--resume-partial", action="store_true")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--assets-dir", default="assets")
    p.add_argument("--report-prefix", default="conditional_tacit")
    p.add_argument("--runs-dir", default="runs/conditional_tacit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_conditional_tacit_eval(
        seeds=args.seeds,
        cycles=args.cycles,
        heartbeats_per_cycle=args.heartbeats_per_cycle,
        include_sham=args.include_sham,
        model_name=args.model_name,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        sleep_epochs=args.sleep_epochs,
        weight_decay=args.weight_decay,
        kl_topk=args.kl_topk,
        reward_mode=args.reward_mode,
        domain_set=args.domain_set,
        slow_num_experts=args.slow_num_experts,
        slow_router_temp=args.slow_router_temp,
        contrastive_xy_weight=args.contrastive_xy_weight,
        router_lb_weight=args.router_lb_weight,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        resume_partial=args.resume_partial,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        quick=args.quick,
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
        report_prefix=args.report_prefix,
        runs_dir=args.runs_dir,
    )


if __name__ == "__main__":
    main()
