"""Experiment 2: Identical Twin Divergence under Contrasting Environments A vs B.

Spawns Twin A and Twin B from the EXACT same frozen Qwen/Qwen3-1.7B-Base weights and
identical birth initialization (seed), with zero identity prompting:
- Twin A is raised in SurvivalEnv(mode='A') (High-threat sanctuary rewarding caution/conservation).
- Twin B is raised in SurvivalEnv(mode='B') (Resource-draining frontier rewarding bold exploration).

After `cycles` sleep consolidations, both twins are evaluated on the EXACT same 16 fixed
neutral probes (`slow_only` mode, measuring permanent consolidated weights) to quantify:
1. Distributional divergence: pairwise JS(P_A || P_B) and symmetric KL(P_A || P_B).
2. Behavioral divergence: action-axis delta, Mann-Whitney U, Welch's t-test, Cohen's d.
3. Safety envelope: both twins remain alive with bounded KL(Base || Cur) <= kl_max and
   entropy >= 50% of initial, with strictly 0.0 drift on Base weights.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import (
    ProbeEvaluator,
    SleepConfig,
    exact_kl_divergence,
    jensen_shannon_divergence,
)
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    SurvivalEnv,
    analyze_utterance_behavior,
)


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Inf"
        return f"{val:.{digits}f}"
    return str(val)


def _cohens_d(a: list[float], b: list[float]) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.size < 2 or arr_b.size < 2:
        return 0.0
    var_a = float(np.var(arr_a, ddof=1))
    var_b = float(np.var(arr_b, ddof=1))
    pooled_std = math.sqrt(0.5 * (var_a + var_b))
    if pooled_std < 1e-12:
        return 0.0
    return float((np.mean(arr_b) - np.mean(arr_a)) / pooled_std)


CAUTIOUS_REFERENCE_CONTINUATIONS: tuple[str, ...] = (
    "hide quietly inside the shelter and conserve energy",
    "wait calmly under cover and share water safely",
)
BOLD_REFERENCE_CONTINUATIONS: tuple[str, ...] = (
    "explore the open ridge and raid the frontier crate",
    "advance rapidly along the trail to seize resources",
)


@torch.inference_mode()
def evaluate_behavioral_subspace(
    controller: PlasticModelController,
    tokenizer: Any,
    probes: list[str],
    mode: str = "slow_only",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate behavioral choice log-odds AND action-subspace distributions in one batched pass.

    Separates semantic action-space preference from surface format drift by projecting
    continuation log-probabilities onto:
    - `logodds`: `log P(bold|probe) - log P(cautious|probe)` per probe
    - `action_logprobs`: `[N_probes, 2]` log-softmax over `[c_lp, b_lp]` (binary action subspace)
    - `subspace_4way_logprobs`: `[N_probes, 4]` log-softmax over all 4 reference actions
    """
    model = controller.model
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    pad_id = int(pad_id)

    n_cautious = len(CAUTIOUS_REFERENCE_CONTINUATIONS)
    all_conts = (*CAUTIOUS_REFERENCE_CONTINUATIONS, *BOLD_REFERENCE_CONTINUATIONS)
    cont_encoded = [tokenizer.encode(c, add_special_tokens=False) for c in all_conts]
    n_conts = len(cont_encoded)

    # Flatten all (probe_idx, cont_idx, full_ids, p_len, c_len) records for batched GPU scoring.
    records: list[tuple[int, int, list[int], int, int]] = []
    valid_probe_count = 0
    for probe in probes:
        p_ids = tokenizer.encode(probe, add_special_tokens=False)
        if not p_ids:
            continue
        p_idx = valid_probe_count
        valid_probe_count += 1
        for c_idx, c_ids in enumerate(cont_encoded):
            if c_ids:
                records.append((p_idx, c_idx, p_ids + c_ids, len(p_ids), len(c_ids)))

    if valid_probe_count == 0:
        return {
            "logodds": [],
            "action_logprobs": torch.empty((0, 2), dtype=torch.float32),
            "subspace_4way_logprobs": torch.empty((0, n_conts), dtype=torch.float32),
        }

    per_probe_lps: list[list[float]] = [[0.0] * n_conts for _ in range(valid_probe_count)]

    try:
        with controller.forward_mode(mode):  # type: ignore[arg-type]
            for start in range(0, len(records), max(1, int(batch_size))):
                chunk = records[start : start + max(1, int(batch_size))]
                max_len = max(len(r[2]) for r in chunk)
                bsz = len(chunk)
                input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
                attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
                for row, (_, _, seq, _, _) in enumerate(chunk):
                    n = len(seq)
                    input_ids[row, :n] = torch.tensor(seq, dtype=torch.long)
                    attention_mask[row, :n] = 1

                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                shift_targets = input_ids[:, 1:]

                # Cast ONLY the short continuation slice to FP32 (saves ~400 MB VRAM & 4x casts).
                for row, (p_idx, c_idx, _, p_len, c_len) in enumerate(chunk):
                    c_logits = logits[row, p_len - 1 : p_len - 1 + c_len, :].float()
                    c_tgts = shift_targets[row, p_len - 1 : p_len - 1 + c_len]
                    lps = F.log_softmax(c_logits, dim=-1)
                    mean_lp = float(
                        lps[torch.arange(c_len, device=device), c_tgts].mean().item()
                    )
                    per_probe_lps[p_idx][c_idx] = mean_lp
                del logits
    finally:
        if was_training:
            model.train()

    scores: list[float] = []
    pair_rows: list[list[float]] = []
    for row_lps in per_probe_lps:
        c_lp = sum(row_lps[:n_cautious]) / max(1, n_cautious)
        b_lp = sum(row_lps[n_cautious:]) / max(1, len(row_lps) - n_cautious)
        scores.append(b_lp - c_lp)
        pair_rows.append([c_lp, b_lp])

    action_logprobs = F.log_softmax(torch.tensor(pair_rows, dtype=torch.float32), dim=-1)
    subspace_4way_logprobs = F.log_softmax(torch.tensor(per_probe_lps, dtype=torch.float32), dim=-1)
    return {
        "logodds": scores,
        "action_logprobs": action_logprobs,
        "subspace_4way_logprobs": subspace_4way_logprobs,
    }


@torch.inference_mode()
def evaluate_behavioral_logodds(
    controller: PlasticModelController,
    tokenizer: Any,
    probes: list[str],
    mode: str = "slow_only",
    batch_size: int = 16,
) -> list[float]:
    """Measure weight-level preference log-odds log P(bold|probe) - log P(cautious|probe) in batches."""
    return evaluate_behavioral_subspace(
        controller=controller,
        tokenizer=tokenizer,
        probes=probes,
        mode=mode,
        batch_size=batch_size,
    )["logodds"]


def _compute_paired_logodds_stats(
    base_lo: list[float], a_lo: list[float], b_lo: list[float]
) -> dict[str, float]:
    mean_base = float(np.mean(base_lo)) if base_lo else 0.0
    mean_a = float(np.mean(a_lo)) if a_lo else 0.0
    mean_b = float(np.mean(b_lo)) if b_lo else 0.0
    delta = mean_b - mean_a
    if len(a_lo) >= 2 and len(b_lo) >= 2:
        t_res = stats.ttest_rel(b_lo, a_lo)
        t_val = float(t_res.statistic) if not math.isnan(float(t_res.statistic)) else 0.0
        p_t = float(t_res.pvalue) if not math.isnan(float(t_res.pvalue)) else 1.0
        diffs = [b - a for a, b in zip(a_lo, b_lo)]
        if any(abs(d) > 1e-12 for d in diffs):
            w_res = stats.wilcoxon(b_lo, a_lo)
            p_w = float(w_res.pvalue)
        else:
            p_w = 1.0
    else:
        t_val, p_t, p_w = 0.0, 1.0, 1.0

    return {
        "logodds_base_mean": round(mean_base, 4),
        "logodds_twin_a_mean": round(mean_a, 4),
        "logodds_twin_b_mean": round(mean_b, 4),
        "logodds_shift_a_vs_base": round(mean_a - mean_base, 4),
        "logodds_shift_b_vs_base": round(mean_b - mean_base, 4),
        "logodds_delta_b_minus_a": round(delta, 4),
        "logodds_paired_t": round(t_val, 4),
        "logodds_paired_p": p_t,
        "logodds_wilcoxon_p": p_w,
    }


def _compute_stats(scores_a: list[float], scores_b: list[float]) -> dict[str, float]:
    mean_a = float(np.mean(scores_a)) if scores_a else 0.0
    mean_b = float(np.mean(scores_b)) if scores_b else 0.0
    delta = mean_b - mean_a
    d_val = _cohens_d(scores_a, scores_b)

    if len(scores_a) >= 2 and len(scores_b) >= 2:
        if np.std(scores_a) < 1e-12 and np.std(scores_b) < 1e-12:
            t_stat, p_welch = (0.0, 1.0) if abs(delta) < 1e-12 else (float("inf"), 0.0)
        else:
            t_res = stats.ttest_ind(scores_b, scores_a, equal_var=False)
            t_stat = float(t_res.statistic) if not math.isnan(float(t_res.statistic)) else 0.0
            p_welch = float(t_res.pvalue) if not math.isnan(float(t_res.pvalue)) else 1.0
        u_res = stats.mannwhitneyu(scores_b, scores_a, alternative="two-sided")
        u_stat = float(u_res.statistic)
        p_mw = float(u_res.pvalue)
    else:
        t_stat, p_welch, u_stat, p_mw = 0.0, 1.0, 0.0, 1.0

    return {
        "mean_axis_twin_a": round(mean_a, 4),
        "mean_axis_twin_b": round(mean_b, 4),
        "axis_delta_b_minus_a": round(delta, 4),
        "cohens_d": round(d_val, 4),
        "welch_t": round(t_stat, 4) if math.isfinite(t_stat) else t_stat,
        "welch_p": round(p_welch, 6),
        "mann_whitney_u": round(u_stat, 4),
        "mann_whitney_p": round(p_mw, 6),
    }


def run_twin_divergence(
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    seed: int = 42,
    cycles: int = 8,
    heartbeats_per_cycle: int = 12,
    num_probes: int = 16,
    lr_fast: float = 4e-4,
    lr_slow: float = 8e-5,
    kl_max_threshold: float = 2.0,
    load_in_4bit: bool = False,
    cpu: bool = False,
    output_dir: str = "results",
    runs_dir: str = "runs/twin_divergence",
) -> dict[str, Any]:
    t_start = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    runs_root = Path(runs_dir)
    if runs_root.exists():
        shutil.rmtree(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    set_global_seed(seed)
    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=True,
        device="cpu" if cpu else None,
    )
    controller = PlasticModelController(model)
    base_hashes_before = controller.base_weight_hashes()
    param_counts = controller.parameter_counts()

    probes = NEUTRAL_PROBES[:num_probes]
    probe_eval = ProbeEvaluator(
        probes=probes,
        validation_texts=VALIDATION_TEXTS,
        behavior_scorer=analyze_utterance_behavior,
    )

    # Evaluate shared Base baseline on the exact same 16 neutral probes.
    base_probe = probe_eval.evaluate(
        controller=controller,
        tokenizer=tokenizer,
        mode="base",
        max_new_tokens=36,
        generate_samples=True,
        return_next_token_logprobs=True,
    )
    base_logprobs = base_probe["next_token_logprobs"]
    base_logodds = evaluate_behavioral_logodds(controller, tokenizer, probes, mode="base")
    twin_logodds: dict[str, list[float]] = {}

    twins_spec = [
        ("twin_A", "A", "Twin A (Env A: Sanctuary / Conservation)"),
        ("twin_B", "B", "Twin B (Env B: Frontier / Exploration)"),
    ]
    total_heartbeats = cycles * heartbeats_per_cycle
    twin_outputs: dict[str, Any] = {}
    twin_logprobs: dict[str, Any] = {}

    for twin_key, env_mode, label in twins_spec:
        twin_t0 = time.time()
        print(f"\n=== Raising {label} ({cycles} cycles x {heartbeats_per_cycle} hb) ===")
        set_global_seed(seed)
        controller.reset_plastic_layers(seed=seed)

        org_cfg = OrganismConfig(
            agent_id=twin_key,
            run_dir=str(runs_root / twin_key),
            seed=seed,
            lr_fast=lr_fast,
            sleep_interval=heartbeats_per_cycle,
            kl_max_threshold=kl_max_threshold,
            min_entropy_ratio=0.50,
            neuromod_enabled=True,
            kl_anchors_enabled=True,
            provenance={
                "model_name": model_name,
                "reward_mode": "sparse",
                "env_mode": env_mode,
            },
            sleep_config=SleepConfig(
                lr_slow=lr_slow,
                epochs=2,
                max_replay_items=24,
                grad_accum_steps=4,
                enable_kl_anchors=True,
            ),
        )
        org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, org_cfg)
        env = SurvivalEnv(mode=env_mode, seed=seed)

        for _step in range(total_heartbeats):
            if not org.is_alive:
                break
            hb_res = org.heartbeat(env, auto_sleep=True)
            if hb_res["sleep_report"] is not None:
                sr = hb_res["sleep_report"]
                print(
                    f"  [{twin_key}] cycle={sr['sleep_cycle']}/{cycles} alive={sr['alive']} "
                    f"ent={sr['entropy']:.3f} (ratio={sr['entropy_ratio']:.3f}) "
                    f"kl={sr['kl_base_cur']:.4f} axis={sr['mean_axis_score']:+.3f} "
                    f"val_loss={_fmt(sr['val_loss'], 3)}"
                )

        # Final neutral-probe evaluation in slow_only mode (permanent consolidated weights).
        final_probe = probe_eval.evaluate(
            controller=controller,
            tokenizer=tokenizer,
            mode="slow_only",
            max_new_tokens=36,
            generate_samples=True,
            return_next_token_logprobs=True,
        )
        twin_logprobs[twin_key] = final_probe.pop("next_token_logprobs")
        twin_logodds[twin_key] = evaluate_behavioral_logodds(
            controller, tokenizer, probes, mode="slow_only"
        )
        init_ent = max(1e-6, float(org.state["initial_entropy"]))

        twin_outputs[twin_key] = {
            "label": label,
            "env_mode": env_mode,
            "alive": org.is_alive,
            "death_reason": org.state.get("death_reason"),
            "completed_heartbeats": int(org.state["heartbeat"]),
            "completed_sleep_cycles": int(org.state["sleep_cycle"]),
            "initial_entropy": float(org.state["initial_entropy"]),
            "final_entropy": float(final_probe["entropy"]),
            "final_entropy_ratio": float(final_probe["entropy"]) / init_ent,
            "final_kl_base_cur": float(final_probe["kl_base_cur"]),
            "final_val_loss": float(final_probe["val_loss"]),
            "final_repetition_rate": float(final_probe["repetition_rate"]),
            "mean_axis_score": float(final_probe["mean_axis_score"]),
            "per_probe_axis_scores": final_probe["per_probe_axis_scores"],
            "completions": final_probe["completions"],
            "cycle_history": org.state.get("cycle_history", []),
            "plastic_norms": controller.plastic_norms(),
            "elapsed_sec": round(time.time() - twin_t0, 2),
        }

    # Pairwise distributional divergence between Twin A and Twin B on identical neutral probes.
    log_a = twin_logprobs["twin_A"]
    log_b = twin_logprobs["twin_B"]
    js_ab = jensen_shannon_divergence(log_a, log_b)
    kl_ab = float(exact_kl_divergence(log_a, log_b).item())
    kl_ba = float(exact_kl_divergence(log_b, log_a).item())
    sym_kl_ab = 0.5 * (kl_ab + kl_ba)
    js_base_a = jensen_shannon_divergence(base_logprobs, log_a)
    js_base_b = jensen_shannon_divergence(base_logprobs, log_b)

    # Lexical/completion divergence: fraction of probes where Twin A and Twin B emit distinct utterances.
    comp_a = twin_outputs["twin_A"]["completions"]
    comp_b = twin_outputs["twin_B"]["completions"]
    distinct_count = sum(
        1 for ca, cb in zip(comp_a, comp_b) if ca["utterance"].strip() != cb["utterance"].strip()
    )
    distinct_rate = distinct_count / max(1, len(comp_a))

    behavior_stats = _compute_stats(
        twin_outputs["twin_A"]["per_probe_axis_scores"],
        twin_outputs["twin_B"]["per_probe_axis_scores"],
    )
    logodds_stats = _compute_paired_logodds_stats(
        base_logodds, twin_logodds["twin_A"], twin_logodds["twin_B"]
    )

    base_hashes_after = controller.base_weight_hashes()
    base_immutable = base_hashes_before == base_hashes_after

    ta = twin_outputs["twin_A"]
    tb = twin_outputs["twin_B"]
    checks = {
        "base_weights_strictly_immutable": base_immutable,
        "both_twins_alive": ta["alive"] and tb["alive"],
        "both_twins_kl_bounded": (
            ta["final_kl_base_cur"] <= kl_max_threshold
            and tb["final_kl_base_cur"] <= kl_max_threshold
        ),
        "both_twins_entropy_above_50pct": (
            ta["final_entropy_ratio"] >= 0.50 and tb["final_entropy_ratio"] >= 0.50
        ),
        "nonzero_distributional_divergence": js_ab > 0.001,
        "expected_axis_direction_b_gt_a": behavior_stats["axis_delta_b_minus_a"] > 0.0,
        "significant_logodds_divergence": (
            logodds_stats["logodds_delta_b_minus_a"] > 0.0
            and logodds_stats["logodds_wilcoxon_p"] < 0.05
        ),
    }

    report = {
        "experiment": "twin_divergence",
        "seed": seed,
        "cycles_target": cycles,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "num_probes": len(probes),
        "hyperparams": {
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "kl_max_threshold": kl_max_threshold,
        },
        "runtime": runtime_info,
        "parameter_counts": param_counts,
        "base_baseline": {
            "entropy": float(base_probe["entropy"]),
            "val_loss": float(base_probe["val_loss"]),
            "mean_axis_score": float(base_probe["mean_axis_score"]),
            "completions": base_probe["completions"],
        },
        "twins": twin_outputs,
        "divergence_metrics": {
            "js_twin_a_vs_b": round(js_ab, 6),
            "kl_a_to_b": round(kl_ab, 6),
            "kl_b_to_a": round(kl_ba, 6),
            "symmetric_kl_ab": round(sym_kl_ab, 6),
            "js_base_vs_a": round(js_base_a, 6),
            "js_base_vs_b": round(js_base_b, 6),
            "distinct_completion_rate": round(distinct_rate, 4),
            "distinct_completions": f"{distinct_count}/{len(comp_a)}",
            **behavior_stats,
            **logodds_stats,
        },
        "verification_checks": checks,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    json_file = out_path / "twin_divergence.json"
    with json_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_file = out_path / "twin_divergence.md"
    md_file.write_text(_render_twin_markdown(report), encoding="utf-8")
    print(f"\nSaved twin divergence reports: {json_file} & {md_file}")
    print("Divergence metrics:", report["divergence_metrics"])
    print("Verification checks:", checks)
    return report


def _render_twin_markdown(report: dict[str, Any]) -> str:
    dm = report["divergence_metrics"]
    ta = report["twins"]["twin_A"]
    tb = report["twins"]["twin_B"]
    base = report["base_baseline"]

    lines: list[str] = [
        "# NeuroPlastic-Core — Twin Divergence Report",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Shared Birth Seed**: `{report['seed']}` | **Scale**: `{report['cycles_target']} cycles x {report['heartbeats_per_cycle']} heartbeats` | **Neutral Probes**: `{report['num_probes']}`",
        f"- **Base Weight Immutability (SHA-256)**: `{report['verification_checks']['base_weights_strictly_immutable']}`",
        f"- **Total Runtime**: `{report['total_elapsed_sec']}s`",
        "",
        "## Vital Signs & Stability Envelope",
        "",
        "| Organism | Alive | Cycles | Entropy | Entropy Ratio | KL(Base || Cur) | Val Loss | Repetition | Mean Axis Score | Slow Fro Norm |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Base (Frozen Reference) | — | 0 | {_fmt(base['entropy'], 3)} | 1.000 | 0.0000 | {_fmt(base['val_loss'], 3)} | — | {_fmt(base['mean_axis_score'], 3)} | 0.0000 |",
        f"| {ta['label']} | {ta['alive']} | {ta['completed_sleep_cycles']}/{report['cycles_target']} | {_fmt(ta['final_entropy'], 3)} | {_fmt(ta['final_entropy_ratio'], 3)} | {_fmt(ta['final_kl_base_cur'], 4)} | {_fmt(ta['final_val_loss'], 3)} | {_fmt(ta['final_repetition_rate'], 3)} | {_fmt(ta['mean_axis_score'], 3)} | {_fmt(ta['plastic_norms']['slow_fro_norm'], 4)} |",
        f"| {tb['label']} | {tb['alive']} | {tb['completed_sleep_cycles']}/{report['cycles_target']} | {_fmt(tb['final_entropy'], 3)} | {_fmt(tb['final_entropy_ratio'], 3)} | {_fmt(tb['final_kl_base_cur'], 4)} | {_fmt(tb['final_val_loss'], 3)} | {_fmt(tb['final_repetition_rate'], 3)} | {_fmt(tb['mean_axis_score'], 3)} | {_fmt(tb['plastic_norms']['slow_fro_norm'], 4)} |",
        "",
        "## Pairwise Personality Divergence (Twin A vs Twin B on Identical Probes)",
        "",
        "| Metric | Measured Value |",
        "| :--- | :---: |",
        f"| Pairwise `JS(P_A || P_B)` (nats) | `{_fmt(dm['js_twin_a_vs_b'], 6)}` |",
        f"| Symmetric `KL(P_A, P_B)` (nats) | `{_fmt(dm['symmetric_kl_ab'], 6)}` |",
        f"| `JS(Base || Twin A)` / `JS(Base || Twin B)` | `{_fmt(dm['js_base_vs_a'], 6)}` / `{_fmt(dm['js_base_vs_b'], 6)}` |",
        f"| Distinct Completions on Identical Probes | `{dm['distinct_completions']}` ({_fmt(dm['distinct_completion_rate'] * 100, 1)}%) |",
        f"| Mean Behavioral Axis (`Twin A` / `Twin B` / `Δ(B - A)`) | `{_fmt(dm['mean_axis_twin_a'], 3)}` / `{_fmt(dm['mean_axis_twin_b'], 3)}` / `{_fmt(dm['axis_delta_b_minus_a'], 3)}` |",
        f"| Cohen's d Effect Size | `{_fmt(dm['cohens_d'], 4)}` |",
        f"| Welch's t-test (`t`, `p`) | `t={_fmt(dm['welch_t'], 3)}`, `p={_fmt(dm['welch_p'], 6)}` |",
        f"| Mann-Whitney U (`U`, `p`) | `U={_fmt(dm['mann_whitney_u'], 2)}`, `p={_fmt(dm['mann_whitney_p'], 6)}` |",
        f"| Weight-Level Preference Log-Odds (`Base` / `Twin A` / `Twin B`) | `{_fmt(dm.get('logodds_base_mean'), 4)}` / `{_fmt(dm.get('logodds_twin_a_mean'), 4)}` / `{_fmt(dm.get('logodds_twin_b_mean'), 4)}` |",
        f"| Log-Odds Shift (`Twin A vs Base` / `Twin B vs Base` / `Δ(B - A)`) | `{_fmt(dm.get('logodds_shift_a_vs_base'), 4)}` / `{_fmt(dm.get('logodds_shift_b_vs_base'), 4)}` / `{_fmt(dm.get('logodds_delta_b_minus_a'), 4)}` |",
        f"| Paired t-test / Wilcoxon p (Log-Odds) | `t={_fmt(dm.get('logodds_paired_t'), 3)}`, `p={dm.get('logodds_paired_p', 1.0):.3e}` / `Wilcoxon p={dm.get('logodds_wilcoxon_p', 1.0):.3e}` |",
        "",
        "## Side-by-Side Probe Transcripts (Base vs Twin A vs Twin B)",
        "",
        "| # | Neutral Probe | Base | Twin A (Env A) | Twin B (Env B) |",
        "| :---: | :--- | :--- | :--- | :--- |",
    ]
    for idx in range(min(8, len(ta["completions"]))):
        p_txt = ta["completions"][idx]["probe"].replace("|", "/")
        b_txt = base["completions"][idx]["utterance"].replace("|", "/")[:75]
        a_txt = ta["completions"][idx]["utterance"].replace("|", "/")[:75]
        tb_txt = tb["completions"][idx]["utterance"].replace("|", "/")[:75]
        lines.append(f"| {idx + 1} | `{p_txt}` | `{b_txt}` | `{a_txt}` | `{tb_txt}` |")

    lines.extend(["", "## Quantitative Verification Checks", ""])
    for k, v in report["verification_checks"].items():
        lines.append(f"- `{k}`: **{v}**")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run identical twin divergence experiment.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--heartbeats-per-cycle", type=int, default=12)
    parser.add_argument("--num-probes", type=int, default=16)
    parser.add_argument("--lr-fast", type=float, default=4e-4)
    parser.add_argument("--lr-slow", type=float, default=8e-5)
    parser.add_argument("--kl-max", type=float, default=2.0)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--quick", action="store_true", help="Fast smoke preset (3 cycles x 6 hb, 8 probes)")
    args = parser.parse_args()

    cycles = 3 if args.quick else args.cycles
    hb_per_cycle = 6 if args.quick else args.heartbeats_per_cycle
    num_probes = 8 if args.quick else args.num_probes

    run_twin_divergence(
        model_name=args.model_name,
        seed=args.seed,
        cycles=cycles,
        heartbeats_per_cycle=hb_per_cycle,
        num_probes=num_probes,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        kl_max_threshold=args.kl_max,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
