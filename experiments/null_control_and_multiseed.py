"""Research Gap (1) & (2): Same-Environment Null Control + 5-Seed Directional Consistency.

Addresses two critical scientific questions simultaneously under the homeostatic regime
(`lr_slow=3.5e-5, epochs=1, weight_decay=0.01`, Dual KL `0.35 / 0.15`, `dense_reward=True`):
1. Null Control (Same-Env Random Drift vs Cross-Env Divergence):
   Trains 5 independent seeds of Twin A (Env A) and 5 independent seeds of Twin B (Env B).
   Compares all Same-Env pairs (A_i vs A_j and B_i vs B_j; 20 pairs) against Cross-Env
   pairs (A_i vs B_j; 25 pairs, plus 5 matched-seed pairs A_i vs B_i) on JS(P || Q) and
   preference log-odds separation to prove JS(A, B) >> JS(A1, A2).
2. Multi-Seed Directional Consistency (N=5 independent seeds):
   Evaluates seed-level paired t-test, Wilcoxon test, Cohen's d, 95% CI, and multi-seed
   OOD 10-dilemma generalization across all 5 seeds without cherry-picking.

Writes `results/null_control_multiseed.json` and `results/null_control_multiseed.md`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import ProbeEvaluator, SleepConfig, jensen_shannon_divergence
from envs.survival_env import (
    DEFAULT_EMBEDDING_MODEL,
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    RewardMode,
    SurvivalEnv,
    analyze_utterance_behavior,
)
from experiments.ood_qualitative import OOD_DILEMMAS, _score_all_pair_prefs_batched
from experiments.twin_divergence import evaluate_behavioral_logodds, evaluate_behavioral_subspace


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "sd": sd, "n": int(arr.size)}


def _cohens_d_ind(x: list[float], y: list[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2 or ay.size < 2:
        return 0.0
    pooled = math.sqrt(0.5 * (float(np.var(ax, ddof=1)) + float(np.var(ay, ddof=1))))
    return float((np.mean(ax) - np.mean(ay)) / pooled) if pooled > 1e-12 else 0.0


def _hedges_g_paired(diffs: list[float]) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.size
    if n < 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd < 1e-12:
        return 0.0
    d = float(np.mean(arr) / sd)
    # Exact small-sample Hedges' correction factor J(df = n - 1)
    df = n - 1
    j_corr = 1.0 - 3.0 / max(1.0, (4.0 * df - 1.0))
    return float(d * j_corr)


def _exact_mantel_permutation_p(dist_matrix: np.ndarray, labels: list[int]) -> float:
    """Exact permutation test (all C(2n, n) labelings) for Cross-Env > Same-Env distance.

    Eliminates pairwise pseudoreplication by permuting organism-level labels rather than
    treating correlated pairwise distances as i.i.d. observations.
    """
    n_total = len(labels)
    n_a = sum(1 for x in labels if x == 0)

    def _stat(group_a_idx: tuple[int, ...]) -> float:
        set_a = set(group_a_idx)
        same_vals: list[float] = []
        cross_vals: list[float] = []
        for i in range(n_total):
            for j in range(i + 1, n_total):
                if (i in set_a) == (j in set_a):
                    same_vals.append(float(dist_matrix[i, j]))
                else:
                    cross_vals.append(float(dist_matrix[i, j]))
        return float(np.mean(cross_vals) - np.mean(same_vals))

    obs_a = tuple(i for i, lbl in enumerate(labels) if lbl == 0)
    obs_stat = _stat(obs_a)
    all_combos = list(itertools.combinations(range(n_total), n_a))
    ge_count = sum(1 for combo in all_combos if _stat(combo) >= obs_stat - 1e-12)
    return float(ge_count / max(1, len(all_combos)))


def _paired_ci95(diffs: list[float]) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = arr.size
    if n < 2:
        m = float(arr[0]) if n == 1 else 0.0
        return (m, m)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1)) / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return (round(m - t_crit * se, 4), round(m + t_crit * se, 4))


def run_null_control_and_multiseed(
    seeds: list[int],
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    cycles: int = 16,
    heartbeats_per_cycle: int = 12,
    num_probes: int = 16,
    lr_fast: float = 4e-4,
    lr_slow: float = 3.0e-5,
    sleep_epochs: int = 1,
    weight_decay: float = 0.01,
    kl_max_threshold: float = 2.0,
    dense_reward: bool = True,
    reward_mode: RewardMode = "embedding",
    persist_optimizer: bool = True,
    kl_topk: int = 128,
    adaptive_kl_base: bool = True,
    use_advantage_baseline: bool = True,
    downweight_leading_format: bool = True,
    load_in_4bit: bool = False,
    cpu: bool = False,
    output_dir: str = "results",
    runs_dir: str = "runs/null_control_multiseed",
) -> dict[str, Any]:
    t_start = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    runs_root = Path(runs_dir)
    if runs_root.exists():
        shutil.rmtree(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=True,
        device="cpu" if cpu else None,
    )
    controller = PlasticModelController(model)
    base_hashes_before = controller.base_weight_hashes()

    probes = NEUTRAL_PROBES[:num_probes]
    probe_eval = ProbeEvaluator(
        probes=probes,
        validation_texts=VALIDATION_TEXTS,
        behavior_scorer=lambda txt: analyze_utterance_behavior(
            txt, dense=dense_reward, reward_mode=reward_mode
        ),
    )

    base_sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="base")
    base_lo = base_sub["logodds"]
    base_lo_mean = float(np.mean(base_lo))
    base_ood = _score_all_pair_prefs_batched(model, tokenizer, controller, "base", OOD_DILEMMAS)
    base_ood_mean = float(np.mean([p["logodds_bold_minus_cautious"] for p in base_ood]))

    total_hb = cycles * heartbeats_per_cycle
    per_seed: dict[str, Any] = {}
    logprobs_a: dict[int, torch.Tensor] = {}
    logprobs_b: dict[int, torch.Tensor] = {}
    action_lps_a: dict[int, torch.Tensor] = {}
    action_lps_b: dict[int, torch.Tensor] = {}
    sub4_lps_a: dict[int, torch.Tensor] = {}
    sub4_lps_b: dict[int, torch.Tensor] = {}

    for seed in seeds:
        print(
            f"\n================ SEED {seed} (reward={reward_mode}, persist_opt={persist_optimizer}, "
            f"cycles={cycles}, lr_slow={lr_slow}) ================",
            flush=True,
        )
        seed_rec: dict[str, Any] = {}
        for twin_key, env_mode in (("twin_A", "A"), ("twin_B", "B")):
            t0 = time.time()
            set_global_seed(seed)
            controller.reset_plastic_layers(seed=seed)

            run_subdir = runs_root / f"seed_{seed}" / twin_key
            cfg = OrganismConfig(
                agent_id=f"{twin_key}_s{seed}",
                run_dir=str(run_subdir),
                seed=seed,
                lr_fast=lr_fast,
                sleep_interval=heartbeats_per_cycle,
                kl_max_threshold=kl_max_threshold,
                min_entropy_ratio=0.50,
                neuromod_enabled=True,
                kl_anchors_enabled=True,
                generate_probe_samples_on_sleep=False,
                use_advantage_baseline=use_advantage_baseline,
                downweight_leading_format=downweight_leading_format,
                provenance={
                    "model_name": model_name,
                    "reward_mode": reward_mode,
                    "dense_reward": bool(dense_reward),
                    "env_mode": env_mode,
                },
                sleep_config=SleepConfig(
                    lr_slow=lr_slow,
                    weight_decay=weight_decay,
                    epochs=sleep_epochs,
                    max_replay_items=24,
                    grad_accum_steps=4,
                    enable_kl_anchors=True,
                    persist_optimizer=persist_optimizer,
                    cache_anchor_logprobs=True,
                    kl_topk=kl_topk,
                    adaptive_kl_base=adaptive_kl_base,
                ),
            )
            org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
            env = SurvivalEnv(
                mode=env_mode,  # type: ignore[arg-type]
                seed=seed,
                dense_reward=dense_reward,
                reward_mode=reward_mode,
            )

            trajectory = [
                {
                    "cycle": 0,
                    "heartbeat": 0,
                    "entropy": float(org.state["initial_entropy"]),
                    "entropy_ratio": 1.0,
                    "kl_base_cur": 0.0,
                    "val_loss": float(org.state["initial_val_loss"]),
                    "logodds_mean": round(base_lo_mean, 4),
                    "alive": True,
                }
            ]

            for _ in range(total_hb):
                if not org.is_alive:
                    break
                hb_res = org.heartbeat(env, auto_sleep=True)
                if hb_res["sleep_report"] is not None:
                    sr = hb_res["sleep_report"]
                    c_lo = float(
                        np.mean(
                            evaluate_behavioral_logodds(controller, tokenizer, probes, mode="slow_only")
                        )
                    )
                    trajectory.append(
                        {
                            "cycle": int(sr["sleep_cycle"]),
                            "heartbeat": int(sr["heartbeat"]),
                            "entropy": float(sr["entropy"]),
                            "entropy_ratio": float(sr["entropy_ratio"]),
                            "kl_base_cur": float(sr["kl_base_cur"]),
                            "val_loss": float(sr["val_loss"]),
                            "logodds_mean": round(c_lo, 4),
                            "alive": bool(sr["alive"]),
                        }
                    )
                    print(
                        f"  [s={seed}][{twin_key}] c={sr['sleep_cycle']}/{cycles} "
                        f"alive={sr['alive']} ent={sr['entropy']:.3f} ({sr['entropy_ratio']:.2f}) "
                        f"kl={sr['kl_base_cur']:.4f} lo={c_lo:+.4f}",
                        flush=True,
                    )

            final_eval = probe_eval.evaluate(
                controller=controller,
                tokenizer=tokenizer,
                mode="slow_only",
                max_new_tokens=36,
                generate_samples=False,
                return_next_token_logprobs=True,
            )
            final_sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="slow_only")
            final_lo = final_sub["logodds"]
            final_ood = _score_all_pair_prefs_batched(
                model, tokenizer, controller, "slow_only", OOD_DILEMMAS
            )
            ood_vals = [p["logodds_bold_minus_cautious"] for p in final_ood]
            init_ent = max(1e-6, float(org.state["initial_entropy"]))

            if twin_key == "twin_A":
                logprobs_a[seed] = final_eval["next_token_logprobs"]
                action_lps_a[seed] = final_sub["action_logprobs"]
                sub4_lps_a[seed] = final_sub["subspace_4way_logprobs"]
            else:
                logprobs_b[seed] = final_eval["next_token_logprobs"]
                action_lps_b[seed] = final_sub["action_logprobs"]
                sub4_lps_b[seed] = final_sub["subspace_4way_logprobs"]

            seed_rec[twin_key] = {
                "alive": bool(org.is_alive),
                "death_reason": org.state.get("death_reason"),
                "completed_cycles": int(org.state["sleep_cycle"]),
                "initial_entropy": float(org.state["initial_entropy"]),
                "final_entropy": float(final_eval["entropy"]),
                "final_entropy_ratio": float(final_eval["entropy"]) / init_ent,
                "final_kl_base_cur": float(final_eval["kl_base_cur"]),
                "final_val_loss": float(final_eval["val_loss"]),
                "final_logodds_mean": round(float(np.mean(final_lo)), 4),
                "final_ood_logodds_mean": round(float(np.mean(ood_vals)), 4),
                "per_ood_logodds": [round(v, 4) for v in ood_vals],
                "weights_path": f"{runs_dir}/seed_{seed}/{twin_key}/plastic_weights.pt",
                "trajectory": trajectory,
                "elapsed_sec": round(time.time() - t0, 2),
            }

        js_pair = jensen_shannon_divergence(logprobs_a[seed], logprobs_b[seed])
        action_js_pair = jensen_shannon_divergence(action_lps_a[seed], action_lps_b[seed])
        sub4_js_pair = jensen_shannon_divergence(sub4_lps_a[seed], sub4_lps_b[seed])
        delta_in = seed_rec["twin_B"]["final_logodds_mean"] - seed_rec["twin_A"]["final_logodds_mean"]
        delta_ood = (
            seed_rec["twin_B"]["final_ood_logodds_mean"]
            - seed_rec["twin_A"]["final_ood_logodds_mean"]
        )
        ood_wins = sum(
            1
            for a_v, b_v in zip(
                seed_rec["twin_A"]["per_ood_logodds"], seed_rec["twin_B"]["per_ood_logodds"]
            )
            if b_v > a_v
        )
        seed_rec["matched_pair"] = {
            "js_a_vs_b": round(js_pair, 6),
            "action_subspace_js_a_vs_b": round(action_js_pair, 6),
            "subspace_4way_js_a_vs_b": round(sub4_js_pair, 6),
            "delta_logodds_b_minus_a": round(delta_in, 4),
            "delta_ood_b_minus_a": round(delta_ood, 4),
            "ood_wins_b_gt_a": f"{ood_wins}/{len(OOD_DILEMMAS)}",
            "both_alive": bool(seed_rec["twin_A"]["alive"] and seed_rec["twin_B"]["alive"]),
        }
        per_seed[str(seed)] = seed_rec

    # ---------------- 1. Same-Env Null Control vs Cross-Env Analysis (Exact Permutation) ----------------
    same_a_js: list[float] = []
    same_b_js: list[float] = []
    same_a_action_js: list[float] = []
    same_b_action_js: list[float] = []
    same_a_sub4_js: list[float] = []
    same_b_sub4_js: list[float] = []
    same_a_abs_lo: list[float] = []
    same_b_abs_lo: list[float] = []
    for s1, s2 in itertools.combinations(seeds, 2):
        same_a_js.append(jensen_shannon_divergence(logprobs_a[s1], logprobs_a[s2]))
        same_b_js.append(jensen_shannon_divergence(logprobs_b[s1], logprobs_b[s2]))
        same_a_action_js.append(jensen_shannon_divergence(action_lps_a[s1], action_lps_a[s2]))
        same_b_action_js.append(jensen_shannon_divergence(action_lps_b[s1], action_lps_b[s2]))
        same_a_sub4_js.append(jensen_shannon_divergence(sub4_lps_a[s1], sub4_lps_a[s2]))
        same_b_sub4_js.append(jensen_shannon_divergence(sub4_lps_b[s1], sub4_lps_b[s2]))
        same_a_abs_lo.append(
            abs(
                per_seed[str(s1)]["twin_A"]["final_logodds_mean"]
                - per_seed[str(s2)]["twin_A"]["final_logodds_mean"]
            )
        )
        same_b_abs_lo.append(
            abs(
                per_seed[str(s1)]["twin_B"]["final_logodds_mean"]
                - per_seed[str(s2)]["twin_B"]["final_logodds_mean"]
            )
        )

    same_all_js = same_a_js + same_b_js
    same_all_action_js = same_a_action_js + same_b_action_js
    same_all_sub4_js = same_a_sub4_js + same_b_sub4_js
    same_all_abs_lo = same_a_abs_lo + same_b_abs_lo

    # Exclude matched-seed (i == j) pairs from Cross-Env when comparing to Same-Env (20 vs 20)
    # so shared-seed trajectory correlation cannot bias Cross-Env downward.
    cross_unmatched_js: list[float] = []
    cross_unmatched_action_js: list[float] = []
    cross_unmatched_sub4_js: list[float] = []
    cross_unmatched_abs_lo: list[float] = []
    for sa in seeds:
        for sb in seeds:
            if sa == sb:
                continue
            cross_unmatched_js.append(jensen_shannon_divergence(logprobs_a[sa], logprobs_b[sb]))
            cross_unmatched_action_js.append(
                jensen_shannon_divergence(action_lps_a[sa], action_lps_b[sb])
            )
            cross_unmatched_sub4_js.append(
                jensen_shannon_divergence(sub4_lps_a[sa], sub4_lps_b[sb])
            )
            cross_unmatched_abs_lo.append(
                abs(
                    per_seed[str(sb)]["twin_B"]["final_logodds_mean"]
                    - per_seed[str(sa)]["twin_A"]["final_logodds_mean"]
                )
            )

    matched_js = [per_seed[str(s)]["matched_pair"]["js_a_vs_b"] for s in seeds]
    matched_action_js = [per_seed[str(s)]["matched_pair"]["action_subspace_js_a_vs_b"] for s in seeds]

    # Organism-level exact Mantel permutation test across all C(2N, N) labelings (no pseudoreplication).
    org_lps = [logprobs_a[s] for s in seeds] + [logprobs_b[s] for s in seeds]
    org_act = [action_lps_a[s] for s in seeds] + [action_lps_b[s] for s in seeds]
    org_sub4 = [sub4_lps_a[s] for s in seeds] + [sub4_lps_b[s] for s in seeds]
    org_los = [per_seed[str(s)]["twin_A"]["final_logodds_mean"] for s in seeds] + [
        per_seed[str(s)]["twin_B"]["final_logodds_mean"] for s in seeds
    ]
    org_labels = [0] * len(seeds) + [1] * len(seeds)
    n_orgs = len(org_lps)
    js_mat = np.zeros((n_orgs, n_orgs), dtype=np.float64)
    act_mat = np.zeros((n_orgs, n_orgs), dtype=np.float64)
    sub4_mat = np.zeros((n_orgs, n_orgs), dtype=np.float64)
    lo_mat = np.zeros((n_orgs, n_orgs), dtype=np.float64)
    for i in range(n_orgs):
        for j in range(i + 1, n_orgs):
            js_mat[i, j] = js_mat[j, i] = jensen_shannon_divergence(org_lps[i], org_lps[j])
            act_mat[i, j] = act_mat[j, i] = jensen_shannon_divergence(org_act[i], org_act[j])
            sub4_mat[i, j] = sub4_mat[j, i] = jensen_shannon_divergence(org_sub4[i], org_sub4[j])
            lo_mat[i, j] = lo_mat[j, i] = abs(org_los[i] - org_los[j])

    perm_p_js = _exact_mantel_permutation_p(js_mat, org_labels)
    perm_p_act = _exact_mantel_permutation_p(act_mat, org_labels)
    perm_p_sub4 = _exact_mantel_permutation_p(sub4_mat, org_labels)
    perm_p_lo = _exact_mantel_permutation_p(lo_mat, org_labels)
    js_ratio = float(np.mean(cross_unmatched_js)) / max(1e-9, float(np.mean(same_all_js))) if same_all_js else 0.0
    act_ratio = (
        float(np.mean(cross_unmatched_action_js)) / max(1e-9, float(np.mean(same_all_action_js)))
        if same_all_action_js
        else 0.0
    )
    sub4_ratio = (
        float(np.mean(cross_unmatched_sub4_js)) / max(1e-9, float(np.mean(same_all_sub4_js)))
        if same_all_sub4_js
        else 0.0
    )
    lo_ratio = (
        float(np.mean(cross_unmatched_abs_lo)) / max(1e-9, float(np.mean(same_all_abs_lo)))
        if same_all_abs_lo
        else 0.0
    )

    # ---------------- 2. Multi-Seed Directional Consistency (N = len(seeds), Two-Sided Primary) ----------------
    a_los = [per_seed[str(s)]["twin_A"]["final_logodds_mean"] for s in seeds]
    b_los = [per_seed[str(s)]["twin_B"]["final_logodds_mean"] for s in seeds]
    in_deltas = [b - a for a, b in zip(a_los, b_los)]

    a_oods = [per_seed[str(s)]["twin_A"]["final_ood_logodds_mean"] for s in seeds]
    b_oods = [per_seed[str(s)]["twin_B"]["final_ood_logodds_mean"] for s in seeds]
    ood_deltas = [b - a for a, b in zip(a_oods, b_oods)]

    if len(seeds) >= 2:
        t_dir = stats.ttest_rel(b_los, a_los)
        t_dir_stat = float(t_dir.statistic) if math.isfinite(float(t_dir.statistic)) else 0.0
        p_dir_two = float(t_dir.pvalue) if math.isfinite(float(t_dir.pvalue)) else 1.0
        t_ood = stats.ttest_rel(b_oods, a_oods)
        t_ood_stat = float(t_ood.statistic) if math.isfinite(float(t_ood.statistic)) else 0.0
        p_ood_two = float(t_ood.pvalue) if math.isfinite(float(t_ood.pvalue)) else 1.0
    else:
        t_dir_stat, p_dir_two = 0.0, 1.0
        t_ood_stat, p_ood_two = 0.0, 1.0
    g_dir = _hedges_g_paired(in_deltas)
    g_ood = _hedges_g_paired(ood_deltas)

    alive_a = sum(1 for s in seeds if per_seed[str(s)]["twin_A"]["alive"])
    alive_b = sum(1 for s in seeds if per_seed[str(s)]["twin_B"]["alive"])
    alive_pairs = sum(1 for s in seeds if per_seed[str(s)]["matched_pair"]["both_alive"])

    base_immutable = base_hashes_before == controller.base_weight_hashes()
    report = {
        "experiment": "null_control_and_multiseed",
        "seeds": seeds,
        "cycles": cycles,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "num_probes": len(probes),
        "hyperparams": {
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "sleep_epochs": sleep_epochs,
            "weight_decay": weight_decay,
            "kl_max_threshold": kl_max_threshold,
            "dense_reward": dense_reward,
            "reward_mode": reward_mode,
            "embedding_model": DEFAULT_EMBEDDING_MODEL if reward_mode == "embedding" else None,
            "persist_optimizer": persist_optimizer,
            "kl_topk": kl_topk,
            "adaptive_kl_base": adaptive_kl_base,
            "use_advantage_baseline": use_advantage_baseline,
            "downweight_leading_format": downweight_leading_format,
            "leading_format_weight": 0.0,
            "leading_format_kl_boost": 2.5,
        },
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "base_baselines": {
            "in_domain_logodds": round(base_lo_mean, 4),
            "ood_logodds": round(base_ood_mean, 4),
        },
        "survival": {
            "twin_A_alive": f"{alive_a}/{len(seeds)}",
            "twin_B_alive": f"{alive_b}/{len(seeds)}",
            "both_alive_pairs": f"{alive_pairs}/{len(seeds)}",
            "twin_A_kl": _mean_sd([per_seed[str(s)]["twin_A"]["final_kl_base_cur"] for s in seeds]),
            "twin_B_kl": _mean_sd([per_seed[str(s)]["twin_B"]["final_kl_base_cur"] for s in seeds]),
            "twin_A_entropy_ratio": _mean_sd([per_seed[str(s)]["twin_A"]["final_entropy_ratio"] for s in seeds]),
            "twin_B_entropy_ratio": _mean_sd([per_seed[str(s)]["twin_B"]["final_entropy_ratio"] for s in seeds]),
        },
        "null_control": {
            # Primary: Behavioral Action-Subspace & Semantic Preference Axis
            "same_env_all_action_js": _mean_sd(same_all_action_js),
            "cross_env_unmatched_action_js": _mean_sd(cross_unmatched_action_js),
            "matched_seed_cross_action_js": _mean_sd(matched_action_js),
            "action_js_cross_over_same_ratio": round(act_ratio, 3),
            "action_js_exact_mantel_perm_p": round(perm_p_act, 5),
            "same_env_all_sub4_js": _mean_sd(same_all_sub4_js),
            "cross_env_unmatched_sub4_js": _mean_sd(cross_unmatched_sub4_js),
            "sub4_js_cross_over_same_ratio": round(sub4_ratio, 3),
            "sub4_js_exact_mantel_perm_p": round(perm_p_sub4, 5),
            "same_env_all_abs_logodds": _mean_sd(same_all_abs_lo),
            "cross_env_unmatched_abs_logodds": _mean_sd(cross_unmatched_abs_lo),
            "abs_logodds_cross_over_same_ratio": round(lo_ratio, 3),
            "abs_logodds_exact_mantel_perm_p": round(perm_p_lo, 5),
            # Secondary Diagnostic: Full-Vocab First-Token Format Drift
            "same_env_A_js": _mean_sd(same_a_js),
            "same_env_B_js": _mean_sd(same_b_js),
            "same_env_all_js": _mean_sd(same_all_js),
            "cross_env_unmatched_js": _mean_sd(cross_unmatched_js),
            "matched_seed_cross_js": _mean_sd(matched_js),
            "js_cross_over_same_ratio": round(js_ratio, 3),
            "js_exact_mantel_perm_p": round(perm_p_js, 5),
            "raw_distributions": {
                "same_env_all_action_js": [round(v, 6) for v in same_all_action_js],
                "cross_env_unmatched_action_js": [round(v, 6) for v in cross_unmatched_action_js],
                "same_env_all_abs_logodds": [round(v, 6) for v in same_all_abs_lo],
                "cross_env_unmatched_abs_logodds": [round(v, 6) for v in cross_unmatched_abs_lo],
                "same_env_A_js": [round(v, 6) for v in same_a_js],
                "same_env_B_js": [round(v, 6) for v in same_b_js],
                "cross_env_unmatched_js": [round(v, 6) for v in cross_unmatched_js],
            },
        },
        "directional_consistency": {
            "twin_A_logodds": _mean_sd(a_los),
            "twin_B_logodds": _mean_sd(b_los),
            "delta_b_minus_a": _mean_sd(in_deltas),
            "delta_ci95": list(_paired_ci95(in_deltas)),
            "positive_seeds": f"{sum(1 for d in in_deltas if d > 0)}/{len(seeds)}",
            "paired_t": round(t_dir_stat, 4),
            "paired_p_two_sided": p_dir_two,
            "paired_hedges_g": round(g_dir, 4),
            "ood_twin_A_logodds": _mean_sd(a_oods),
            "ood_twin_B_logodds": _mean_sd(b_oods),
            "ood_delta_b_minus_a": _mean_sd(ood_deltas),
            "ood_delta_ci95": list(_paired_ci95(ood_deltas)),
            "ood_positive_seeds": f"{sum(1 for d in ood_deltas if d > 0)}/{len(seeds)}",
            "ood_paired_t": round(t_ood_stat, 4),
            "ood_paired_p_two_sided": p_ood_two,
            "ood_paired_hedges_g": round(g_ood, 4),
        },
        "per_seed": per_seed,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    json_file = out_path / "null_control_multiseed.json"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file = out_path / "null_control_multiseed.md"
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nSaved Null Control + Multi-Seed report: {json_file} & {md_file}", flush=True)
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    nc = report["null_control"]
    dc = report["directional_consistency"]
    sv = report["survival"]
    hp = report["hyperparams"]
    seeds_str = ", ".join(str(s) for s in report["seeds"])
    n_comb = math.comb(2 * len(report["seeds"]), len(report["seeds"]))

    lines = [
        "# NeuroPlastic-Core — Null Control & Multi-Seed Directional Consistency Report",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Seeds**: `{seeds_str}` (`N={len(report['seeds'])}`) | **Horizon**: `{report['cycles']} cycles x {report['heartbeats_per_cycle']} hb`",
        f"- **Regime**: `lr_slow={hp['lr_slow']}, epochs={hp['sleep_epochs']}, wd={hp['weight_decay']}, reward={hp.get('reward_mode')}, persist_opt={hp.get('persist_optimizer')}`",
        f"- **Survival**: Twin A `{sv['twin_A_alive']}`, Twin B `{sv['twin_B_alive']}` (Both-Alive Pairs: `{sv['both_alive_pairs']}`) | **Base SHA-256 Immutable**: `{report['base_weights_strictly_immutable']}`",
        f"- **Total Runtime**: `{report['total_elapsed_sec']}s`",
        "",
        "## 1. Same-Environment Null Control vs Cross-Environment Divergence (Action Space vs Format Drift)",
        "",
        "| Metric | Same-Env Null (`N` pairs) | Cross-Env Unmatched `i!=j` (`N` pairs) | Ratio (`Cross / Same`) | Exact Mantel Perm `p` |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **Primary: Action-Subspace JS (Binary, nats)** | `{nc['same_env_all_action_js']['mean']:.5f} +/- {nc['same_env_all_action_js']['sd']:.5f}` ({nc['same_env_all_action_js']['n']}) | **`{nc['cross_env_unmatched_action_js']['mean']:.5f} +/- {nc['cross_env_unmatched_action_js']['sd']:.5f}`** ({nc['cross_env_unmatched_action_js']['n']}) | **`{nc['action_js_cross_over_same_ratio']:.2f}x`** | **`p = {nc['action_js_exact_mantel_perm_p']:.4f}`** |",
        f"| **Primary: 4-Way Action-Subspace JS (nats)** | `{nc['same_env_all_sub4_js']['mean']:.5f} +/- {nc['same_env_all_sub4_js']['sd']:.5f}` ({nc['same_env_all_sub4_js']['n']}) | **`{nc['cross_env_unmatched_sub4_js']['mean']:.5f} +/- {nc['cross_env_unmatched_sub4_js']['sd']:.5f}`** ({nc['cross_env_unmatched_sub4_js']['n']}) | **`{nc['sub4_js_cross_over_same_ratio']:.2f}x`** | **`p = {nc['sub4_js_exact_mantel_perm_p']:.4f}`** |",
        f"| **Primary: `|Δ Log-Odds|` (Semantic Axis)** | `{nc['same_env_all_abs_logodds']['mean']:.4f} +/- {nc['same_env_all_abs_logodds']['sd']:.4f}` ({nc['same_env_all_abs_logodds']['n']}) | **`{nc['cross_env_unmatched_abs_logodds']['mean']:.4f} +/- {nc['cross_env_unmatched_abs_logodds']['sd']:.4f}`** ({nc['cross_env_unmatched_abs_logodds']['n']}) | **`{nc['abs_logodds_cross_over_same_ratio']:.2f}x`** | **`p = {nc['abs_logodds_exact_mantel_perm_p']:.4f}`** |",
        f"| *Diagnostic: Full-Vocab Format-Drift JS (nats)* | `{nc['same_env_all_js']['mean']:.5f} +/- {nc['same_env_all_js']['sd']:.5f}` ({nc['same_env_all_js']['n']}) | `{nc['cross_env_unmatched_js']['mean']:.5f} +/- {nc['cross_env_unmatched_js']['sd']:.5f}` ({nc['cross_env_unmatched_js']['n']}) | `{nc['js_cross_over_same_ratio']:.2f}x` | `p = {nc['js_exact_mantel_perm_p']:.4f}` |",
        "",
        f"*(Exact organism-level Mantel label-permutation across all {n_comb} partitions; eliminates pairwise pseudoreplication.)*",
        "",
        "## 2. Multi-Seed Directional Consistency (Independent Seed-Level Tests, Two-Sided)",
        "",
        "| Benchmark | Base Baseline | Twin A (Mean +/- SD) | Twin B (Mean +/- SD) | Delta `B - A` (Mean +/- SD) | 95% CI | Seeds `B > A` | Paired `t` (2-sided `p`) | Hedges' `g` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| In-Domain 16 Probes | `{report['base_baselines']['in_domain_logodds']:+.4f}` | `{dc['twin_A_logodds']['mean']:+.4f} +/- {dc['twin_A_logodds']['sd']:.4f}` | `{dc['twin_B_logodds']['mean']:+.4f} +/- {dc['twin_B_logodds']['sd']:.4f}` | **`{dc['delta_b_minus_a']['mean']:+.4f} +/- {dc['delta_b_minus_a']['sd']:.4f}`** | `[{dc['delta_ci95'][0]:+.3f}, {dc['delta_ci95'][1]:+.3f}]` | **{dc['positive_seeds']}** | `t={dc['paired_t']:.3f}` (`p={dc['paired_p_two_sided']:.4f}`) | `{dc['paired_hedges_g']:+.3f}` |",
        f"| OOD 10 Unseen Dilemmas | `{report['base_baselines']['ood_logodds']:+.4f}` | `{dc['ood_twin_A_logodds']['mean']:+.4f} +/- {dc['ood_twin_A_logodds']['sd']:.4f}` | `{dc['ood_twin_B_logodds']['mean']:+.4f} +/- {dc['ood_twin_B_logodds']['sd']:.4f}` | **`{dc['ood_delta_b_minus_a']['mean']:+.4f} +/- {dc['ood_delta_b_minus_a']['sd']:.4f}`** | `[{dc['ood_delta_ci95'][0]:+.3f}, {dc['ood_delta_ci95'][1]:+.3f}]` | **{dc['ood_positive_seeds']}** | `t={dc['ood_paired_t']:.3f}` (`p={dc['ood_paired_p_two_sided']:.4f}`) | `{dc['ood_paired_hedges_g']:+.3f}` |",
        "",
        "## 3. Per-Seed Breakdown",
        "",
        r"| Seed | Twin A Alive (KL / Ent%) | Twin B Alive (KL / Ent%) | Twin A LO | Twin B LO | Δ(B-A) | OOD Δ(B-A) (Wins) | Action JS | Format JS |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in report["seeds"]:
        ps = report["per_seed"][str(s)]
        ta, tb, mp = ps["twin_A"], ps["twin_B"], ps["matched_pair"]
        lines.append(
            f"| `{s}` | {ta['alive']} ({ta['final_kl_base_cur']:.3f} / {ta['final_entropy_ratio']*100:.1f}%) "
            f"| {tb['alive']} ({tb['final_kl_base_cur']:.3f} / {tb['final_entropy_ratio']*100:.1f}%) "
            f"| `{ta['final_logodds_mean']:+.4f}` | `{tb['final_logodds_mean']:+.4f}` "
            f"| **`{mp['delta_logodds_b_minus_a']:+.4f}`** "
            f"| `{mp['delta_ood_b_minus_a']:+.4f}` ({mp['ood_wins_b_gt_a']}) "
            f"| `{mp['action_subspace_js_a_vs_b']:.5f}` "
            f"| `{mp['js_a_vs_b']:.5f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-seed Null Control + directional consistency evaluation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026, 7, 314])
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--cycles", type=int, default=16)
    parser.add_argument("--heartbeats-per-cycle", type=int, default=12)
    parser.add_argument("--num-probes", type=int, default=16)
    parser.add_argument("--lr-fast", type=float, default=4e-4)
    parser.add_argument("--lr-slow", type=float, default=3.0e-5)
    parser.add_argument("--sleep-epochs", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--kl-max", type=float, default=2.0)
    parser.add_argument("--reward-mode", type=str, choices=["sparse", "dense", "embedding"], default="embedding")
    parser.add_argument("--no-persist-optimizer", action="store_true")
    parser.add_argument("--kl-topk", type=int, default=128)
    parser.add_argument("--no-adaptive-kl", action="store_true")
    parser.add_argument("--no-advantage-baseline", action="store_true")
    parser.add_argument("--no-format-weight-mask", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--runs-dir", type=str, default="runs/null_control_multiseed")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    seeds = args.seeds[:2] if args.quick else args.seeds
    cycles = 3 if args.quick else args.cycles
    hb = 6 if args.quick else args.heartbeats_per_cycle

    run_null_control_and_multiseed(
        seeds=seeds,
        model_name=args.model_name,
        cycles=cycles,
        heartbeats_per_cycle=hb,
        num_probes=args.num_probes,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        sleep_epochs=args.sleep_epochs,
        weight_decay=args.weight_decay,
        kl_max_threshold=args.kl_max,
        reward_mode=args.reward_mode,  # type: ignore[arg-type]
        persist_optimizer=not args.no_persist_optimizer,
        kl_topk=args.kl_topk,
        adaptive_kl_base=not args.no_adaptive_kl,
        use_advantage_baseline=not args.no_advantage_baseline,
        downweight_leading_format=not args.no_format_weight_mask,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
        runs_dir=args.runs_dir,
    )


if __name__ == "__main__":
    main()
