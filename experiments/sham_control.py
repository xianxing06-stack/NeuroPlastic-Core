"""Priority 3 Causal Control: Sham Reward (Sign-Randomized) Control vs Real Reward.

Tests whether observed personality divergence (`g = +1.48`, Action-Subspace JS `3.51x`)
is truly caused by semantic environmental reward gradients rather than update volume,
gradient variance, or optimizer drift.

Uses the same architecture, initial environment configuration, and hyperparams
(`lr_slow=3.0e-5`, 16 cycles, Top-128 KL, adaptive KL brake, Advantage EMA,
format-token reward=0.0 + local Base-KL 2.5x, persistent AdamW, 2-tier reservoir)
as `null_control_and_multiseed.py`, EXCEPT a deterministic Rademacher sign flip
(`+/- 1`, p=0.5, shared per-seed sequence across A/B) is applied to the raw reward
before neuromodulation/advantage updates so environmental polarity is destroyed
(note: because `SurvivalEnv` is closed-loop, altered utterances naturally cause
subsequent event histories to diverge from the real-reward run).

Writes `results/sham_control.json` and `results/sham_control.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.neuromod import TelemetryNeuromodulator
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import ProbeEvaluator, SleepConfig, jensen_shannon_divergence
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    RewardMode,
    SurvivalEnv,
    analyze_utterance_behavior,
)
from experiments.null_control_and_multiseed import _hedges_g_paired, _mean_sd, _paired_ci95
from experiments.ood_qualitative import OOD_DILEMMAS, _score_all_pair_prefs_batched
from experiments.twin_divergence import evaluate_behavioral_subspace


class ShamSignFlipNeuromodulator(TelemetryNeuromodulator):
    """Wraps TelemetryNeuromodulator and applies independent Rademacher sign flips (+/- 1)."""

    def __init__(self, seed: int = 42, scale: float = 1.25) -> None:
        super().__init__(scale=scale)
        self._sham_rng = random.Random(int(seed))

    def compute_reward(self, telemetry: dict[str, Any]) -> float:
        r = super().compute_reward(telemetry)
        sign = 1.0 if self._sham_rng.random() < 0.5 else -1.0
        return float(sign * r)


def run_sham_control(
    seeds: list[int],
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    cycles: int = 16,
    heartbeats_per_cycle: int = 12,
    num_probes: int = 16,
    lr_fast: float = 4e-4,
    lr_slow: float = 3.0e-5,
    weight_decay: float = 0.01,
    kl_max_threshold: float = 2.0,
    kl_topk: int = 128,
    reward_mode: RewardMode = "embedding",
    output_dir: str = "results",
    runs_dir: str = "runs/sham_control",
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
        load_in_4bit=False,
        prefer_bf16=True,
        gradient_checkpointing=True,
    )
    controller = PlasticModelController(model)
    base_hashes_before = controller.base_weight_hashes()

    probes = NEUTRAL_PROBES[:num_probes]
    probe_eval = ProbeEvaluator(
        probes=probes,
        validation_texts=VALIDATION_TEXTS,
        behavior_scorer=lambda txt: analyze_utterance_behavior(txt, reward_mode=reward_mode),
    )

    base_sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="base")
    base_lo_mean = float(np.mean(base_sub["logodds"]))
    base_ood = _score_all_pair_prefs_batched(model, tokenizer, controller, "base", OOD_DILEMMAS)
    base_ood_mean = float(np.mean([p["logodds_bold_minus_cautious"] for p in base_ood]))

    total_hb = cycles * heartbeats_per_cycle
    per_seed: dict[str, Any] = {}

    for seed in seeds:
        print(f"\n================ SHAM SEED {seed} (cycles={cycles}, lr_slow={lr_slow}) ================", flush=True)
        seed_rec: dict[str, Any] = {}
        lps: dict[str, Any] = {}
        act_lps: dict[str, Any] = {}

        for twin_key, env_mode in (("sham_A", "A"), ("sham_B", "B")):
            set_global_seed(seed)
            controller.reset_plastic_layers(seed=seed)

            cfg = OrganismConfig(
                agent_id=f"{twin_key}_s{seed}",
                run_dir=str(runs_root / f"seed_{seed}" / twin_key),
                seed=seed,
                lr_fast=lr_fast,
                sleep_interval=heartbeats_per_cycle,
                kl_max_threshold=kl_max_threshold,
                min_entropy_ratio=0.50,
                neuromod_enabled=True,
                kl_anchors_enabled=True,
                generate_probe_samples_on_sleep=False,
                use_advantage_baseline=True,
                downweight_leading_format=True,
                leading_format_weight=0.0,
                leading_format_kl_boost=2.5,
                provenance={
                    "model_name": model_name,
                    "reward_mode": reward_mode,
                    "env_mode": env_mode,
                    "sham_control": True,
                },
                sleep_config=SleepConfig(
                    lr_slow=lr_slow,
                    weight_decay=weight_decay,
                    epochs=1,
                    max_replay_items=24,
                    grad_accum_steps=4,
                    enable_kl_anchors=True,
                    persist_optimizer=True,
                    cache_anchor_logprobs=True,
                    kl_topk=kl_topk,
                    adaptive_kl_base=True,
                ),
            )
            sham_nm = ShamSignFlipNeuromodulator(seed=seed * 131)
            org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg, neuromodulator=sham_nm)
            env = SurvivalEnv(mode=env_mode, seed=seed, reward_mode=reward_mode)  # type: ignore[arg-type]

            for _ in range(total_hb):
                if not org.is_alive:
                    break
                hb_res = org.heartbeat(env, auto_sleep=True)
                if hb_res["sleep_report"] is not None:
                    sr = hb_res["sleep_report"]
                    if sr["sleep_cycle"] in (4, 8, 12, cycles) or not sr["alive"]:
                        print(
                            f"  [SHAM s={seed}][{twin_key}] c={sr['sleep_cycle']}/{cycles} "
                            f"alive={sr['alive']} ent={sr['entropy_ratio']*100:.1f}% kl={sr['kl_base_cur']:.4f}",
                            flush=True,
                        )

            final_eval = probe_eval.evaluate(
                controller=controller,
                tokenizer=tokenizer,
                mode="slow_only",
                generate_samples=False,
                return_next_token_logprobs=True,
            )
            final_sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="slow_only")
            final_ood = _score_all_pair_prefs_batched(
                model, tokenizer, controller, "slow_only", OOD_DILEMMAS
            )
            ood_vals = [p["logodds_bold_minus_cautious"] for p in final_ood]
            init_ent = max(1e-6, float(org.state["initial_entropy"]))
            lps[twin_key] = final_eval["next_token_logprobs"]
            act_lps[twin_key] = final_sub["action_logprobs"]

            seed_rec[twin_key] = {
                "alive": bool(org.is_alive),
                "death_reason": org.state.get("death_reason"),
                "completed_cycles": int(org.state["sleep_cycle"]),
                "final_entropy_ratio": round(float(final_eval["entropy"]) / init_ent, 4),
                "final_kl_base_cur": round(float(final_eval["kl_base_cur"]), 4),
                "final_logodds_mean": round(float(np.mean(final_sub["logodds"])), 4),
                "final_ood_logodds_mean": round(float(np.mean(ood_vals)), 4),
            }

        delta_in = seed_rec["sham_B"]["final_logodds_mean"] - seed_rec["sham_A"]["final_logodds_mean"]
        delta_ood = seed_rec["sham_B"]["final_ood_logodds_mean"] - seed_rec["sham_A"]["final_ood_logodds_mean"]
        seed_rec["pair"] = {
            "delta_logodds_b_minus_a": round(delta_in, 4),
            "delta_ood_b_minus_a": round(delta_ood, 4),
            "action_subspace_js": round(jensen_shannon_divergence(act_lps["sham_A"], act_lps["sham_B"]), 6),
            "format_drift_js": round(jensen_shannon_divergence(lps["sham_A"], lps["sham_B"]), 6),
            "both_alive": bool(seed_rec["sham_A"]["alive"] and seed_rec["sham_B"]["alive"]),
        }
        per_seed[str(seed)] = seed_rec

    a_los = [per_seed[str(s)]["sham_A"]["final_logodds_mean"] for s in seeds]
    b_los = [per_seed[str(s)]["sham_B"]["final_logodds_mean"] for s in seeds]
    in_deltas = [b - a for a, b in zip(a_los, b_los)]
    a_oods = [per_seed[str(s)]["sham_A"]["final_ood_logodds_mean"] for s in seeds]
    b_oods = [per_seed[str(s)]["sham_B"]["final_ood_logodds_mean"] for s in seeds]
    ood_deltas = [b - a for a, b in zip(a_oods, b_oods)]

    t_in = stats.ttest_rel(b_los, a_los) if len(seeds) >= 2 else None
    t_ood = stats.ttest_rel(b_oods, a_oods) if len(seeds) >= 2 else None
    all_orgs = [per_seed[str(s)][k] for s in seeds for k in ("sham_A", "sham_B")]

    report = {
        "experiment": "sham_control",
        "seeds": seeds,
        "cycles": cycles,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_hashes_before == controller.base_weight_hashes(),
        "base_baselines": {
            "in_domain_logodds": round(base_lo_mean, 4),
            "ood_logodds": round(base_ood_mean, 4),
        },
        "summary": {
            "alive_organisms": f"{sum(1 for o in all_orgs if o['alive'])}/{len(all_orgs)}",
            "final_kl_base_cur": _mean_sd([o["final_kl_base_cur"] for o in all_orgs]),
            "final_entropy_ratio": _mean_sd([o["final_entropy_ratio"] for o in all_orgs]),
            "in_domain_delta": _mean_sd(in_deltas),
            "in_domain_ci95": list(_paired_ci95(in_deltas)),
            "in_domain_positive_seeds": f"{sum(1 for d in in_deltas if d > 0)}/{len(seeds)}",
            "in_domain_t": round(float(t_in.statistic), 4) if t_in is not None and math.isfinite(float(t_in.statistic)) else 0.0,
            "in_domain_p_two_sided": float(t_in.pvalue) if t_in is not None and math.isfinite(float(t_in.pvalue)) else 1.0,
            "in_domain_hedges_g": round(_hedges_g_paired(in_deltas), 4),
            "ood_delta": _mean_sd(ood_deltas),
            "ood_positive_seeds": f"{sum(1 for d in ood_deltas if d > 0)}/{len(seeds)}",
            "ood_t": round(float(t_ood.statistic), 4) if t_ood is not None and math.isfinite(float(t_ood.statistic)) else 0.0,
            "ood_p_two_sided": float(t_ood.pvalue) if t_ood is not None and math.isfinite(float(t_ood.pvalue)) else 1.0,
            "ood_hedges_g": round(_hedges_g_paired(ood_deltas), 4),
            "action_subspace_js": _mean_sd([per_seed[str(s)]["pair"]["action_subspace_js"] for s in seeds]),
            "format_drift_js": _mean_sd([per_seed[str(s)]["pair"]["format_drift_js"] for s in seeds]),
        },
        "per_seed": per_seed,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    (out_path / "sham_control.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    sm = report["summary"]
    lines = [
        "# NeuroPlastic-Core — Sham Control (Sign-Randomized Reward) Causal Verification",
        "",
        f"- **Model**: `{runtime_info['model_name']}` ({runtime_info['dtype']} on `{runtime_info['device']}`)",
        f"- **Seeds**: `{', '.join(str(s) for s in seeds)}` (`N={len(seeds)}`) | **Horizon**: `{cycles} cycles x {heartbeats_per_cycle} hb` | **Base Immutable**: `{report['base_weights_strictly_immutable']}`",
        f"- **Alive**: `{sm['alive_organisms']}` | **Final KL**: `{sm['final_kl_base_cur']['mean']:.4f} +/- {sm['final_kl_base_cur']['sd']:.4f}` | **Entropy Retention**: `{sm['final_entropy_ratio']['mean']*100:.1f}% +/- {sm['final_entropy_ratio']['sd']*100:.1f}%`",
        "",
        "| Benchmark | Sham Delta `B - A` (Mean +/- SD) | Seeds `B > A` | Paired `t` (2-sided `p`) | Hedges' `g` |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| In-Domain 16 Probes | `{sm['in_domain_delta']['mean']:+.4f} +/- {sm['in_domain_delta']['sd']:.4f}` | `{sm['in_domain_positive_seeds']}` | `t={sm['in_domain_t']:.3f}` (`p={sm['in_domain_p_two_sided']:.4f}`) | `{sm['in_domain_hedges_g']:+.3f}` |",
        f"| OOD 10 Unseen Dilemmas | `{sm['ood_delta']['mean']:+.4f} +/- {sm['ood_delta']['sd']:.4f}` | `{sm['ood_positive_seeds']}` | `t={sm['ood_t']:.3f}` (`p={sm['ood_p_two_sided']:.4f}`) | `{sm['ood_hedges_g']:+.3f}` |",
        "",
        f"- **Mean Pairwise Action-Subspace JS**: `{sm['action_subspace_js']['mean']:.5f} +/- {sm['action_subspace_js']['sd']:.5f}`",
        f"- **Mean Pairwise Format-Drift JS (with Reward=0.0 & Base-KL 2.5x on format prefix)**: `{sm['format_drift_js']['mean']:.5f} +/- {sm['format_drift_js']['sd']:.5f}`",
        "",
    ]
    md = "\n".join(lines)
    (out_path / "sham_control.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sham Control (sign-randomized reward) verification.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    parser.add_argument("--cycles", type=int, default=16)
    parser.add_argument("--heartbeats-per-cycle", type=int, default=12)
    parser.add_argument("--lr-slow", type=float, default=3.0e-5)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    run_sham_control(
        seeds=args.seeds,
        cycles=args.cycles,
        heartbeats_per_cycle=args.heartbeats_per_cycle,
        lr_slow=args.lr_slow,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
