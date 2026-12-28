"""Longevity & Anti-Aging Verification: Bidirectional Reversal Learning (A -> B and B -> A).

Demonstrates true lifelong plasticity without rollback or weight reset:
- Organism `A_to_B`: Raised in Env A (Sanctuary) for `cycles_per_phase` (default 15) cycles,
  then switched seamlessly into Env B (Frontier) for another `cycles_per_phase` cycles (30 total).
- Organism `B_to_A`: Raised in Env B (Frontier) for `cycles_per_phase` cycles, then switched
  into Env A (Sanctuary) for `cycles_per_phase` cycles (30 total).

Verifies:
1. Phase 1 specialization: `B_to_A` > `A_to_B` in preference log-odds at midpoint.
2. Phase 2 reversal (no plasticity exhaustion / aging lock-in): both organisms reverse
   trajectory after the environment switch, crossing over so `A_to_B` > `B_to_A` (or strongly
   reversing relative to their midpoint) while remaining alive with adaptive KL braking.
3. Two-tier replay retention (short-term + long-term reservoir), continuous `slow_delta_norm`
   tracking (`aging_warning`), and strict Base SHA-256 immutability.

Writes `results/reversal_learning.json` and `results/reversal_learning.md`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import ProbeEvaluator, SleepConfig
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    RewardMode,
    SurvivalEnv,
    analyze_utterance_behavior,
)
from experiments.ood_qualitative import OOD_DILEMMAS, _score_all_pair_prefs_batched
from experiments.twin_divergence import evaluate_behavioral_subspace


def _run_reversal_organism(
    label: str,
    phase1_mode: str,
    phase2_mode: str,
    controller: PlasticModelController,
    tokenizer: Any,
    probe_eval: ProbeEvaluator,
    probes: list[str],
    base_lo_mean: float,
    seed: int,
    cycles_per_phase: int,
    heartbeats_per_cycle: int,
    lr_fast: float,
    lr_slow: float,
    weight_decay: float,
    kl_max_threshold: float,
    kl_topk: int,
    reward_mode: RewardMode,
    run_dir: Path,
    v2_reversal_tuning: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    set_global_seed(seed)
    controller.reset_plastic_layers(seed=seed)

    cfg = OrganismConfig(
        agent_id=label,
        run_dir=str(run_dir),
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
        aging_window_cycles=5,
        aging_min_delta_norm=1e-4,
        shift_threshold=0.45 if v2_reversal_tuning else 0.35,
        shift_warmup_steps=36 if v2_reversal_tuning else 12,
        short_term_age_decay=0.70 if v2_reversal_tuning else None,
        shift_purge_age_cycles=3.0 if v2_reversal_tuning else None,
        checkpoint_every_heartbeat=False,
        provenance={
            "reward_mode": reward_mode,
            "phase1_mode": phase1_mode,
            "phase2_mode": phase2_mode,
            "v2_reversal_tuning": bool(v2_reversal_tuning),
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
            anchor_batch_size=2,
            kl_topk=kl_topk,
            adaptive_kl_base=True,
        ),
    )
    org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
    env_p1 = SurvivalEnv(mode=phase1_mode, seed=seed, reward_mode=reward_mode)  # type: ignore[arg-type]
    env_p2 = SurvivalEnv(mode=phase2_mode, seed=seed + 777, reward_mode=reward_mode)  # type: ignore[arg-type]

    trajectory: list[dict[str, Any]] = [
        {
            "cycle": 0,
            "phase": 1,
            "env_mode": phase1_mode,
            "heartbeat": 0,
            "entropy": float(org.state["initial_entropy"]),
            "entropy_ratio": 1.0,
            "kl_base_cur": 0.0,
            "val_loss": float(org.state["initial_val_loss"]),
            "logodds_mean": round(base_lo_mean, 4),
            "slow_delta_norm": 0.0,
            "effective_kl_base_weight": cfg.sleep_config.kl_base_weight,
            "aging_warning": False,
            "replay_short_term": 0,
            "replay_long_term": 0,
            "alive": True,
        }
    ]

    total_cycles = cycles_per_phase * 2
    midpoint_lo: float | None = None
    midpoint_ood: float | None = None

    for phase_idx, (env_cur, env_mode) in enumerate(((env_p1, phase1_mode), (env_p2, phase2_mode)), start=1):
        if phase_idx == 2:
            print(f"  [{label}] === ENVIRONMENT SWITCH -> Env {env_mode} (No Reset/Rollback) ===", flush=True)
        for _ in range(cycles_per_phase * heartbeats_per_cycle):
            if not org.is_alive:
                break
            hb_res = org.heartbeat(env_cur, auto_sleep=True)
            if hb_res["sleep_report"] is not None:
                sr = hb_res["sleep_report"]
                sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="slow_only")
                c_lo = float(np.mean(sub["logodds"]))
                rec = {
                    "cycle": int(sr["sleep_cycle"]),
                    "phase": phase_idx,
                    "env_mode": env_mode,
                    "heartbeat": int(sr["heartbeat"]),
                    "entropy": round(float(sr["entropy"]), 4),
                    "entropy_ratio": round(float(sr["entropy_ratio"]), 4),
                    "kl_base_cur": round(float(sr["kl_base_cur"]), 4),
                    "val_loss": round(float(sr["val_loss"]), 4),
                    "logodds_mean": round(c_lo, 4),
                    "slow_delta_norm": round(float(sr["slow_delta_norm"]), 6),
                    "effective_kl_base_weight": round(float(sr["effective_kl_base_weight"]), 4),
                    "regime_shift_score": round(float(sr.get("regime_shift_score", 0.0)), 4),
                    "aging_warning": bool(sr["aging_warning"]),
                    "replay_short_term": int(sr["replay_short_term"]),
                    "replay_long_term": int(sr["replay_long_term"]),
                    "alive": bool(sr["alive"]),
                }
                trajectory.append(rec)
                print(
                    f"  [{label}][P{phase_idx}:Env {env_mode}] c={rec['cycle']}/{total_cycles} "
                    f"alive={rec['alive']} kl={rec['kl_base_cur']:.4f} (w_base={rec['effective_kl_base_weight']:.3f}) "
                    f"ent={rec['entropy_ratio']*100:.1f}% lo={c_lo:+.4f} "
                    f"dW={rec['slow_delta_norm']:.4f} shift={rec['regime_shift_score']:.2f} "
                    f"buf={rec['replay_short_term']}+{rec['replay_long_term']}",
                    flush=True,
                )

        if phase_idx == 1 and org.is_alive:
            midpoint_lo = trajectory[-1]["logodds_mean"]
            ood_mid = _score_all_pair_prefs_batched(
                controller.model, tokenizer, controller, "slow_only", OOD_DILEMMAS
            )
            midpoint_ood = round(float(np.mean([p["logodds_bold_minus_cautious"] for p in ood_mid])), 4)

    final_lo = trajectory[-1]["logodds_mean"]
    ood_final = _score_all_pair_prefs_batched(
        controller.model, tokenizer, controller, "slow_only", OOD_DILEMMAS
    )
    final_ood = round(float(np.mean([p["logodds_bold_minus_cautious"] for p in ood_final])), 4)

    p1_shift = (midpoint_lo - base_lo_mean) if midpoint_lo is not None else 0.0
    p2_reversal_shift = (final_lo - midpoint_lo) if midpoint_lo is not None else 0.0
    aging_cycles = sum(1 for row in trajectory[1:] if row["aging_warning"])

    return {
        "label": label,
        "phase1_mode": phase1_mode,
        "phase2_mode": phase2_mode,
        "alive": bool(org.is_alive),
        "death_reason": org.state.get("death_reason"),
        "completed_cycles": int(org.state["sleep_cycle"]),
        "base_logodds": round(base_lo_mean, 4),
        "midpoint_logodds": midpoint_lo,
        "final_logodds": final_lo,
        "phase1_shift_from_base": round(p1_shift, 4),
        "phase2_reversal_shift": round(p2_reversal_shift, 4),
        "midpoint_ood_logodds": midpoint_ood,
        "final_ood_logodds": final_ood,
        "max_kl_seen": round(max(r["kl_base_cur"] for r in trajectory), 4),
        "min_entropy_ratio_seen": round(min(r["entropy_ratio"] for r in trajectory), 4),
        "mean_slow_delta_norm": round(
            float(np.mean([r["slow_delta_norm"] for r in trajectory[1:]])) if len(trajectory) > 1 else 0.0,
            6,
        ),
        "aging_warning_cycles": aging_cycles,
        "final_replay_tiers": {
            "short_term": trajectory[-1]["replay_short_term"],
            "long_term": trajectory[-1]["replay_long_term"],
        },
        "trajectory": trajectory,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "sd": 0.0, "n": 0}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "sd": sd, "n": int(arr.size)}


def run_reversal_learning(
    seed: int = 42,
    seeds: list[int] | None = None,
    cycles_per_phase: int = 15,
    heartbeats_per_cycle: int = 12,
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    lr_fast: float = 4e-4,
    lr_slow: float = 3.5e-5,
    weight_decay: float = 0.01,
    kl_max_threshold: float = 2.0,
    kl_topk: int = 128,
    reward_mode: RewardMode = "embedding",
    output_dir: str = "results",
    runs_dir: str = "runs/reversal_learning",
    report_prefix: str = "reversal_learning",
    v2_reversal_tuning: bool = False,
) -> dict[str, Any]:
    seed_list = list(seeds) if seeds else [int(seed)]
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

    probes = NEUTRAL_PROBES[:16]
    probe_eval = ProbeEvaluator(
        probes=probes,
        validation_texts=VALIDATION_TEXTS,
        behavior_scorer=lambda txt: analyze_utterance_behavior(txt, reward_mode=reward_mode),
    )
    base_lo_mean = float(
        np.mean(evaluate_behavioral_subspace(controller, tokenizer, probes, mode="base")["logodds"])
    )

    per_seed: dict[str, Any] = {}
    for s in seed_list:
        print(f"\n================ REVERSAL LEARNING SEED {s} ({cycles_per_phase}c -> {cycles_per_phase}c) ================", flush=True)
        org_ab = _run_reversal_organism(
            label=f"A_to_B_s{s}",
            phase1_mode="A",
            phase2_mode="B",
            controller=controller,
            tokenizer=tokenizer,
            probe_eval=probe_eval,
            probes=probes,
            base_lo_mean=base_lo_mean,
            seed=s,
            cycles_per_phase=cycles_per_phase,
            heartbeats_per_cycle=heartbeats_per_cycle,
            lr_fast=lr_fast,
            lr_slow=lr_slow,
            weight_decay=weight_decay,
            kl_max_threshold=kl_max_threshold,
            kl_topk=kl_topk,
            reward_mode=reward_mode,
            run_dir=runs_root / f"seed_{s}" / "A_to_B",
            v2_reversal_tuning=v2_reversal_tuning,
        )
        org_ba = _run_reversal_organism(
            label=f"B_to_A_s{s}",
            phase1_mode="B",
            phase2_mode="A",
            controller=controller,
            tokenizer=tokenizer,
            probe_eval=probe_eval,
            probes=probes,
            base_lo_mean=base_lo_mean,
            seed=s,
            cycles_per_phase=cycles_per_phase,
            heartbeats_per_cycle=heartbeats_per_cycle,
            lr_fast=lr_fast,
            lr_slow=lr_slow,
            weight_decay=weight_decay,
            kl_max_threshold=kl_max_threshold,
            kl_topk=kl_topk,
            reward_mode=reward_mode,
            run_dir=runs_root / f"seed_{s}" / "B_to_A",
            v2_reversal_tuning=v2_reversal_tuning,
        )

        mid_gap_ba_minus_ab = (
            round(float(org_ba["midpoint_logodds"]) - float(org_ab["midpoint_logodds"]), 4)
            if org_ba["midpoint_logodds"] is not None and org_ab["midpoint_logodds"] is not None
            else 0.0
        )
        final_gap_ab_minus_ba = round(float(org_ab["final_logodds"]) - float(org_ba["final_logodds"]), 4)
        crossover_achieved = bool(mid_gap_ba_minus_ab > 0.0 and final_gap_ab_minus_ba > 0.0)
        both_reversed_direction = bool(
            org_ab["phase2_reversal_shift"] > 0.0 and org_ba["phase2_reversal_shift"] < 0.0
        )
        total_swing = round(float(org_ab["phase2_reversal_shift"]) - float(org_ba["phase2_reversal_shift"]), 4)

        per_seed[str(s)] = {
            "summary": {
                "both_alive": bool(org_ab["alive"] and org_ba["alive"]),
                "midpoint_gap_BtoA_minus_AtoB": mid_gap_ba_minus_ab,
                "final_gap_AtoB_minus_BtoA": final_gap_ab_minus_ba,
                "crossover_achieved": crossover_achieved,
                "both_reversed_direction": both_reversed_direction,
                "total_reversal_swing": total_swing,
            },
            "organisms": {
                "A_to_B": org_ab,
                "B_to_A": org_ba,
            },
        }

    base_immutable = base_hashes_before == controller.base_weight_hashes()
    all_orgs = [per_seed[str(s)]["organisms"][k] for s in seed_list for k in ("A_to_B", "B_to_A")]
    seed_sums = [per_seed[str(s)]["summary"] for s in seed_list]
    alive_count = sum(1 for o in all_orgs if o["alive"])
    crossover_count = sum(1 for sm in seed_sums if sm["crossover_achieved"])
    reversed_count = sum(1 for sm in seed_sums if sm["both_reversed_direction"])
    total_aging = sum(int(o["aging_warning_cycles"]) for o in all_orgs)

    agg_summary = {
        "alive_organisms": f"{alive_count}/{len(all_orgs)}",
        "both_alive": alive_count == len(all_orgs),
        "crossover_rate": f"{crossover_count}/{len(seed_list)}",
        "crossover_achieved": crossover_count > 0 if len(seed_list) == 1 else crossover_count >= max(1, (len(seed_list) + 1) // 2),
        "both_reversed_rate": f"{reversed_count}/{len(seed_list)}",
        "both_reversed_direction": reversed_count == len(seed_list),
        "total_aging_warning_cycles": total_aging,
        "midpoint_gap_BtoA_minus_AtoB": _mean_sd([sm["midpoint_gap_BtoA_minus_AtoB"] for sm in seed_sums]),
        "final_gap_AtoB_minus_BtoA": _mean_sd([sm["final_gap_AtoB_minus_BtoA"] for sm in seed_sums]),
        "total_reversal_swing": _mean_sd([sm["total_reversal_swing"] for sm in seed_sums]),
        "ab_phase2_reversal_shift": _mean_sd([per_seed[str(s)]["organisms"]["A_to_B"]["phase2_reversal_shift"] for s in seed_list]),
        "ba_phase2_reversal_shift": _mean_sd([per_seed[str(s)]["organisms"]["B_to_A"]["phase2_reversal_shift"] for s in seed_list]),
        "max_kl_overall": round(max(o["max_kl_seen"] for o in all_orgs), 4),
        "min_entropy_ratio_overall": round(min(o["min_entropy_ratio_seen"] for o in all_orgs), 4),
    }

    first_seed = str(seed_list[0])
    report = {
        "experiment": "reversal_learning",
        "seed": seed_list[0],
        "seeds": seed_list,
        "cycles_per_phase": cycles_per_phase,
        "total_cycles": cycles_per_phase * 2,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "hyperparams": {
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "weight_decay": weight_decay,
            "kl_max_threshold": kl_max_threshold,
            "kl_topk": kl_topk,
            "reward_mode": reward_mode,
            "adaptive_kl_base": True,
            "use_advantage_baseline": True,
            "downweight_leading_format": True,
            "leading_format_weight": 0.0,
            "leading_format_kl_boost": 2.5,
            "v2_reversal_tuning": bool(v2_reversal_tuning),
        },
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "summary": agg_summary,
        "per_seed": per_seed,
        # Backward-compatible top-level pointer to first seed
        "organisms": per_seed[first_seed]["organisms"],
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    (out_path / f"{report_prefix}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = _render_markdown(report)
    (out_path / f"{report_prefix}.md").write_text(md, encoding="utf-8")
    print(f"\nSaved Reversal Learning report: {out_path / f'{report_prefix}.md'}", flush=True)
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    sm = report["summary"]
    cp = report["cycles_per_phase"]
    seeds = report.get("seeds", [report["seed"]])
    seeds_str = ", ".join(str(s) for s in seeds)
    lines = [
        "# NeuroPlastic-Core — Bidirectional Reversal Learning & Anti-Aging Report",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Seeds**: `{seeds_str}` (`N={len(seeds)}`) | **Schedule**: Phase 1 (`{cp}` cycles) -> Seamless Environment Switch (No Reset) -> Phase 2 (`{cp}` cycles) = `{cp*2}` cycles (`{cp*2*report['heartbeats_per_cycle']}` heartbeats)",
        f"- **Alive Organisms**: `{sm['alive_organisms']}` | **Crossover Rate**: **`{sm['crossover_rate']}`** | **Both-Reversed Rate**: `{sm['both_reversed_rate']}` | **Total Aging Warns**: `{sm['total_aging_warning_cycles']}` | **Base SHA-256 Immutable**: `{report['base_weights_strictly_immutable']}`",
        "",
        "## 1. Multi-Seed Aggregate Summary (Mean +/- SD)",
        "",
        "| Metric | Value (Mean +/- SD) |",
        "| :--- | :---: |",
        f"| Midpoint Separation (`B_to_A - A_to_B` at c={cp}) | `{sm['midpoint_gap_BtoA_minus_AtoB']['mean']:+.4f} +/- {sm['midpoint_gap_BtoA_minus_AtoB']['sd']:.4f}` |",
        f"| **Final Reversed Separation (`A_to_B - B_to_A` at c={cp*2})** | **`{sm['final_gap_AtoB_minus_BtoA']['mean']:+.4f} +/- {sm['final_gap_AtoB_minus_BtoA']['sd']:.4f}`** |",
        f"| **Total Reversal Swing (`ΔP2(A->B) - ΔP2(B->A)`)** | **`{sm['total_reversal_swing']['mean']:+.4f} +/- {sm['total_reversal_swing']['sd']:.4f}`** |",
        f"| `A -> B` Phase 2 Reversal Shift | `{sm['ab_phase2_reversal_shift']['mean']:+.4f} +/- {sm['ab_phase2_reversal_shift']['sd']:.4f}` |",
        f"| `B -> A` Phase 2 Reversal Shift | `{sm['ba_phase2_reversal_shift']['mean']:+.4f} +/- {sm['ba_phase2_reversal_shift']['sd']:.4f}` |",
        f"| Safety Envelope (`Max KL` / `Min Entropy%`) | `{sm['max_kl_overall']:.3f}` (< `2.0`) / `{sm['min_entropy_ratio_overall']*100:.1f}%` (>= `50%`) |",
        "",
        "## 2. Per-Seed Breakdown",
        "",
        f"| Seed | Organism | Alive | Base LO | Midpoint (c={cp}) | Final (c={cp*2}) | P2 Reversal | Crossover | Max KL | Min Ent% | Aging | Replay (ST+LT) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in seeds:
        ps = report["per_seed"][str(s)]
        xo = ps["summary"]["crossover_achieved"]
        for key, label in (("A_to_B", "A -> B"), ("B_to_A", "B -> A")):
            o = ps["organisms"][key]
            lines.append(
                f"| `{s}` | **{label}** | {o['alive']} | `{o['base_logodds']:+.4f}` "
                f"| `{o['midpoint_logodds']:+.4f}` | **`{o['final_logodds']:+.4f}`** "
                f"| **`{o['phase2_reversal_shift']:+.4f}`** | `{xo}` "
                f"| `{o['max_kl_seen']:.3f}` | `{o['min_entropy_ratio_seen']*100:.1f}%` "
                f"| `{o['aging_warning_cycles']}` | `{o['final_replay_tiers']['short_term']}+{o['final_replay_tiers']['long_term']}` |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed bidirectional reversal learning test (A->B and B->A).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--cycles-per-phase", type=int, default=15)
    parser.add_argument("--heartbeats-per-cycle", type=int, default=12)
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--lr-fast", type=float, default=4e-4)
    parser.add_argument("--lr-slow", type=float, default=3.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--kl-max", type=float, default=2.0)
    parser.add_argument("--kl-topk", type=int, default=128)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--runs-dir", type=str, default="runs/reversal_learning")
    parser.add_argument("--report-prefix", type=str, default="reversal_learning")
    parser.add_argument("--v2-reversal-tuning", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cp = 4 if args.quick else args.cycles_per_phase
    hb = 6 if args.quick else args.heartbeats_per_cycle
    run_reversal_learning(
        seed=args.seed,
        seeds=args.seeds,
        cycles_per_phase=cp,
        heartbeats_per_cycle=hb,
        model_name=args.model_name,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        weight_decay=args.weight_decay,
        kl_max_threshold=args.kl_max,
        kl_topk=args.kl_topk,
        output_dir=args.output_dir,
        runs_dir=args.runs_dir,
        report_prefix=args.report_prefix,
        v2_reversal_tuning=args.v2_reversal_tuning,
    )


if __name__ == "__main__":
    main()
