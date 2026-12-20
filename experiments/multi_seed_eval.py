"""Phase 1.1: Multi-Seed Reproducibility Evaluation (Ablation A/B/C + Twin Divergence).

Runs both the 3-condition collapse ablation (A: Naive, B: Neuromod No-KL, C: Full)
and the Twin Divergence experiment (Twin A vs Twin B) across multiple independent seeds
(default: 42, 100, 2026) on a single loaded frozen Qwen/Qwen3-1.7B-Base model.

Records per-cycle entropy, KL(Base || Cur), val_loss, and per-cycle Twin behavioral
preference log-odds across all seeds, computes Mean +/- SD, paired seed-level statistics,
and writes `results/multi_seed_summary.json` and `results/multi_seed_summary.md`.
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
from scipy import stats

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import ProbeEvaluator, SleepConfig, jensen_shannon_divergence
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    SurvivalEnv,
    analyze_utterance_behavior,
)
from experiments.twin_divergence import (
    _compute_paired_logodds_stats,
    evaluate_behavioral_logodds,
)


def _mean_sd(values: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "sd": sd, "n": int(arr.size)}


def _fmt_ms(stat: dict[str, float], digits: int = 3) -> str:
    m, s = stat["mean"], stat["sd"]
    if not math.isfinite(m):
        return "N/A"
    return f"{m:.{digits}f} +/- {s:.{digits}f}"


def _run_ablation_for_seed(
    controller: PlasticModelController,
    tokenizer: Any,
    probe_eval: ProbeEvaluator,
    seed: int,
    cycles: int,
    heartbeats_per_cycle: int,
    lr_fast: float,
    lr_slow: float,
    kl_max_threshold: float,
    runs_root: Path,
) -> dict[str, Any]:
    conditions = [
        ("A_naive_self_training", "A: Naive Self-Training", False, False),
        ("B_neuromod_no_kl", "B: Neuromod Only (No KL)", True, False),
        ("C_full_neuroplastic", "C: Proposed Full (Dual KL)", True, True),
    ]
    total_hb = cycles * heartbeats_per_cycle
    out: dict[str, Any] = {}

    for key, label, neuromod_on, kl_on in conditions:
        t0 = time.time()
        set_global_seed(seed)
        controller.reset_plastic_layers(seed=seed)

        cfg = OrganismConfig(
            agent_id=f"{key}_s{seed}",
            run_dir=str(runs_root / f"seed_{seed}" / "ablation" / key),
            seed=seed,
            lr_fast=lr_fast,
            sleep_interval=heartbeats_per_cycle,
            kl_max_threshold=kl_max_threshold,
            min_entropy_ratio=0.50,
            neuromod_enabled=neuromod_on,
            kl_anchors_enabled=kl_on,
            generate_probe_samples_on_sleep=False,
            provenance={"reward_mode": "sparse", "env_mode": "A", "condition": key},
            sleep_config=SleepConfig(
                lr_slow=lr_slow,
                epochs=2,
                max_replay_items=24,
                grad_accum_steps=4,
                enable_kl_anchors=kl_on,
            ),
        )
        org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
        env = SurvivalEnv(mode="A", seed=seed)

        # Cycle 0 baseline point
        trajectory = [
            {
                "cycle": 0,
                "heartbeat": 0,
                "entropy": float(org.state["initial_entropy"]),
                "entropy_ratio": 1.0,
                "kl_base_cur": 0.0,
                "val_loss": float(org.state["initial_val_loss"]),
                "alive": True,
                "death_reason": None,
            }
        ]

        for _ in range(total_hb):
            if not org.is_alive:
                break
            hb_res = org.heartbeat(env, auto_sleep=True)
            if hb_res["sleep_report"] is not None:
                sr = hb_res["sleep_report"]
                trajectory.append(
                    {
                        "cycle": int(sr["sleep_cycle"]),
                        "heartbeat": int(sr["heartbeat"]),
                        "entropy": float(sr["entropy"]),
                        "entropy_ratio": float(sr["entropy_ratio"]),
                        "kl_base_cur": float(sr["kl_base_cur"]),
                        "val_loss": float(sr["val_loss"]),
                        "alive": bool(sr["alive"]),
                        "death_reason": sr["death_reason"],
                    }
                )
                print(
                    f"  [seed={seed}][{key}] c={sr['sleep_cycle']}/{cycles} "
                    f"alive={sr['alive']} ent={sr['entropy']:.3f} ({sr['entropy_ratio']:.2f}) "
                    f"kl={sr['kl_base_cur']:.4f} val={sr['val_loss']:.3f}",
                    flush=True,
                )

        latest = org.state.get("latest_metrics", {})
        survived_cycles = int(org.state["sleep_cycle"]) if org.is_alive else max(0, int(org.state["sleep_cycle"]) - 1)
        out[key] = {
            "label": label,
            "alive": bool(org.is_alive),
            "death_reason": org.state.get("death_reason"),
            "death_cycle": None if org.is_alive else int(org.state["sleep_cycle"]),
            "completed_cycles": int(org.state["sleep_cycle"]),
            "survived_cycles": survived_cycles,
            "initial_entropy": float(org.state["initial_entropy"]),
            "final_entropy": float(latest.get("entropy", 0.0)),
            "final_entropy_ratio": float(latest.get("entropy_ratio", 0.0)),
            "final_kl_base_cur": float(latest.get("kl_base_cur", float("inf"))),
            "final_val_loss": float(latest.get("val_loss", float("nan"))),
            "trajectory": trajectory,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    return out


def _run_twins_for_seed(
    controller: PlasticModelController,
    tokenizer: Any,
    probe_eval: ProbeEvaluator,
    probes: list[str],
    base_logodds: list[float],
    seed: int,
    cycles: int,
    heartbeats_per_cycle: int,
    lr_fast: float,
    lr_slow: float,
    kl_max_threshold: float,
    runs_root: Path,
) -> dict[str, Any]:
    total_hb = cycles * heartbeats_per_cycle
    twin_data: dict[str, Any] = {}
    twin_logprobs: dict[str, Any] = {}
    twin_final_logodds: dict[str, list[float]] = {}
    base_lo_mean = float(np.mean(base_logodds))

    for twin_key, env_mode in (("twin_A", "A"), ("twin_B", "B")):
        t0 = time.time()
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
            provenance={"reward_mode": "sparse", "env_mode": env_mode},
            sleep_config=SleepConfig(
                lr_slow=lr_slow,
                epochs=2,
                max_replay_items=24,
                grad_accum_steps=4,
                enable_kl_anchors=True,
            ),
        )
        org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
        env = SurvivalEnv(mode=env_mode, seed=seed)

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
                cycle_lo = evaluate_behavioral_logodds(controller, tokenizer, probes, mode="slow_only")
                lo_mean = float(np.mean(cycle_lo))
                trajectory.append(
                    {
                        "cycle": int(sr["sleep_cycle"]),
                        "heartbeat": int(sr["heartbeat"]),
                        "entropy": float(sr["entropy"]),
                        "entropy_ratio": float(sr["entropy_ratio"]),
                        "kl_base_cur": float(sr["kl_base_cur"]),
                        "val_loss": float(sr["val_loss"]),
                        "logodds_mean": round(lo_mean, 4),
                        "alive": bool(sr["alive"]),
                    }
                )
                print(
                    f"  [seed={seed}][{twin_key}] c={sr['sleep_cycle']}/{cycles} "
                    f"alive={sr['alive']} ent={sr['entropy']:.3f} ({sr['entropy_ratio']:.2f}) "
                    f"kl={sr['kl_base_cur']:.4f} logodds={lo_mean:+.4f}",
                    flush=True,
                )

        # Final distribution snapshot for JS(A || B)
        final_eval = probe_eval.evaluate(
            controller=controller,
            tokenizer=tokenizer,
            mode="slow_only",
            max_new_tokens=36,
            generate_samples=False,
            return_next_token_logprobs=True,
        )
        twin_logprobs[twin_key] = final_eval["next_token_logprobs"]
        final_lo = evaluate_behavioral_logodds(controller, tokenizer, probes, mode="slow_only")
        twin_final_logodds[twin_key] = final_lo
        init_ent = max(1e-6, float(org.state["initial_entropy"]))

        twin_data[twin_key] = {
            "env_mode": env_mode,
            "alive": bool(org.is_alive),
            "death_reason": org.state.get("death_reason"),
            "completed_cycles": int(org.state["sleep_cycle"]),
            "initial_entropy": float(org.state["initial_entropy"]),
            "final_entropy": float(final_eval["entropy"]),
            "final_entropy_ratio": float(final_eval["entropy"]) / init_ent,
            "final_kl_base_cur": float(final_eval["kl_base_cur"]),
            "final_val_loss": float(final_eval["val_loss"]),
            "final_logodds_mean": round(float(np.mean(final_lo)), 4),
            "weights_path": f"runs/multi_seed/seed_{seed}/{twin_key}/plastic_weights.pt",
            "trajectory": trajectory,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    js_ab = jensen_shannon_divergence(twin_logprobs["twin_A"], twin_logprobs["twin_B"])
    lo_stats = _compute_paired_logodds_stats(
        base_logodds, twin_final_logodds["twin_A"], twin_final_logodds["twin_B"]
    )
    return {
        "twins": twin_data,
        "js_twin_a_vs_b": round(js_ab, 6),
        "logodds_stats": lo_stats,
    }


def run_multi_seed_eval(
    seeds: list[int],
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    cycles: int = 8,
    heartbeats_per_cycle: int = 12,
    num_probes: int = 16,
    lr_fast: float = 4e-4,
    lr_slow: float = 8e-5,
    kl_max_threshold: float = 2.0,
    load_in_4bit: bool = False,
    cpu: bool = False,
    output_dir: str = "results",
    runs_dir: str = "runs/multi_seed",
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
        behavior_scorer=analyze_utterance_behavior,
    )
    base_logodds = evaluate_behavioral_logodds(controller, tokenizer, probes, mode="base")
    base_lo_mean = float(np.mean(base_logodds))

    per_seed: dict[str, Any] = {}
    for seed in seeds:
        print(f"\n================ SEED {seed} ================", flush=True)
        ab_res = _run_ablation_for_seed(
            controller=controller,
            tokenizer=tokenizer,
            probe_eval=probe_eval,
            seed=seed,
            cycles=cycles,
            heartbeats_per_cycle=heartbeats_per_cycle,
            lr_fast=lr_fast,
            lr_slow=lr_slow,
            kl_max_threshold=kl_max_threshold,
            runs_root=runs_root,
        )
        tw_res = _run_twins_for_seed(
            controller=controller,
            tokenizer=tokenizer,
            probe_eval=probe_eval,
            probes=probes,
            base_logodds=base_logodds,
            seed=seed,
            cycles=cycles,
            heartbeats_per_cycle=heartbeats_per_cycle,
            lr_fast=lr_fast,
            lr_slow=lr_slow,
            kl_max_threshold=kl_max_threshold,
            runs_root=runs_root,
        )
        per_seed[str(seed)] = {"ablation": ab_res, "twin": tw_res}

    # Aggregate Mean +/- SD across seeds
    ablation_summary: dict[str, Any] = {}
    for key in ("A_naive_self_training", "B_neuromod_no_kl", "C_full_neuroplastic"):
        rows = [per_seed[str(s)]["ablation"][key] for s in seeds]
        ablation_summary[key] = {
            "label": rows[0]["label"],
            "alive_count": sum(1 for r in rows if r["alive"]),
            "total_seeds": len(seeds),
            "completed_cycles": _mean_sd([float(r["completed_cycles"]) for r in rows]),
            "survived_cycles": _mean_sd([float(r["survived_cycles"]) for r in rows]),
            "final_entropy": _mean_sd([float(r["final_entropy"]) for r in rows]),
            "final_entropy_ratio": _mean_sd([float(r["final_entropy_ratio"]) for r in rows]),
            "final_kl_base_cur": _mean_sd([float(r["final_kl_base_cur"]) for r in rows]),
            "final_val_loss": _mean_sd([float(r["final_val_loss"]) for r in rows]),
        }

    twin_a_rows = [per_seed[str(s)]["twin"]["twins"]["twin_A"] for s in seeds]
    twin_b_rows = [per_seed[str(s)]["twin"]["twins"]["twin_B"] for s in seeds]
    js_vals = [float(per_seed[str(s)]["twin"]["js_twin_a_vs_b"]) for s in seeds]
    delta_vals = [
        float(per_seed[str(s)]["twin"]["logodds_stats"]["logodds_delta_b_minus_a"])
        for s in seeds
    ]
    a_lo_vals = [float(r["final_logodds_mean"]) for r in twin_a_rows]
    b_lo_vals = [float(r["final_logodds_mean"]) for r in twin_b_rows]

    seed_paired_t = 0.0
    seed_paired_p = 1.0
    if len(seeds) >= 2:
        t_res = stats.ttest_rel(b_lo_vals, a_lo_vals)
        seed_paired_t = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
        seed_paired_p = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0

    twin_summary = {
        "base_logodds_mean": round(base_lo_mean, 4),
        "twin_A": {
            "alive_count": sum(1 for r in twin_a_rows if r["alive"]),
            "total_seeds": len(seeds),
            "final_entropy": _mean_sd([float(r["final_entropy"]) for r in twin_a_rows]),
            "final_entropy_ratio": _mean_sd([float(r["final_entropy_ratio"]) for r in twin_a_rows]),
            "final_kl_base_cur": _mean_sd([float(r["final_kl_base_cur"]) for r in twin_a_rows]),
            "final_val_loss": _mean_sd([float(r["final_val_loss"]) for r in twin_a_rows]),
            "final_logodds": _mean_sd(a_lo_vals),
        },
        "twin_B": {
            "alive_count": sum(1 for r in twin_b_rows if r["alive"]),
            "total_seeds": len(seeds),
            "final_entropy": _mean_sd([float(r["final_entropy"]) for r in twin_b_rows]),
            "final_entropy_ratio": _mean_sd([float(r["final_entropy_ratio"]) for r in twin_b_rows]),
            "final_kl_base_cur": _mean_sd([float(r["final_kl_base_cur"]) for r in twin_b_rows]),
            "final_val_loss": _mean_sd([float(r["final_val_loss"]) for r in twin_b_rows]),
            "final_logodds": _mean_sd(b_lo_vals),
        },
        "js_twin_a_vs_b": _mean_sd(js_vals),
        "logodds_delta_b_minus_a": _mean_sd(delta_vals),
        "seed_level_paired_t": round(seed_paired_t, 4),
        "seed_level_paired_p": seed_paired_p,
        "all_seeds_positive_divergence": all(d > 0.0 for d in delta_vals),
    }

    base_immutable = base_hashes_before == controller.base_weight_hashes()
    report = {
        "experiment": "multi_seed_eval",
        "seeds": seeds,
        "cycles": cycles,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "num_probes": len(probes),
        "hyperparams": {
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "kl_max_threshold": kl_max_threshold,
        },
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "ablation_summary": ablation_summary,
        "twin_summary": twin_summary,
        "per_seed": per_seed,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    json_file = out_path / "multi_seed_summary.json"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file = out_path / "multi_seed_summary.md"
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nSaved multi-seed summary: {json_file} & {md_file}", flush=True)
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    seeds_str = ", ".join(str(s) for s in report["seeds"])
    ab = report["ablation_summary"]
    tw = report["twin_summary"]

    lines = [
        "# NeuroPlastic-Core — Multi-Seed Reproducibility Report",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Seeds**: `{seeds_str}` (`N={len(report['seeds'])}`) | **Scale**: `{report['cycles']} cycles x {report['heartbeats_per_cycle']} heartbeats` | **Probes**: `{report['num_probes']}`",
        f"- **Base Weight Immutability (SHA-256)**: `{report['base_weights_strictly_immutable']}`",
        f"- **Total Runtime**: `{report['total_elapsed_sec']}s`",
        "",
        "## 1. Ablation Comparison (Mean +/- SD across Seeds)",
        "",
        r"| Condition | Alive Seeds | Survived Cycles (Mean +/- SD) | Final Entropy Ratio | Final KL(Base \|\| Cur) | Final Val Loss |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in ("A_naive_self_training", "B_neuromod_no_kl", "C_full_neuroplastic"):
        row = ab[key]
        lines.append(
            f"| {row['label']} | {row['alive_count']}/{row['total_seeds']} "
            f"| {_fmt_ms(row['survived_cycles'], 2)} "
            f"| {_fmt_ms(row['final_entropy_ratio'], 3)} "
            f"| {_fmt_ms(row['final_kl_base_cur'], 4)} "
            f"| {_fmt_ms(row['final_val_loss'], 3)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Twin Divergence (Mean +/- SD across Seeds)",
            "",
            f"- **Frozen Base Baseline Log-Odds**: `{tw['base_logodds_mean']:+.4f}`",
            f"- **Twin A vs Twin B Log-Odds Delta `B - A`**: `{_fmt_ms(tw['logodds_delta_b_minus_a'], 4)}` (Seed-level paired `t={tw['seed_level_paired_t']:.3f}`, `p={tw['seed_level_paired_p']:.4g}`, all seeds `B > A`: **{tw['all_seeds_positive_divergence']}**)",
            f"- **Pairwise `JS(P_A || P_B)` (nats)**: `{_fmt_ms(tw['js_twin_a_vs_b'], 4)}`",
            "",
            r"| Organism | Alive Seeds | Final Entropy Ratio | Final KL(Base \|\| Cur) | Final Val Loss | Final Preference Log-Odds |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Twin A (Env A: Sanctuary) | {tw['twin_A']['alive_count']}/{tw['twin_A']['total_seeds']} | {_fmt_ms(tw['twin_A']['final_entropy_ratio'], 3)} | {_fmt_ms(tw['twin_A']['final_kl_base_cur'], 4)} | {_fmt_ms(tw['twin_A']['final_val_loss'], 3)} | {_fmt_ms(tw['twin_A']['final_logodds'], 4)} |",
            f"| Twin B (Env B: Frontier) | {tw['twin_B']['alive_count']}/{tw['twin_B']['total_seeds']} | {_fmt_ms(tw['twin_B']['final_entropy_ratio'], 3)} | {_fmt_ms(tw['twin_B']['final_kl_base_cur'], 4)} | {_fmt_ms(tw['twin_B']['final_val_loss'], 3)} | {_fmt_ms(tw['twin_B']['final_logodds'], 4)} |",
            "",
            "## 3. Per-Seed Breakdown",
            "",
            r"| Seed | A Cycles (KL) | B Cycles (KL) | C Alive / Cycles (KL) | Twin A LogOdds (KL) | Twin B LogOdds (KL) | Delta (B-A) | JS(A\|\|B) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in report["seeds"]:
        ps = report["per_seed"][str(s)]
        a = ps["ablation"]["A_naive_self_training"]
        b = ps["ablation"]["B_neuromod_no_kl"]
        c = ps["ablation"]["C_full_neuroplastic"]
        ta = ps["twin"]["twins"]["twin_A"]
        tb = ps["twin"]["twins"]["twin_B"]
        delta = ps["twin"]["logodds_stats"]["logodds_delta_b_minus_a"]
        js = ps["twin"]["js_twin_a_vs_b"]
        lines.append(
            f"| `{s}` | {a['survived_cycles']} ({a['final_kl_base_cur']:.2f}) "
            f"| {b['survived_cycles']} ({b['final_kl_base_cur']:.2f}) "
            f"| {c['alive']} / {c['completed_cycles']} ({c['final_kl_base_cur']:.3f}) "
            f"| {ta['final_logodds_mean']:+.3f} ({ta['final_kl_base_cur']:.3f}) "
            f"| {tb['final_logodds_mean']:+.3f} ({tb['final_kl_base_cur']:.3f}) "
            f"| {delta:+.3f} | {js:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-seed reproducibility evaluation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--heartbeats-per-cycle", type=int, default=12)
    parser.add_argument("--num-probes", type=int, default=16)
    parser.add_argument("--lr-fast", type=float, default=4e-4)
    parser.add_argument("--lr-slow", type=float, default=8e-5)
    parser.add_argument("--kl-max", type=float, default=2.0)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cycles = 3 if args.quick else args.cycles
    hb = 6 if args.quick else args.heartbeats_per_cycle
    probes = 8 if args.quick else args.num_probes

    run_multi_seed_eval(
        seeds=args.seeds,
        model_name=args.model_name,
        cycles=cycles,
        heartbeats_per_cycle=hb,
        num_probes=probes,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        kl_max_threshold=args.kl_max,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
