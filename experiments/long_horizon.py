"""Phase 1.2: 30-Cycle Long-Horizon Equilibrium Test (360 Heartbeats).

Runs the proposed full NeuroPlastic-Core architecture (Condition C) for 30 continuous
sleep cycles (12 heartbeats/cycle = 360 heartbeats) to test whether KL(Base || Cur) and
entropy reach a bounded dynamic equilibrium rather than diverging over long horizons.

Writes `results/long_horizon.json` and `results/long_horizon.md`.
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
    SurvivalEnv,
    analyze_utterance_behavior,
)
from experiments.twin_divergence import evaluate_behavioral_logodds


def run_long_horizon(
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    seed: int = 42,
    env_mode: str = "A",
    cycles: int = 30,
    heartbeats_per_cycle: int = 12,
    num_probes: int = 16,
    lr_fast: float = 4e-4,
    lr_slow: float = 2e-5,
    sleep_epochs: int = 1,
    weight_decay: float = 0.01,
    kl_max_threshold: float = 2.0,
    load_in_4bit: bool = False,
    cpu: bool = False,
    output_dir: str = "results",
    runs_dir: str = "runs/long_horizon",
) -> dict[str, Any]:
    t0 = time.time()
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

    probes = NEUTRAL_PROBES[:num_probes]
    probe_eval = ProbeEvaluator(
        probes=probes,
        validation_texts=VALIDATION_TEXTS,
        behavior_scorer=analyze_utterance_behavior,
    )

    cfg = OrganismConfig(
        agent_id=f"long_horizon_{env_mode}_s{seed}",
        run_dir=str(runs_root / f"env_{env_mode}_s{seed}"),
        seed=seed,
        lr_fast=lr_fast,
        sleep_interval=heartbeats_per_cycle,
        kl_max_threshold=kl_max_threshold,
        min_entropy_ratio=0.50,
        neuromod_enabled=True,
        kl_anchors_enabled=True,
        generate_probe_samples_on_sleep=False,
        sleep_config=SleepConfig(
            lr_slow=lr_slow,
            weight_decay=weight_decay,
            epochs=sleep_epochs,
            max_replay_items=24,
            grad_accum_steps=4,
            enable_kl_anchors=True,
        ),
    )
    org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
    env = SurvivalEnv(mode=env_mode, seed=seed)  # type: ignore[arg-type]

    base_lo = float(np.mean(evaluate_behavioral_logodds(controller, tokenizer, probes, mode="base")))
    trajectory: list[dict[str, Any]] = [
        {
            "cycle": 0,
            "heartbeat": 0,
            "entropy": float(org.state["initial_entropy"]),
            "entropy_ratio": 1.0,
            "kl_base_cur": 0.0,
            "val_loss": float(org.state["initial_val_loss"]),
            "logodds_mean": round(base_lo, 4),
            "slow_fro_norm": 0.0,
            "fast_fro_norm": 0.0,
            "sleep_kl_prev": 0.0,
            "sleep_kl_base": 0.0,
            "alive": True,
            "death_reason": None,
        }
    ]

    total_hb = cycles * heartbeats_per_cycle
    print(f"=== Long-Horizon Test: {cycles} cycles x {heartbeats_per_cycle} hb = {total_hb} hb ===", flush=True)
    for _ in range(total_hb):
        if not org.is_alive:
            break
        hb_res = org.heartbeat(env, auto_sleep=True)
        if hb_res["sleep_report"] is not None:
            sr = hb_res["sleep_report"]
            lo = float(np.mean(evaluate_behavioral_logodds(controller, tokenizer, probes, mode="slow_only")))
            ss = sr.get("sleep_stats", {})
            norms = sr.get("plastic_norms", {})
            row = {
                "cycle": int(sr["sleep_cycle"]),
                "heartbeat": int(sr["heartbeat"]),
                "entropy": float(sr["entropy"]),
                "entropy_ratio": float(sr["entropy_ratio"]),
                "kl_base_cur": float(sr["kl_base_cur"]),
                "val_loss": float(sr["val_loss"]),
                "logodds_mean": round(lo, 4),
                "slow_fro_norm": float(norms.get("slow_fro_norm", 0.0)),
                "fast_fro_norm": float(norms.get("fast_fro_norm", 0.0)),
                "sleep_kl_prev": float(ss.get("sleep_kl_prev", 0.0)),
                "sleep_kl_base": float(ss.get("sleep_kl_base", 0.0)),
                "alive": bool(sr["alive"]),
                "death_reason": sr["death_reason"],
            }
            trajectory.append(row)
            print(
                f"  [long] c={row['cycle']:2d}/{cycles} hb={row['heartbeat']:3d} "
                f"alive={row['alive']} ent={row['entropy']:.3f} ({row['entropy_ratio']:.3f}) "
                f"kl={row['kl_base_cur']:.4f} val={row['val_loss']:.3f} "
                f"slow_norm={row['slow_fro_norm']:.3f} logodds={row['logodds_mean']:+.3f}",
                flush=True,
            )

    # Equilibrium statistics over second half (cycles >= cycles // 2)
    half = max(1, cycles // 2)
    late_rows = [r for r in trajectory if r["cycle"] >= half]
    late_kls = [r["kl_base_cur"] for r in late_rows]
    late_ents = [r["entropy_ratio"] for r in late_rows]
    kl_slope = (
        float(np.polyfit([r["cycle"] for r in late_rows], late_kls, 1)[0])
        if len(late_rows) >= 2
        else 0.0
    )

    base_immutable = base_hashes_before == controller.base_weight_hashes()
    report = {
        "experiment": "long_horizon",
        "seed": seed,
        "env_mode": env_mode,
        "cycles_target": cycles,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "total_heartbeats_target": total_hb,
        "completed_cycles": int(org.state["sleep_cycle"]),
        "completed_heartbeats": int(org.state["heartbeat"]),
        "alive": bool(org.is_alive),
        "death_reason": org.state.get("death_reason"),
        "hyperparams": {
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "sleep_epochs": sleep_epochs,
            "weight_decay": weight_decay,
            "kl_max_threshold": kl_max_threshold,
        },
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "equilibrium_stats": {
            "max_kl_observed": round(max(r["kl_base_cur"] for r in trajectory), 4),
            "min_entropy_ratio_observed": round(min(r["entropy_ratio"] for r in trajectory), 4),
            "second_half_kl_mean": round(float(np.mean(late_kls)), 4) if late_kls else 0.0,
            "second_half_kl_sd": round(float(np.std(late_kls, ddof=1)), 4) if len(late_kls) > 1 else 0.0,
            "second_half_kl_slope_per_cycle": round(kl_slope, 5),
            "second_half_entropy_ratio_mean": round(float(np.mean(late_ents)), 4) if late_ents else 0.0,
            "survived_all_cycles": bool(org.is_alive and int(org.state["sleep_cycle"]) == cycles),
        },
        "trajectory": trajectory,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    json_file = out_path / "long_horizon.json"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file = out_path / "long_horizon.md"
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nSaved long-horizon report: {json_file} & {md_file}", flush=True)
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    eq = report["equilibrium_stats"]
    lines = [
        "# NeuroPlastic-Core — 30-Cycle Long-Horizon Equilibrium Report",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Seed**: `{report['seed']}` | **Env Mode**: `{report['env_mode']}` | **Scale**: `{report['cycles_target']} cycles x {report['heartbeats_per_cycle']} heartbeats = {report['total_heartbeats_target']} heartbeats`",
        f"- **Alive**: `{report['alive']}` (`{report['completed_cycles']}/{report['cycles_target']}` cycles) | **Base Immutability**: `{report['base_weights_strictly_immutable']}`",
        f"- **Total Runtime**: `{report['total_elapsed_sec']}s`",
        "",
        "## Equilibrium Summary (Second Half: Cycles 15..30)",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| Max `KL(Base || Cur)` Observed | `{eq['max_kl_observed']:.4f}` (limit `{report['hyperparams']['kl_max_threshold']:.2f}`) |",
        f"| Second-Half KL Mean +/- SD | `{eq['second_half_kl_mean']:.4f} +/- {eq['second_half_kl_sd']:.4f}` |",
        f"| Second-Half KL Linear Slope / Cycle | `{eq['second_half_kl_slope_per_cycle']:+.5f}` |",
        f"| Min Entropy Ratio Observed | `{eq['min_entropy_ratio_observed']:.3f}` (floor `0.500`) |",
        f"| Second-Half Entropy Ratio Mean | `{eq['second_half_entropy_ratio_mean']:.3f}` |",
        "",
        "## Per-Cycle Trajectory",
        "",
        r"| Cycle | Heartbeat | Entropy | Ratio | KL(Base \|\| Cur) | Val Loss | Slow Fro Norm | Log-Odds | Alive |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["trajectory"]:
        lines.append(
            f"| {r['cycle']} | {r['heartbeat']} | {r['entropy']:.3f} | {r['entropy_ratio']:.3f} "
            f"| {r['kl_base_cur']:.4f} | {r['val_loss']:.3f} | {r['slow_fro_norm']:.3f} "
            f"| {r['logodds_mean']:+.3f} | {r['alive']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30-cycle long-horizon equilibrium test.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-mode", type=str, choices=("A", "B"), default="A")
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--heartbeats-per-cycle", type=int, default=12)
    parser.add_argument("--num-probes", type=int, default=16)
    parser.add_argument("--lr-fast", type=float, default=4e-4)
    parser.add_argument("--lr-slow", type=float, default=2e-5)
    parser.add_argument("--sleep-epochs", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--kl-max", type=float, default=2.0)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cycles = 6 if args.quick else args.cycles
    hb = 6 if args.quick else args.heartbeats_per_cycle

    run_long_horizon(
        model_name=args.model_name,
        seed=args.seed,
        env_mode=args.env_mode,
        cycles=cycles,
        heartbeats_per_cycle=hb,
        num_probes=args.num_probes,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        sleep_epochs=args.sleep_epochs,
        weight_decay=args.weight_decay,
        kl_max_threshold=args.kl_max,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
