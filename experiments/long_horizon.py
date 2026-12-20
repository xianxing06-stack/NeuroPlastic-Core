"""Long-Horizon Equilibrium & Ultra-Long (100-Cycle / 1,200-Heartbeat) Longevity Test.

Runs the full NeuroPlastic-Core architecture (Top-128 KL cache, adaptive Base-KL brake,
2-tier short/long-term reservoir replay, metaplastic regime-shift decay, Advantage EMA,
format-token 0.0 reward + 2.5x Base-KL boost, non-lethal aging monitor) over 30 or 100
continuous sleep cycles (with optional mid-run seamless environment switch, e.g. 50c->50c).

Writes `results/<report_prefix>.json` and `results/<report_prefix>.md`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
from experiments.twin_divergence import evaluate_behavioral_logodds


def _vram_stats_mb() -> tuple[float, float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0, 0.0
    alloc = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    resv = torch.cuda.memory_reserved() / (1024.0 * 1024.0)
    peak = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return round(alloc, 1), round(resv, 1), round(peak, 1)


def run_long_horizon(
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    seed: int = 42,
    env_mode: str = "A",
    switch_cycle: int | None = None,
    cycles: int = 30,
    heartbeats_per_cycle: int = 12,
    num_probes: int = 16,
    lr_fast: float = 4e-4,
    lr_slow: float = 3.0e-5,
    sleep_epochs: int = 1,
    weight_decay: float = 0.01,
    kl_max_threshold: float = 2.0,
    kl_topk: int = 128,
    reward_mode: RewardMode = "embedding",
    adaptive_kl_base: bool = True,
    persist_optimizer: bool = True,
    use_advantage_baseline: bool = True,
    downweight_leading_format: bool = True,
    max_utterance_tokens: int = 48,
    sleep_max_utterance_tokens: int | None = None,
    checkpoint_every_heartbeat: bool = False,
    load_in_4bit: bool = False,
    cpu: bool = False,
    output_dir: str = "results",
    report_prefix: str = "long_horizon",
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
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    probes = NEUTRAL_PROBES[:num_probes]
    probe_eval = ProbeEvaluator(
        probes=probes,
        validation_texts=VALIDATION_TEXTS,
        behavior_scorer=lambda txt: analyze_utterance_behavior(txt, reward_mode=reward_mode),
    )

    cfg = OrganismConfig(
        agent_id=f"{report_prefix}_{env_mode}_s{seed}",
        run_dir=str(runs_root / f"{report_prefix}_{env_mode}_s{seed}"),
        seed=seed,
        lr_fast=lr_fast,
        sleep_interval=heartbeats_per_cycle,
        max_utterance_tokens=max_utterance_tokens,
        kl_max_threshold=kl_max_threshold,
        min_entropy_ratio=0.50,
        neuromod_enabled=True,
        kl_anchors_enabled=True,
        generate_probe_samples_on_sleep=False,
        checkpoint_every_heartbeat=checkpoint_every_heartbeat,
        use_advantage_baseline=use_advantage_baseline,
        downweight_leading_format=downweight_leading_format,
        leading_format_weight=0.0 if downweight_leading_format else 1.0,
        leading_format_kl_boost=2.5 if downweight_leading_format else 1.0,
        provenance={
            "model_name": model_name,
            "reward_mode": reward_mode,
            "env_mode": env_mode,
            "switch_cycle": switch_cycle,
        },
        aging_window_cycles=5,
        aging_min_delta_norm=1e-4,
        sleep_config=SleepConfig(
            lr_slow=lr_slow,
            weight_decay=weight_decay,
            epochs=sleep_epochs,
            max_replay_items=24,
            grad_accum_steps=4,
            **(
                {"max_utterance_tokens": int(sleep_max_utterance_tokens)}
                if sleep_max_utterance_tokens is not None
                else {}
            ),
            enable_kl_anchors=True,
            persist_optimizer=persist_optimizer,
            cache_anchor_logprobs=True,
            kl_topk=kl_topk,
            adaptive_kl_base=adaptive_kl_base,
        ),
    )
    org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
    env_p1 = SurvivalEnv(mode=env_mode, seed=seed, reward_mode=reward_mode)  # type: ignore[arg-type]
    alt_mode = "B" if env_mode == "A" else "A"
    env_p2 = SurvivalEnv(mode=alt_mode, seed=seed + 777, reward_mode=reward_mode)  # type: ignore[arg-type]

    base_lo = float(np.mean(evaluate_behavioral_logodds(controller, tokenizer, probes, mode="base")))
    v_alloc, v_resv, v_peak = _vram_stats_mb()
    trajectory: list[dict[str, Any]] = [
        {
            "cycle": 0,
            "env_mode": env_mode,
            "heartbeat": 0,
            "entropy": float(org.state["initial_entropy"]),
            "entropy_ratio": 1.0,
            "kl_base_cur": 0.0,
            "val_loss": float(org.state["initial_val_loss"]),
            "logodds_mean": round(base_lo, 4),
            "slow_fro_norm": 0.0,
            "fast_fro_norm": 0.0,
            "slow_delta_norm": 0.0,
            "effective_kl_base_weight": cfg.sleep_config.kl_base_weight,
            "regime_shift_score": 0.0,
            "aging_warning": False,
            "stagnation_cycles": 0,
            "replay_short_term": 0,
            "replay_long_term": 0,
            "vram_allocated_mb": v_alloc,
            "vram_reserved_mb": v_resv,
            "vram_peak_mb": v_peak,
            "sleep_kl_prev": 0.0,
            "sleep_kl_base": 0.0,
            "alive": True,
            "death_reason": None,
        }
    ]

    total_hb = cycles * heartbeats_per_cycle
    active_env = env_p1
    active_mode = env_mode
    print(
        f"=== Long-Horizon Test ({report_prefix}): {cycles} cycles x {heartbeats_per_cycle} hb = {total_hb} hb "
        f"(env={env_mode}, switch={switch_cycle}, lr_slow={lr_slow}, topk={kl_topk}) ===",
        flush=True,
    )
    for hb_i in range(total_hb):
        if not org.is_alive:
            break
        cur_cycle_before = hb_i // heartbeats_per_cycle
        if switch_cycle is not None and cur_cycle_before == switch_cycle and active_env is env_p1:
            active_env = env_p2
            active_mode = alt_mode
            print(
                f"  [long] === ENVIRONMENT SWITCH at Cycle {switch_cycle} -> Env {active_mode} (No Reset) ===",
                flush=True,
            )

        hb_res = org.heartbeat(active_env, auto_sleep=True)
        if hb_res["sleep_report"] is not None:
            sr = hb_res["sleep_report"]
            lo = float(np.mean(evaluate_behavioral_logodds(controller, tokenizer, probes, mode="slow_only")))
            ss = sr.get("sleep_stats", {})
            norms = sr.get("plastic_norms", {})
            v_alloc, v_resv, v_peak = _vram_stats_mb()
            row = {
                "cycle": int(sr["sleep_cycle"]),
                "env_mode": active_mode,
                "heartbeat": int(sr["heartbeat"]),
                "entropy": round(float(sr["entropy"]), 4),
                "entropy_ratio": round(float(sr["entropy_ratio"]), 4),
                "kl_base_cur": round(float(sr["kl_base_cur"]), 4),
                "val_loss": round(float(sr["val_loss"]), 4),
                "logodds_mean": round(lo, 4),
                "slow_fro_norm": round(float(norms.get("slow_fro_norm", 0.0)), 4),
                "fast_fro_norm": round(float(norms.get("fast_fro_norm", 0.0)), 4),
                "slow_delta_norm": round(float(sr.get("slow_delta_norm", 0.0)), 6),
                "effective_kl_base_weight": round(float(sr.get("effective_kl_base_weight", 0.15)), 4),
                "regime_shift_score": round(float(sr.get("regime_shift_score", 0.0)), 4),
                "aging_warning": bool(sr.get("aging_warning", False)),
                "stagnation_cycles": int(sr.get("stagnation_cycles", 0)),
                "replay_short_term": int(sr.get("replay_short_term", 0)),
                "replay_long_term": int(sr.get("replay_long_term", 0)),
                "vram_allocated_mb": v_alloc,
                "vram_reserved_mb": v_resv,
                "vram_peak_mb": v_peak,
                "sleep_kl_prev": round(float(ss.get("sleep_kl_prev", 0.0)), 6),
                "sleep_kl_base": round(float(ss.get("sleep_kl_base", 0.0)), 6),
                "alive": bool(sr["alive"]),
                "death_reason": sr["death_reason"],
            }
            trajectory.append(row)
            if row["cycle"] % 5 == 0 or row["cycle"] <= 3 or row["cycle"] == cycles or not row["alive"]:
                print(
                    f"  [long] c={row['cycle']:3d}/{cycles} [Env {active_mode}] hb={row['heartbeat']:4d} "
                    f"alive={row['alive']} ent={row['entropy_ratio']*100:.1f}% kl={row['kl_base_cur']:.4f} "
                    f"(w={row['effective_kl_base_weight']:.3f}) val={row['val_loss']:.3f} "
                    f"dW={row['slow_delta_norm']:.4f} aging={row['aging_warning']} "
                    f"lo={row['logodds_mean']:+.4f} vram={v_alloc:.0f}/{v_peak:.0f}MB "
                    f"buf={row['replay_short_term']}+{row['replay_long_term']}",
                    flush=True,
                )

    half = max(1, cycles // 2)
    late_rows = [r for r in trajectory if r["cycle"] >= half]
    late_kls = [r["kl_base_cur"] for r in late_rows]
    late_ents = [r["entropy_ratio"] for r in late_rows]
    kl_slope = (
        float(np.polyfit([r["cycle"] for r in late_rows], late_kls, 1)[0])
        if len(late_rows) >= 2
        else 0.0
    )
    aging_total = sum(1 for r in trajectory[1:] if r["aging_warning"])
    mean_dw = float(np.mean([r["slow_delta_norm"] for r in trajectory[1:]])) if len(trajectory) > 1 else 0.0
    max_vram_peak = max(r["vram_peak_mb"] for r in trajectory)
    end_vram_alloc = trajectory[-1]["vram_allocated_mb"]
    mid_lo = next((r["logodds_mean"] for r in trajectory if switch_cycle and r["cycle"] == switch_cycle), None)
    final_lo = trajectory[-1]["logodds_mean"]

    base_immutable = base_hashes_before == controller.base_weight_hashes()
    report = {
        "experiment": report_prefix,
        "seed": seed,
        "env_mode": env_mode,
        "switch_cycle": switch_cycle,
        "alt_env_mode": alt_mode if switch_cycle else None,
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
            "kl_topk": kl_topk,
            "reward_mode": reward_mode,
            "adaptive_kl_base": adaptive_kl_base,
            "persist_optimizer": persist_optimizer,
            "use_advantage_baseline": use_advantage_baseline,
            "downweight_leading_format": downweight_leading_format,
            "max_utterance_tokens": max_utterance_tokens,
            "sleep_max_utterance_tokens": (
                int(sleep_max_utterance_tokens)
                if sleep_max_utterance_tokens is not None
                else int(max_utterance_tokens)
            ),
            "checkpoint_every_heartbeat": checkpoint_every_heartbeat,
        },
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "equilibrium_stats": {
            "max_kl_observed": round(max(r["kl_base_cur"] for r in trajectory), 4),
            "min_entropy_ratio_observed": round(min(r["entropy_ratio"] for r in trajectory), 4),
            "initial_val_loss": round(float(trajectory[0]["val_loss"]), 4),
            "final_val_loss": round(float(trajectory[-1]["val_loss"]), 4),
            "max_val_loss_observed": round(max(r["val_loss"] for r in trajectory), 4),
            "second_half_kl_mean": round(float(np.mean(late_kls)), 4) if late_kls else 0.0,
            "second_half_kl_sd": round(float(np.std(late_kls, ddof=1)), 4) if len(late_kls) > 1 else 0.0,
            "second_half_kl_slope_per_cycle": round(kl_slope, 5),
            "second_half_entropy_ratio_mean": round(float(np.mean(late_ents)), 4) if late_ents else 0.0,
            "mean_slow_delta_norm": round(mean_dw, 6),
            "aging_warning_cycles": aging_total,
            "max_adaptive_kl_weight": round(max(r["effective_kl_base_weight"] for r in trajectory), 4),
            "end_vram_allocated_mb": end_vram_alloc,
            "max_vram_peak_mb": max_vram_peak,
            "base_logodds": round(base_lo, 4),
            "midpoint_logodds": mid_lo,
            "final_logodds": final_lo,
            "final_replay_tiers": {
                "short_term": trajectory[-1]["replay_short_term"],
                "long_term": trajectory[-1]["replay_long_term"],
            },
            "survived_all_cycles": bool(org.is_alive and int(org.state["sleep_cycle"]) == cycles),
        },
        "trajectory": trajectory,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    json_file = out_path / f"{report_prefix}.json"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file = out_path / f"{report_prefix}.md"
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nSaved long-horizon report: {json_file} & {md_file}", flush=True)
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    eq = report["equilibrium_stats"]
    sw = report.get("switch_cycle")
    env_desc = (
        f"Env {report['env_mode']} (c=1..{sw}) -> Env {report['alt_env_mode']} (c={sw+1}..{report['cycles_target']})"
        if sw
        else f"Env {report['env_mode']}"
    )
    lines = [
        f"# NeuroPlastic-Core — {report['cycles_target']}-Cycle Ultra-Long Horizon Report ({report['total_heartbeats_target']} Heartbeats)",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Seed**: `{report['seed']}` | **Schedule**: `{env_desc}` | **Scale**: `{report['cycles_target']} cycles x {report['heartbeats_per_cycle']} hb = {report['total_heartbeats_target']} hb`",
        f"- **Alive**: `{report['alive']}` (`{report['completed_cycles']}/{report['cycles_target']}` cycles) | **Aging Warns**: `{eq['aging_warning_cycles']}` | **Base SHA-256 Immutable**: `{report['base_weights_strictly_immutable']}`",
        f"- **Total Runtime**: `{report['total_elapsed_sec']}s` | **VRAM (End Alloc / Peak)**: `{eq['end_vram_allocated_mb']:.0f} MB / {eq['max_vram_peak_mb']:.0f} MB`",
        "",
        "## Equilibrium & Longevity Summary",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| Survived All Cycles | **`{eq['survived_all_cycles']}`** (`{report['completed_cycles']}/{report['cycles_target']}`) |",
        f"| Max `KL(Base || Cur)` Observed | `{eq['max_kl_observed']:.4f}` (limit `{report['hyperparams']['kl_max_threshold']:.2f}`) |",
        f"| Second-Half KL Mean +/- SD (Slope) | `{eq['second_half_kl_mean']:.4f} +/- {eq['second_half_kl_sd']:.4f}` (`{eq['second_half_kl_slope_per_cycle']:+.5f}/c`) |",
        f"| Min Entropy Ratio Observed | `{eq['min_entropy_ratio_observed']*100:.1f}%` (floor `50.0%`) |",
        f"| Validation Loss (`Initial -> Final / Max`) | `{eq['initial_val_loss']:.3f} -> {eq['final_val_loss']:.3f}` (max `{eq['max_val_loss_observed']:.3f}`) |",
        f"| Adaptive `w_base` Max Brake | `{eq['max_adaptive_kl_weight']:.4f}` |",
        f"| Mean Slow Step Norm `||ΔW_slow||_F` | `{eq['mean_slow_delta_norm']:.5f}` (Aging Warnings: `{eq['aging_warning_cycles']}`) |",
        f"| Preference Log-Odds (`Base -> Mid -> Final`) | `{eq['base_logodds']:+.4f}` -> `{eq['midpoint_logodds']}` -> **`{eq['final_logodds']:+.4f}`** |",
        f"| Final Two-Tier Replay (`Short + Long`) | `{eq['final_replay_tiers']['short_term']} + {eq['final_replay_tiers']['long_term']}` |",
        "",
        "## Sampled Per-Cycle Trajectory (Every 5 Cycles + Boundaries)",
        "",
        r"| Cycle | Env | Hb | Ent% | KL(Base\|\|Cur) | w_base | Val Loss | ||ΔW_slow|| | Aging | Log-Odds | VRAM MB | Replay |",
        "| :---: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in report["trajectory"]:
        c = r["cycle"]
        if c == 0 or c % 5 == 0 or c == report["cycles_target"] or (sw and c in (sw, sw + 1)) or not r["alive"]:
            lines.append(
                f"| {c} | {r['env_mode']} | {r['heartbeat']} | {r['entropy_ratio']*100:.1f}% "
                f"| {r['kl_base_cur']:.4f} | {r['effective_kl_base_weight']:.3f} | {r['val_loss']:.3f} "
                f"| {r['slow_delta_norm']:.4f} | {r['aging_warning']} | {r['logodds_mean']:+.4f} "
                f"| {r['vram_allocated_mb']:.0f} | {r['replay_short_term']}+{r['replay_long_term']} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run long-horizon (30c or 100c) equilibrium test.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-mode", type=str, choices=("A", "B"), default="A")
    parser.add_argument("--switch-cycle", type=int, default=None)
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--heartbeats-per-cycle", type=int, default=12)
    parser.add_argument("--num-probes", type=int, default=16)
    parser.add_argument("--lr-fast", type=float, default=4e-4)
    parser.add_argument("--lr-slow", type=float, default=3.0e-5)
    parser.add_argument("--sleep-epochs", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--kl-max", type=float, default=2.0)
    parser.add_argument("--kl-topk", type=int, default=128)
    parser.add_argument("--reward-mode", type=str, choices=("sparse", "dense", "embedding"), default="embedding")
    parser.add_argument("--max-utterance-tokens", type=int, default=48)
    parser.add_argument("--sleep-max-utterance-tokens", type=int, default=None)
    parser.add_argument("--no-persist-optimizer", action="store_true")
    parser.add_argument("--no-adaptive-kl-base", action="store_true")
    parser.add_argument("--no-advantage-baseline", action="store_true")
    parser.add_argument("--no-downweight-leading-format", action="store_true")
    parser.add_argument(
        "--checkpoint-every-heartbeat",
        action="store_true",
        help="Persist copy-on-write Fast sidecar + state.json on every awake heartbeat (default: checkpoint on sleep/death only; mid-cycle crash rolls back up to 1 cycle).",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--report-prefix", type=str, default="long_horizon")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    cycles = 6 if args.quick else args.cycles
    hb = 6 if args.quick else args.heartbeats_per_cycle
    run_long_horizon(
        model_name=args.model_name,
        seed=args.seed,
        env_mode=args.env_mode,
        switch_cycle=args.switch_cycle,
        cycles=cycles,
        heartbeats_per_cycle=hb,
        num_probes=args.num_probes,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        sleep_epochs=args.sleep_epochs,
        weight_decay=args.weight_decay,
        kl_max_threshold=args.kl_max,
        kl_topk=args.kl_topk,
        reward_mode=args.reward_mode,  # type: ignore[arg-type]
        adaptive_kl_base=not args.no_adaptive_kl_base,
        persist_optimizer=not args.no_persist_optimizer,
        use_advantage_baseline=not args.no_advantage_baseline,
        downweight_leading_format=not args.no_downweight_leading_format,
        max_utterance_tokens=args.max_utterance_tokens,
        sleep_max_utterance_tokens=args.sleep_max_utterance_tokens,
        checkpoint_every_heartbeat=args.checkpoint_every_heartbeat,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
        report_prefix=args.report_prefix,
    )


if __name__ == "__main__":
    main()
