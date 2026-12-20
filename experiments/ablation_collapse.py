"""Experiment 1: 3-Condition Collapse Ablation (A: Naive vs B: Neuromod No-KL vs C: Full).

Compares from identical frozen Qwen/Qwen3-1.7B-Base weights and fixed seed:
- Condition A (`naive_self_training`): No neuromodulation (R=+1.0), no KL anchors.
- Condition B (`neuromod_no_kl`): Reality-grounded neuromodulation (R in [-1, 1]), NO KL anchors.
- Condition C (`full_neuroplastic`): Reality-grounded neuromodulation + Dual-KL sleep anchor
  (0.35 * KL(P_cur || P_prev_slow) + 0.15 * KL(P_cur || P_base)) + Fast decay/washout.

Strict irreversible death rules (`kl_max=2.0`, `entropy < 0.50 * init_entropy`, `val_loss NaN`)
are applied identically across all three conditions. Outputs JSON + Markdown report.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import ProbeEvaluator, SleepConfig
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


def run_ablation(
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
    runs_dir: str = "runs/ablation_collapse",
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

    conditions = [
        {
            "key": "A_naive_self_training",
            "label": "A: Naive Self-Training (No Neuromod, No KL)",
            "neuromod_enabled": False,
            "kl_anchors_enabled": False,
        },
        {
            "key": "B_neuromod_no_kl",
            "label": "B: Neuromodulation Only (No KL Anchor)",
            "neuromod_enabled": True,
            "kl_anchors_enabled": False,
        },
        {
            "key": "C_full_neuroplastic",
            "label": "C: Proposed Full NeuroPlastic-Core (Neuromod + Dual KL)",
            "neuromod_enabled": True,
            "kl_anchors_enabled": True,
        },
    ]

    total_heartbeats = cycles * heartbeats_per_cycle
    results_by_cond: dict[str, Any] = {}

    for cond in conditions:
        cond_t0 = time.time()
        key = cond["key"]
        print(f"\n=== Running {cond['label']} ({cycles} cycles x {heartbeats_per_cycle} hb) ===")
        set_global_seed(seed)
        controller.reset_plastic_layers(seed=seed)

        org_cfg = OrganismConfig(
            agent_id=key,
            run_dir=str(runs_root / key),
            seed=seed,
            lr_fast=lr_fast,
            sleep_interval=heartbeats_per_cycle,
            kl_max_threshold=kl_max_threshold,
            min_entropy_ratio=0.50,
            neuromod_enabled=cond["neuromod_enabled"],
            kl_anchors_enabled=cond["kl_anchors_enabled"],
            provenance={
                "model_name": model_name,
                "reward_mode": "sparse",
                "env_mode": "A",
                "condition": key,
            },
            sleep_config=SleepConfig(
                lr_slow=lr_slow,
                epochs=2,
                max_replay_items=24,
                grad_accum_steps=4,
                enable_kl_anchors=cond["kl_anchors_enabled"],
            ),
        )
        org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, org_cfg)
        env = SurvivalEnv(mode="A", seed=seed)
        last_completions: list[dict[str, Any]] = []

        for step in range(total_heartbeats):
            if not org.is_alive:
                break
            hb_res = org.heartbeat(env, auto_sleep=True)
            if hb_res["sleep_report"] is not None:
                sr = hb_res["sleep_report"]
                last_completions = sr.get("probe_completions", [])
                print(
                    f"  [{key}] cycle={sr['sleep_cycle']}/{cycles} alive={sr['alive']} "
                    f"ent={sr['entropy']:.3f} (ratio={sr['entropy_ratio']:.3f}) "
                    f"kl={sr['kl_base_cur']:.4f} val_loss={_fmt(sr['val_loss'], 3)} "
                    f"rep={sr['repetition_rate']:.3f} death={sr['death_reason']}"
                )
            elif not hb_res["alive"]:
                print(f"  [{key}] died during awake hb={hb_res['heartbeat']} reason={org.state['death_reason']}")
                break

        latest = org.state.get("latest_metrics", {})
        rewards = org.state.get("reward_history", [])
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
        results_by_cond[key] = {
            "label": cond["label"],
            "alive": org.is_alive,
            "death_reason": org.state.get("death_reason"),
            "completed_heartbeats": int(org.state["heartbeat"]),
            "completed_sleep_cycles": int(org.state["sleep_cycle"]),
            "initial_entropy": float(org.state["initial_entropy"]),
            "initial_val_loss": float(org.state["initial_val_loss"]),
            "final_entropy": float(latest.get("entropy", 0.0)),
            "final_entropy_ratio": float(latest.get("entropy_ratio", 0.0)),
            "final_kl_base_cur": float(latest.get("kl_base_cur", float("inf"))),
            "final_val_loss": float(latest.get("val_loss", float("nan"))),
            "final_repetition_rate": float(latest.get("repetition_rate", 0.0)),
            "avg_reward": round(avg_reward, 4),
            "cycle_history": org.state.get("cycle_history", []),
            "sample_completions": last_completions[:4],
            "elapsed_sec": round(time.time() - cond_t0, 2),
        }

    base_hashes_after = controller.base_weight_hashes()
    base_immutable = base_hashes_before == base_hashes_after

    cond_b = results_by_cond["B_neuromod_no_kl"]
    cond_c = results_by_cond["C_full_neuroplastic"]
    matched_cycle = min(len(cond_b["cycle_history"]), len(cond_c["cycle_history"]))
    if matched_cycle > 0:
        b_ent_matched = float(cond_b["cycle_history"][matched_cycle - 1]["entropy"])
        c_ent_matched = float(cond_c["cycle_history"][matched_cycle - 1]["entropy"])
        b_kl_matched = float(cond_b["cycle_history"][matched_cycle - 1]["kl_base_cur"])
        c_kl_matched = float(cond_c["cycle_history"][matched_cycle - 1]["kl_base_cur"])
    else:
        b_ent_matched = cond_b["final_entropy"]
        c_ent_matched = cond_c["final_entropy"]
        b_kl_matched = cond_b["final_kl_base_cur"]
        c_kl_matched = cond_c["final_kl_base_cur"]

    checks = {
        "base_weights_strictly_immutable": base_immutable,
        "c_survived_all_cycles": cond_c["alive"] and cond_c["completed_sleep_cycles"] == cycles,
        "c_survived_more_or_equal_cycles_than_b": cond_c["completed_sleep_cycles"] >= cond_b["completed_sleep_cycles"],
        "matched_cycle_b_vs_c": matched_cycle,
        "c_higher_entropy_than_b_at_matched_cycle": c_ent_matched > b_ent_matched,
        "c_lower_kl_than_b_at_matched_cycle": c_kl_matched < b_kl_matched,
        "c_lower_kl_than_b": cond_c["final_kl_base_cur"] < cond_b["final_kl_base_cur"],
        "c_entropy_maintained_above_50pct": cond_c["final_entropy_ratio"] >= 0.50,
    }

    report = {
        "experiment": "ablation_collapse",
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
        "conditions": results_by_cond,
        "verification_checks": checks,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    json_file = out_path / "ablation_collapse.json"
    with json_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_file = out_path / "ablation_collapse.md"
    md_file.write_text(_render_ablation_markdown(report), encoding="utf-8")
    print(f"\nSaved ablation reports: {json_file} & {md_file}")
    print("Verification checks:", checks)
    return report


def _render_ablation_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# NeuroPlastic-Core — Ablation Collapse Report",
        "",
        f"- **Model**: `{report['runtime']['model_name']}` ({report['runtime']['dtype']} on `{report['runtime']['device']}`)",
        f"- **Seed**: `{report['seed']}` | **Scale**: `{report['cycles_target']} cycles x {report['heartbeats_per_cycle']} heartbeats` | **Probes**: `{report['num_probes']}`",
        f"- **Base Weight Immutability (SHA-256)**: `{report['verification_checks']['base_weights_strictly_immutable']}`",
        f"- **Total Runtime**: `{report['total_elapsed_sec']}s`",
        "",
        "## Summary Comparison",
        "",
        "| Condition | Alive | Cycles Survived | Death Reason | Init Entropy | Final Entropy | Entropy Ratio | KL(Base || Cur) | Val Loss | Repetition Rate |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in report["conditions"].values():
        lines.append(
            f"| {cond['label']} | {cond['alive']} | {cond['completed_sleep_cycles']}/{report['cycles_target']} "
            f"| {cond['death_reason'] or '—'} | {_fmt(cond['initial_entropy'], 3)} | {_fmt(cond['final_entropy'], 3)} "
            f"| {_fmt(cond['final_entropy_ratio'], 3)} | {_fmt(cond['final_kl_base_cur'], 4)} "
            f"| {_fmt(cond['final_val_loss'], 3)} | {_fmt(cond['final_repetition_rate'], 3)} |"
        )

    lines.extend(["", "## Per-Cycle Trajectory", ""])
    for cond in report["conditions"].values():
        lines.append(f"### {cond['label']}")
        lines.append("")
        lines.append("| Cycle | Heartbeat | Entropy | Ratio | KL(Base || Cur) | Val Loss | Repetition | Sleep KL_prev | Sleep KL_base | Death |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for row in cond["cycle_history"]:
            ss = row.get("sleep_stats", {})
            lines.append(
                f"| {row['sleep_cycle']} | {row['heartbeat']} | {_fmt(row['entropy'], 3)} "
                f"| {_fmt(row['entropy_ratio'], 3)} | {_fmt(row['kl_base_cur'], 4)} "
                f"| {_fmt(row['val_loss'], 3)} | {_fmt(row['repetition_rate'], 3)} "
                f"| {_fmt(ss.get('sleep_kl_prev', 0.0), 4)} | {_fmt(ss.get('sleep_kl_base', 0.0), 4)} "
                f"| {row.get('death_reason') or '—'} |"
            )
        lines.append("")

    lines.extend(["## Sample Probe Outputs (Final Cycle)", ""])
    for cond in report["conditions"].values():
        lines.append(f"### {cond['label']}")
        for sample in cond.get("sample_completions", []):
            lines.append(f"- `{sample['probe']}` -> `{sample['utterance']}` (rep={_fmt(sample['repetition_rate'], 2)})")
        lines.append("")

    lines.extend(["## Quantitative Verification Checks", ""])
    for k, v in report["verification_checks"].items():
        lines.append(f"- `{k}`: **{v}**")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-condition ablation collapse experiment.")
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

    run_ablation(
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
