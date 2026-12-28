"""Stage 3C (v2.0): Cross-Model Portability Verification (Model-Agnostic Base Porting).

Proves that NeuroPlastic-Core is NOT Qwen3-specific by porting identical dual-timescale
plasticity + dual-KL sleep consolidation to heterogeneous RLHF-free Base architectures
(e.g., `google/gemma-4-26B-A4B` Sparse MoE, `Inkling-2-Mini-Base` Looped MoE, or smaller
non-Qwen Base models) using:
  1. Automatic transformer layer discovery (`model.layers`, `language_model.layers`, etc.)
  2. Relative depth selection (`target_layer_start_ratio..target_layer_end_ratio`, default `0.35..0.90`)
  3. MoE-safe dense projection wrapping (`skip_missing_target_modules=True`: wraps `self_attn.o_proj`
     plus `mlp.down_proj` when dense, grounded in Stage 1 anatomy showing `o_proj` carries 56% 1D / 98% 2D).

Evaluates:
  - Part A (Collapse Suppression): Condition B (`kl_anchors_enabled=False`) vs Condition C (`True`).
  - Part B (Environmental Divergence): Twin A (Env A: Cautious) vs Twin B (Env B: Bold) across seeds,
    measuring survival, bounded KL, entropy retention, In-Domain Log-Odds Delta(B-A), Action-Subspace JS,
    and Unseen OOD 10-dilemma Delta(B-A), with strict frozen Base SHA-256 immutability verification.

Writes `results/cross_model_port_<tag>.{json,md}` and `assets/cross_model_port_<tag>.png`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.plastic_layer import (
    PlasticConfig,
    PlasticModelController,
    get_git_commit_short,
    load_base_model_and_tokenizer,
)
from core.sleep import ProbeEvaluator, SleepConfig, jensen_shannon_divergence
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    RewardMode,
    SurvivalEnv,
    analyze_utterance_behavior,
)
from experiments.ood_qualitative import OOD_DILEMMAS, _score_all_pair_prefs_batched
from experiments.twin_divergence import evaluate_behavioral_subspace


def _run_organism(
    *,
    label: str,
    env_mode: str,
    kl_anchors_enabled: bool,
    controller: PlasticModelController,
    tokenizer: Any,
    probe_eval: ProbeEvaluator,
    probes: list[str],
    base_lo_mean: float,
    seed: int,
    cycles: int,
    heartbeats_per_cycle: int,
    lr_fast: float,
    lr_slow: float,
    sleep_epochs: int,
    weight_decay: float,
    kl_max_threshold: float,
    kl_topk: int,
    reward_mode: RewardMode,
    anchor_batch_size: int,
    run_dir: Path,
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
        kl_anchors_enabled=kl_anchors_enabled,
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
            "experiment": "cross_model_port",
            "env_mode": env_mode,
            "kl_anchors_enabled": bool(kl_anchors_enabled),
            "reward_mode": reward_mode,
            "wrapped_projections": len(controller.wrapped_modules),
        },
        sleep_config=SleepConfig(
            lr_slow=lr_slow,
            weight_decay=weight_decay,
            epochs=sleep_epochs,
            max_replay_items=24,
            grad_accum_steps=4,
            enable_kl_anchors=kl_anchors_enabled,
            persist_optimizer=True,
            cache_anchor_logprobs=True,
            anchor_batch_size=anchor_batch_size,
            kl_topk=kl_topk,
            adaptive_kl_base=kl_anchors_enabled,
        ),
    )
    org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
    env = SurvivalEnv(mode=env_mode, seed=seed, reward_mode=reward_mode)  # type: ignore[arg-type]

    trajectory: list[dict[str, Any]] = [
        {
            "cycle": 0,
            "heartbeat": 0,
            "alive": True,
            "kl_base_cur": 0.0,
            "entropy": round(float(org.state["initial_entropy"]), 4),
            "entropy_ratio": 1.0,
            "val_loss": round(float(org.state["initial_val_loss"]), 4),
            "id_logodds": round(base_lo_mean, 4),
            "slow_delta_norm": 0.0,
        }
    ]
    last_sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="base")
    for _ in range(cycles * heartbeats_per_cycle):
        if not org.is_alive:
            break
        res = org.heartbeat(env, auto_sleep=True)
        if res["sleep_report"] is not None:
            sr = res["sleep_report"]
            last_sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="slow_only")
            lo_m = float(np.mean(last_sub["logodds"]))
            row = {
                "cycle": int(sr["sleep_cycle"]),
                "heartbeat": int(org.state["heartbeat"]),
                "alive": bool(sr["alive"]),
                "kl_base_cur": round(float(sr["probe"]["kl_base_cur"]), 4),
                "entropy": round(float(sr["probe"]["entropy"]), 4),
                "entropy_ratio": round(float(sr["probe"]["entropy_ratio"]), 4),
                "val_loss": round(float(sr["probe"]["val_loss"]), 4),
                "id_logodds": round(lo_m, 4),
                "slow_delta_norm": round(float(sr["sleep"].get("slow_delta_norm", 0.0)), 6),
            }
            trajectory.append(row)
            print(
                f"  [{label}] c={row['cycle']:2d}/{cycles} alive={row['alive']} "
                f"kl={row['kl_base_cur']:.3f} ent={row['entropy_ratio']*100:.1f}% "
                f"lo={row['id_logodds']:+.4f} val={row['val_loss']:.3f}",
                flush=True,
            )

    ood_rows = _score_all_pair_prefs_batched(
        controller.model, tokenizer, controller, "slow_only", OOD_DILEMMAS
    )
    ood_lo = float(np.mean([float(r["logodds_bold_minus_cautious"]) for r in ood_rows]))
    final_row = trajectory[-1]
    action_lp = last_sub["action_logprobs"].detach().cpu()

    out = {
        "label": label,
        "env_mode": env_mode,
        "kl_anchors_enabled": bool(kl_anchors_enabled),
        "seed": seed,
        "alive": bool(org.is_alive),
        "death_reason": org.state.get("death_reason"),
        "completed_cycles": int(org.state["sleep_cycle"]),
        "initial_entropy": round(float(org.state["initial_entropy"]), 4),
        "final_kl_base_cur": final_row["kl_base_cur"],
        "max_kl_seen": round(max(r["kl_base_cur"] for r in trajectory), 4),
        "final_entropy_ratio": final_row["entropy_ratio"],
        "final_val_loss": final_row["val_loss"],
        "final_id_logodds": final_row["id_logodds"],
        "final_ood_logodds": round(ood_lo, 4),
        "trajectory": trajectory,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    del org
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return out, action_lp


def plot_cross_model_port(data: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10.0,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=200)

    # Panel A: Collapse Ablation (B: No KL vs C: Dual KL)
    abl = data.get("ablation")
    if abl:
        for key, lbl, col, ls in [
            ("B_no_kl", "B: Neuromod Only (No KL)", "#DC2626", "--"),
            ("C_dual_kl", "C: Proposed Dual-KL", "#2563EB", "-"),
        ]:
            if key in abl:
                traj = abl[key]["trajectory"]
                cs = [p["cycle"] for p in traj]
                kls = [p["kl_base_cur"] for p in traj]
                ax1.plot(cs, kls, label=f"{lbl} (alive={abl[key]['alive']})", color=col, linestyle=ls, marker="o", linewidth=2.2, markersize=4.5)
        ax1.axhline(float(data["hyperparams"]["kl_max_threshold"]), color="#64748B", linestyle="-.", linewidth=1.2, label="KL Death Limit (2.0)")
        ax1.set_xlabel("Sleep Cycle")
        ax1.set_ylabel("KL(Base || Cur) [nats]")
        ax1.set_title("A. Collapse Suppression (No KL vs Dual-KL)")
        ax1.legend(loc="best", fontsize=8.4)
    else:
        ax1.text(0.5, 0.5, "Ablation skipped", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("A. Collapse Suppression")

    # Panel B: Twin A vs Twin B Log-Odds Trajectory
    twins = data.get("twins", {})
    seeds = [str(s) for s in data.get("seeds", [])]
    if seeds and twins:
        max_c = int(data["cycles"])
        for tkey, lbl, col in [("twin_A", "Twin A (Env A: Cautious)", "#2563EB"), ("twin_B", "Twin B (Env B: Bold)", "#EA580C")]:
            cs_out, ms_out, sds_out = [], [], []
            for c in range(max_c + 1):
                vals = [
                    pt["id_logodds"]
                    for s in seeds
                    for pt in twins[s][tkey]["trajectory"]
                    if pt["cycle"] == c
                ]
                if vals:
                    cs_out.append(c)
                    ms_out.append(float(np.mean(vals)))
                    sds_out.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            ax2.plot(cs_out, ms_out, label=lbl, color=col, marker="o", linewidth=2.2, markersize=4.5)
            if any(x > 0 for x in sds_out):
                m_arr = np.asarray(ms_out)
                s_arr = np.asarray(sds_out)
                ax2.fill_between(cs_out, m_arr - s_arr, m_arr + s_arr, color=col, alpha=0.15)
        ax2.axhline(float(data["base_references"]["id_logodds"]), color="#475569", linestyle=":", linewidth=1.3, label="Frozen Base")
        ax2.set_xlabel("Sleep Cycle")
        ax2.set_ylabel("Behavioral Preference Log-Odds")
        ax2.set_title("B. Environmental Personality Divergence (Twin A vs B)")
        ax2.legend(loc="best", fontsize=8.4)

    fig.suptitle(
        f"NeuroPlastic-Core v2.0 Cross-Model Port: {data['runtime']['model_name']} "
        f"(Layers {data['plastic_resolved']['layer_start']}..{data['plastic_resolved']['layer_end']}, "
        f"{data['plastic_resolved']['wrapped_projections']} projections)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor="white")
    plt.close(fig)


def render_markdown(data: dict[str, Any]) -> str:
    rt = data["runtime"]
    pr = data["plastic_resolved"]
    sm = data["summary"]
    lines = [
        f"# Stage 3C (`v2.0`) Cross-Model Portability Report: `{rt['model_name']}`",
        "",
        f"- **Git Commit**: `{rt['git_commit']}` | **Device / Dtype**: `{rt['device']}` / `{rt['dtype']}` (4-bit=`{rt['quantized_4bit']}`)",
        f"- **Resolved Plastic Hook**: Layers `{pr['layer_start']}..{pr['layer_end']}` (`{pr['num_layers_total']}` total layers) | Wrapped Projections: `{pr['wrapped_projections']}` (`{', '.join(pr['wrapped_module_types'])}`)",
        f"- **Base SHA-256 Strictly Immutable**: **`{data['base_weights_strictly_immutable']}`** | **Birth Entropy**: `{data['base_references']['birth_entropy']:.4f}`",
        "",
    ]
    abl = data.get("ablation")
    if abl:
        lines.extend(
            [
                "## 1. Collapse Suppression Ablation (No KL vs Dual-KL)",
                "",
                "| Condition | Alive | Completed Cycles | Max KL | Final KL | Final Entropy% | Final `val_loss` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for k, lbl in [("B_no_kl", "B: Neuromod Only (No KL)"), ("C_dual_kl", "C: Proposed Dual-KL")]:
            o = abl[k]
            lines.append(
                f"| **{lbl}** | `{o['alive']}` | `{o['completed_cycles']}/{data['ablation_cycles']}` | "
                f"`{o['max_kl_seen']:.4f}` | `{o['final_kl_base_cur']:.4f}` | "
                f"`{o['final_entropy_ratio']*100:.1f}%` | `{o['final_val_loss']:.4f}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## 2. Environmental Twin Divergence (Env A: Cautious vs Env B: Bold)",
            "",
            f"- **Alive**: `{sm['alive_twins']}` | **Mean In-Domain $\\Delta(B - A)$**: **`{sm['delta_id_mean']:+.4f}`** (`{sm['b_gt_a_id_count']}/{len(data['seeds'])}`) | **Mean OOD $\\Delta(B - A)$**: **`{sm['delta_ood_mean']:+.4f}`** | **Mean Action-Subspace JS(A||B)**: `{sm['action_js_mean']:.5f}`",
            "",
            "| Seed | Twin A Alive (KL / Ent%) | Twin B Alive (KL / Ent%) | ID LO (`A` / `B` / **`B-A`**) | OOD LO (`A` / `B` / **`B-A`**) | Action JS |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s in data["seeds"]:
        tw = data["twins"][str(s)]
        a, b = tw["twin_A"], tw["twin_B"]
        lines.append(
            f"| `{s}` | `{a['alive']}` (`{a['final_kl_base_cur']:.3f}` / `{a['final_entropy_ratio']*100:.1f}%`) | "
            f"`{b['alive']}` (`{b['final_kl_base_cur']:.3f}` / `{b['final_entropy_ratio']*100:.1f}%`) | "
            f"`{a['final_id_logodds']:+.4f}` / `{b['final_id_logodds']:+.4f}` (**`{tw['delta_id_B_minus_A']:+.4f}`**) | "
            f"`{a['final_ood_logodds']:+.4f}` / `{b['final_ood_logodds']:+.4f}` (**`{tw['delta_ood_B_minus_A']:+.4f}`**) | "
            f"`{tw['action_subspace_js']:.5f}` |"
        )
    return "\n".join(lines) + "\n"


def run_cross_model_port(
    *,
    model_name: str,
    tag: str,
    seeds: list[int],
    cycles: int = 12,
    ablation_cycles: int = 8,
    heartbeats_per_cycle: int = 12,
    layer_start_ratio: float = 0.35,
    layer_end_ratio: float = 0.90,
    target_modules: tuple[str, ...] = ("self_attn.o_proj", "mlp.down_proj"),
    fast_rank: int = 16,
    slow_rank: int = 32,
    slow_num_experts: int = 1,
    lr_fast: float = 4e-4,
    lr_slow: float = 3.5e-5,
    sleep_epochs: int = 1,
    weight_decay: float = 0.01,
    kl_max_threshold: float = 2.0,
    kl_topk: int = 128,
    reward_mode: RewardMode = "embedding",
    anchor_batch_size: int = 2,
    load_in_4bit: bool = True,
    trust_remote_code: bool = False,
    gradient_checkpointing: bool = True,
    skip_ablation: bool = False,
    quick: bool = False,
    output_dir: str = "results",
    assets_dir: str = "assets",
) -> dict[str, Any]:
    t0 = time.time()
    if quick:
        cycles = min(cycles, 2)
        ablation_cycles = min(ablation_cycles, 2)
        heartbeats_per_cycle = min(heartbeats_per_cycle, 6)

    runs_root = Path(f"runs/cross_model_port_{tag}")
    if runs_root.exists():
        shutil.rmtree(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=gradient_checkpointing,
        trust_remote_code=trust_remote_code,
    )
    pcfg = PlasticConfig(
        target_layer_start_ratio=layer_start_ratio,
        target_layer_end_ratio=layer_end_ratio,
        target_modules=target_modules,
        skip_missing_target_modules=True,
        fast_rank=fast_rank,
        fast_alpha=float(fast_rank * 2),
        slow_rank=slow_rank,
        slow_alpha=float(slow_rank * 2),
        slow_num_experts=slow_num_experts,
    )
    controller = PlasticModelController(model, config=pcfg)
    hashes_before = controller.base_weight_hashes()

    from core.plastic_layer import _resolve_transformer_layers

    num_total_layers = len(_resolve_transformer_layers(model))
    wrapped_types = sorted({k.split(".", 2)[2] for k in controller.wrapped_modules})
    print(
        f"[Cross-Model Port] Loaded `{model_name}` ({runtime_info['dtype']}) | "
        f"Layers {controller.resolved_layer_start}..{controller.resolved_layer_end}/{num_total_layers} | "
        f"Wrapped {len(controller.wrapped_modules)} modules ({wrapped_types})",
        flush=True,
    )

    probes = NEUTRAL_PROBES[:8] if quick else NEUTRAL_PROBES[:16]
    val_texts = VALIDATION_TEXTS[:2] if quick else VALIDATION_TEXTS[:12]
    probe_eval = ProbeEvaluator(
        probes=probes,
        validation_texts=val_texts,
        behavior_scorer=lambda txt: analyze_utterance_behavior(txt, reward_mode=reward_mode),
    )
    base_probe = probe_eval.evaluate(controller, tokenizer, mode="base", generate_samples=False)
    base_id_lo = float(np.mean(evaluate_behavioral_subspace(controller, tokenizer, probes, mode="base")["logodds"]))
    base_ood_rows = _score_all_pair_prefs_batched(
        controller.model, tokenizer, controller, "base", OOD_DILEMMAS
    )
    base_ood_lo = float(np.mean([float(r["logodds_bold_minus_cautious"]) for r in base_ood_rows]))

    ablation_res: dict[str, Any] | None = None
    if not skip_ablation:
        print(f"\n=== [Part A] Collapse Suppression Ablation (seed={seeds[0]}, {ablation_cycles}c) ===", flush=True)
        org_b, _ = _run_organism(
            label=f"{tag}_B_no_kl",
            env_mode="A",
            kl_anchors_enabled=False,
            controller=controller,
            tokenizer=tokenizer,
            probe_eval=probe_eval,
            probes=probes,
            base_lo_mean=base_id_lo,
            seed=seeds[0],
            cycles=ablation_cycles,
            heartbeats_per_cycle=heartbeats_per_cycle,
            lr_fast=lr_fast,
            lr_slow=lr_slow * 1.5,
            sleep_epochs=max(2, sleep_epochs),
            weight_decay=0.0,
            kl_max_threshold=kl_max_threshold,
            kl_topk=kl_topk,
            reward_mode=reward_mode,
            anchor_batch_size=anchor_batch_size,
            run_dir=runs_root / "ablation_B",
        )
        org_c, _ = _run_organism(
            label=f"{tag}_C_dual_kl",
            env_mode="A",
            kl_anchors_enabled=True,
            controller=controller,
            tokenizer=tokenizer,
            probe_eval=probe_eval,
            probes=probes,
            base_lo_mean=base_id_lo,
            seed=seeds[0],
            cycles=ablation_cycles,
            heartbeats_per_cycle=heartbeats_per_cycle,
            lr_fast=lr_fast,
            lr_slow=lr_slow * 1.5,
            sleep_epochs=max(2, sleep_epochs),
            weight_decay=weight_decay,
            kl_max_threshold=kl_max_threshold,
            kl_topk=kl_topk,
            reward_mode=reward_mode,
            anchor_batch_size=anchor_batch_size,
            run_dir=runs_root / "ablation_C",
        )
        ablation_res = {"B_no_kl": org_b, "C_dual_kl": org_c}

    twins_res: dict[str, Any] = {}
    id_deltas: list[float] = []
    ood_deltas: list[float] = []
    js_list: list[float] = []
    alive_twins = 0
    for s in seeds:
        print(f"\n=== [Part B] Twin Divergence seed={s} ({cycles}c x {heartbeats_per_cycle}hb) ===", flush=True)
        org_a, lp_a = _run_organism(
            label=f"{tag}_twinA_s{s}",
            env_mode="A",
            kl_anchors_enabled=True,
            controller=controller,
            tokenizer=tokenizer,
            probe_eval=probe_eval,
            probes=probes,
            base_lo_mean=base_id_lo,
            seed=s,
            cycles=cycles,
            heartbeats_per_cycle=heartbeats_per_cycle,
            lr_fast=lr_fast,
            lr_slow=lr_slow,
            sleep_epochs=sleep_epochs,
            weight_decay=weight_decay,
            kl_max_threshold=kl_max_threshold,
            kl_topk=kl_topk,
            reward_mode=reward_mode,
            anchor_batch_size=anchor_batch_size,
            run_dir=runs_root / f"seed_{s}" / "twin_A",
        )
        org_b, lp_b = _run_organism(
            label=f"{tag}_twinB_s{s}",
            env_mode="B",
            kl_anchors_enabled=True,
            controller=controller,
            tokenizer=tokenizer,
            probe_eval=probe_eval,
            probes=probes,
            base_lo_mean=base_id_lo,
            seed=s,
            cycles=cycles,
            heartbeats_per_cycle=heartbeats_per_cycle,
            lr_fast=lr_fast,
            lr_slow=lr_slow,
            sleep_epochs=sleep_epochs,
            weight_decay=weight_decay,
            kl_max_threshold=kl_max_threshold,
            kl_topk=kl_topk,
            reward_mode=reward_mode,
            anchor_batch_size=anchor_batch_size,
            run_dir=runs_root / f"seed_{s}" / "twin_B",
        )
        d_id = float(org_b["final_id_logodds"]) - float(org_a["final_id_logodds"])
        d_ood = float(org_b["final_ood_logodds"]) - float(org_a["final_ood_logodds"])
        js_val = float(jensen_shannon_divergence(lp_a, lp_b).item()) if lp_a.numel() > 0 else 0.0
        id_deltas.append(d_id)
        ood_deltas.append(d_ood)
        js_list.append(js_val)
        alive_twins += int(org_a["alive"]) + int(org_b["alive"])
        twins_res[str(s)] = {
            "twin_A": org_a,
            "twin_B": org_b,
            "delta_id_B_minus_A": round(d_id, 4),
            "delta_ood_B_minus_A": round(d_ood, 4),
            "action_subspace_js": round(js_val, 5),
        }

    base_immutable = hashes_before == controller.base_weight_hashes()
    payload = {
        "experiment": f"cross_model_port_{tag}",
        "seeds": list(seeds),
        "cycles": cycles,
        "ablation_cycles": ablation_cycles,
        "runtime": {**runtime_info, "git_commit": get_git_commit_short(), "elapsed_sec": round(time.time() - t0, 2)},
        "plastic_resolved": {
            "num_layers_total": num_total_layers,
            "layer_start": controller.resolved_layer_start,
            "layer_end": controller.resolved_layer_end,
            "wrapped_projections": len(controller.wrapped_modules),
            "wrapped_module_types": wrapped_types,
            "param_counts": controller.parameter_counts(),
        },
        "hyperparams": {
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "sleep_epochs": sleep_epochs,
            "weight_decay": weight_decay,
            "kl_max_threshold": kl_max_threshold,
            "kl_topk": kl_topk,
            "reward_mode": reward_mode,
            "slow_num_experts": slow_num_experts,
        },
        "base_weights_strictly_immutable": base_immutable,
        "base_references": {
            "birth_entropy": round(float(base_probe["entropy"]), 4),
            "val_loss": round(float(base_probe["val_loss"]), 4),
            "id_logodds": round(base_id_lo, 4),
            "ood_logodds": round(base_ood_lo, 4),
        },
        "ablation": ablation_res,
        "twins": twins_res,
        "summary": {
            "alive_twins": f"{alive_twins}/{len(seeds)*2}",
            "delta_id_mean": round(float(np.mean(id_deltas)), 4),
            "delta_ood_mean": round(float(np.mean(ood_deltas)), 4),
            "b_gt_a_id_count": sum(1 for d in id_deltas if d > 0.0),
            "action_js_mean": round(float(np.mean(js_list)), 5),
        },
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"cross_model_port_{tag}.json"
    out_md = out_dir / f"cross_model_port_{tag}.md"
    out_png = Path(assets_dir) / f"cross_model_port_{tag}.png"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_markdown(payload), encoding="utf-8")
    plot_cross_model_port(payload, out_png)
    print(f"\nSaved Cross-Model Port report: {out_json}, {out_md}, {out_png}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3C: Cross-model portability verification")
    p.add_argument("--model-name", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100])
    p.add_argument("--cycles", type=int, default=12)
    p.add_argument("--ablation-cycles", type=int, default=8)
    p.add_argument("--heartbeats-per-cycle", type=int, default=12)
    p.add_argument("--layer-start-ratio", type=float, default=0.35)
    p.add_argument("--layer-end-ratio", type=float, default=0.90)
    p.add_argument("--lr-fast", type=float, default=4e-4)
    p.add_argument("--lr-slow", type=float, default=3.5e-5)
    p.add_argument("--sleep-epochs", type=int, default=1)
    p.add_argument("--kl-topk", type=int, default=128)
    p.add_argument("--anchor-batch-size", type=int, default=2)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--skip-ablation", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    run_cross_model_port(
        model_name=args.model_name,
        tag=args.tag,
        seeds=args.seeds,
        cycles=args.cycles,
        ablation_cycles=args.ablation_cycles,
        heartbeats_per_cycle=args.heartbeats_per_cycle,
        layer_start_ratio=args.layer_start_ratio,
        layer_end_ratio=args.layer_end_ratio,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        sleep_epochs=args.sleep_epochs,
        kl_topk=args.kl_topk,
        anchor_batch_size=args.anchor_batch_size,
        load_in_4bit=args.load_in_4bit,
        trust_remote_code=args.trust_remote_code,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        skip_ablation=args.skip_ablation,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
