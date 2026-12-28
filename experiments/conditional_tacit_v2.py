"""Stage 2a (v2.0): Controlled Pilot Comparison for Far-OOD Conditional Tacit Transfer.

Directly compares two parameter-budget-matched arms under the new 16-domain training suite
(`v2_16domain`) and contrastive X/Y sleep margin loss (`contrastive_xy_weight=0.15`):
  - Arm 1 (`e1_single`): v1.0 single Slow adapter (`r=32`, `slow_num_experts=1`)
  - Arm 2 (`e2_gated`):  v2.0 Input-Gated 2-Expert Slow (`r=16 x 2 = 32`, `slow_num_experts=2`,
                         `router_lb_weight=0.05`)

Outputs:
  - `results/conditional_tacit_v2_pilot.json`
  - `results/conditional_tacit_v2_pilot.md`
  - `assets/conditional_tacit_v2_pilot.png`
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.plastic_layer import get_git_commit_short
from experiments.conditional_tacit_eval import run_conditional_tacit_eval


def plot_conditional_tacit_v2_pilot(data: dict[str, Any], out_png: Path) -> None:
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
    arms = data["arms"]
    arm_keys = ["e1_single", "e2_gated"]
    arm_labels = ["Arm 1: 16-Domain\nSingle Slow (E=1, r=32)", "Arm 2: 16-Domain\nGated 2-Expert (E=2, r=16x2)"]
    colors = ["#2563EB", "#059669"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    # Panel A: In-Domain vs Unseen OOD Interaction (N - I)
    x = np.arange(2)
    w = 0.34
    id_means = [arms[k]["summary"]["in_domain"]["interaction"]["mean"] for k in arm_keys]
    id_sds = [arms[k]["summary"]["in_domain"]["interaction"]["sd"] for k in arm_keys]
    ood_means = [arms[k]["summary"]["ood"]["interaction"]["mean"] for k in arm_keys]
    ood_sds = [arms[k]["summary"]["ood"]["interaction"]["sd"] for k in arm_keys]

    ax1.bar(x - w / 2, id_means, width=w, yerr=id_sds, capsize=4, color="#2563EB", alpha=0.86, label="In-Domain Interaction (N - I)")
    ax1.bar(x + w / 2, ood_means, width=w, yerr=ood_sds, capsize=4, color="#059669", alpha=0.86, label="Unseen OOD Interaction (N - I)")
    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    # Phase 4c v1.0 OOD baseline reference (+0.0595)
    ax1.axhline(0.0595, color="#D97706", linestyle="--", linewidth=1.3, label="v1.0 Phase 4c OOD Mean (+0.0595)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_labels, fontsize=9.0)
    ax1.set_ylabel("Interaction Delta CSI (Normal - Inverted)")
    ax1.set_title("A. Pilot Comparison: In-Domain & Unseen OOD Transfer")
    ax1.legend(loc="best", fontsize=8.3)

    # Panel B: Per-domain OOD interaction across 10 unseen domains
    base_pairs = arms["e1_single"]["base_eval"]["ood"]["per_pair"]
    dom_labels = [p["id"] for p in base_pairs]
    xd = np.arange(len(dom_labels))
    wd = 0.38
    for idx_a, (akey, alabel, col) in enumerate(zip(arm_keys, ["E=1 Single", "E=2 Gated"], colors)):
        seeds = arms[akey]["seeds"]
        vals = []
        for pidx in range(len(base_pairs)):
            nv = [arms[akey]["per_seed"][str(s)]["normal"]["ood"]["per_pair"][pidx]["delta_csi"] for s in seeds]
            iv = [arms[akey]["per_seed"][str(s)]["inverted"]["ood"]["per_pair"][pidx]["delta_csi"] for s in seeds]
            vals.append(float(np.mean([a - b for a, b in zip(nv, iv)])))
        offset = -wd / 2 if idx_a == 0 else wd / 2
        ax2.bar(xd + offset, vals, width=wd, color=col, alpha=0.85, label=alabel)
    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(dom_labels, fontsize=8.2, rotation=25)
    ax2.set_ylabel("Mean OOD Interaction (N - I)")
    ax2.set_title("B. Per-Domain Unseen OOD Breakdown (10 Pairs)")
    ax2.legend(loc="best", fontsize=8.5)

    fig.suptitle(
        f"NeuroPlastic-Core v2.0 Stage 2a Pilot (N={len(data['seeds'])} seeds x {data['cycles']}c, 16-Domain Suite)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor="white")
    plt.close(fig)


def render_pilot_markdown(data: dict[str, Any]) -> str:
    arms = data["arms"]
    lines = [
        f"# Stage 2a (`v2.0`) パイロット比較: 16 ドメイン × 単一 Slow (`E=1`) vs Input-Gated 2-Expert (`E=2`)",
        "",
        f"- **Git Commit**: `{data['runtime']['git_commit']}` | **Seeds**: `{data['seeds']}` | **Cycles**: `{data['cycles']}` | **Domain Set**: `v2_16domain`",
        f"- **Selected Winner**: **`{data['winner']}`** ({data['winner_reason']})",
        "",
        "| Arm (Same Total Rank `r=32`) | Alive | ID Interaction (`N - I`) | **Unseen OOD Interaction (`N - I`)** | OOD `N>I` | OOD Hedges' `g` | OOD `p_perm` | Mean Final KL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for akey, label in [
        ("e1_single", "Arm 1: 16-Domain + Single Slow (`E=1`)"),
        ("e2_gated", "Arm 2: 16-Domain + Gated 2-Expert (`E=2`)"),
    ]:
        a = arms[akey]
        id_itx = a["summary"]["in_domain"]["interaction"]
        ood_itx = a["summary"]["ood"]["interaction"]
        kls = [
            a["per_seed"][str(s)][rg]["final_kl_base_cur"]
            for s in a["seeds"]
            for rg in ("normal", "inverted")
        ]
        lines.append(
            f"| **{label}** | `{a['summary']['alive_organisms']}` | "
            f"`{id_itx['mean']:+.4f} +/- {id_itx['sd']:.4f}` | "
            f"**`{ood_itx['mean']:+.4f} +/- {ood_itx['sd']:.4f}`** | "
            f"`{a['summary']['ood']['normal_gt_inverted_count']}/{len(a['seeds'])}` | "
            f"`{ood_itx['hedges_g']:+.3f}` | `{ood_itx['p_perm_exact_two_sided']:.4f}` | `{float(np.mean(kls)):.3f}` |"
        )
    # Router separation stats for Arm 2
    r_seps = []
    for s in arms["e2_gated"]["seeds"]:
        for rg in ("normal", "inverted"):
            ro = arms["e2_gated"]["per_seed"][str(s)][rg].get("router_ood_separation")
            if isinstance(ro, dict):
                r_seps.append(float(ro["abs_gate_separation"]))
    if r_seps:
        lines.extend(
            [
                "",
                f"- **Arm 2 (`E=2`) Router OOD Context Separation (`|P(e0|X) - P(e0|Y)|`)**: Mean `{float(np.mean(r_seps)):.4f}` (max `{float(np.max(r_seps)):.4f}`)",
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2a v2.0 Pilot: E=1 vs E=2 Gated Slow on 16-domain suite")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--cycles", type=int, default=24)
    p.add_argument("--heartbeats-per-cycle", type=int, default=12)
    p.add_argument("--model-name", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--lr-slow", type=float, default=4.5e-5)
    p.add_argument("--contrastive-xy-weight", type=float, default=0.15)
    p.add_argument("--router-lb-weight", type=float, default=0.05)
    p.add_argument("--resume-partial", action="store_true")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    print("=== Stage 2a Pilot Arm 1: 16-Domain + Single Slow (E=1) ===", flush=True)
    arm1 = run_conditional_tacit_eval(
        seeds=args.seeds,
        cycles=args.cycles,
        heartbeats_per_cycle=args.heartbeats_per_cycle,
        include_sham=False,
        model_name=args.model_name,
        lr_slow=args.lr_slow,
        domain_set="v2_16domain",
        slow_num_experts=1,
        contrastive_xy_weight=args.contrastive_xy_weight,
        router_lb_weight=0.0,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        resume_partial=args.resume_partial,
        quick=args.quick,
        report_prefix="conditional_tacit_v2_pilot_e1",
        runs_dir="runs/conditional_tacit_v2_pilot_e1",
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n=== Stage 2a Pilot Arm 2: 16-Domain + Input-Gated 2-Expert Slow (E=2) ===", flush=True)
    arm2 = run_conditional_tacit_eval(
        seeds=args.seeds,
        cycles=args.cycles,
        heartbeats_per_cycle=args.heartbeats_per_cycle,
        include_sham=False,
        model_name=args.model_name,
        lr_slow=args.lr_slow,
        domain_set="v2_16domain",
        slow_num_experts=2,
        contrastive_xy_weight=args.contrastive_xy_weight,
        router_lb_weight=args.router_lb_weight,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        resume_partial=args.resume_partial,
        quick=args.quick,
        report_prefix="conditional_tacit_v2_pilot_e2",
        runs_dir="runs/conditional_tacit_v2_pilot_e2",
    )

    o1 = float(arm1["summary"]["ood"]["interaction"]["mean"])
    o2 = float(arm2["summary"]["ood"]["interaction"]["mean"])
    alive1 = bool(arm1["summary"]["all_alive"])
    alive2 = bool(arm2["summary"]["all_alive"])
    if alive2 and (not alive1 or o2 >= o1):
        winner = "e2_gated"
        reason = f"Higher Unseen OOD interaction ({o2:+.4f} vs {o1:+.4f}) with full survival"
    else:
        winner = "e1_single"
        reason = f"Higher Unseen OOD interaction ({o1:+.4f} vs {o2:+.4f}) with full survival"

    payload = {
        "experiment": "conditional_tacit_v2_pilot",
        "seeds": list(args.seeds),
        "cycles": int(arm1["cycles"]),
        "runtime": {
            "git_commit": get_git_commit_short(),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "winner": winner,
        "winner_reason": reason,
        "arms": {"e1_single": arm1, "e2_gated": arm2},
    }

    out_json = Path("results/conditional_tacit_v2_pilot.json")
    out_md = Path("results/conditional_tacit_v2_pilot.md")
    out_png = Path("assets/conditional_tacit_v2_pilot.png")
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_pilot_markdown(payload), encoding="utf-8")
    plot_conditional_tacit_v2_pilot(payload, out_png)
    print(f"\n[Stage 2a Pilot Complete] Winner={winner} ({reason}) -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
