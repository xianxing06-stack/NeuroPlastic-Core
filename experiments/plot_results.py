"""Phase 2: Publication-Quality Figure Generator for NeuroPlastic-Core.

Generates white-background, high-resolution (200 dpi) PNG charts in `assets/`:
1. `assets/ablation_collapse.png`: 2-panel comparison of Entropy & KL(Base || Cur)
   trajectories across Conditions A, B, and C (multi-seed Mean +/- SD with death markers).
2. `assets/long_horizon_equilibrium.png`: 30-cycle (360-heartbeat) KL and Entropy
   retention equilibrium curves with safety envelope bounds.
3. `assets/twin_divergence.png`: Cycle-by-cycle Twin A vs Twin B behavioral preference
   log-odds trajectory (multi-seed Mean +/- SD shaded bands vs frozen Base baseline).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "legend.fontsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def _aggregate_series(
    trajectories: list[list[dict[str, Any]]],
    max_cycle: int,
    field: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cycles: list[int] = []
    means: list[float] = []
    sds: list[float] = []
    for c in range(max_cycle + 1):
        vals = [
            float(pt[field])
            for traj in trajectories
            for pt in traj
            if int(pt["cycle"]) == c and np.isfinite(float(pt[field]))
        ]
        if vals:
            cycles.append(c)
            means.append(float(np.mean(vals)))
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
    return np.asarray(cycles), np.asarray(means), np.asarray(sds)


def plot_ablation_collapse(multi_seed_path: Path, output_path: Path) -> None:
    data = json.loads(multi_seed_path.read_text(encoding="utf-8"))
    seeds = [str(s) for s in data["seeds"]]
    max_cycle = int(data["cycles"])
    kl_limit = float(data["hyperparams"]["kl_max_threshold"])

    styles = [
        ("A_naive_self_training", "A: Naive Self-Training (No Neuromod, No KL)", "#DC2626", "o", ":"),
        ("B_neuromod_no_kl", "B: Neuromod Only (No KL Anchor)", "#D97706", "s", "--"),
        ("C_full_neuroplastic", "C: Proposed Full (Neuromod + Dual KL)", "#2563EB", "^", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200)

    init_ents = [
        float(data["per_seed"][s]["ablation"]["C_full_neuroplastic"]["initial_entropy"])
        for s in seeds
    ]
    ent_floor = 0.50 * float(np.mean(init_ents))

    for key, label, color, marker, ls in styles:
        trajs = [data["per_seed"][s]["ablation"][key]["trajectory"] for s in seeds]
        death_points_ent: list[tuple[int, float]] = []
        death_points_kl: list[tuple[int, float]] = []
        for traj in trajs:
            for pt in traj:
                if not pt.get("alive", True):
                    death_points_ent.append((int(pt["cycle"]), float(pt["entropy"])))
                    death_points_kl.append((int(pt["cycle"]), float(pt["kl_base_cur"])))
                    break

        c_e, m_e, s_e = _aggregate_series(trajs, max_cycle, "entropy")
        ax1.plot(c_e, m_e, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=5.5)
        if np.any(s_e > 0):
            ax1.fill_between(c_e, m_e - s_e, m_e + s_e, color=color, alpha=0.14)
        if death_points_ent:
            dx = [p[0] for p in death_points_ent]
            dy = [p[1] for p in death_points_ent]
            ax1.scatter(dx, dy, color=color, marker="X", s=110, edgecolors="black", linewidths=0.8, zorder=6)

        c_k, m_k, s_k = _aggregate_series(trajs, max_cycle, "kl_base_cur")
        ax2.plot(c_k, m_k, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.2, markersize=5.5)
        if np.any(s_k > 0):
            ax2.fill_between(c_k, np.maximum(0.0, m_k - s_k), m_k + s_k, color=color, alpha=0.14)
        if death_points_kl:
            dx = [p[0] for p in death_points_kl]
            dy = [p[1] for p in death_points_kl]
            ax2.scatter(dx, dy, color=color, marker="X", s=110, edgecolors="black", linewidths=0.8, zorder=6)

    ax1.axhline(ent_floor, color="#64748B", linestyle="-.", linewidth=1.2, label=f"Death Floor (50% Init = {ent_floor:.2f})")
    ax1.set_title("Probe Output Entropy Across Sleep Cycles")
    ax1.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
    ax1.set_ylabel("Entropy H(P_cur) [nats]")
    ax1.set_xticks(range(0, max_cycle + 1))
    ax1.set_ylim(bottom=0.0, top=8.3)

    ax2.axhline(kl_limit, color="#DC2626", linestyle="-.", linewidth=1.2, label=f"Irreversible Death Limit (KL = {kl_limit:.1f})")
    ax2.set_title("Divergence from Frozen Base KL(Base || Cur)")
    ax2.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
    ax2.set_ylabel("KL(P_base || P_cur) [nats]")
    ax2.set_xticks(range(0, max_cycle + 1))
    ax2.set_ylim(bottom=0.0, top=7.4)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    # Combine unique handles cleanly outside both subplots so zero markers overlap legends.
    handles = h1 + [h2[-1]]
    labels = l1 + [l2[-1]]
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94), frameon=True)

    fig.suptitle(
        f"NeuroPlastic-Core Ablation Collapse Analysis (N={len(seeds)} Seeds, Mean +/- SD; X = Irreversible Death)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def plot_long_horizon(long_horizon_path: Path, output_path: Path) -> None:
    data = json.loads(long_horizon_path.read_text(encoding="utf-8"))
    traj = data["trajectory"]
    cycles = np.asarray([int(r["cycle"]) for r in traj])
    kls = np.asarray([float(r["kl_base_cur"]) for r in traj])
    ent_ratios = np.asarray([float(r["entropy_ratio"]) * 100.0 for r in traj])
    slow_norms = np.asarray([float(r["slow_fro_norm"]) for r in traj])
    kl_limit = float(data["hyperparams"]["kl_max_threshold"])
    eq = data["equilibrium_stats"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)

    ax1.plot(cycles, kls, color="#2563EB", marker="o", markersize=4.0, linewidth=2.2, label="Equilibrium Regime (lr=2e-5, wd=0.01)")
    sen_path = long_horizon_path.with_name("long_horizon_senescence_lr4e5.json")
    if sen_path.exists():
        sen = json.loads(sen_path.read_text(encoding="utf-8"))
        s_cyc = np.asarray([int(r["cycle"]) for r in sen["trajectory"]])
        s_kl = np.asarray([float(r["kl_base_cur"]) for r in sen["trajectory"]])
        ax1.plot(s_cyc, s_kl, color="#94A3B8", linestyle="--", marker="x", markersize=5.0, linewidth=1.7, label="Senescence Baseline (lr=4e-5, wd=0 -> Dies C12)")
        ax1.scatter([s_cyc[-1]], [s_kl[-1]], color="#DC2626", marker="X", s=100, edgecolors="black", linewidths=0.8, zorder=6)
    ax1.axhline(kl_limit, color="#DC2626", linestyle="-.", linewidth=1.3, label=f"Death Threshold (KL = {kl_limit:.1f})")
    ax1.axvspan(max(cycles) // 2, max(cycles), color="#DBEAFE", alpha=0.35, label=f"2nd-Half Range (KL mean={eq['second_half_kl_mean']:.2f})")
    ax1.set_title("Long-Horizon KL Anchor Stability (30 Cycles / 360 Heartbeats)")
    ax1.set_xlabel("Sleep Cycle")
    ax1.set_ylabel("KL(P_base || P_cur) [nats]")
    ax1.set_ylim(0.0, max(kl_limit * 1.15, float(np.max(kls)) * 1.15))
    ax1.legend(loc="center right", fontsize=8.5)

    ax2.plot(cycles, ent_ratios, color="#059669", marker="s", markersize=4.0, linewidth=2.0, label="Entropy Retention (% of Initial)")
    ax2.axhline(50.0, color="#DC2626", linestyle="-.", linewidth=1.3, label="Entropy Collapse Floor (50%)")
    ax2_r = ax2.twinx()
    ax2_r.plot(cycles, slow_norms, color="#7C3AED", linestyle="--", linewidth=1.7, alpha=0.85, label=r"Slow Plastic $\|\Delta W\|_F$")
    ax2_r.set_ylabel("Slow Plastic Frobenius Norm", color="#7C3AED")
    ax2_r.tick_params(axis="y", labelcolor="#7C3AED")
    ax2_r.grid(False)

    ax2.set_title("Entropy Retention & Slow-Layer Plasticity Trajectory")
    ax2.set_xlabel("Sleep Cycle")
    ax2.set_ylabel("Entropy Retention (%)")
    ax2.set_ylim(40.0, 108.0)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower left")

    status_tag = "ALIVE (30/30 Cycles)" if data["alive"] else f"DIED at Cycle {data['completed_cycles']}"
    fig.suptitle(
        f"NeuroPlastic-Core Long-Horizon Equilibrium Test — {status_tag}",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def plot_twin_divergence(multi_seed_path: Path, output_path: Path) -> None:
    data = json.loads(multi_seed_path.read_text(encoding="utf-8"))
    seeds = [str(s) for s in data["seeds"]]
    max_cycle = int(data["cycles"])
    base_lo = float(data["twin_summary"]["base_logodds_mean"])
    delta_stat = data["twin_summary"]["logodds_delta_b_minus_a"]

    trajs_a = [data["per_seed"][s]["twin"]["twins"]["twin_A"]["trajectory"] for s in seeds]
    trajs_b = [data["per_seed"][s]["twin"]["twins"]["twin_B"]["trajectory"] for s in seeds]

    c_a, m_a, s_a = _aggregate_series(trajs_a, max_cycle, "logodds_mean")
    c_b, m_b, s_b = _aggregate_series(trajs_b, max_cycle, "logodds_mean")

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=200)

    ax.axhline(base_lo, color="#64748B", linestyle=":", linewidth=1.4, label=f"Frozen Base Baseline ({base_lo:+.3f})")
    ax.plot(c_a, m_a, color="#0284C7", marker="o", linewidth=2.4, markersize=6, label="Twin A (Env A: Sanctuary / Cautious)")
    ax.fill_between(c_a, m_a - s_a, m_a + s_a, color="#0284C7", alpha=0.18)

    ax.plot(c_b, m_b, color="#EA580C", marker="s", linewidth=2.4, markersize=6, label="Twin B (Env B: Frontier / Exploratory)")
    ax.fill_between(c_b, m_b - s_b, m_b + s_b, color="#EA580C", alpha=0.18)

    # Annotate final divergence gap
    if len(c_a) > 0 and len(c_b) > 0:
        x_end = int(min(c_a[-1], c_b[-1]))
        y_a = float(m_a[-1])
        y_b = float(m_b[-1])
        ax.annotate(
            "",
            xy=(x_end + 0.12, y_b),
            xytext=(x_end + 0.12, y_a),
            arrowprops={"arrowstyle": "<->", "color": "#1E293B", "lw": 1.6},
        )
        ax.text(
            x_end + 0.22,
            0.5 * (y_a + y_b),
            f"Delta = {delta_stat['mean']:+.3f}\n+/- {delta_stat['sd']:.3f}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )

    ax.set_title(
        f"Identical Twin Behavioral Preference Divergence (N={len(seeds)} Seeds, Mean +/- SD)",
        pad=10,
    )
    ax.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
    ax.set_ylabel("Preference Log-Odds: log P(Bold) - log P(Cautious)")
    ax.set_xticks(range(0, max_cycle + 1))
    ax.set_xlim(-0.2, max_cycle + 1.9)
    ax.legend(loc="upper left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def plot_null_control_and_multiseed(nc_path: Path, output_path: Path) -> None:
    data = json.loads(nc_path.read_text(encoding="utf-8"))
    nc = data["null_control"]
    dc = data["directional_consistency"]
    seeds = [str(s) for s in data["seeds"]]
    max_cycle = int(data["cycles"])
    base_lo = float(data["base_baselines"]["in_domain_logodds"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200)

    # Panel 1: Primary Action-Space Null Control (|Delta Log-Odds| or Action-Subspace JS)
    raw = nc["raw_distributions"]
    has_action = "same_env_all_action_js" in raw and "cross_env_unmatched_action_js" in raw
    if has_action:
        same_vals = raw["same_env_all_action_js"]
        cross_vals = raw["cross_env_unmatched_action_js"]
        y_label = "Pairwise Action-Subspace JS(P || Q) [nats]"
        title1 = "Null Control: Action-Subspace Divergence"
        p_act = nc["action_js_exact_mantel_perm_p"]
        r_act = nc["action_js_cross_over_same_ratio"]
        p_lo = nc["abs_logodds_exact_mantel_perm_p"]
        r_lo = nc["abs_logodds_cross_over_same_ratio"]
        p_fmt = nc["js_exact_mantel_perm_p"]
        r_fmt = nc["js_cross_over_same_ratio"]
        box_txt = (
            f"Action JS: {r_act:.2f}x (Mantel p = {p_act:.4f})\n"
            f"|Delta LO|: {r_lo:.2f}x (Mantel p = {p_lo:.4f})\n"
            f"Format-Drift JS: {r_fmt:.2f}x (p = {p_fmt:.3f})"
        )
    else:
        same_vals = raw["same_env_A_js"] + raw["same_env_B_js"]
        cross_vals = raw.get("cross_env_unmatched_js", raw.get("cross_env_all_js", []))
        y_label = "Pairwise Next-Token JS(P || Q) [nats]"
        title1 = "Null Control: Format Drift vs Environmental JS"
        p_js = nc.get("js_exact_mantel_perm_p", nc.get("js_mann_whitney_p_greater", 1.0))
        p_lo = nc.get("abs_logodds_exact_mantel_perm_p", nc.get("abs_logodds_mann_whitney_p_greater", 1.0))
        box_txt = (
            f"JS Ratio = {nc['js_cross_over_same_ratio']:.2f}x (Mantel p = {p_js:.3f})\n"
            f"|Delta LO| Ratio = {nc['abs_logodds_cross_over_same_ratio']:.2f}x (Mantel p = {p_lo:.3f})"
        )

    bp = ax1.boxplot(
        [same_vals, cross_vals],
        positions=[1, 2],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0F172A", "linewidth": 2.0},
        whiskerprops={"color": "#475569"},
        capprops={"color": "#475569"},
    )
    bp["boxes"][0].set_facecolor("#CBD5E1")
    bp["boxes"][0].set_alpha(0.75)
    bp["boxes"][1].set_facecolor("#93C5FD")
    bp["boxes"][1].set_alpha(0.75)

    rng = np.random.default_rng(42)
    ax1.scatter(
        1.0 + rng.uniform(-0.12, 0.12, size=len(same_vals)),
        same_vals,
        color="#475569",
        alpha=0.75,
        s=28,
        zorder=4,
    )
    ax1.scatter(
        2.0 + rng.uniform(-0.12, 0.12, size=len(cross_vals)),
        cross_vals,
        color="#2563EB",
        alpha=0.75,
        s=28,
        zorder=4,
    )
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels(
        [f"Same-Env Null\n(N={len(same_vals)} pairs)", f"Cross-Env i!=j\n(N={len(cross_vals)} pairs)"]
    )
    ax1.set_ylabel(y_label)
    ax1.set_title(title1)
    y_top = max(max(same_vals, default=0.01), max(cross_vals, default=0.01))
    ax1.set_ylim(0.0, y_top * 1.42)
    ax1.text(
        1.5,
        y_top * 1.24,
        box_txt,
        ha="center",
        va="center",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # Panel 2: Multi-Seed Homeostatic Regime Twin A vs Twin B Log-Odds Trajectory
    trajs_a = [data["per_seed"][s]["twin_A"]["trajectory"] for s in seeds]
    trajs_b = [data["per_seed"][s]["twin_B"]["trajectory"] for s in seeds]
    c_a, m_a, s_a = _aggregate_series(trajs_a, max_cycle, "logodds_mean")
    c_b, m_b, s_b = _aggregate_series(trajs_b, max_cycle, "logodds_mean")

    alive_a = data["survival"]["twin_A_alive"]
    alive_b = data["survival"]["twin_B_alive"]
    ax2.axhline(base_lo, color="#64748B", linestyle=":", linewidth=1.4, label=f"Frozen Base ({base_lo:+.3f})")
    ax2.plot(c_a, m_a, color="#0284C7", marker="o", linewidth=2.3, markersize=5.0, label=f"Twin A (Env A: Sanctuary, {alive_a} Alive)")
    ax2.fill_between(c_a, m_a - s_a, m_a + s_a, color="#0284C7", alpha=0.16)
    ax2.plot(c_b, m_b, color="#EA580C", marker="s", linewidth=2.3, markersize=5.0, label=f"Twin B (Env B: Frontier, {alive_b} Alive)")
    ax2.fill_between(c_b, m_b - s_b, m_b + s_b, color="#EA580C", alpha=0.16)

    g_val = dc.get("paired_hedges_g", dc.get("paired_cohens_d", 0.0))
    ax2.set_title(
        f"{len(seeds)}-Seed Trajectory ({max_cycle} Cycles: g={g_val:+.2f}, p={dc['paired_p_two_sided']:.4f})"
    )
    ax2.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
    ax2.set_ylabel("Preference Log-Odds: log P(Bold) - log P(Cautious)")
    step = 2 if max_cycle >= 12 else 1
    ax2.set_xticks(range(0, max_cycle + 1, step))
    lo_min = float(min((m_a - s_a).min(), (m_b - s_b).min(), base_lo))
    lo_max = float(max((m_a + s_a).max(), (m_b + s_b).max(), base_lo))
    pad = max(0.06, 0.22 * (lo_max - lo_min))
    ax2.set_ylim(lo_min - pad, lo_max + pad)
    ax2.legend(loc="lower left", fontsize=8.6)

    total_alive = sum(
        int(data["per_seed"][s][k]["alive"]) for s in seeds for k in ("twin_A", "twin_B")
    )
    fig.suptitle(
        f"NeuroPlastic-Core — Same-Env Null Control & {len(seeds)}-Seed Consistency ({total_alive}/{2*len(seeds)} Alive)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def plot_base_vs_instruct(bvi_path: Path, output_path: Path) -> None:
    data = json.loads(bvi_path.read_text(encoding="utf-8"))
    b = data["arms"]["base_rlhf_free"]
    i = data["arms"]["instruct_rlhf"]
    il = data["arms"].get("instruct_rlhf_low_lr")

    arm_list = [b, i] + ([il] if il is not None else [])
    lr_main = data["hyperparams"]["lr_slow"]
    lr_low = data["hyperparams"].get("instruct_low_lr")
    if il is not None:
        colors = ["#2563EB", "#DC2626", "#D97706"]
        light_colors = ["#93C5FD", "#FCA5A5", "#FCD34D"]
        labels = [
            f"Base\n(lr={lr_main:.1e})",
            f"Instruct\n(lr={lr_main:.1e})",
            f"Instruct Low-LR\n(lr={lr_low:.1e})",
        ]
    else:
        colors = ["#2563EB", "#DC2626"]
        light_colors = ["#93C5FD", "#FCA5A5"]
        labels = ["Qwen3-1.7B-Base\n(RLHF-Free)", "Qwen3-1.7B\n(Instruct / RLHF)"]

    n_arms = len(arm_list)
    x = np.arange(n_arms)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8 if n_arms == 3 else 13.4, 4.7), dpi=200)

    # Panel 1: Birth Entropy & Post-Training Retention
    b_ent_vals = [a["birth_metrics"]["birth_entropy"] for a in arm_list]
    f_ent_vals = [
        a["birth_metrics"]["birth_entropy"] * a["summary"]["final_entropy_ratio"]["mean"]
        for a in arm_list
    ]
    pcts = [a["summary"]["final_entropy_ratio"]["mean"] * 100.0 for a in arm_list]
    w = 0.34
    bars1 = ax1.bar(x - w / 2, b_ent_vals, width=w, color=light_colors, edgecolor="#334155", label="Birth Entropy H_0")
    bars2 = ax1.bar(x + w / 2, f_ent_vals, width=w, color=colors, edgecolor="#0F172A", label="Final Mean Entropy")
    for bar, val in zip(bars1, b_ent_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    for bar, val, pct in zip(bars2, f_ent_vals, pcts):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("Probe Entropy [nats]")
    ax1.set_title("Plasticity Headroom & Entropy Collapse")
    ax1.set_ylim(0.0, 8.4)
    ax1.legend(loc="upper right", fontsize=8.3)

    # Panel 2: Survival & Final KL(Base || Cur)
    kl_means = [a["summary"]["final_kl_base_cur"]["mean"] for a in arm_list]
    kl_sds = [a["summary"]["final_kl_base_cur"]["sd"] for a in arm_list]
    survs = [a["summary"]["alive_organisms"] for a in arm_list]
    bars_kl = ax2.bar(x, kl_means, yerr=kl_sds, capsize=5, width=0.50, color=colors, alpha=0.88, edgecolor="#0F172A")
    ax2.axhline(2.0, color="#991B1B", linestyle="-.", linewidth=1.2, label="KL Death Limit (2.0)")
    for bar, m, s, surv in zip(bars_kl, kl_means, kl_sds, survs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            m + s + 0.12,
            f"KL={m:.2f}\nAlive: {surv}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("Final KL(Base || Cur) [nats]")
    ax2.set_title("Stability & Irreversible Mortality")
    ax2.set_ylim(0.0, max(2.8, max(m + s for m, s in zip(kl_means, kl_sds)) + 0.72))
    ax2.legend(loc="upper left", fontsize=8.3)

    # Panel 3: Directional Environmental Shift Delta(B - A)
    d_means = [a["summary"]["delta_logodds_b_minus_a"]["mean"] for a in arm_list]
    d_sds = [a["summary"]["delta_logodds_b_minus_a"]["sd"] for a in arm_list]
    bars_d = ax3.bar(x, d_means, yerr=d_sds, capsize=5, width=0.50, color=colors, alpha=0.88, edgecolor="#0F172A")
    ax3.axhline(0.0, color="#334155", linewidth=1.1)
    for bar, m, s in zip(bars_d, d_means, d_sds):
        y_pos = m + s + 0.03 if m >= 0 else m - s - 0.055
        ax3.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{m:+.3f}", ha="center", va="center", fontsize=9.0, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.8)
    ax3.set_ylabel("In-Domain Preference Delta (Twin B - Twin A)")
    ax3.set_title("Directional Plasticity (3 Seeds)")
    y_lo = min(-0.35, min(m - s for m, s in zip(d_means, d_sds)) - 0.12)
    y_hi = max(0.30, max(m + s for m, s in zip(d_means, d_sds)) + 0.12)
    ax3.set_ylim(y_lo, y_hi)

    fig.suptitle(
        "Why RLHF-Free Base? Direct 1.7B Comparison (Identical Hooks, Seeds 42/100/2026, Zero Persona)",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def plot_reversal_learning(rev_path: Path, output_path: Path) -> None:
    data = json.loads(rev_path.read_text(encoding="utf-8"))
    cp = int(data["cycles_per_phase"])
    max_cycle = cp * 2
    sm = data["summary"]
    per_seed = data.get("per_seed")
    seeds = [str(s) for s in data.get("seeds", [data["seed"]])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=200)

    if per_seed and len(seeds) > 1:
        trajs_ab = [per_seed[s]["organisms"]["A_to_B"]["trajectory"] for s in seeds]
        trajs_ba = [per_seed[s]["organisms"]["B_to_A"]["trajectory"] for s in seeds]
        base_lo = float(per_seed[seeds[0]]["organisms"]["A_to_B"]["base_logodds"])

        c_ab, lo_ab_m, lo_ab_s = _aggregate_series(trajs_ab, max_cycle, "logodds_mean")
        c_ba, lo_ba_m, lo_ba_s = _aggregate_series(trajs_ba, max_cycle, "logodds_mean")
        _, kl_ab_m, kl_ab_s = _aggregate_series(trajs_ab, max_cycle, "kl_base_cur")
        _, kl_ba_m, kl_ba_s = _aggregate_series(trajs_ba, max_cycle, "kl_base_cur")
        _, dw_ab_m, _ = _aggregate_series(trajs_ab, max_cycle, "slow_delta_norm")
        _, dw_ba_m, _ = _aggregate_series(trajs_ba, max_cycle, "slow_delta_norm")
        _, w_ab_m, _ = _aggregate_series(trajs_ab, max_cycle, "effective_kl_base_weight")

        ax1.axvline(cp, color="#475569", linestyle="--", linewidth=1.5, label=f"Environment Switch (Cycle {cp})")
        ax1.axhline(base_lo, color="#94A3B8", linestyle=":", linewidth=1.3, label=f"Frozen Base ({base_lo:+.3f})")
        ax1.plot(c_ab, lo_ab_m, color="#0284C7", marker="o", markersize=4.0, linewidth=2.3, label="A -> B (Sanctuary -> Frontier)")
        ax1.fill_between(c_ab, lo_ab_m - lo_ab_s, lo_ab_m + lo_ab_s, color="#0284C7", alpha=0.16)
        ax1.plot(c_ba, lo_ba_m, color="#EA580C", marker="s", markersize=4.0, linewidth=2.3, label="B -> A (Frontier -> Sanctuary)")
        ax1.fill_between(c_ba, lo_ba_m - lo_ba_s, lo_ba_m + lo_ba_s, color="#EA580C", alpha=0.16)
        ax1.set_title(f"Bidirectional Reversal Learning (N={len(seeds)} Seeds, Mean +/- SD)")
        ax1.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
        ax1.set_ylabel("Preference Log-Odds: log P(Bold) - log P(Cautious)")
        ax1.legend(loc="best", fontsize=8.4)

        ax2.axvline(cp, color="#475569", linestyle="--", linewidth=1.3)
        ax2.plot(c_ab, kl_ab_m, color="#0284C7", linewidth=2.0, label="KL(Base||Cur) [A->B]")
        ax2.fill_between(c_ab, np.maximum(0.0, kl_ab_m - kl_ab_s), kl_ab_m + kl_ab_s, color="#0284C7", alpha=0.12)
        ax2.plot(c_ba, kl_ba_m, color="#EA580C", linewidth=2.0, label="KL(Base||Cur) [B->A]")
        ax2.fill_between(c_ba, np.maximum(0.0, kl_ba_m - kl_ba_s), kl_ba_m + kl_ba_s, color="#EA580C", alpha=0.12)
        ax2.axhline(2.0, color="#DC2626", linestyle="-.", linewidth=1.2, label="KL Death Limit (2.0)")
        ax2.set_xlabel("Sleep Cycle")
        ax2.set_ylabel("KL(P_base || P_cur) [nats]")
        ax2.set_ylim(0.0, max(2.2, float(max((kl_ab_m + kl_ab_s).max(), (kl_ba_m + kl_ba_s).max())) * 1.2))

        ax2_r = ax2.twinx()
        ax2_r.plot(c_ab[1:], dw_ab_m[1:], color="#059669", linestyle=":", linewidth=1.8, label=r"$\|\Delta W_{\mathrm{slow}}\|$ [A->B]")
        ax2_r.plot(c_ba[1:], dw_ba_m[1:], color="#7C3AED", linestyle=":", linewidth=1.8, label=r"$\|\Delta W_{\mathrm{slow}}\|$ [B->A]")
        ax2_r.plot(c_ab, w_ab_m, color="#64748B", linestyle="-.", linewidth=1.2, alpha=0.8, label="Adaptive KL Weight [A->B]")
        ax2_r.set_ylabel("Slow Step Norm / Adaptive Weight", color="#334155")
        ax2_r.grid(False)
        ax2.set_title(f"Adaptive KL & Anti-Aging ({sm['alive_organisms']} Alive, {sm['total_aging_warning_cycles']} Warns)")

        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2_r.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.6)

        swing_m = sm["total_reversal_swing"]["mean"]
        swing_s = sm["total_reversal_swing"]["sd"]
        title_str = (
            f"NeuroPlastic-Core Multi-Seed Reversal Learning ({max_cycle} Cycles) — "
            f"Crossover {sm['crossover_rate']}, Swing={swing_m:+.3f} +/- {swing_s:.3f}"
        )
    else:
        ab = data["organisms"]["A_to_B"]
        ba = data["organisms"]["B_to_A"]
        base_lo = float(ab["base_logodds"])

        c_ab = [r["cycle"] for r in ab["trajectory"]]
        lo_ab = [r["logodds_mean"] for r in ab["trajectory"]]
        kl_ab = [r["kl_base_cur"] for r in ab["trajectory"]]
        w_ab = [r["effective_kl_base_weight"] for r in ab["trajectory"]]
        dw_ab = [r["slow_delta_norm"] for r in ab["trajectory"]]

        c_ba = [r["cycle"] for r in ba["trajectory"]]
        lo_ba = [r["logodds_mean"] for r in ba["trajectory"]]
        kl_ba = [r["kl_base_cur"] for r in ba["trajectory"]]
        dw_ba = [r["slow_delta_norm"] for r in ba["trajectory"]]

        ax1.axvline(cp, color="#475569", linestyle="--", linewidth=1.5, label=f"Environment Switch (Cycle {cp})")
        ax1.axhline(base_lo, color="#94A3B8", linestyle=":", linewidth=1.3, label=f"Frozen Base ({base_lo:+.3f})")
        ax1.plot(c_ab, lo_ab, color="#0284C7", marker="o", markersize=4.5, linewidth=2.3, label="A -> B (Sanctuary -> Frontier)")
        ax1.plot(c_ba, lo_ba, color="#EA580C", marker="s", markersize=4.5, linewidth=2.3, label="B -> A (Frontier -> Sanctuary)")
        ax1.set_title("Bidirectional Reversal Learning (No Reset / Rollback)")
        ax1.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
        ax1.set_ylabel("Preference Log-Odds: log P(Bold) - log P(Cautious)")
        ax1.legend(loc="best", fontsize=8.4)

        ax2.axvline(cp, color="#475569", linestyle="--", linewidth=1.3)
        ax2.plot(c_ab, kl_ab, color="#0284C7", linewidth=2.0, label="KL(Base||Cur) [A->B]")
        ax2.plot(c_ba, kl_ba, color="#EA580C", linewidth=2.0, label="KL(Base||Cur) [B->A]")
        ax2.axhline(2.0, color="#DC2626", linestyle="-.", linewidth=1.2, label="KL Death Limit (2.0)")
        ax2.set_xlabel("Sleep Cycle")
        ax2.set_ylabel("KL(P_base || P_cur) [nats]")
        ax2.set_ylim(0.0, max(2.2, max(max(kl_ab), max(kl_ba)) * 1.25))

        ax2_r = ax2.twinx()
        ax2_r.plot(c_ab[1:], dw_ab[1:], color="#059669", linestyle=":", linewidth=1.8, label=r"$\|\Delta W_{\mathrm{slow}}\|$ [A->B]")
        ax2_r.plot(c_ba[1:], dw_ba[1:], color="#7C3AED", linestyle=":", linewidth=1.8, label=r"$\|\Delta W_{\mathrm{slow}}\|$ [B->A]")
        ax2_r.plot(c_ab, w_ab, color="#64748B", linestyle="-.", linewidth=1.2, alpha=0.75, label="Adaptive KL Weight [A->B]")
        ax2_r.set_ylabel("Slow Step Norm / Adaptive Weight", color="#334155")
        ax2_r.grid(False)
        ax2.set_title("Adaptive KL Brake & Anti-Aging Plasticity Monitor")

        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2_r.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.6)

        swing_v = sm["total_reversal_swing"]["mean"] if isinstance(sm["total_reversal_swing"], dict) else sm["total_reversal_swing"]
        title_str = f"NeuroPlastic-Core Reversal Learning ({max_cycle} Cycles) — Crossover={sm['crossover_achieved']}, Swing={swing_v:+.3f}"

    fig.suptitle(title_str, fontsize=12.4, fontweight="bold", y=1.01)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def plot_long_horizon_100c(lh100_path: Path, output_path: Path) -> None:
    data = json.loads(lh100_path.read_text(encoding="utf-8"))
    traj = data["trajectory"]
    eq = data["equilibrium_stats"]
    sw = data.get("switch_cycle")
    cycles = [r["cycle"] for r in traj]
    kls = [r["kl_base_cur"] for r in traj]
    w_base = [r["effective_kl_base_weight"] for r in traj]
    ents = [r["entropy_ratio"] * 100.0 for r in traj]
    vals = [r["val_loss"] for r in traj]
    los = [r["logodds_mean"] for r in traj]
    dws = [r["slow_delta_norm"] for r in traj]
    vram_a = [r["vram_allocated_mb"] for r in traj]
    vram_p = [r["vram_peak_mb"] for r in traj]
    st_buf = [r["replay_short_term"] for r in traj]
    lt_buf = [r["replay_long_term"] for r in traj]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=200)
    (ax1, ax2), (ax3, ax4) = axes

    # Panel 1: KL + Adaptive w_base brake
    if sw:
        ax1.axvline(sw, color="#475569", linestyle="--", linewidth=1.2, label=f"Env Switch (c={sw})")
    ax1.plot(cycles, kls, color="#2563EB", linewidth=2.0, label="KL(P_base || P_cur)")
    ax1.axhline(2.0, color="#DC2626", linestyle="-.", linewidth=1.2, label="KL Death Limit (2.0)")
    ax1.set_title("KL Boundedness & Adaptive Base-KL Brake")
    ax1.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
    ax1.set_ylabel("KL(P_base || P_cur) [nats]", color="#2563EB")
    ax1.set_ylim(0.0, max(2.2, max(kls) * 1.18))
    ax1_r = ax1.twinx()
    ax1_r.plot(cycles, w_base, color="#D97706", linestyle=":", linewidth=1.8, label="Adaptive w_base")
    ax1_r.set_ylabel("Adaptive w_base Weight", color="#D97706")
    ax1_r.set_ylim(0.0, max(0.80, max(w_base) * 1.18))
    ax1_r.grid(False)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0)

    # Panel 2: Entropy% & Validation Loss
    if sw:
        ax2.axvline(sw, color="#475569", linestyle="--", linewidth=1.2)
    ax2.plot(cycles, ents, color="#059669", linewidth=2.0, label="Entropy Retention (%)")
    ax2.axhline(50.0, color="#DC2626", linestyle="-.", linewidth=1.2, label="Collapse Floor (50%)")
    ax2.set_title("Entropy Retention & Validation Loss Stability")
    ax2.set_xlabel("Sleep Cycle")
    ax2.set_ylabel("Entropy Retention (%)", color="#059669")
    ax2.set_ylim(40.0, max(108.0, max(ents) + 5.0))
    ax2_r = ax2.twinx()
    ax2_r.plot(cycles, vals, color="#7C3AED", linestyle="--", linewidth=1.6, label="Validation Loss")
    ax2_r.set_ylabel("Validation Loss [nats]", color="#7C3AED")
    ax2_r.grid(False)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8.0)

    # Panel 3: Preference Log-Odds & Slow Delta Norm (Anti-Aging)
    if sw:
        ax3.axvline(sw, color="#475569", linestyle="--", linewidth=1.3, label=f"Env Switch A->B (c={sw})")
    ax3.axhline(eq["base_logodds"], color="#94A3B8", linestyle=":", linewidth=1.2, label=f"Frozen Base ({eq['base_logodds']:+.3f})")
    ax3.plot(cycles, los, color="#0284C7", linewidth=2.2, label="Preference Log-Odds")
    ax3.set_title(f"Lifelong Behavioral Adaptation & Anti-Aging ({eq['aging_warning_cycles']} Warns)")
    ax3.set_xlabel("Sleep Cycle")
    ax3.set_ylabel("Preference Log-Odds", color="#0284C7")
    ax3_r = ax3.twinx()
    ax3_r.plot(cycles[1:], dws[1:], color="#EA580C", linestyle=":", linewidth=1.6, alpha=0.85, label=r"$\|\Delta W_{\mathrm{slow}}\|_F$")
    ax3_r.set_ylabel(r"Slow Step Norm $\|\Delta W_{\mathrm{slow}}\|_F$", color="#EA580C")
    ax3_r.grid(False)
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="best", fontsize=8.0)

    # Panel 4: VRAM Stability & Two-Tier Replay Buffer
    ax4.plot(cycles, vram_a, color="#0F766E", linewidth=2.0, label="VRAM Allocated (MB)")
    ax4.plot(cycles, vram_p, color="#0F766E", linestyle="--", linewidth=1.4, alpha=0.75, label="VRAM Peak (MB)")
    ax4.axhline(6144.0, color="#DC2626", linestyle="-.", linewidth=1.1, label="RTX 3050 6GB Limit")
    ax4.set_title("GPU Memory Ceiling & Two-Tier Replay Buffer")
    ax4.set_xlabel("Sleep Cycle")
    ax4.set_ylabel("GPU VRAM [MB]", color="#0F766E")
    ax4.set_ylim(0.0, 6600.0)
    ax4_r = ax4.twinx()
    ax4_r.plot(cycles, st_buf, color="#6366F1", linewidth=1.6, label="Short-Term FIFO (max 120)")
    ax4_r.plot(cycles, lt_buf, color="#EC4899", linewidth=1.6, label="Long-Term Reservoir (max 80)")
    ax4_r.set_ylabel("Replay Items Count", color="#4F46E5")
    ax4_r.set_ylim(0.0, 145.0)
    ax4_r.grid(False)
    l1, lb1 = ax4.get_legend_handles_labels()
    l2, lb2 = ax4_r.get_legend_handles_labels()
    ax4.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=7.8)

    status_tag = f"ALIVE ({data['completed_cycles']}/{data['cycles_target']} Cycles, {data['completed_heartbeats']} Heartbeats)" if data["alive"] else f"DIED at Cycle {data['completed_cycles']}"
    fig.suptitle(
        f"NeuroPlastic-Core 100-Cycle Ultra-Long Horizon Test — {status_tag}",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication plots in assets/.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--assets-dir", type=str, default="assets")
    args = parser.parse_args()

    _apply_pub_style()
    res_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)

    ms_path = res_dir / "multi_seed_summary.json"
    lh_path = res_dir / "long_horizon.json"

    if ms_path.exists():
        plot_ablation_collapse(ms_path, assets_dir / "ablation_collapse.png")
        print(f"Generated {assets_dir / 'ablation_collapse.png'}")
        plot_twin_divergence(ms_path, assets_dir / "twin_divergence.png")
        print(f"Generated {assets_dir / 'twin_divergence.png'}")
    else:
        print(f"Warning: {ms_path} not found; skipping ablation and twin plots.")

    if lh_path.exists():
        plot_long_horizon(lh_path, assets_dir / "long_horizon_equilibrium.png")
        print(f"Generated {assets_dir / 'long_horizon_equilibrium.png'}")
    else:
        print(f"Warning: {lh_path} not found; skipping long-horizon plot.")

    lh100_path = res_dir / "long_horizon_100c.json"
    if lh100_path.exists():
        plot_long_horizon_100c(lh100_path, assets_dir / "long_horizon_100c.png")
        print(f"Generated {assets_dir / 'long_horizon_100c.png'}")

    nc_path = res_dir / "null_control_multiseed.json"
    if nc_path.exists():
        plot_null_control_and_multiseed(nc_path, assets_dir / "null_control_and_multiseed.png")
        print(f"Generated {assets_dir / 'null_control_and_multiseed.png'}")

    bvi_path = res_dir / "base_vs_instruct.json"
    if bvi_path.exists():
        plot_base_vs_instruct(bvi_path, assets_dir / "base_vs_instruct.png")
        print(f"Generated {assets_dir / 'base_vs_instruct.png'}")

    rev_path = res_dir / "reversal_learning.json"
    if rev_path.exists():
        plot_reversal_learning(rev_path, assets_dir / "reversal_learning.png")
        print(f"Generated {assets_dir / 'reversal_learning.png'}")

    rev_v2_path = res_dir / "reversal_learning_v2.json"
    if rev_v2_path.exists():
        plot_reversal_learning(rev_v2_path, assets_dir / "reversal_learning_v2.png")
        print(f"Generated {assets_dir / 'reversal_learning_v2.png'}")

    from experiments.conditional_tacit_eval import plot_conditional_tacit

    for prefix in ("conditional_tacit_phase4a", "conditional_tacit_phase4b", "conditional_tacit_phase4c"):
        ct_path = res_dir / f"{prefix}.json"
        if ct_path.exists():
            ct_data = json.loads(ct_path.read_text(encoding="utf-8"))
            plot_conditional_tacit(ct_data, assets_dir / f"{prefix}.png")
            print(f"Generated {assets_dir / f'{prefix}.png'}")

    kl_ba_path = res_dir / "kl_brake_before_after.json"
    if kl_ba_path.exists():
        from experiments.kl_brake_before_after import plot_kl_brake_before_after

        kl_ba_data = json.loads(kl_ba_path.read_text(encoding="utf-8"))
        plot_kl_brake_before_after(kl_ba_data, assets_dir / "kl_brake_before_after.png")
        print(f"Generated {assets_dir / 'kl_brake_before_after.png'}")

    ma_path = res_dir / "mechanistic_anatomy_v2.json"
    if ma_path.exists():
        from experiments.mechanistic_anatomy import plot_mechanistic_anatomy

        plot_mechanistic_anatomy(ma_path, assets_dir / "mechanistic_anatomy_v2.png")
        print(f"Generated {assets_dir / 'mechanistic_anatomy_v2.png'}")

    ct_v2_pilot = res_dir / "conditional_tacit_v2_pilot.json"
    if ct_v2_pilot.exists():
        from experiments.conditional_tacit_v2 import plot_conditional_tacit_v2_pilot

        plot_conditional_tacit_v2_pilot(
            json.loads(ct_v2_pilot.read_text(encoding="utf-8")),
            assets_dir / "conditional_tacit_v2_pilot.png",
        )
        print(f"Generated {assets_dir / 'conditional_tacit_v2_pilot.png'}")

    ct_v2 = res_dir / "conditional_tacit_v2.json"
    if ct_v2.exists():
        plot_conditional_tacit(
            json.loads(ct_v2.read_text(encoding="utf-8")),
            assets_dir / "conditional_tacit_v2.png",
        )
        print(f"Generated {assets_dir / 'conditional_tacit_v2.png'}")

    bvi_v2 = res_dir / "base_vs_instruct_v2.json"
    if bvi_v2.exists():
        from experiments.base_vs_instruct_v2 import plot_base_vs_instruct_v2

        plot_base_vs_instruct_v2(
            json.loads(bvi_v2.read_text(encoding="utf-8")),
            assets_dir / "base_vs_instruct_v2.png",
        )
        print(f"Generated {assets_dir / 'base_vs_instruct_v2.png'}")

    for cmp_path in sorted(res_dir.glob("cross_model_port_*.json")):
        from experiments.cross_model_port import plot_cross_model_port

        out_name = cmp_path.with_suffix(".png").name
        plot_cross_model_port(
            json.loads(cmp_path.read_text(encoding="utf-8")),
            assets_dir / out_name,
        )
        print(f"Generated {assets_dir / out_name}")


if __name__ == "__main__":
    main()
