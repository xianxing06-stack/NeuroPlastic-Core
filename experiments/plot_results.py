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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=200)

    # Panel 1: Same-Env Null Control vs Cross-Env JS distribution
    same_a = nc["raw_distributions"]["same_env_A_js"]
    same_b = nc["raw_distributions"]["same_env_B_js"]
    same_all = same_a + same_b
    cross_all = nc["raw_distributions"].get(
        "cross_env_unmatched_js", nc["raw_distributions"].get("cross_env_all_js", [])
    )

    bp = ax1.boxplot(
        [same_all, cross_all],
        positions=[1, 2],
        widths=0.42,
        patch_artist=True,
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
        1.0 + rng.uniform(-0.12, 0.12, size=len(same_all)),
        same_all,
        color="#475569",
        alpha=0.75,
        s=28,
        zorder=4,
    )
    ax1.scatter(
        2.0 + rng.uniform(-0.12, 0.12, size=len(cross_all)),
        cross_all,
        color="#2563EB",
        alpha=0.75,
        s=28,
        zorder=4,
    )
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels(
        [f"Same-Env Null\n(N={len(same_all)} pairs)", f"Cross-Env i!=j\n(N={len(cross_all)} pairs)"]
    )
    ax1.set_ylabel("Pairwise Next-Token JS(P || Q) [nats]")
    ax1.set_title("Null Control: Format Drift vs Environmental JS")
    ax1.set_ylim(0.0, max(max(same_all), max(cross_all)) * 1.28)
    p_js = nc.get("js_exact_mantel_perm_p", nc.get("js_mann_whitney_p_greater", 1.0))
    p_lo = nc.get("abs_logodds_exact_mantel_perm_p", nc.get("abs_logodds_mann_whitney_p_greater", 1.0))
    ax1.text(
        1.5,
        max(max(same_all), max(cross_all)) * 1.14,
        f"JS Ratio = {nc['js_cross_over_same_ratio']:.2f}x (Mantel p = {p_js:.3f})\n"
        f"|Delta LO| Ratio = {nc['abs_logodds_cross_over_same_ratio']:.2f}x (Mantel p = {p_lo:.3f})",
        ha="center",
        va="center",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # Panel 2: 5-Seed Homeostatic Regime Twin A vs Twin B Log-Odds Trajectory
    trajs_a = [data["per_seed"][s]["twin_A"]["trajectory"] for s in seeds]
    trajs_b = [data["per_seed"][s]["twin_B"]["trajectory"] for s in seeds]
    c_a, m_a, s_a = _aggregate_series(trajs_a, max_cycle, "logodds_mean")
    c_b, m_b, s_b = _aggregate_series(trajs_b, max_cycle, "logodds_mean")

    ax2.axhline(base_lo, color="#64748B", linestyle=":", linewidth=1.4, label=f"Frozen Base ({base_lo:+.3f})")
    ax2.plot(c_a, m_a, color="#0284C7", marker="o", linewidth=2.3, markersize=5.5, label="Twin A (Env A: Sanctuary, 5/5 Alive)")
    ax2.fill_between(c_a, m_a - s_a, m_a + s_a, color="#0284C7", alpha=0.16)
    ax2.plot(c_b, m_b, color="#EA580C", marker="s", linewidth=2.3, markersize=5.5, label="Twin B (Env B: Frontier, 5/5 Alive)")
    ax2.fill_between(c_b, m_b - s_b, m_b + s_b, color="#EA580C", alpha=0.16)

    g_val = dc.get("paired_hedges_g", dc.get("paired_cohens_d", 0.0))
    ax2.set_title(f"5-Seed Homeostatic Trajectory (g={g_val:+.2f}, p={dc['paired_p_two_sided']:.2f})")
    ax2.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
    ax2.set_ylabel("Preference Log-Odds: log P(Bold) - log P(Cautious)")
    ax2.set_xticks(range(0, max_cycle + 1))
    ax2.set_ylim(0.28, 0.56)
    ax2.legend(loc="lower left", fontsize=8.8)

    fig.suptitle(
        "NeuroPlastic-Core — Same-Env Null Control & 5-Seed Homeostatic Consistency (10/10 Alive)",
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
    bs, is_ = b["summary"], i["summary"]
    bb, ib = b["birth_metrics"], i["birth_metrics"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 4.6), dpi=200)
    colors = ["#2563EB", "#DC2626"]
    labels = ["Qwen3-1.7B-Base\n(RLHF-Free)", "Qwen3-1.7B\n(Instruct / RLHF)"]

    # Panel 1: Birth Entropy & Post-Training Retention
    b_ent_vals = [bb["birth_entropy"], ib["birth_entropy"]]
    f_ent_vals = [
        bb["birth_entropy"] * bs["final_entropy_ratio"]["mean"],
        ib["birth_entropy"] * is_["final_entropy_ratio"]["mean"],
    ]
    x = np.arange(2)
    w = 0.34
    bars1 = ax1.bar(x - w / 2, b_ent_vals, width=w, color=["#93C5FD", "#FCA5A5"], edgecolor="#334155", label="Birth Entropy H_0")
    bars2 = ax1.bar(x + w / 2, f_ent_vals, width=w, color=colors, edgecolor="#0F172A", label="Final Mean Entropy")
    for bar, val in zip(bars1, b_ent_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    for bar, val, pct in zip(
        bars2, f_ent_vals, [bs["final_entropy_ratio"]["mean"] * 100, is_["final_entropy_ratio"]["mean"] * 100]
    ):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.14, f"{val:.2f}\n({pct:.0f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Probe Entropy [nats]")
    ax1.set_title("Plasticity Headroom & Entropy Collapse")
    ax1.set_ylim(0.0, 8.2)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Survival & Final KL(Base || Cur)
    kl_means = [bs["final_kl_base_cur"]["mean"], is_["final_kl_base_cur"]["mean"]]
    kl_sds = [bs["final_kl_base_cur"]["sd"], is_["final_kl_base_cur"]["sd"]]
    b_surv = bs["alive_organisms"]
    i_surv = is_["alive_organisms"]
    bars_kl = ax2.bar(x, kl_means, yerr=kl_sds, capsize=5, width=0.48, color=colors, alpha=0.88, edgecolor="#0F172A")
    ax2.axhline(2.0, color="#991B1B", linestyle="-.", linewidth=1.2, label="KL Death Limit (2.0)")
    for bar, m, s, surv in zip(bars_kl, kl_means, kl_sds, [b_surv, i_surv]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            m + s + 0.12,
            f"KL={m:.2f}\nAlive: {surv}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Final KL(Base || Cur) [nats]")
    ax2.set_title("Stability & Irreversible Mortality")
    ax2.set_ylim(0.0, max(2.8, max(kl_means[0] + kl_sds[0], kl_means[1] + kl_sds[1]) + 0.65))
    ax2.legend(loc="upper left", fontsize=8.5)

    # Panel 3: Directional Environmental Shift Delta(B - A)
    d_means = [bs["delta_logodds_b_minus_a"]["mean"], is_["delta_logodds_b_minus_a"]["mean"]]
    d_sds = [bs["delta_logodds_b_minus_a"]["sd"], is_["delta_logodds_b_minus_a"]["sd"]]
    bars_d = ax3.bar(x, d_means, yerr=d_sds, capsize=5, width=0.48, color=colors, alpha=0.88, edgecolor="#0F172A")
    ax3.axhline(0.0, color="#334155", linewidth=1.1)
    for bar, m, s in zip(bars_d, d_means, d_sds):
        y_pos = m + s + 0.025 if m >= 0 else m - s - 0.055
        ax3.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{m:+.3f}", ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.set_ylabel("In-Domain Preference Delta (Twin B - Twin A)")
    ax3.set_title("Directional Plasticity (3 Seeds)")
    ax3.set_ylim(-0.35, 0.30)

    fig.suptitle(
        "Why RLHF-Free Base? Direct 1.7B Comparison (Identical Hooks, Seeds 42/100/2026, Zero Persona)",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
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

    nc_path = res_dir / "null_control_multiseed.json"
    if nc_path.exists():
        plot_null_control_and_multiseed(nc_path, assets_dir / "null_control_and_multiseed.png")
        print(f"Generated {assets_dir / 'null_control_and_multiseed.png'}")

    bvi_path = res_dir / "base_vs_instruct.json"
    if bvi_path.exists():
        plot_base_vs_instruct(bvi_path, assets_dir / "base_vs_instruct.png")
        print(f"Generated {assets_dir / 'base_vs_instruct.png'}")


if __name__ == "__main__":
    main()
