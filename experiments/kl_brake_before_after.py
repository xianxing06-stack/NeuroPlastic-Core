"""NeuroPlastic-Core v1.0 — Adaptive KL Brake Quadratic Curve Before/After Comparison.

Compares the exact real 100-cycle runs (50c Env A -> 50c Env B, seed=42, Qwen3-1.7B-Base BF16):
- Before (commit `6a6c471`): late ramp `u >= 0.70`, exponent `1.5`, `max_weight = 0.60`, no `lr_slow` throttle
  -> Cycle 84 death (`KL = 2.2692 > 2.0`, 2nd-half KL slope `+0.01094/c`, `val_loss = 4.942`).
- After (commit `f42db90` / `v1.0`): early quadratic brake `u >= 0.55`, exponent `2.0`, `max_weight = 1.50`
  + danger-zone `lr_slow` throttle (`0.5x` at `u >= 0.75`, `0.25x` at `u >= 0.85`)
  -> 100/100 cycles survived (`Max KL = 1.5193`, 2nd-half KL slope `-0.00479/c`, `val_loss = 4.197`, full `+1.430` reversal).

Outputs:
- `results/kl_brake_before_after.json` (self-contained archived trajectories for offline re-plotting)
- `results/kl_brake_before_after.md`
- `assets/kl_brake_before_after.png`
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.sleep import compute_adaptive_kl_base_weight, compute_effective_lr_slow


def compute_legacy_kl_base_weight(
    base_weight: float = 0.15,
    current_kl_base: float = 0.0,
    kl_max_threshold: float = 2.0,
    min_weight: float = 0.05,
    max_weight: float = 0.60,
) -> float:
    """Exact pre-fix Wall-1 adaptive KL brake formula from commit `6a6c471`."""
    u = max(0.0, min(1.0, float(current_kl_base) / max(1e-6, float(kl_max_threshold))))
    mid_high = max(float(base_weight), min(float(max_weight), 0.35))
    if u < 0.25:
        w = float(min_weight) + (float(base_weight) - float(min_weight)) * (u / 0.25)
    elif u < 0.70:
        w = float(base_weight) + (mid_high - float(base_weight)) * ((u - 0.25) / 0.45)
    else:
        w = mid_high + (float(max_weight) - mid_high) * (((u - 0.70) / 0.30) ** 1.5)
    return float(max(min_weight, min(max_weight, w)))


def _compact_trajectory(raw_report: dict[str, Any]) -> list[dict[str, Any]]:
    keys = (
        "cycle",
        "env_mode",
        "kl_base_cur",
        "entropy_ratio",
        "val_loss",
        "effective_kl_base_weight",
        "logodds_mean",
        "alive",
    )
    return [{k: r[k] for k in keys if k in r} for r in raw_report.get("trajectory", [])]


def plot_kl_brake_before_after(data: dict[str, Any], output_path: Path) -> None:
    """Render 2-panel Before/After figure: analytical brake curve + 100-cycle empirical trajectories."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.alpha": 0.55,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
        }
    )

    kl_limit = 2.0
    kls = np.linspace(0.0, kl_limit, 201)
    w_before = [compute_legacy_kl_base_weight(0.15, float(k), kl_limit) for k in kls]
    w_after = [compute_adaptive_kl_base_weight(0.15, float(k), kl_limit) for k in kls]
    lr_mult = [compute_effective_lr_slow(1.0, float(k), kl_limit) for k in kls]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=200)

    # Panel A: Analytical Brake Formula Comparison + lr_slow Throttle
    ax1.plot(kls, w_before, color="#DC2626", linestyle="--", linewidth=2.2, label="Before (6a6c471): u>=0.70, p=1.5, max=0.60")
    ax1.plot(kls, w_after, color="#0284C7", linewidth=2.5, label="After (v1.0): u>=0.55, p=2.0, max=1.50")
    ax1.axvline(1.10, color="#0284C7", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.axvline(1.40, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.text(1.12, 1.32, "New ramp\nKL=1.10 (u=0.55)", color="#0284C7", fontsize=8.3)
    ax1.text(1.42, 0.22, "Old ramp\nKL=1.40", color="#DC2626", fontsize=8.3)
    ax1.set_xlabel("Current KL(Base || Cur) [nats]")
    ax1.set_ylabel("Adaptive Base Anchor Weight w_base")
    ax1.set_title("A. Analytical Brake Curve & Danger-Zone LR Throttle")
    ax1.set_ylim(0.0, 1.65)

    ax1_r = ax1.twinx()
    ax1_r.step(kls, lr_mult, where="post", color="#059669", linestyle="-.", linewidth=1.8, label="After: lr_slow multiplier (0.5x / 0.25x)")
    ax1_r.set_ylabel("Effective lr_slow Multiplier", color="#059669")
    ax1_r.tick_params(axis="y", labelcolor="#059669")
    ax1_r.set_ylim(0.0, 1.25)
    ax1_r.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0)

    # Panel B: Empirical 100-Cycle KL(Base || Cur) Trajectories (50c Env A -> 50c Env B)
    tb = data["before"]["trajectory"]
    ta = data["after"]["trajectory"]
    xb = [r["cycle"] for r in tb]
    yb = [r["kl_base_cur"] for r in tb]
    xa = [r["cycle"] for r in ta]
    ya = [r["kl_base_cur"] for r in ta]

    ax2.axhline(2.0, color="#991B1B", linestyle=":", linewidth=1.4, label="Death Threshold KL = 2.0")
    ax2.axvline(50, color="#64748B", linestyle="--", linewidth=1.2, label="Env Switch (A -> B at c=50)")
    ax2.plot(xb, yb, color="#DC2626", linewidth=2.0, alpha=0.9, label="Before (6a6c471): Died at c=84 (KL=2.27)")
    ax2.scatter([xb[-1]], [yb[-1]], color="#991B1B", marker="X", s=95, zorder=5)
    ax2.plot(xa, ya, color="#0284C7", linewidth=2.3, label="After (v1.0): 100/100 Alive (Max KL=1.52)")
    ax2.annotate(
        "Cycle 84 Death\n(KL=2.269)",
        xy=(xb[-1], yb[-1]),
        xytext=(61, 2.15),
        arrowprops={"arrowstyle": "->", "color": "#991B1B", "lw": 1.2},
        fontsize=8.5,
        fontweight="bold",
        color="#991B1B",
    )
    ax2.annotate(
        "Equilibrium\n(slope -0.0048/c)",
        xy=(95, ya[-1]),
        xytext=(66, 0.45),
        arrowprops={"arrowstyle": "->", "color": "#0284C7", "lw": 1.2},
        fontsize=8.5,
        fontweight="bold",
        color="#0284C7",
    )
    ax2.set_xlabel("Sleep Cycle (12 Heartbeats / Cycle)")
    ax2.set_ylabel("KL(P_base || P_cur) [nats]")
    ax2.set_title("B. Empirical 100-Cycle Run (50c Env A -> 50c Env B)")
    ax2.set_xlim(0, 102)
    ax2.set_ylim(0.0, 2.50)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "NeuroPlastic-Core Adaptive KL Brake Fix: Diagnosing Cycle-84 Overshoot -> 100/100 Equilibrium",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", metadata={"Software": "NeuroPlastic-Core"})
    plt.close(fig)


def _render_markdown(data: dict[str, Any]) -> str:
    b = data["before"]["summary"]
    a = data["after"]["summary"]
    lines = [
        "# NeuroPlastic-Core v1.0 — Adaptive KL Brake Quadratic Curve Before/After Comparison",
        "",
        "- **Setup**: Identical 100-cycle schedule (`50c Env A -> 50c Env B`, `1,200 heartbeats`, `seed=42` single seed, `Qwen/Qwen3-1.7B-Base` BF16, `lr_slow=3.0e-5`, `kl_topk=128`, `reward=embedding`).",
        "- **Confounding Note (Important)**: Commit `f42db90` jointly introduced **Wall 1** (earlier quadratic KL brake `u >= 0.55, p = 2.0, max_weight = 1.50` + danger-zone `lr_slow` throttle `0.5x / 0.25x`) and **Wall B** (persistent regime-shift latch, minimum cycle replay, transient `kl_prev` relief). Therefore, this table is a **bundled v1.0 stabilization patch comparison (`seed=42`)** rather than an isolated single-factor ablation of the KL brake alone.",
        "- **Diagnosis**: Top-128+Tail KL is a lower bound capturing `~71%` of full-vocab KL; under the original brake (`u >= 0.70`, exponent `1.5`, `max_weight = 0.60`, no `lr_slow` throttle), a late single-sleep jump overshot `KL = 2.0` at Cycle 84 (`1.35 -> 1.95 -> 2.27`).",
        "- **Fix**: Earlier quadratic ramp (`u >= 0.55`, exponent `2.0`, `max_weight = 1.50` to absorb ~30% Top-k attenuation) + automatic danger-zone `lr_slow` throttle (`0.5x` at `u >= 0.75`, `0.25x` at `u >= 0.85`).",
        "",
        "| Metric (100-Cycle Run, `seed=42`) | Before (`6a6c471`: `u>=0.70, p=1.5, max=0.60`) | After (`f42db90` / `v1.0`: `u>=0.55, p=2.0, max=1.50 + lr throttle`) |",
        "| :--- | :---: | :---: |",
        f"| **Survival** | **`{b['alive']}`** (`{b['completed_cycles']}/100`, died at Cycle 84) | **`{a['alive']}`** (**`{a['completed_cycles']}/100`**, 1,200 hb) |",
        f"| **Max `KL(Base \\|\\| Cur)` Observed** | `{b['max_kl_observed']:.4f}` (`> 2.0` limit) | **`{a['max_kl_observed']:.4f}`** (`< 2.0` limit) |",
        f"| **2nd-Half KL Slope (`/cycle`)** | `{b['second_half_kl_slope_per_cycle']:+.5f}/c` (diverging) | **`{a['second_half_kl_slope_per_cycle']:+.5f}/c`** (self-stabilizing) |",
        f"| **Min Entropy Ratio Observed** | `{b['min_entropy_ratio_observed']*100:.1f}%` | **`{a['min_entropy_ratio_observed']*100:.1f}%`** |",
        f"| **Final `val_loss`** | `{b['final_val_loss']:.3f}` (degraded) | **`{a['final_val_loss']:.3f}`** (stable) |",
        f"| **Max Adaptive `w_base` Engaged** | `{b['max_adaptive_kl_weight']:.4f}` | **`{a['max_adaptive_kl_weight']:.4f}`** |",
        f"| **Log-Odds (`Base -> Mid c=50 -> Final`)** | `{b['base_logodds']:+.3f} -> {b['midpoint_logodds']:+.3f} -> {b['final_logodds']:+.3f}` | **`{a['base_logodds']:+.3f} -> {a['midpoint_logodds']:+.3f} -> {a['final_logodds']:+.3f}`** (`+1.430` reversal) |",
        f"| **Aging Warnings** | `{b['aging_warning_cycles']}` | **`{a['aging_warning_cycles']}`** |",
        "",
    ]
    return "\n".join(lines)


def build_kl_brake_comparison(
    before_commit: str = "6a6c471",
    after_json_path: str = "results/long_horizon_100c.json",
    output_dir: str = "results",
    assets_dir: str = "assets",
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    out_json = Path(output_dir) / "kl_brake_before_after.json"
    out_md = Path(output_dir) / "kl_brake_before_after.md"
    out_png = Path(assets_dir) / "kl_brake_before_after.png"

    before_raw_text = subprocess.check_output(
        ["git", "-C", str(repo_root), "show", f"{before_commit}:results/long_horizon_100c.json"],
        text=True,
    )
    before_raw = json.loads(before_raw_text)
    after_raw = json.loads(Path(after_json_path).read_text(encoding="utf-8"))

    def _summarize(raw: dict[str, Any], commit_tag: str) -> dict[str, Any]:
        eq = raw["equilibrium_stats"]
        return {
            "commit": commit_tag,
            "summary": {
                "alive": bool(raw["alive"]),
                "completed_cycles": int(raw["completed_cycles"]),
                "max_kl_observed": float(eq["max_kl_observed"]),
                "second_half_kl_slope_per_cycle": float(eq["second_half_kl_slope_per_cycle"]),
                "min_entropy_ratio_observed": float(eq["min_entropy_ratio_observed"]),
                "final_val_loss": float(eq["final_val_loss"]),
                "max_adaptive_kl_weight": float(eq["max_adaptive_kl_weight"]),
                "base_logodds": float(eq["base_logodds"]),
                "midpoint_logodds": float(eq["midpoint_logodds"]),
                "final_logodds": float(eq["final_logodds"]),
                "aging_warning_cycles": int(eq["aging_warning_cycles"]),
            },
            "trajectory": _compact_trajectory(raw),
        }

    data = {
        "experiment": "kl_brake_before_after",
        "before": _summarize(before_raw, before_commit),
        "after": _summarize(after_raw, "f42db90"),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(_render_markdown(data), encoding="utf-8")
    plot_kl_brake_before_after(data, out_png)
    print(f"Saved KL brake before/after comparison: {out_json}, {out_md}, {out_png}", flush=True)
    return data


def main() -> None:
    p = argparse.ArgumentParser(description="Build adaptive KL brake before/after 100-cycle comparison.")
    p.add_argument("--before-commit", default="6a6c471")
    p.add_argument("--after-json", default="results/long_horizon_100c.json")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--assets-dir", default="assets")
    args = p.parse_args()
    build_kl_brake_comparison(
        before_commit=args.before_commit,
        after_json_path=args.after_json,
        output_dir=args.output_dir,
        assets_dir=args.assets_dir,
    )


if __name__ == "__main__":
    main()
