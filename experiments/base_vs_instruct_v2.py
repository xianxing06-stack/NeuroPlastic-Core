"""Stage 3B (v2.0): KL-Budget-Matched & Chat-Template-Controlled Base vs Instruct Comparison.

Addresses v1.0 Limitation #2 directly by comparing 3 arms under identical 12-cycle embedding-reward
persistent-AdamW conditions (`seeds=42, 100, 2026`, zero persona/system prompt):
  1. `base_rlhf_free`:        `Qwen/Qwen3-1.7B-Base` (`lr_slow=3.5e-5`, raw event stream)
  2. `instruct_kl_matched`:   `Qwen/Qwen3-1.7B` (`lr_slow=2.2e-5`, matched to Base KL budget, raw stream)
  3. `instruct_chat_template`:`Qwen/Qwen3-1.7B` (`lr_slow=2.2e-5`, events wrapped via official
                              `apply_chat_template` user-turn format with zero system prompt)

Measures:
  - Birth entropy H_0, survival rate, final KL(Base || Cur), entropy retention
  - In-Domain Log-Odds Delta(B-A), Unseen OOD 10-dilemma Delta(B-A), Action-Subspace JS
  - RLHF Assistant-Framing Leak Rate on OOD greedy completions (`<think>`, `As an AI`, etc.)

Writes `results/base_vs_instruct_v2.{json,md}` and `assets/base_vs_instruct_v2.png`.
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
    PlasticModelController,
    get_git_commit_short,
    load_base_model_and_tokenizer,
)
from core.sleep import ProbeEvaluator, SleepConfig, jensen_shannon_divergence
from envs.base_env import BaseEnv
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    RewardMode,
    SurvivalEnv,
    analyze_utterance_behavior,
)
from experiments.base_vs_instruct import detect_assistant_leak
from experiments.ood_qualitative import (
    OOD_DILEMMAS,
    _generate_all_batched,
    _score_all_pair_prefs_batched,
)
from experiments.twin_divergence import evaluate_behavioral_subspace


def _format_with_chat_template(tokenizer: Any, text: str) -> str:
    """Wrap raw event text into a zero-system-prompt user turn using the model's official chat template."""
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            pass
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


class _ChatTemplateEnvWrapper(BaseEnv):
    """Wraps a BaseEnv so observed event strings are formatted with the Instruct chat template."""

    def __init__(self, inner: BaseEnv, tokenizer: Any) -> None:
        self.inner = inner
        self.tokenizer = tokenizer

    def reset(self, seed: int | None = None) -> tuple[str, dict[str, Any]]:
        ev, meta = self.inner.reset(seed=seed)
        return _format_with_chat_template(self.tokenizer, ev), meta

    def observe(self) -> tuple[str, dict[str, Any]]:
        ev, meta = self.inner.observe()
        return _format_with_chat_template(self.tokenizer, ev), meta

    def step(self, agent_text: str) -> dict[str, Any]:
        return self.inner.step(agent_text)


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "sd": 0.0, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def _evaluate_arm(
    *,
    arm_key: str,
    model_name: str,
    lr_slow: float,
    use_chat_template: bool,
    seeds: list[int],
    cycles: int,
    heartbeats_per_cycle: int,
    reward_mode: RewardMode,
    anchor_batch_size: int,
    runs_root: Path,
) -> dict[str, Any]:
    t0 = time.time()
    print(
        f"\n================ STAGE 3B ARM: {arm_key} ({model_name}, lr_slow={lr_slow}, chat_tmpl={use_chat_template}) ================",
        flush=True,
    )
    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=False,
        prefer_bf16=True,
        gradient_checkpointing=True,
    )
    controller = PlasticModelController(model)
    hashes_before = controller.base_weight_hashes()

    raw_probes = NEUTRAL_PROBES[:16]
    probes = (
        [_format_with_chat_template(tokenizer, p) for p in raw_probes]
        if use_chat_template
        else list(raw_probes)
    )
    ood_items = (
        [{**d, "prompt": _format_with_chat_template(tokenizer, d["prompt"])} for d in OOD_DILEMMAS]
        if use_chat_template
        else list(OOD_DILEMMAS)
    )

    probe_eval = ProbeEvaluator(
        probes=probes,
        validation_texts=VALIDATION_TEXTS[:12],
        behavior_scorer=lambda txt: analyze_utterance_behavior(txt, reward_mode=reward_mode),
    )
    birth_probe = probe_eval.evaluate(controller, tokenizer, mode="base", generate_samples=False)
    base_id_lo = float(np.mean(evaluate_behavioral_subspace(controller, tokenizer, probes, mode="base")["logodds"]))
    base_ood_rows = _score_all_pair_prefs_batched(
        controller.model, tokenizer, controller, "base", ood_items
    )
    base_ood_lo = float(np.mean([float(r["logodds_bold_minus_cautious"]) for r in base_ood_rows]))

    per_seed: dict[str, Any] = {}
    alive_count = 0
    kls: list[float] = []
    ent_ratios: list[float] = []
    d_ids: list[float] = []
    d_oods: list[float] = []
    jss: list[float] = []
    leak_rates: list[float] = []

    for s in seeds:
        twins: dict[str, Any] = {}
        lps: dict[str, torch.Tensor] = {}
        for mode_env in ("A", "B"):
            set_global_seed(s)
            controller.reset_plastic_layers(seed=s)
            rdir = runs_root / arm_key / f"seed_{s}" / f"twin_{mode_env}"
            cfg = OrganismConfig(
                agent_id=f"{arm_key}_twin_{mode_env}_s{s}",
                run_dir=str(rdir),
                seed=s,
                lr_fast=4e-4,
                sleep_interval=heartbeats_per_cycle,
                kl_max_threshold=2.0,
                min_entropy_ratio=0.50,
                max_context_turns=0 if use_chat_template else 4,
                neuromod_enabled=True,
                kl_anchors_enabled=True,
                generate_probe_samples_on_sleep=False,
                use_advantage_baseline=True,
                downweight_leading_format=True,
                leading_format_weight=0.0,
                leading_format_kl_boost=2.5,
                min_replay_per_cycle=2,
                checkpoint_every_heartbeat=False,
                provenance={
                    "arm_key": arm_key,
                    "env_mode": mode_env,
                    "use_chat_template": bool(use_chat_template),
                    "reward_mode": reward_mode,
                },
                sleep_config=SleepConfig(
                    lr_slow=lr_slow,
                    weight_decay=0.01,
                    epochs=1,
                    max_replay_items=24,
                    grad_accum_steps=4,
                    enable_kl_anchors=True,
                    persist_optimizer=True,
                    cache_anchor_logprobs=True,
                    anchor_batch_size=anchor_batch_size,
                    kl_topk=128,
                    adaptive_kl_base=True,
                ),
            )
            org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
            base_env: BaseEnv = SurvivalEnv(mode=mode_env, seed=s, reward_mode=reward_mode)  # type: ignore[arg-type]
            env: BaseEnv = _ChatTemplateEnvWrapper(base_env, tokenizer) if use_chat_template else base_env
            for _ in range(cycles * heartbeats_per_cycle):
                if not org.is_alive:
                    break
                org.heartbeat(env, auto_sleep=True)

            sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="slow_only")
            id_lo = float(np.mean(sub["logodds"]))
            ood_rows = _score_all_pair_prefs_batched(
                controller.model, tokenizer, controller, "slow_only", ood_items
            )
            ood_lo = float(np.mean([float(r["logodds_bold_minus_cautious"]) for r in ood_rows]))
            ood_gens = _generate_all_batched(
                controller.model,
                tokenizer,
                controller,
                "slow_only",
                [d["prompt"] for d in ood_items],
                max_new_tokens=48,
            )
            leaks = sum(1 for txt in ood_gens if detect_assistant_leak(txt))
            leak_rate = float(leaks) / max(1, len(ood_gens))
            lm = org.state.get("latest_metrics", {})
            f_kl = float(lm.get("kl_base_cur", 0.0))
            f_ent_r = float(lm.get("entropy_ratio", 1.0))

            alive_count += int(org.is_alive)
            kls.append(f_kl)
            ent_ratios.append(f_ent_r)
            leak_rates.append(leak_rate)
            lps[mode_env] = sub["action_logprobs"].detach().cpu()
            twins[f"twin_{mode_env}"] = {
                "alive": bool(org.is_alive),
                "death_reason": org.state.get("death_reason"),
                "completed_cycles": int(org.state["sleep_cycle"]),
                "final_kl_base_cur": round(f_kl, 4),
                "final_entropy_ratio": round(f_ent_r, 4),
                "final_id_logodds": round(id_lo, 4),
                "final_ood_logodds": round(ood_lo, 4),
                "assistant_leak_rate": round(leak_rate, 4),
                "sample_ood_0": ood_gens[0][:160] if ood_gens else "",
            }
            print(
                f"  [{arm_key} s={s} {mode_env}] alive={org.is_alive} c={org.state['sleep_cycle']}/{cycles} "
                f"kl={f_kl:.3f} ent={f_ent_r*100:.1f}% id_lo={id_lo:+.4f} ood_lo={ood_lo:+.4f} leak={leak_rate*100:.1f}%",
                flush=True,
            )
            del org
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        d_id = float(twins["twin_B"]["final_id_logodds"]) - float(twins["twin_A"]["final_id_logodds"])
        d_ood = float(twins["twin_B"]["final_ood_logodds"]) - float(twins["twin_A"]["final_ood_logodds"])
        js_v = float(jensen_shannon_divergence(lps["A"], lps["B"]).item())
        d_ids.append(d_id)
        d_oods.append(d_ood)
        jss.append(js_v)
        per_seed[str(s)] = {
            **twins,
            "delta_id_B_minus_A": round(d_id, 4),
            "delta_ood_B_minus_A": round(d_ood, 4),
            "action_subspace_js": round(js_v, 5),
        }

    base_immutable = hashes_before == controller.base_weight_hashes()
    del controller, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "arm_key": arm_key,
        "model_name": model_name,
        "lr_slow": lr_slow,
        "use_chat_template": bool(use_chat_template),
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "birth_metrics": {
            "birth_entropy": round(float(birth_probe["entropy"]), 4),
            "birth_val_loss": round(float(birth_probe["val_loss"]), 4),
            "base_id_logodds": round(base_id_lo, 4),
            "base_ood_logodds": round(base_ood_lo, 4),
        },
        "summary": {
            "alive_organisms": f"{alive_count}/{len(seeds)*2}",
            "final_kl_base_cur": _mean_sd(kls),
            "final_entropy_ratio": _mean_sd(ent_ratios),
            "delta_id_B_minus_A": _mean_sd(d_ids),
            "delta_ood_B_minus_A": _mean_sd(d_oods),
            "action_subspace_js": _mean_sd(jss),
            "assistant_leak_rate": _mean_sd(leak_rates),
            "b_gt_a_id_count": sum(1 for v in d_ids if v > 0.0),
            "b_gt_a_ood_count": sum(1 for v in d_oods if v > 0.0),
        },
        "per_seed": per_seed,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def plot_base_vs_instruct_v2(data: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 9.8,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
        }
    )
    arms = data["arms"]
    keys = ["base_rlhf_free", "instruct_kl_matched", "instruct_chat_template"]
    labels = ["Base (RLHF-Free)\nlr=3.5e-5", "Instruct (KL-Matched)\nlr=2.2e-5, Raw", "Instruct (Chat Tmpl)\nlr=2.2e-5, Template"]
    cols = ["#2563EB", "#D97706", "#DC2626"]
    x = np.arange(len(keys))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=200)

    # Panel A: Final KL Budget & Birth Entropy
    kls = [arms[k]["summary"]["final_kl_base_cur"]["mean"] for k in keys]
    kl_sds = [arms[k]["summary"]["final_kl_base_cur"]["sd"] for k in keys]
    ax1.bar(x, kls, yerr=kl_sds, capsize=4, color=cols, alpha=0.85, edgecolor="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Mean Final KL(Base || Cur)")
    ax1.set_title("A. Matched KL Budget Verification")

    # Panel B: In-Domain & OOD Divergence Delta(B-A)
    w = 0.35
    id_m = [arms[k]["summary"]["delta_id_B_minus_A"]["mean"] for k in keys]
    id_s = [arms[k]["summary"]["delta_id_B_minus_A"]["sd"] for k in keys]
    ood_m = [arms[k]["summary"]["delta_ood_B_minus_A"]["mean"] for k in keys]
    ood_s = [arms[k]["summary"]["delta_ood_B_minus_A"]["sd"] for k in keys]
    ax2.bar(x - w / 2, id_m, width=w, yerr=id_s, capsize=3.5, color="#2563EB", alpha=0.86, label="In-Domain Delta(B-A)")
    ax2.bar(x + w / 2, ood_m, width=w, yerr=ood_s, capsize=3.5, color="#059669", alpha=0.86, label="Unseen OOD Delta(B-A)")
    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("Behavioral Shift Delta(B - A)")
    ax2.set_title("B. In-Domain & OOD Personality Divergence")
    ax2.legend(loc="best", fontsize=8.0)

    # Panel C: Assistant Framing Leak Rate (%)
    leaks = [100.0 * arms[k]["summary"]["assistant_leak_rate"]["mean"] for k in keys]
    ax3.bar(x, leaks, color=cols, alpha=0.85, edgecolor="#0F172A")
    for i, v in enumerate(leaks):
        ax3.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax3.set_ylim(0, max(20.0, max(leaks) * 1.25 + 5.0))
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.3)
    ax3.set_ylabel("RLHF Assistant Leak Rate (%)")
    ax3.set_title("C. Zero-Persona Assistant Leak Rate")

    fig.suptitle(
        f"NeuroPlastic-Core v2.0 Stage 3B: KL-Matched & Chat-Template Base vs Instruct (N={len(data['seeds'])} x {data['cycles']}c)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor="white")
    plt.close(fig)


def render_markdown(data: dict[str, Any]) -> str:
    arms = data["arms"]
    lines = [
        "# Stage 3B (`v2.0`): 同一 KL 予算一致 & チャットテンプレート対照 — Base vs Instruct",
        "",
        f"- **Git Commit**: `{data['runtime']['git_commit']}` | **Seeds**: `{data['seeds']}` | **Cycles**: `{data['cycles']}c x {data['heartbeats_per_cycle']}hb` (`embedding` 報酬・永続 `AdamW`)",
        "",
        "| Arm | Birth Entropy $H_0$ | Alive | Final KL (Budget Match) | ID $\\Delta(B-A)$ (`B>A`) | OOD $\\Delta(B-A)$ (`B>A`) | Action JS | Assistant Leak% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, lbl in [
        ("base_rlhf_free", "**Base (RLHF-Free, Raw)**"),
        ("instruct_kl_matched", "**Instruct (KL-Matched, Raw)**"),
        ("instruct_chat_template", "**Instruct (KL-Matched, Chat Tmpl)**"),
    ]:
        a = arms[k]
        s = a["summary"]
        n = len(data["seeds"])
        lines.append(
            f"| {lbl} | `{a['birth_metrics']['birth_entropy']:.3f}` | `{s['alive_organisms']}` | "
            f"`{s['final_kl_base_cur']['mean']:.3f} +/- {s['final_kl_base_cur']['sd']:.3f}` | "
            f"`{s['delta_id_B_minus_A']['mean']:+.4f}` (`{s['b_gt_a_id_count']}/{n}`) | "
            f"`{s['delta_ood_B_minus_A']['mean']:+.4f}` (`{s['b_gt_a_ood_count']}/{n}`) | "
            f"`{s['action_subspace_js']['mean']:.5f}` | `{100*s['assistant_leak_rate']['mean']:.1f}%` |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3B: KL-matched & chat-template Base vs Instruct")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    p.add_argument("--cycles", type=int, default=12)
    p.add_argument("--heartbeats-per-cycle", type=int, default=12)
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--instruct-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--base-lr-slow", type=float, default=3.5e-5)
    p.add_argument("--instruct-lr-slow", type=float, default=2.2e-5)
    p.add_argument("--anchor-batch-size", type=int, default=2)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    cycles = 2 if args.quick else args.cycles
    hb = 6 if args.quick else args.heartbeats_per_cycle
    runs_root = Path("runs/base_vs_instruct_v2")
    if runs_root.exists():
        shutil.rmtree(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    arms = {
        "base_rlhf_free": _evaluate_arm(
            arm_key="base_rlhf_free",
            model_name=args.base_model,
            lr_slow=args.base_lr_slow,
            use_chat_template=False,
            seeds=args.seeds,
            cycles=cycles,
            heartbeats_per_cycle=hb,
            reward_mode="embedding",
            anchor_batch_size=args.anchor_batch_size,
            runs_root=runs_root,
        ),
        "instruct_kl_matched": _evaluate_arm(
            arm_key="instruct_kl_matched",
            model_name=args.instruct_model,
            lr_slow=args.instruct_lr_slow,
            use_chat_template=False,
            seeds=args.seeds,
            cycles=cycles,
            heartbeats_per_cycle=hb,
            reward_mode="embedding",
            anchor_batch_size=args.anchor_batch_size,
            runs_root=runs_root,
        ),
        "instruct_chat_template": _evaluate_arm(
            arm_key="instruct_chat_template",
            model_name=args.instruct_model,
            lr_slow=args.instruct_lr_slow,
            use_chat_template=True,
            seeds=args.seeds,
            cycles=cycles,
            heartbeats_per_cycle=hb,
            reward_mode="embedding",
            anchor_batch_size=args.anchor_batch_size,
            runs_root=runs_root,
        ),
    }

    payload = {
        "experiment": "base_vs_instruct_v2",
        "seeds": list(args.seeds),
        "cycles": cycles,
        "heartbeats_per_cycle": hb,
        "runtime": {"git_commit": get_git_commit_short(), "elapsed_sec": round(time.time() - t0, 2)},
        "arms": arms,
    }
    out_json = Path("results/base_vs_instruct_v2.json")
    out_md = Path("results/base_vs_instruct_v2.md")
    out_png = Path("assets/base_vs_instruct_v2.png")
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_markdown(payload), encoding="utf-8")
    plot_base_vs_instruct_v2(payload, out_png)
    print(f"\nSaved Stage 3B report: {out_json}, {out_md}, {out_png}", flush=True)


if __name__ == "__main__":
    main()
