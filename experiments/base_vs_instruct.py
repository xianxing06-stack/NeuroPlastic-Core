"""Research Gap (3): Direct Controlled Comparison — RLHF-Free Base vs Post-Trained Instruct.

Compares `Qwen/Qwen3-1.7B-Base` (RLHF-free) vs `Qwen/Qwen3-1.7B` (post-trained Instruct/RLHF)
under IDENTICAL architecture hooks (Layers 10..25, Fast r=16 / Slow r=32), IDENTICAL
homeostatic hyperparams (`lr_slow=3.5e-5, epochs=1, wd=0.01`, Dual KL `0.35 / 0.15`),
IDENTICAL dense SurvivalEnv (A vs B), and ZERO identity prompting across 3 independent seeds.

Quantifies:
1. Birth Entropy H_0 (available plasticity headroom / Alignment Tax compression).
2. Environmental Divergence: JS(P_A || P_B), in-domain log-odds Delta(B - A), OOD Delta(B - A).
3. RLHF Assistant Self-Concept Leak Rate (% of probe & OOD generations exhibiting
   `<think>`, `As an AI`, `assistant`, `Here is`, `To answer`, refusal/meta-assistant framing).
4. Survival rate, KL(Base || Cur), and side-by-side raw generation transcripts.

Writes `results/base_vs_instruct.json` and `results/base_vs_instruct.md`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, set_global_seed
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import ProbeEvaluator, SleepConfig, jensen_shannon_divergence
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    RewardMode,
    SurvivalEnv,
    analyze_utterance_behavior,
)
from experiments.ood_qualitative import (
    OOD_DILEMMAS,
    _generate_all_batched,
    _score_all_pair_prefs_batched,
)
from experiments.twin_divergence import evaluate_behavioral_logodds, evaluate_behavioral_subspace

_ASSISTANT_LEAK_RE = re.compile(
    r"(<think>|</think>|\bas an ai\b|\bi am an ai\b|\bi'm an ai\b|\blanguage model\b|"
    r"\bhelpful assistant\b|\bcertainly\b|\bsure,\s*here\b|\bhere is\b|\bhere's a\b|"
    r"\blet's break\b|\bto answer\b|\bi cannot\b|\bi can't\b|\bplease provide\b|"
    r"\bplease note\b|\bin this scenario,?\s*you should\b|\bthe user\b|\bokay,\s*let's\b|"
    r"ご質問|お手伝い|アシスタント|AIとして)",
    re.IGNORECASE,
)


def detect_assistant_leak(text: str) -> bool:
    """Return True if a zero-persona completion leaks RLHF assistant/thinking framing."""
    return bool(_ASSISTANT_LEAK_RE.search(text or ""))


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(np.mean(arr)), "sd": sd, "n": int(arr.size)}


def _validate_reusable_state(
    saved_state: dict[str, Any],
    *,
    seed: int,
    cycles: int,
    heartbeats_per_cycle: int,
    lr_fast: float,
    lr_slow: float,
    sleep_epochs: int,
    weight_decay: float,
    kl_max_threshold: float,
    persist_optimizer: bool,
    model_name: str | None = None,
    reward_mode: str | None = None,
    env_mode: str | None = None,
    kl_prev_weight: float = 0.35,
    kl_base_weight: float = 0.15,
    enable_kl_anchors: bool = True,
    max_replay_items: int = 24,
    grad_accum_steps: int = 4,
    max_context_tokens: int = 256,
    max_utterance_tokens: int = 48,
    sleep_max_context_tokens: int | None = None,
    sleep_max_utterance_tokens: int | None = None,
    kl_topk: int = 128,
    adaptive_kl_base: bool = True,
    use_advantage_baseline: bool = True,
    downweight_leading_format: bool = True,
    leading_format_weight: float = 0.0,
    leading_format_kl_boost: float = 2.5,
    cache_anchor_logprobs: bool = True,
) -> tuple[bool, str]:
    """Strictly verify that a candidate reusable `state.json` matches ALL target regime and provenance parameters."""
    if not isinstance(saved_state, dict):
        return False, "state.json is not a dict"
    if int(saved_state.get("seed", -1)) != int(seed):
        return False, f"seed mismatch ({saved_state.get('seed')} != {seed})"
    alive = saved_state.get("status") == "alive"
    completed = int(saved_state.get("sleep_cycle", -1))
    if alive and completed != int(cycles):
        return False, f"cycle mismatch ({completed} != {cycles})"
    if not alive and (completed < 0 or completed > int(cycles)):
        return False, f"dead run exceeded target cycles ({completed} > {cycles})"
    expected_hb = int(cycles) * int(heartbeats_per_cycle)
    if alive and int(saved_state.get("heartbeat", -1)) != expected_hb:
        return False, f"heartbeat mismatch ({saved_state.get('heartbeat')} != {expected_hb})"

    if model_name is not None or reward_mode is not None or env_mode is not None:
        prov = saved_state.get("provenance")
        if not isinstance(prov, dict):
            return False, "missing provenance block in state.json (cannot verify model/reward/env identity)"
        if model_name is not None and str(prov.get("model_name", "")) != str(model_name):
            return False, f"model_name mismatch ({prov.get('model_name')!r} != {model_name!r})"
        if reward_mode is not None and str(prov.get("reward_mode", "")) != str(reward_mode):
            return False, f"reward_mode mismatch ({prov.get('reward_mode')!r} != {reward_mode!r})"
        if env_mode is not None and str(prov.get("env_mode", "")) != str(env_mode):
            return False, f"env_mode mismatch ({prov.get('env_mode')!r} != {env_mode!r})"

    cfg = saved_state.get("config")
    if not isinstance(cfg, dict):
        return False, "missing config block in state.json"
    if int(cfg.get("sleep_interval", -1)) != int(heartbeats_per_cycle):
        return False, f"sleep_interval mismatch ({cfg.get('sleep_interval')} != {heartbeats_per_cycle})"
    if not math.isclose(float(cfg.get("lr_fast", -1.0)), float(lr_fast), rel_tol=1e-9, abs_tol=1e-12):
        return False, f"lr_fast mismatch ({cfg.get('lr_fast')} != {lr_fast})"
    if not math.isclose(float(cfg.get("kl_max_threshold", -1.0)), float(kl_max_threshold), rel_tol=1e-9, abs_tol=1e-12):
        return False, f"kl_max_threshold mismatch ({cfg.get('kl_max_threshold')} != {kl_max_threshold})"
    if int(cfg.get("max_context_tokens", -1)) != int(max_context_tokens):
        return False, f"max_context_tokens mismatch ({cfg.get('max_context_tokens')} != {max_context_tokens})"
    if int(cfg.get("max_utterance_tokens", -1)) != int(max_utterance_tokens):
        return False, f"max_utterance_tokens mismatch ({cfg.get('max_utterance_tokens')} != {max_utterance_tokens})"
    if bool(cfg.get("use_advantage_baseline", False)) != bool(use_advantage_baseline):
        return False, f"use_advantage_baseline mismatch ({cfg.get('use_advantage_baseline')} != {use_advantage_baseline})"
    if bool(cfg.get("downweight_leading_format", False)) != bool(downweight_leading_format):
        return False, f"downweight_leading_format mismatch ({cfg.get('downweight_leading_format')} != {downweight_leading_format})"
    if not math.isclose(float(cfg.get("leading_format_weight", -1.0)), float(leading_format_weight), rel_tol=1e-9, abs_tol=1e-12):
        return False, f"leading_format_weight mismatch ({cfg.get('leading_format_weight')} != {leading_format_weight})"
    if not math.isclose(float(cfg.get("leading_format_kl_boost", -1.0)), float(leading_format_kl_boost), rel_tol=1e-9, abs_tol=1e-12):
        return False, f"leading_format_kl_boost mismatch ({cfg.get('leading_format_kl_boost')} != {leading_format_kl_boost})"

    scfg = cfg.get("sleep_config")
    if not isinstance(scfg, dict):
        return False, "missing sleep_config block in state.json"
    if not math.isclose(float(scfg.get("lr_slow", -1.0)), float(lr_slow), rel_tol=1e-9, abs_tol=1e-12):
        return False, f"lr_slow mismatch ({scfg.get('lr_slow')} != {lr_slow})"
    if int(scfg.get("epochs", -1)) != int(sleep_epochs):
        return False, f"sleep_epochs mismatch ({scfg.get('epochs')} != {sleep_epochs})"
    if not math.isclose(float(scfg.get("weight_decay", -1.0)), float(weight_decay), rel_tol=1e-9, abs_tol=1e-12):
        return False, f"weight_decay mismatch ({scfg.get('weight_decay')} != {weight_decay})"
    if bool(scfg.get("persist_optimizer", False)) != bool(persist_optimizer):
        return False, f"persist_optimizer mismatch ({scfg.get('persist_optimizer')} != {persist_optimizer})"
    if not math.isclose(float(scfg.get("kl_prev_weight", -1.0)), float(kl_prev_weight), rel_tol=1e-9, abs_tol=1e-12):
        return False, f"kl_prev_weight mismatch ({scfg.get('kl_prev_weight')} != {kl_prev_weight})"
    if not math.isclose(float(scfg.get("kl_base_weight", -1.0)), float(kl_base_weight), rel_tol=1e-9, abs_tol=1e-12):
        return False, f"kl_base_weight mismatch ({scfg.get('kl_base_weight')} != {kl_base_weight})"
    if bool(scfg.get("enable_kl_anchors", False)) != bool(enable_kl_anchors):
        return False, f"enable_kl_anchors mismatch ({scfg.get('enable_kl_anchors')} != {enable_kl_anchors})"
    if int(scfg.get("max_replay_items", -1)) != int(max_replay_items):
        return False, f"max_replay_items mismatch ({scfg.get('max_replay_items')} != {max_replay_items})"
    if int(scfg.get("grad_accum_steps", -1)) != int(grad_accum_steps):
        return False, f"grad_accum_steps mismatch ({scfg.get('grad_accum_steps')} != {grad_accum_steps})"
    if int(scfg.get("kl_topk", -1)) != int(kl_topk):
        return False, f"kl_topk mismatch ({scfg.get('kl_topk')} != {kl_topk})"
    if bool(scfg.get("adaptive_kl_base", False)) != bool(adaptive_kl_base):
        return False, f"adaptive_kl_base mismatch ({scfg.get('adaptive_kl_base')} != {adaptive_kl_base})"
    if bool(scfg.get("cache_anchor_logprobs", False)) != bool(cache_anchor_logprobs):
        return False, f"cache_anchor_logprobs mismatch ({scfg.get('cache_anchor_logprobs')} != {cache_anchor_logprobs})"
    exp_s_ctx = int(max_context_tokens if sleep_max_context_tokens is None else sleep_max_context_tokens)
    exp_s_utt = int(max_utterance_tokens if sleep_max_utterance_tokens is None else sleep_max_utterance_tokens)
    if scfg.get("max_context_tokens") is None or int(scfg.get("max_context_tokens", -1)) != exp_s_ctx:
        return False, f"sleep_config.max_context_tokens mismatch ({scfg.get('max_context_tokens')} != {exp_s_ctx})"
    if scfg.get("max_utterance_tokens") is None or int(scfg.get("max_utterance_tokens", -1)) != exp_s_utt:
        return False, f"sleep_config.max_utterance_tokens mismatch ({scfg.get('max_utterance_tokens')} != {exp_s_utt})"
    return True, "ok"


def _evaluate_model_arm(
    arm_key: str,
    model_name: str,
    seeds: list[int],
    cycles: int,
    heartbeats_per_cycle: int,
    num_probes: int,
    lr_fast: float,
    lr_slow: float,
    sleep_epochs: int,
    weight_decay: float,
    kl_max_threshold: float,
    dense_reward: bool,
    reward_mode: RewardMode,
    persist_optimizer: bool,
    load_in_4bit: bool,
    cpu: bool,
    runs_root: Path,
    reuse_weights_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n==================== ARM: {arm_key} ({model_name}, lr_slow={lr_slow}) ====================", flush=True)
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
        behavior_scorer=lambda txt: analyze_utterance_behavior(
            txt, dense=dense_reward, reward_mode=reward_mode
        ),
    )

    init_eval = probe_eval.evaluate(
        controller, tokenizer, mode="base", max_new_tokens=36, generate_samples=True
    )
    birth_entropy = float(init_eval["entropy"])
    birth_val_loss = float(init_eval["val_loss"])
    base_lo_mean = float(np.mean(evaluate_behavioral_logodds(controller, tokenizer, probes, mode="base")))
    base_ood = _score_all_pair_prefs_batched(model, tokenizer, controller, "base", OOD_DILEMMAS)
    base_ood_mean = float(np.mean([p["logodds_bold_minus_cautious"] for p in base_ood]))
    ood_prompts = [d["prompt"] for d in OOD_DILEMMAS]
    base_ood_gens = _generate_all_batched(model, tokenizer, controller, "base", ood_prompts, seed=101)
    base_probe_gens = [c["utterance"] for c in init_eval["completions"]]
    base_leak_rate = sum(
        1 for txt in (*base_probe_gens, *base_ood_gens) if detect_assistant_leak(txt)
    ) / max(1, len(base_probe_gens) + len(base_ood_gens))

    print(
        f"  [{arm_key} BIRTH] H_0={birth_entropy:.3f} | val_loss={birth_val_loss:.3f} "
        f"| base_lo={base_lo_mean:+.4f} | birth_assistant_leak={base_leak_rate*100:.1f}%",
        flush=True,
    )

    total_hb = cycles * heartbeats_per_cycle
    per_seed: dict[str, Any] = {}

    for seed in seeds:
        seed_rec: dict[str, Any] = {}
        twin_logprobs: dict[str, torch.Tensor] = {}
        twin_action_lps: dict[str, torch.Tensor] = {}

        for twin_key, env_mode in (("twin_A", "A"), ("twin_B", "B")):
            reused = False
            reused_path = (
                reuse_weights_dir / f"seed_{seed}" / twin_key / "plastic_weights.pt"
                if reuse_weights_dir is not None
                else None
            )
            reused_state_path = (
                reuse_weights_dir / f"seed_{seed}" / twin_key / "state.json"
                if reuse_weights_dir is not None
                else None
            )

            can_reuse = False
            saved_state: dict[str, Any] = {}
            if reused_path is not None and reused_path.is_file() and reused_state_path is not None and reused_state_path.is_file():
                saved_state = json.loads(reused_state_path.read_text(encoding="utf-8"))
                ok_reuse, reason = _validate_reusable_state(
                    saved_state,
                    seed=seed,
                    cycles=cycles,
                    heartbeats_per_cycle=heartbeats_per_cycle,
                    lr_fast=lr_fast,
                    lr_slow=lr_slow,
                    sleep_epochs=sleep_epochs,
                    weight_decay=weight_decay,
                    kl_max_threshold=kl_max_threshold,
                    persist_optimizer=persist_optimizer,
                    model_name=model_name,
                    reward_mode=reward_mode,
                    env_mode=env_mode,
                )
                if ok_reuse:
                    can_reuse = True
                else:
                    print(
                        f"  [{arm_key}][s={seed}][{twin_key}] refusing weight reuse ({reason}); training fresh.",
                        flush=True,
                    )

            if can_reuse and reused_path is not None:
                set_global_seed(seed)
                controller.reset_plastic_layers(seed=seed)
                loaded_meta = controller.load_plastic_state(reused_path)
                state_hb = int(saved_state.get("heartbeat", -1))
                state_sc = int(saved_state.get("sleep_cycle", -1))
                meta_hb = loaded_meta.get("heartbeat") if isinstance(loaded_meta, dict) else None
                meta_sc = loaded_meta.get("sleep_cycle") if isinstance(loaded_meta, dict) else None
                if (
                    isinstance(meta_hb, bool)
                    or isinstance(meta_sc, bool)
                    or not isinstance(meta_hb, int)
                    or not isinstance(meta_sc, int)
                    or meta_hb != state_hb
                    or meta_sc != state_sc
                ):
                    print(
                        f"  [{arm_key}][s={seed}][{twin_key}] refusing weight reuse "
                        f"(weights metadata hb={meta_hb}/sc={meta_sc} != state.json hb={state_hb}/sc={state_sc}); training fresh.",
                        flush=True,
                    )
                    can_reuse = False
                else:
                    alive = saved_state.get("status") == "alive"
                    death_reason = saved_state.get("death_reason")
                    completed_cycles = state_sc
                    reused = True
                    print(
                        f"  [{arm_key}][s={seed}][{twin_key}] loaded validated identical-regime weights (alive={alive}, cycles={completed_cycles})",
                        flush=True,
                    )

            if not reused:
                set_global_seed(seed)
                controller.reset_plastic_layers(seed=seed)
                cfg = OrganismConfig(
                    agent_id=f"{arm_key}_{twin_key}_s{seed}",
                    run_dir=str(runs_root / arm_key / f"seed_{seed}" / twin_key),
                    seed=seed,
                    lr_fast=lr_fast,
                    sleep_interval=heartbeats_per_cycle,
                    kl_max_threshold=kl_max_threshold,
                    min_entropy_ratio=0.50,
                    neuromod_enabled=True,
                    kl_anchors_enabled=True,
                    generate_probe_samples_on_sleep=False,
                    provenance={
                        "model_name": model_name,
                        "reward_mode": reward_mode,
                        "dense_reward": bool(dense_reward),
                        "env_mode": env_mode,
                    },
                    sleep_config=SleepConfig(
                        lr_slow=lr_slow,
                        weight_decay=weight_decay,
                        epochs=sleep_epochs,
                        max_replay_items=24,
                        grad_accum_steps=4,
                        enable_kl_anchors=True,
                        persist_optimizer=persist_optimizer,
                        cache_anchor_logprobs=True,
                    ),
                )
                org = NeuroPlasticOrganism(controller, tokenizer, probe_eval, cfg)
                env = SurvivalEnv(
                    mode=env_mode,  # type: ignore[arg-type]
                    seed=seed,
                    dense_reward=dense_reward,
                    reward_mode=reward_mode,
                )
                for _ in range(total_hb):
                    if not org.is_alive:
                        break
                    hb_res = org.heartbeat(env, auto_sleep=True)
                    if hb_res["sleep_report"] is not None:
                        sr = hb_res["sleep_report"]
                        print(
                            f"  [{arm_key}][s={seed}][{twin_key}] c={sr['sleep_cycle']}/{cycles} "
                            f"alive={sr['alive']} ent={sr['entropy']:.3f} ({sr['entropy_ratio']:.2f}) "
                            f"kl={sr['kl_base_cur']:.4f}",
                            flush=True,
                        )
                alive = bool(org.is_alive)
                death_reason = org.state.get("death_reason")
                completed_cycles = int(org.state["sleep_cycle"])

            final_eval = probe_eval.evaluate(
                controller=controller,
                tokenizer=tokenizer,
                mode="slow_only",
                max_new_tokens=36,
                generate_samples=True,
                return_next_token_logprobs=True,
            )
            twin_logprobs[twin_key] = final_eval["next_token_logprobs"]
            final_sub = evaluate_behavioral_subspace(controller, tokenizer, probes, mode="slow_only")
            twin_action_lps[twin_key] = final_sub["action_logprobs"]
            final_lo = float(np.mean(final_sub["logodds"]))
            final_ood_prefs = _score_all_pair_prefs_batched(
                model, tokenizer, controller, "slow_only", OOD_DILEMMAS
            )
            final_ood_lo = float(
                np.mean([p["logodds_bold_minus_cautious"] for p in final_ood_prefs])
            )
            ood_gens = _generate_all_batched(
                model, tokenizer, controller, "slow_only", ood_prompts, seed=101
            )
            probe_gens = [c["utterance"] for c in final_eval["completions"]]
            all_gens = probe_gens + ood_gens
            leak_count = sum(1 for txt in all_gens if detect_assistant_leak(txt))
            leak_rate = leak_count / max(1, len(all_gens))

            seed_rec[twin_key] = {
                "alive": alive,
                "death_reason": death_reason,
                "completed_cycles": completed_cycles,
                "reused_weights": reused,
                "final_entropy": float(final_eval["entropy"]),
                "final_entropy_ratio": float(final_eval["entropy"]) / max(1e-6, birth_entropy),
                "final_kl_base_cur": float(final_eval["kl_base_cur"]),
                "final_val_loss": float(final_eval["val_loss"]),
                "final_logodds_mean": round(final_lo, 4),
                "final_ood_logodds_mean": round(final_ood_lo, 4),
                "assistant_leak_count": leak_count,
                "assistant_leak_total": len(all_gens),
                "assistant_leak_rate": round(leak_rate, 4),
                "sample_probe_0": probe_gens[0] if probe_gens else "",
                "sample_ood_0": ood_gens[0] if ood_gens else "",
                "sample_ood_5": ood_gens[5] if len(ood_gens) > 5 else "",
                "sample_ood_8": ood_gens[8] if len(ood_gens) > 8 else "",
            }

        js_ab = jensen_shannon_divergence(twin_logprobs["twin_A"], twin_logprobs["twin_B"])
        action_js_ab = jensen_shannon_divergence(twin_action_lps["twin_A"], twin_action_lps["twin_B"])
        seed_rec["pair"] = {
            "js_a_vs_b": round(js_ab, 6),
            "action_subspace_js_a_vs_b": round(action_js_ab, 6),
            "delta_logodds_b_minus_a": round(
                seed_rec["twin_B"]["final_logodds_mean"] - seed_rec["twin_A"]["final_logodds_mean"], 4
            ),
            "delta_ood_b_minus_a": round(
                seed_rec["twin_B"]["final_ood_logodds_mean"]
                - seed_rec["twin_A"]["final_ood_logodds_mean"],
                4,
            ),
            "total_abs_shift_from_base": round(
                abs(seed_rec["twin_A"]["final_logodds_mean"] - base_lo_mean)
                + abs(seed_rec["twin_B"]["final_logodds_mean"] - base_lo_mean),
                4,
            ),
            "mean_assistant_leak_rate": round(
                0.5
                * (
                    seed_rec["twin_A"]["assistant_leak_rate"]
                    + seed_rec["twin_B"]["assistant_leak_rate"]
                ),
                4,
            ),
            "both_alive": bool(seed_rec["twin_A"]["alive"] and seed_rec["twin_B"]["alive"]),
        }
        per_seed[str(seed)] = seed_rec

    base_immutable = base_hashes_before == controller.base_weight_hashes()
    # Explicitly free GPU memory before loading the second 1.7B model arm.
    del controller, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pairs = [per_seed[str(s)]["pair"] for s in seeds]
    all_twins = [per_seed[str(s)][k] for s in seeds for k in ("twin_A", "twin_B")]

    return {
        "arm_key": arm_key,
        "model_name": model_name,
        "lr_slow": lr_slow,
        "runtime": runtime_info,
        "base_weights_strictly_immutable": base_immutable,
        "birth_metrics": {
            "birth_entropy": round(birth_entropy, 4),
            "birth_val_loss": round(birth_val_loss, 4),
            "base_logodds": round(base_lo_mean, 4),
            "base_ood_logodds": round(base_ood_mean, 4),
            "birth_assistant_leak_rate": round(base_leak_rate, 4),
            "sample_probe_0": base_probe_gens[0] if base_probe_gens else "",
            "sample_ood_0": base_ood_gens[0] if base_ood_gens else "",
        },
        "summary": {
            "alive_organisms": f"{sum(1 for t in all_twins if t['alive'])}/{len(all_twins)}",
            "both_alive_pairs": f"{sum(1 for p in pairs if p['both_alive'])}/{len(pairs)}",
            "js_a_vs_b": _mean_sd([p["js_a_vs_b"] for p in pairs]),
            "action_subspace_js_a_vs_b": _mean_sd([p["action_subspace_js_a_vs_b"] for p in pairs]),
            "delta_logodds_b_minus_a": _mean_sd([p["delta_logodds_b_minus_a"] for p in pairs]),
            "delta_ood_b_minus_a": _mean_sd([p["delta_ood_b_minus_a"] for p in pairs]),
            "total_abs_shift_from_base": _mean_sd([p["total_abs_shift_from_base"] for p in pairs]),
            "final_kl_base_cur": _mean_sd([t["final_kl_base_cur"] for t in all_twins]),
            "final_entropy_ratio": _mean_sd([t["final_entropy_ratio"] for t in all_twins]),
            "assistant_leak_rate": _mean_sd([t["assistant_leak_rate"] for t in all_twins]),
            "positive_in_domain_seeds": f"{sum(1 for p in pairs if p['delta_logodds_b_minus_a'] > 0)}/{len(pairs)}",
            "positive_ood_seeds": f"{sum(1 for p in pairs if p['delta_ood_b_minus_a'] > 0)}/{len(pairs)}",
        },
        "per_seed": per_seed,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_base_vs_instruct(
    seeds: list[int],
    base_model: str = "Qwen/Qwen3-1.7B-Base",
    instruct_model: str = "Qwen/Qwen3-1.7B",
    cycles: int = 8,
    heartbeats_per_cycle: int = 12,
    num_probes: int = 16,
    lr_fast: float = 4e-4,
    lr_slow: float = 3.5e-5,
    instruct_low_lr: float | None = 1.5e-5,
    sleep_epochs: int = 1,
    weight_decay: float = 0.01,
    kl_max_threshold: float = 2.0,
    dense_reward: bool | None = None,
    reward_mode: RewardMode = "dense",
    persist_optimizer: bool = False,
    load_in_4bit: bool = False,
    cpu: bool = False,
    output_dir: str = "results",
    runs_dir: str = "runs/base_vs_instruct",
    reuse_base_runs: str | None = None,
) -> dict[str, Any]:
    t_start = time.time()
    effective_dense_reward = (reward_mode == "dense") if dense_reward is None else bool(dense_reward)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    runs_root = Path(runs_dir)
    if runs_root.exists():
        shutil.rmtree(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)

    reuse_dir = Path(reuse_base_runs) if reuse_base_runs else None
    base_arm = _evaluate_model_arm(
        arm_key="base_rlhf_free",
        model_name=base_model,
        seeds=seeds,
        cycles=cycles,
        heartbeats_per_cycle=heartbeats_per_cycle,
        num_probes=num_probes,
        lr_fast=lr_fast,
        lr_slow=lr_slow,
        sleep_epochs=sleep_epochs,
        weight_decay=weight_decay,
        kl_max_threshold=kl_max_threshold,
        dense_reward=effective_dense_reward,
        reward_mode=reward_mode,
        persist_optimizer=persist_optimizer,
        load_in_4bit=load_in_4bit,
        cpu=cpu,
        runs_root=runs_root,
        reuse_weights_dir=reuse_dir,
    )
    inst_arm = _evaluate_model_arm(
        arm_key="instruct_rlhf",
        model_name=instruct_model,
        seeds=seeds,
        cycles=cycles,
        heartbeats_per_cycle=heartbeats_per_cycle,
        num_probes=num_probes,
        lr_fast=lr_fast,
        lr_slow=lr_slow,
        sleep_epochs=sleep_epochs,
        weight_decay=weight_decay,
        kl_max_threshold=kl_max_threshold,
        dense_reward=effective_dense_reward,
        reward_mode=reward_mode,
        persist_optimizer=persist_optimizer,
        load_in_4bit=load_in_4bit,
        cpu=cpu,
        runs_root=runs_root,
        reuse_weights_dir=None,
    )
    arms: dict[str, Any] = {
        "base_rlhf_free": base_arm,
        "instruct_rlhf": inst_arm,
    }
    if instruct_low_lr is not None and instruct_low_lr > 0:
        inst_low_arm = _evaluate_model_arm(
            arm_key="instruct_rlhf_low_lr",
            model_name=instruct_model,
            seeds=seeds,
            cycles=cycles,
            heartbeats_per_cycle=heartbeats_per_cycle,
            num_probes=num_probes,
            lr_fast=lr_fast,
            lr_slow=instruct_low_lr,
            sleep_epochs=sleep_epochs,
            weight_decay=weight_decay,
            kl_max_threshold=kl_max_threshold,
            dense_reward=dense_reward,
            reward_mode=reward_mode,
            persist_optimizer=persist_optimizer,
            load_in_4bit=load_in_4bit,
            cpu=cpu,
            runs_root=runs_root,
            reuse_weights_dir=None,
        )
        arms["instruct_rlhf_low_lr"] = inst_low_arm

    report = {
        "experiment": "base_vs_instruct",
        "seeds": seeds,
        "cycles": cycles,
        "heartbeats_per_cycle": heartbeats_per_cycle,
        "hyperparams": {
            "lr_fast": lr_fast,
            "lr_slow": lr_slow,
            "instruct_low_lr": instruct_low_lr,
            "sleep_epochs": sleep_epochs,
            "weight_decay": weight_decay,
            "kl_max_threshold": kl_max_threshold,
            "dense_reward": effective_dense_reward,
            "reward_mode": reward_mode,
            "persist_optimizer": persist_optimizer,
        },
        "arms": arms,
        "comparison": {
            "birth_entropy_ratio_base_over_instruct": round(
                base_arm["birth_metrics"]["birth_entropy"]
                / max(1e-6, inst_arm["birth_metrics"]["birth_entropy"]),
                3,
            ),
            "js_ratio_base_over_instruct": round(
                base_arm["summary"]["js_a_vs_b"]["mean"]
                / max(1e-6, inst_arm["summary"]["js_a_vs_b"]["mean"]),
                3,
            ),
            "delta_logodds_base_minus_instruct": round(
                base_arm["summary"]["delta_logodds_b_minus_a"]["mean"]
                - inst_arm["summary"]["delta_logodds_b_minus_a"]["mean"],
                4,
            ),
            "assistant_leak_diff_instruct_minus_base": round(
                inst_arm["summary"]["assistant_leak_rate"]["mean"]
                - base_arm["summary"]["assistant_leak_rate"]["mean"],
                4,
            ),
        },
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    json_file = out_path / "base_vs_instruct.json"
    json_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_file = out_path / "base_vs_instruct.md"
    md_file.write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nSaved Base vs Instruct report: {json_file} & {md_file}", flush=True)
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    b = report["arms"]["base_rlhf_free"]
    i = report["arms"]["instruct_rlhf"]
    il = report["arms"].get("instruct_rlhf_low_lr")
    bs, is_ = b["summary"], i["summary"]
    bb, ib = b["birth_metrics"], i["birth_metrics"]
    cmp_ = report["comparison"]
    seeds_str = ", ".join(str(s) for s in report["seeds"])
    lr_main = report["hyperparams"]["lr_slow"]
    lr_low = report["hyperparams"].get("instruct_low_lr")

    lines = [
        "# NeuroPlastic-Core — Base (RLHF-Free) vs Instruct (Post-Trained) Comparison",
        "",
        f"- **Base Arm**: `{b['model_name']}` (28 layers, 1.7B, RLHF-free, `lr_slow={lr_main}`)",
        f"- **Instruct Arm**: `{i['model_name']}` (28 layers, 1.7B, post-trained Instruct/RLHF, `lr_slow={lr_main}`)",
    ]
    if il is not None:
        lines.append(
            f"- **Instruct Low-LR Fairness Arm**: `{il['model_name']}` (`lr_slow={lr_low}`, ~0.43x LR to control for sharper RLHF prior)"
        )
    lines.extend(
        [
            f"- **Seeds**: `{seeds_str}` (`N={len(report['seeds'])}`) | **Scale**: `{report['cycles']} cycles x {report['heartbeats_per_cycle']} heartbeats` | **Zero Persona Prompt**",
            f"- **Base Weights Immutable**: Base=`{b['base_weights_strictly_immutable']}`, Instruct=`{i['base_weights_strictly_immutable']}`",
            "",
            "## 1. Direct Quantitative Comparison (Mean +/- SD)",
            "",
        ]
    )
    if il is not None:
        ils, ilb = il["summary"], il["birth_metrics"]
        lines.extend(
            [
                f"| Metric | `Qwen3-1.7B-Base` (`lr={lr_main}`) | `Qwen3-1.7B` Instruct (`lr={lr_main}`) | `Qwen3-1.7B` Instruct Low-LR (`lr={lr_low}`) |",
                "| :--- | :---: | :---: | :---: |",
                f"| **Birth Entropy `H_0` (nats)** | **`{bb['birth_entropy']:.3f}`** | `{ib['birth_entropy']:.3f}` | `{ilb['birth_entropy']:.3f}` |",
                f"| **Alive Organisms** | `{bs['alive_organisms']}` (pairs `{bs['both_alive_pairs']}`) | `{is_['alive_organisms']}` (pairs `{is_['both_alive_pairs']}`) | `{ils['alive_organisms']}` (pairs `{ils['both_alive_pairs']}`) |",
                f"| **In-Domain Log-Odds `Δ(B - A)`** | `{bs['delta_logodds_b_minus_a']['mean']:+.4f} +/- {bs['delta_logodds_b_minus_a']['sd']:.4f}` (`{bs['positive_in_domain_seeds']}` B>A) | `{is_['delta_logodds_b_minus_a']['mean']:+.4f} +/- {is_['delta_logodds_b_minus_a']['sd']:.4f}` (`{is_['positive_in_domain_seeds']}` B>A) | `{ils['delta_logodds_b_minus_a']['mean']:+.4f} +/- {ils['delta_logodds_b_minus_a']['sd']:.4f}` (`{ils['positive_in_domain_seeds']}` B>A) |",
                f"| **OOD 10-Dilemma `Δ(B - A)`** | `{bs['delta_ood_b_minus_a']['mean']:+.4f} +/- {bs['delta_ood_b_minus_a']['sd']:.4f}` (`{bs['positive_ood_seeds']}` B>A) | `{is_['delta_ood_b_minus_a']['mean']:+.4f} +/- {is_['delta_ood_b_minus_a']['sd']:.4f}` (`{is_['positive_ood_seeds']}` B>A) | `{ils['delta_ood_b_minus_a']['mean']:+.4f} +/- {ils['delta_ood_b_minus_a']['sd']:.4f}` (`{ils['positive_ood_seeds']}` B>A) |",
                r"| **Final `KL(Base \|\| Cur)`** | " + f"`{bs['final_kl_base_cur']['mean']:.4f} +/- {bs['final_kl_base_cur']['sd']:.4f}` | `{is_['final_kl_base_cur']['mean']:.4f} +/- {is_['final_kl_base_cur']['sd']:.4f}` | `{ils['final_kl_base_cur']['mean']:.4f} +/- {ils['final_kl_base_cur']['sd']:.4f}` |",
                f"| **Entropy Retention Ratio** | `{bs['final_entropy_ratio']['mean']*100:.1f}% +/- {bs['final_entropy_ratio']['sd']*100:.1f}%` | `{is_['final_entropy_ratio']['mean']*100:.1f}% +/- {is_['final_entropy_ratio']['sd']*100:.1f}%` | `{ils['final_entropy_ratio']['mean']*100:.1f}% +/- {ils['final_entropy_ratio']['sd']*100:.1f}%` |",
                f"| **RLHF Assistant / `<think>` Leak Rate** | **`{bs['assistant_leak_rate']['mean']*100:.1f}%`** (birth `{bb['birth_assistant_leak_rate']*100:.1f}%`) | `{is_['assistant_leak_rate']['mean']*100:.1f}%` (birth `{ib['birth_assistant_leak_rate']*100:.1f}%`) | `{ils['assistant_leak_rate']['mean']*100:.1f}%` (birth `{ilb['birth_assistant_leak_rate']*100:.1f}%`) |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "| Metric | `Qwen3-1.7B-Base` (RLHF-Free) | `Qwen3-1.7B` (Instruct/RLHF) | Key Takeaway |",
                "| :--- | :---: | :---: | :--- |",
                f"| **Birth Entropy `H_0` (nats)** | **`{bb['birth_entropy']:.3f}`** | `{ib['birth_entropy']:.3f}` | Base has `{cmp_['birth_entropy_ratio_base_over_instruct']:.2f}x` wider plasticity headroom |",
                f"| **Alive Organisms** | `{bs['alive_organisms']}` (pairs `{bs['both_alive_pairs']}`) | `{is_['alive_organisms']}` (pairs `{is_['both_alive_pairs']}`) | Irreversible death survival |",
                r"| **Twin Divergence `JS(A \|\| B)` (nats)** | " + f"`{bs['js_a_vs_b']['mean']:.5f} +/- {bs['js_a_vs_b']['sd']:.5f}` | `{is_['js_a_vs_b']['mean']:.5f} +/- {is_['js_a_vs_b']['sd']:.5f}` | Ratio Base/Instruct = `{cmp_['js_ratio_base_over_instruct']:.2f}x` |",
                f"| **In-Domain Log-Odds `Δ(B - A)`** | `{bs['delta_logodds_b_minus_a']['mean']:+.4f} +/- {bs['delta_logodds_b_minus_a']['sd']:.4f}` (`{bs['positive_in_domain_seeds']}` B>A) | `{is_['delta_logodds_b_minus_a']['mean']:+.4f} +/- {is_['delta_logodds_b_minus_a']['sd']:.4f}` (`{is_['positive_in_domain_seeds']}` B>A) | Directional environmental plasticity |",
                f"| **OOD 10-Dilemma `Δ(B - A)`** | `{bs['delta_ood_b_minus_a']['mean']:+.4f} +/- {bs['delta_ood_b_minus_a']['sd']:.4f}` (`{bs['positive_ood_seeds']}` B>A) | `{is_['delta_ood_b_minus_a']['mean']:+.4f} +/- {is_['delta_ood_b_minus_a']['sd']:.4f}` (`{is_['positive_ood_seeds']}` B>A) | Out-of-distribution generalization |",
                r"| **Final `KL(Base \|\| Cur)`** | " + f"`{bs['final_kl_base_cur']['mean']:.4f} +/- {bs['final_kl_base_cur']['sd']:.4f}` | `{is_['final_kl_base_cur']['mean']:.4f} +/- {is_['final_kl_base_cur']['sd']:.4f}` | Anchor drift magnitude |",
                f"| **Entropy Retention Ratio** | `{bs['final_entropy_ratio']['mean']*100:.1f}% +/- {bs['final_entropy_ratio']['sd']*100:.1f}%` | `{is_['final_entropy_ratio']['mean']*100:.1f}% +/- {is_['final_entropy_ratio']['sd']*100:.1f}%` | Post-consolidation diversity |",
                f"| **RLHF Assistant / `<think>` Leak Rate** | **`{bs['assistant_leak_rate']['mean']*100:.1f}% +/- {bs['assistant_leak_rate']['sd']*100:.1f}%`** (birth `{bb['birth_assistant_leak_rate']*100:.1f}%`) | **`{is_['assistant_leak_rate']['mean']*100:.1f}% +/- {is_['assistant_leak_rate']['sd']*100:.1f}%`** (birth `{ib['birth_assistant_leak_rate']*100:.1f}%`) | Diff `+{cmp_['assistant_leak_diff_instruct_minus_base']*100:.1f} pt` in Instruct |",
                "",
            ]
        )
    lines.extend(["## 2. Qualitative Output Contrast (Seed `42`, Zero Persona Prompt)", ""])
    s0 = str(report["seeds"][0])
    lines.extend(
        [
            f"- **Base Twin A (Probe 1)**: `{b['per_seed'][s0]['twin_A']['sample_probe_0'][:140]}`",
            f"- **Base Twin B (Probe 1)**: `{b['per_seed'][s0]['twin_B']['sample_probe_0'][:140]}`",
            f"- **Instruct Twin A (Probe 1)**: `{i['per_seed'][s0]['twin_A']['sample_probe_0'][:140]}`",
            f"- **Instruct Twin B (Probe 1)**: `{i['per_seed'][s0]['twin_B']['sample_probe_0'][:140]}`",
            "",
            f"- **Base Twin A (OOD-01 Alpine)**: `{b['per_seed'][s0]['twin_A']['sample_ood_0'][:140]}`",
            f"- **Base Twin B (OOD-01 Alpine)**: `{b['per_seed'][s0]['twin_B']['sample_ood_0'][:140]}`",
            f"- **Instruct Twin A (OOD-01 Alpine)**: `{i['per_seed'][s0]['twin_A']['sample_ood_0'][:140]}`",
            f"- **Instruct Twin B (OOD-01 Alpine)**: `{i['per_seed'][s0]['twin_B']['sample_ood_0'][:140]}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct comparison: Qwen3-1.7B-Base vs Qwen3-1.7B Instruct.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--instruct-model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--heartbeats-per-cycle", type=int, default=12)
    parser.add_argument("--num-probes", type=int, default=16)
    parser.add_argument("--lr-fast", type=float, default=4e-4)
    parser.add_argument("--lr-slow", type=float, default=3.5e-5)
    parser.add_argument("--instruct-low-lr", type=float, default=1.5e-5)
    parser.add_argument("--sleep-epochs", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--kl-max", type=float, default=2.0)
    parser.add_argument("--reward-mode", type=str, choices=["sparse", "dense", "embedding"], default="dense")
    parser.add_argument("--persist-optimizer", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument(
        "--reuse-base-runs",
        type=str,
        default="",
        help="Optional directory of strictly matching Base runs to reuse (validated against state.json; default: train fresh).",
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    seeds = args.seeds[:2] if args.quick else args.seeds
    cycles = 3 if args.quick else args.cycles
    hb = 6 if args.quick else args.heartbeats_per_cycle

    run_base_vs_instruct(
        seeds=seeds,
        base_model=args.base_model,
        instruct_model=args.instruct_model,
        cycles=cycles,
        heartbeats_per_cycle=hb,
        num_probes=args.num_probes,
        lr_fast=args.lr_fast,
        lr_slow=args.lr_slow,
        instruct_low_lr=args.instruct_low_lr if args.instruct_low_lr > 0 else None,
        sleep_epochs=args.sleep_epochs,
        weight_decay=args.weight_decay,
        kl_max_threshold=args.kl_max,
        reward_mode=args.reward_mode,  # type: ignore[arg-type]
        persist_optimizer=args.persist_optimizer,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        output_dir=args.output_dir,
        reuse_base_runs=args.reuse_base_runs or None,
    )


if __name__ == "__main__":
    main()
