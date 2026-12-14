"""Inference benchmark for NeuroPlastic-Core (latency, tok/s, and numerical fidelity).

Measures 5 real inference workloads on Qwen/Qwen3-1.7B-Base with attached Fast/Slow
plastic layers:
1. Single-turn generation (`model.generate` with EventStopCriteria, 8 runs) -> ms & tok/s
2. Probe distribution evaluation (16 neutral probes + 4 val texts, no generation) -> ms
3. Probe full evaluation (16 neutral probes + generation + 4 val texts) -> ms
4. Behavioral preference log-odds (16 probes x 4 reference continuations) -> ms
5. General-domain Perplexity benchmark (30 passages) -> ms
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import StoppingCriteriaList

from core.neuromod import EventStopCriteria, sanitize_utterance
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import ProbeEvaluator
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    analyze_utterance_behavior,
)
from experiments.eval_perplexity import (
    ENGLISH_GENERAL_CORPUS,
    JAPANESE_GENERAL_CORPUS,
    evaluate_corpus_ppl,
)
from experiments.twin_divergence import evaluate_behavioral_logodds


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_benchmark(
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    weights_path: str | None = "runs/twin_divergence/twin_A/plastic_weights.pt",
    load_in_4bit: bool = False,
    cpu: bool = False,
    gen_runs: int = 8,
    max_new_tokens: int = 36,
    output_json: str | None = None,
) -> dict[str, Any]:
    model, tok, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=False,
        device="cpu" if cpu else None,
    )
    ctrl = PlasticModelController(model)
    if weights_path and Path(weights_path).is_file():
        ctrl.load_plastic_state(weights_path)
    else:
        # Non-zero plastic weights so fast+slow paths are exercised realistically.
        with torch.no_grad():
            for mod in ctrl.wrapped_modules.values():
                mod.fast_B.normal_(0.0, 1e-3)
                mod.slow_B.normal_(0.0, 1e-3)
    model.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    base_hashes_before = ctrl.base_weight_hashes()
    probe_eval = ProbeEvaluator(
        probes=NEUTRAL_PROBES,
        validation_texts=VALIDATION_TEXTS,
        behavior_scorer=analyze_utterance_behavior,
    )

    # Warmup (exclude one-time CUDA kernel init from steady-state timings)
    warm_enc = {
        k: v.to(model.device)
        for k, v in tok(NEUTRAL_PROBES[0], return_tensors="pt", add_special_tokens=False).items()
    }
    with torch.no_grad(), ctrl.forward_mode("active"):
        _ = model.generate(
            **warm_enc,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    _sync()

    # 1. Single-turn generation latency & throughput (active mode: Base + Fast + Slow)
    total_gen_tokens = 0
    _sync()
    t0 = time.perf_counter()
    with torch.inference_mode(), ctrl.forward_mode("active"):
        for i in range(gen_runs):
            prompt = NEUTRAL_PROBES[i % len(NEUTRAL_PROBES)]
            enc = {
                k: v.to(model.device)
                for k, v in tok(prompt, return_tensors="pt", add_special_tokens=False).items()
            }
            plen = int(enc["input_ids"].shape[1])
            stop = StoppingCriteriaList([EventStopCriteria(tok, prompt_length=plen)])
            torch.manual_seed(100 + i)
            ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                repetition_penalty=1.15,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                stopping_criteria=stop,
            )
            n_new = int(ids.shape[1] - plen)
            total_gen_tokens += max(1, n_new)
            _ = sanitize_utterance(tok.decode(ids[0, plen:], skip_special_tokens=True))
    _sync()
    gen_sec = time.perf_counter() - t0
    gen_ms_per_turn = (gen_sec / gen_runs) * 1000.0
    gen_tok_per_sec = total_gen_tokens / max(1e-9, gen_sec)

    # 2. Probe distribution eval (16 probes + 4 val texts, no generation)
    _sync()
    t0 = time.perf_counter()
    dist_res = probe_eval.evaluate(
        ctrl, tok, mode="slow_only", max_new_tokens=max_new_tokens, generate_samples=False
    )
    _sync()
    probe_dist_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Probe full eval (16 probes + generation + 4 val texts)
    _sync()
    t0 = time.perf_counter()
    full_res = probe_eval.evaluate(
        ctrl, tok, mode="slow_only", max_new_tokens=max_new_tokens, generate_samples=True
    )
    _sync()
    probe_full_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Behavioral preference log-odds (16 probes x 4 continuations)
    _sync()
    t0 = time.perf_counter()
    lo_vals = evaluate_behavioral_logodds(ctrl, tok, NEUTRAL_PROBES, mode="slow_only")
    _sync()
    logodds_ms = (time.perf_counter() - t0) * 1000.0

    # 5. Perplexity corpus eval (30 passages)
    _sync()
    t0 = time.perf_counter()
    ppl_en = evaluate_corpus_ppl(ctrl, tok, ENGLISH_GENERAL_CORPUS, mode="slow_only")
    ppl_ja = evaluate_corpus_ppl(ctrl, tok, JAPANESE_GENERAL_CORPUS, mode="slow_only")
    _sync()
    ppl_ms = (time.perf_counter() - t0) * 1000.0

    base_immutable = ctrl.base_weight_hashes() == base_hashes_before
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    report = {
        "runtime": runtime_info,
        "peak_vram_mb": peak_vram_mb,
        "base_weights_immutable": base_immutable,
        "timings": {
            "single_turn_gen_ms": round(gen_ms_per_turn, 2),
            "single_turn_gen_tok_per_sec": round(gen_tok_per_sec, 2),
            "single_turn_total_tokens": int(total_gen_tokens),
            "probe_dist_eval_ms": round(probe_dist_ms, 2),
            "probe_full_eval_ms": round(probe_full_ms, 2),
            "logodds_eval_ms": round(logodds_ms, 2),
            "perplexity_eval_ms": round(ppl_ms, 2),
        },
        "fidelity_snapshot": {
            "entropy": round(float(dist_res["entropy"]), 5),
            "kl_base_cur": round(float(dist_res["kl_base_cur"]), 5),
            "val_loss": round(float(dist_res["val_loss"]), 5),
            "mean_logodds": round(sum(lo_vals) / max(1, len(lo_vals)), 5),
            "ppl_en": ppl_en["perplexity"],
            "ppl_ja": ppl_ja["perplexity"],
            "sample_0": full_res["completions"][0]["utterance"][:80] if full_res["completions"] else "",
        },
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NeuroPlastic-Core inference speed.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--weights", type=str, default="runs/twin_divergence/twin_A/plastic_weights.pt")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gen-runs", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=36)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    run_benchmark(
        model_name=args.model_name,
        weights_path=args.weights,
        load_in_4bit=args.load_in_4bit,
        cpu=args.cpu,
        gen_runs=args.gen_runs,
        max_new_tokens=args.max_new_tokens,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
