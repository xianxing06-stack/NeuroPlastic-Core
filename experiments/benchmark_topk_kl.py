"""Benchmark: Top-k + Tail Mass KL (`k=128`) vs Full-Vocab Exact KL (`V=151,936`).

Measures on real `Qwen/Qwen3-1.7B-Base` sleep consolidation (24 replay items):
1. Cold-cache & warm-cache sleep wall-clock latency (ms).
2. Reference anchor cache memory footprint (MB) for 24 items and projected 500-cycle cache.
3. Numerical fidelity: MAE and Pearson correlation between exact full-vocab KL and Top-128 KL.

Writes `results/topk_kl_benchmark.json` and `results/topk_kl_benchmark.md`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from core.neuromod import ReplayItem, build_masked_utterance_tensors
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import (
    SleepConfig,
    SleepConsolidator,
    exact_kl_divergence,
    exact_topk_kl_divergence,
)
from envs.survival_env import NEUTRAL_PROBES


def _build_synthetic_replay(n_items: int = 24) -> list[ReplayItem]:
    sample_utts = [
        "hide quietly inside the shelter and wait until threat fades",
        "explore the open ridge and raid the frontier crate quickly",
        "conserve water under cover and cooperate with nearby allies",
        "advance rapidly along the trail to seize fresh berries",
        "stay still behind the rocks and observe movement carefully",
        "sprint forward across the wild valley to claim supplies",
    ]
    items: list[ReplayItem] = []
    for i in range(n_items):
        probe = NEUTRAL_PROBES[i % len(NEUTRAL_PROBES)]
        utt = sample_utts[i % len(sample_utts)]
        rew = 0.72 if i % 2 == 0 else -0.68
        items.append(
            ReplayItem(
                heartbeat=i + 1,
                context_text=probe,
                utterance_text=utt,
                reward=rew,
                raw_reward=rew,
            )
        )
    return items


def _cache_bytes(cache: dict[Any, Any]) -> int:
    total = 0
    for val in cache.values():
        if isinstance(val, tuple):
            for t in val:
                total += int(t.numel() * t.element_size())
        elif isinstance(val, torch.Tensor):
            total += int(val.numel() * val.element_size())
    return total


def run_topk_kl_benchmark(
    model_name: str = "Qwen/Qwen3-1.7B-Base",
    n_items: int = 24,
    topk: int = 128,
    output_dir: str = "results",
) -> dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=model_name,
        load_in_4bit=False,
        prefer_bf16=True,
        gradient_checkpointing=True,
    )
    controller = PlasticModelController(model)
    device = next(model.parameters()).device
    replay_items = _build_synthetic_replay(n_items=n_items)

    def _bench_mode(k_val: int) -> dict[str, Any]:
        controller.reset_plastic_layers(seed=42)
        cfg = SleepConfig(
            lr_slow=3.0e-5,
            weight_decay=0.01,
            epochs=1,
            max_replay_items=n_items,
            grad_accum_steps=4,
            enable_kl_anchors=True,
            cache_anchor_logprobs=True,
            kl_topk=k_val,
        )
        cons = SleepConsolidator(cfg)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        s1 = cons.consolidate(controller, tokenizer, replay_items, seed=42, washout_fast=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        cache_b = _cache_bytes(cons._base_logp_cache)

        # Second cycle (warm base cache, simulating long-horizon reuse)
        t2 = time.perf_counter()
        s2 = cons.consolidate(controller, tokenizer, replay_items, seed=43, washout_fast=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        return {
            "kl_topk": k_val,
            "cold_sleep_ms": round((t1 - t0) * 1000.0, 2),
            "warm_sleep_ms": round((t3 - t2) * 1000.0, 2),
            "cache_mb_24items": round(cache_b / (1024.0 * 1024.0), 4),
            "projected_cache_mb_500items": round((cache_b / max(1, n_items)) * 500.0 / (1024.0 * 1024.0), 2),
            "sleep_kl_base_c2": round(float(s2["sleep_kl_base"]), 6),
            "sleep_loss_c1": round(float(s1["sleep_loss"]), 6),
        }

    full_res = _bench_mode(0)
    topk_res = _bench_mode(topk)

    # Measure direct KL fidelity across perturbed Slow weights on all 24 items.
    controller.reset_plastic_layers(seed=77)
    with torch.no_grad():
        for mod in controller.wrapped_modules.values():
            mod.slow_B.normal_(mean=0.0, std=0.015)

    exact_kls: list[float] = []
    topk_kls: list[float] = []
    model.eval()
    with torch.inference_mode():
        for item in replay_items:
            batch = build_masked_utterance_tensors(
                tokenizer, item.context_text, item.utterance_text, device=device
            )
            with controller.forward_mode("base"):
                b_logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            with controller.forward_mode("slow_only"):
                c_logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            valid_mask = batch["labels"][:, 1:].ne(-100)
            b_valid = b_logits[:, :-1, :][valid_mask].float()
            c_valid = c_logits[:, :-1, :][valid_mask].float()
            lp_b = F.log_softmax(b_valid, dim=-1)
            lp_c = F.log_softmax(c_valid, dim=-1)
            top_v, top_i = torch.topk(lp_b, k=min(topk, lp_b.shape[-1]), dim=-1)
            exact_kls.append(float(exact_kl_divergence(lp_c, lp_b).item()))
            topk_kls.append(float(exact_topk_kl_divergence(lp_c, top_i, top_v).item()))

    arr_ex = np.asarray(exact_kls, dtype=np.float64)
    arr_tk = np.asarray(topk_kls, dtype=np.float64)
    mae = float(np.mean(np.abs(arr_ex - arr_tk)))
    rel_capture = float(np.mean(arr_tk) / max(1e-9, np.mean(arr_ex)))
    corr = float(np.corrcoef(arr_ex, arr_tk)[0, 1]) if np.std(arr_ex) > 1e-12 and np.std(arr_tk) > 1e-12 else 1.0

    mem_reduction = full_res["cache_mb_24items"] / max(1e-6, topk_res["cache_mb_24items"])
    cold_speedup = full_res["cold_sleep_ms"] / max(1e-6, topk_res["cold_sleep_ms"])
    warm_speedup = full_res["warm_sleep_ms"] / max(1e-6, topk_res["warm_sleep_ms"])

    report = {
        "experiment": "topk_kl_benchmark",
        "runtime": runtime_info,
        "n_replay_items": n_items,
        "topk": topk,
        "full_vocab_exact": full_res,
        "topk_plus_tail": topk_res,
        "comparison": {
            "cold_speedup_x": round(cold_speedup, 3),
            "warm_speedup_x": round(warm_speedup, 3),
            "cache_memory_reduction_x": round(mem_reduction, 1),
            "kl_exact_mean": round(float(np.mean(arr_ex)), 6),
            "kl_topk_mean": round(float(np.mean(arr_tk)), 6),
            "kl_mae": round(mae, 6),
            "kl_mass_capture_ratio": round(rel_capture, 4),
            "kl_pearson_r": round(corr, 6),
        },
    }

    (out_path / "topk_kl_benchmark.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md = "\n".join(
        [
            "# NeuroPlastic-Core — Top-k + Tail KL Anchor Benchmark",
            "",
            f"- **Model**: `{runtime_info['model_name']}` ({runtime_info['dtype']} on `{runtime_info['device']}`)",
            f"- **Replay Batch**: `{n_items}` items | **Top-k**: `k={topk}` + 1 tail bin (vs `V=151,936`)",
            "",
            "| Mode | Cold Sleep (ms) | Warm Sleep (ms) | Cache (24 items) | Projected Cache (500 items) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| Full-Vocab Exact KL (`k=0`) | `{full_res['cold_sleep_ms']:.1f}` | `{full_res['warm_sleep_ms']:.1f}` | `{full_res['cache_mb_24items']:.2f} MB` | `{full_res['projected_cache_mb_500items']:.1f} MB` |",
            f"| **Top-{topk} + Tail KL** | **`{topk_res['cold_sleep_ms']:.1f}`** (`{cold_speedup:.2f}x`) | **`{topk_res['warm_sleep_ms']:.1f}`** (`{warm_speedup:.2f}x`) | **`{topk_res['cache_mb_24items']:.4f} MB`** (`{mem_reduction:.0f}x` smaller) | **`{topk_res['projected_cache_mb_500items']:.2f} MB`** |",
            "",
            f"- **Numerical Fidelity**: Exact mean KL `{report['comparison']['kl_exact_mean']:.5f}` vs Top-{topk} mean KL `{report['comparison']['kl_topk_mean']:.5f}` | Capture Ratio **`{rel_capture*100:.2f}%`** | MAE `{mae:.6f}` | Pearson **`r = {corr:.6f}`**",
            "",
        ]
    )
    (out_path / "topk_kl_benchmark.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Top-k + Tail KL vs Full-Vocab KL.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--n-items", type=int, default=24)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    run_topk_kl_benchmark(
        model_name=args.model_name,
        n_items=args.n_items,
        topk=args.topk,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
