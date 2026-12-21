"""Offline CPU unit tests for v1.0 evaluation tools (general capabilities & KL brake comparison)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from core.plastic_layer import PlasticConfig, PlasticModelController
from experiments.eval_general_capabilities import (
    evaluate_mmlu_mc,
    extract_gsm8k_number,
    load_gsm8k_subset,
    load_mmlu_subset,
)
from experiments.kl_brake_before_after import (
    compute_legacy_kl_base_weight,
    plot_kl_brake_before_after,
)
from tests.test_lifecycle_and_neuromod import _ToyHFCausalLM


class _OptTok:
    pad_token_id = 0
    eos_token_id = 1
    _map = {" A": 10, " B": 11, " C": 12, " D": 13, "A": 10, "B": 11, "C": 12, "D": 13}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._map:
            return [self._map[text]]
        return [2 + (abs(hash(w)) % 7) for w in text.split()[:8]] or [2]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(i)) for i in ids)


def test_extract_gsm8k_number_handles_standard_and_edge_cases() -> None:
    assert extract_gsm8k_number("Step 1: 3 + 2 = 5.\n#### 5") == "5"
    assert extract_gsm8k_number("Total is $1,250.00\n#### $1,250.00") == "1250"
    assert extract_gsm8k_number("#### -18.50\nQuestion: fake\n#### 999") == "-18.5"
    assert extract_gsm8k_number("So the final answer is 42.") == "42"
    assert extract_gsm8k_number("no digits here") is None
    assert extract_gsm8k_number("") is None


def test_mmlu_mc_and_offline_caches(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _ToyHFCausalLM(num_layers=28, hidden=32, vocab=64)
    ctrl = PlasticModelController(
        model,
        PlasticConfig(target_layer_start=10, target_layer_end=25, fast_rank=4, fast_alpha=8.0, slow_rank=8, slow_alpha=16.0),
    )
    tok = _OptTok()
    items = [
        {"subject": "bio", "question": "q1", "choices": ["a", "b", "c", "d"], "answer_idx": 0},
        {"subject": "hist", "question": "q2", "choices": ["a", "b", "c", "d"], "answer_idx": 2},
    ]
    res = evaluate_mmlu_mc(ctrl, tok, items, mode="base", batch_size=2)
    assert res["total"] == 2
    assert 0.0 <= res["accuracy"] <= 1.0
    assert set(res["per_subject_accuracy"].keys()) == {"bio", "hist"}

    # Offline cache loaders
    mmlu_cache = tmp_path / "mmlu.json"
    mmlu_cache.write_text(
        json.dumps({"subjects": ["bio"], "per_subject": 1, "items": [items[0]]}),
        encoding="utf-8",
    )
    assert len(load_mmlu_subset(subjects=("bio",), per_subject=1, cache_path=str(mmlu_cache))) == 1

    gsm_cache = tmp_path / "gsm.json"
    gsm_cache.write_text(json.dumps([{"question": "1+1?", "answer_raw": "#### 2", "gold": "2"}]), encoding="utf-8")
    assert len(load_gsm8k_subset(max_items=1, cache_path=str(gsm_cache))) == 1


def test_kl_brake_legacy_vs_v1_and_plot_rendering(tmp_path: Path) -> None:
    from core.sleep import compute_adaptive_kl_base_weight

    # At KL=1.50 (u=0.75), new quadratic brake must engage substantially harder than legacy 6a6c471 brake
    w_old = compute_legacy_kl_base_weight(0.15, 1.50, 2.0)
    w_new = compute_adaptive_kl_base_weight(0.15, 1.50, 2.0)
    assert w_new > w_old + 0.25

    synth = {
        "before": {
            "trajectory": [
                {"cycle": 0, "kl_base_cur": 0.0},
                {"cycle": 50, "kl_base_cur": 1.1},
                {"cycle": 84, "kl_base_cur": 2.27},
            ]
        },
        "after": {
            "trajectory": [
                {"cycle": 0, "kl_base_cur": 0.0},
                {"cycle": 50, "kl_base_cur": 1.0},
                {"cycle": 100, "kl_base_cur": 1.12},
            ]
        },
    }
    png = tmp_path / "kl_brake.png"
    plot_kl_brake_before_after(synth, png)
    assert png.is_file() and png.stat().st_size > 5000
