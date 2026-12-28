"""Offline CPU unit tests for Stage 1 mechanistic anatomy of DeltaW_slow."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from core.plastic_layer import PlasticConfig, PlasticModelController
from experiments.mechanistic_anatomy import (
    build_masking_regimes,
    cross_seed_diff_cosine,
    load_slow_factors_from_checkpoint,
    low_rank_diff_svd_and_cosine,
    low_rank_svd_spectrum,
    plot_mechanistic_anatomy,
    temporary_slow_mask,
    temporary_weight_space_interpolation,
)
from tests.test_lifecycle_and_neuromod import _ToyHFCausalLM


def _make_ctrl(seed: int = 42, slow_rank: int = 8) -> tuple[torch.nn.Module, PlasticModelController]:
    torch.manual_seed(seed)
    model = _ToyHFCausalLM(num_layers=28, hidden=32, vocab=64)
    cfg = PlasticConfig(
        target_layer_start=10,
        target_layer_end=25,
        fast_rank=4,
        fast_alpha=8.0,
        slow_rank=slow_rank,
        slow_alpha=16.0,
    )
    ctrl = PlasticModelController(model, config=cfg)
    return model, ctrl


def _randomize_slow(ctrl: PlasticModelController, seed: int = 7) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for mod in ctrl.wrapped_modules.values():
            mod.slow_A.normal_(mean=0.0, std=0.05)
            mod.slow_B.normal_(mean=0.0, std=0.05)


def test_low_rank_svd_spectrum_exact_against_materialized() -> None:
    torch.manual_seed(0)
    mat_a = torch.randn(5, 17)
    mat_b = torch.randn(13, 5)
    scaling = 2.5

    res = low_rank_svd_spectrum(mat_a, mat_b, scaling=scaling)
    delta_w = scaling * (mat_b.double() @ mat_a.double())
    sv = torch.linalg.svdvals(delta_w)

    assert len(res["singular_values"]) == 5
    got_sv = torch.tensor(res["singular_values"], dtype=torch.float64)
    assert torch.allclose(got_sv, sv[:5], atol=1e-8, rtol=1e-7)
    assert res["frobenius_norm"] == pytest.approx(
        float(torch.linalg.norm(delta_w, "fro").item()), rel=1e-7
    )
    assert res["spectral_norm"] == pytest.approx(float(sv[0].item()), rel=1e-7)

    total = float((sv[:5] ** 2).sum().item())
    p = (sv[:5] ** 2) / total
    eff = math.exp(-float(torch.sum(p * torch.log(p)).item()))
    assert res["effective_rank"] == pytest.approx(eff, rel=1e-7)

    for k in (1, 2, 4, 8, 16):
        expected = float((sv[: min(k, 5)] ** 2).sum().item() / total)
        assert res["energy_topk"][k] == pytest.approx(expected, rel=1e-7)

    # Negative scaling must not change singular values; zero matrix is safe.
    res_neg = low_rank_svd_spectrum(mat_a, mat_b, scaling=-2.5)
    assert torch.allclose(
        torch.tensor(res_neg["singular_values"], dtype=torch.float64),
        got_sv,
        atol=1e-8,
    )
    zero = low_rank_svd_spectrum(torch.zeros(4, 6), torch.zeros(3, 4))
    assert zero["frobenius_norm"] == 0.0
    assert zero["spectral_norm"] == 0.0
    assert zero["effective_rank"] == 0.0
    assert all(v == 0.0 for v in zero["energy_topk"].values())


def test_low_rank_diff_svd_and_cosine_exact() -> None:
    torch.manual_seed(1)
    a1 = torch.randn(4, 12)
    b1 = torch.randn(10, 4)
    a2 = torch.randn(4, 12)
    b2 = torch.randn(10, 4)
    scaling = 1.7

    res = low_rank_diff_svd_and_cosine(a1, b1, a2, b2, scaling=scaling)
    w1 = scaling * (b1.double() @ a1.double())
    w2 = scaling * (b2.double() @ a2.double())
    diff = w2 - w1
    sv_diff = torch.linalg.svdvals(diff)
    got_sv = torch.tensor(res["singular_values"], dtype=torch.float64)

    assert len(res["singular_values"]) == 8
    assert torch.allclose(got_sv, sv_diff[:8], atol=1e-8, rtol=1e-7)
    expected_cos = float(
        (torch.sum(w1 * w2) / (torch.linalg.norm(w1) * torch.linalg.norm(w2))).item()
    )
    assert res["cosine_similarity"] == pytest.approx(expected_cos, abs=1e-7)
    assert res["cosine"] == res["cosine_similarity"]
    assert res["frobenius_norm_1"] == pytest.approx(
        float(torch.linalg.norm(w1).item()), rel=1e-7
    )
    assert res["frobenius_norm_2"] == pytest.approx(
        float(torch.linalg.norm(w2).item()), rel=1e-7
    )
    assert res["diff_frobenius_norm"] == pytest.approx(
        float(torch.linalg.norm(diff).item()), rel=1e-7
    )

    identical = low_rank_diff_svd_and_cosine(a1, b1, a1, b1, scaling=scaling)
    assert identical["cosine_similarity"] == pytest.approx(1.0, abs=1e-7)
    assert identical["frobenius_norm"] == pytest.approx(0.0, abs=1e-7)

    zero_w2 = low_rank_diff_svd_and_cosine(
        a1, b1, torch.zeros_like(a2), torch.zeros_like(b2), scaling=scaling
    )
    assert zero_w2["cosine_similarity"] == 0.0
    assert zero_w2["frobenius_norm"] == pytest.approx(
        float(torch.linalg.norm(w1).item()), rel=1e-7
    )


def test_cross_seed_diff_cosine() -> None:
    torch.manual_seed(2)
    a = torch.randn(3, 6)
    b = torch.randn(5, 3)
    c = torch.randn(3, 6)
    d = torch.randn(5, 3)
    factors = {
        42: {"mod_m": (a, b), "mod_n": (c, d)},
        100: {"mod_m": (a.clone(), b.clone()), "mod_n": (c.clone(), d.clone())},
        2026: {"mod_m": (c.clone(), d.clone()), "mod_n": (a.clone(), b.clone())},
    }
    res = cross_seed_diff_cosine(factors)
    assert res["overall"]["n"] == 6
    w_m_ab = b.double() @ a.double()
    w_m_cd = d.double() @ c.double()
    expected_m_cos = float(
        (torch.sum(w_m_ab * w_m_cd) / (torch.linalg.norm(w_m_ab) * torch.linalg.norm(w_m_cd))).item()
    )
    # Per module: pairs (42,100) same -> 1, (42,2026) -> cos, (100,2026) -> cos.
    expected_m_mean = float((1.0 + 2.0 * expected_m_cos) / 3.0)
    assert res["per_module"]["mod_m"]["mean"] == pytest.approx(expected_m_mean, abs=1e-6)
    assert res["per_module"]["mod_m"]["n_pairs"] == 3
    assert len(res["per_seed_pair"]) == 3
    assert cross_seed_diff_cosine({})["overall"]["n"] == 0


def test_load_slow_factors_from_checkpoint(tmp_path: Path) -> None:
    a = torch.randn(4, 6)
    b = torch.randn(5, 4)
    path = tmp_path / "plastic_weights.pt"
    torch.save(
        {
            "config": {"slow_alpha": 12.0, "slow_rank": 4},
            "metadata": {"sleep_cycle": 3, "agent_id": "x"},
            "slow": {"layers.10.self_attn.o_proj": {"A": a, "B": b}},
            "fast": {},
        },
        path,
    )
    factors, scaling, meta = load_slow_factors_from_checkpoint(path)
    assert scaling == pytest.approx(3.0)
    assert set(factors.keys()) == {"layers.10.self_attn.o_proj"}
    got_a, got_b = factors["layers.10.self_attn.o_proj"]
    assert torch.equal(got_a, a)
    assert torch.equal(got_b, b)
    assert got_a.dtype == torch.float32
    assert meta["sleep_cycle"] == 3

    path_default = tmp_path / "legacy.pt"
    torch.save(
        {
            "config": {},
            "metadata": {},
            "slow": {"layers.11.mlp.down_proj": {"A": a, "B": b}},
        },
        path_default,
    )
    _, default_scaling, _ = load_slow_factors_from_checkpoint(path_default)
    assert default_scaling == pytest.approx(2.0)


def test_temporary_slow_mask_zeroes_restores_and_handles_exceptions() -> None:
    model, ctrl = _make_ctrl(seed=42)
    _randomize_slow(ctrl, seed=11)
    x = torch.randint(0, 64, (2, 7))
    mask_ones = torch.ones_like(x)

    with torch.inference_mode():
        with ctrl.forward_mode("slow_only"):
            full_ref = model(input_ids=x, attention_mask=mask_ones).logits.detach().clone()
        with ctrl.forward_mode("base"):
            base_ref = model(input_ids=x, attention_mask=mask_ones).logits.detach().clone()

    orig_b = {k: m.slow_B.detach().clone() for k, m in ctrl.wrapped_modules.items()}
    active = {next(iter(ctrl.wrapped_modules.keys()))}
    with temporary_slow_mask(ctrl, active):
        for key, mod in ctrl.wrapped_modules.items():
            if key in active:
                assert torch.equal(mod.slow_B.detach(), orig_b[key])
            else:
                assert torch.count_nonzero(mod.slow_B).item() == 0
        with torch.inference_mode():
            with ctrl.forward_mode("slow_only"):
                masked_out = model(input_ids=x, attention_mask=mask_ones).logits.detach().clone()
    for key, mod in ctrl.wrapped_modules.items():
        assert torch.equal(mod.slow_B.detach(), orig_b[key])
    with torch.inference_mode():
        with ctrl.forward_mode("slow_only"):
            restored = model(input_ids=x, attention_mask=mask_ones).logits.detach().clone()
    assert torch.allclose(restored, full_ref, atol=1e-6)
    assert not torch.allclose(masked_out, full_ref, atol=1e-6)

    with temporary_slow_mask(ctrl, set()):
        with torch.inference_mode():
            with ctrl.forward_mode("slow_only"):
                fake_base = model(input_ids=x, attention_mask=mask_ones).logits.detach().clone()
    assert torch.allclose(fake_base, base_ref, atol=1e-6)

    with pytest.raises(RuntimeError):
        with temporary_slow_mask(ctrl, active):
            raise RuntimeError("boom")
    for key, mod in ctrl.wrapped_modules.items():
        assert torch.equal(mod.slow_B.detach(), orig_b[key])


def test_temporary_weight_space_interpolation_exact_rank64_and_restore() -> None:
    model, ctrl = _make_ctrl(seed=7, slow_rank=8)
    _randomize_slow(ctrl, seed=13)
    torch.manual_seed(17)
    factors_a: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    factors_b: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key, mod in ctrl.wrapped_modules.items():
        r = mod.config.slow_rank
        factors_a[key] = (
            torch.randn(r, mod.in_features) * 0.05,
            torch.randn(mod.out_features, r) * 0.05,
        )
        factors_b[key] = (
            torch.randn(r, mod.in_features) * 0.05,
            torch.randn(mod.out_features, r) * 0.05,
        )
    orig_params = {
        k: (m.slow_A, m.slow_B) for k, m in ctrl.wrapped_modules.items()
    }
    orig_vals = {
        k: (m.slow_A.detach().clone(), m.slow_B.detach().clone())
        for k, m in ctrl.wrapped_modules.items()
    }
    lam = 0.3
    with temporary_weight_space_interpolation(ctrl, factors_a, factors_b, lam):
        for key, mod in ctrl.wrapped_modules.items():
            a_a, b_a = factors_a[key]
            a_b, b_b = factors_b[key]
            exp_a = torch.cat([a_a, a_b], dim=0)
            exp_b = torch.cat([(1.0 - lam) * b_a, lam * b_b], dim=1)
            assert mod.slow_A.shape == exp_a.shape == (16, mod.in_features)
            assert mod.slow_B.shape == exp_b.shape == (mod.out_features, 16)
            assert torch.allclose(mod.slow_A.detach(), exp_a, atol=1e-6)
            assert torch.allclose(mod.slow_B.detach(), exp_b, atol=1e-6)
            got_delta = mod.slow_scaling * (mod.slow_B.detach() @ mod.slow_A.detach())
            exp_delta = mod.slow_scaling * (
                (1.0 - lam) * (b_a @ a_a) + lam * (b_b @ a_b)
            )
            assert torch.allclose(got_delta, exp_delta, atol=1e-5)

        key0 = next(iter(ctrl.wrapped_modules.keys()))
        mod0 = ctrl.wrapped_modules[key0]
        mod0.mode = "slow_only"
        mod0.clear_inference_cache()
        x = torch.randn(2, mod0.in_features)
        with torch.inference_mode():
            out_fused = mod0(x)
        with torch.no_grad():
            pass
        base_out = mod0.base_layer(x)
        delta0 = mod0.slow_scaling * (mod0.slow_B.detach() @ mod0.slow_A.detach())
        expected_out = base_out + x @ delta0.T
        assert torch.allclose(out_fused, expected_out, atol=1e-4)
    for key, mod in ctrl.wrapped_modules.items():
        assert mod.slow_A is orig_params[key][0]
        assert mod.slow_B is orig_params[key][1]
        assert torch.equal(mod.slow_A.detach(), orig_vals[key][0])
        assert torch.equal(mod.slow_B.detach(), orig_vals[key][1])
        assert mod.slow_A.shape == (8, mod.in_features)

    with pytest.raises(ValueError):
        with temporary_weight_space_interpolation(ctrl, factors_a, factors_b, 0.5):
            raise ValueError("boom")
    for key, mod in ctrl.wrapped_modules.items():
        assert mod.slow_A is orig_params[key][0]
        assert torch.equal(mod.slow_B.detach(), orig_vals[key][1])


def test_build_masking_regimes_counts_and_partition() -> None:
    _, ctrl = _make_ctrl()
    regimes = build_masking_regimes(ctrl)
    assert len(regimes["full"]) == 32
    assert len(regimes["base"]) == 0
    assert len(regimes["early_10_15_only"]) == 12
    assert len(regimes["early_10_15_drop"]) == 20
    assert len(regimes["mid_16_20_only"]) == 10
    assert len(regimes["mid_16_20_drop"]) == 22
    assert len(regimes["late_21_25_only"]) == 10
    assert len(regimes["late_21_25_drop"]) == 22
    assert len(regimes["o_proj_only"]) == 16
    assert len(regimes["down_proj_only"]) == 16
    for band in ("early_10_15", "mid_16_20", "late_21_25"):
        only = regimes[f"{band}_only"]
        drop = regimes[f"{band}_drop"]
        assert only.isdisjoint(drop)
        assert only | drop == regimes["full"]
    assert regimes["o_proj_only"] | regimes["down_proj_only"] == regimes["full"]
    assert regimes["o_proj_only"].isdisjoint(regimes["down_proj_only"])


def _synthetic_report() -> dict:
    layers = [str(i) for i in range(10, 26)]

    def stat(m: float, s: float = 0.1) -> dict:
        return {"mean": m, "sd": s, "min": m - s, "max": m + s, "n": 8}

    per_layer = {
        ds: {
            proj: {layer: 1.0 + 0.1 * int(layer) + (0.2 if proj == "down_proj" else 0.0) for layer in layers}
            for proj in ("o_proj", "down_proj")
        }
        for ds in ("1d_twin", "2d_conditional", "sham")
    }
    spec_cats = ("1d_twin", "2d_conditional", "sham", "pair_diff_1d", "pair_diff_2d")
    spec = {
        cat: {
            "effective_rank": stat(5.0),
            "top4_energy_pct": stat(60.0),
            "frobenius_norm": stat(1.0),
            "spectral_norm": stat(0.5),
        }
        for cat in spec_cats
    }
    regimes = (
        "full",
        "base",
        "early_10_15_only",
        "early_10_15_drop",
        "mid_16_20_only",
        "mid_16_20_drop",
        "late_21_25_only",
        "late_21_25_drop",
        "o_proj_only",
        "down_proj_only",
    )
    s1 = {
        r: {
            "active_module_count": 16,
            "delta_in_domain": stat(0.5),
            "delta_ood": stat(0.2),
            "val_loss": stat(2.0),
            "retention_in_domain_pct": stat(50.0),
            "retention_ood_pct": stat(40.0),
        }
        for r in regimes
    }
    s2 = {
        r: {
            "active_module_count": 16,
            "delta_csi_in_domain": stat(0.1),
            "delta_csi_ood": stat(0.05),
            "val_loss": stat(2.0),
            "retention_in_domain_pct": stat(45.0),
            "retention_ood_pct": stat(35.0),
        }
        for r in regimes
    }
    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    interp = {
        "evaluated": True,
        "lams": lams,
        "summary": {
            "lams": lams,
            "in_domain_logodds": {"mean": [-0.5, -0.25, 0.0, 0.25, 0.5], "sd": [0.05] * 5},
            "ood_logodds": {"mean": [-0.2, -0.1, 0.0, 0.1, 0.2], "sd": [0.04] * 5},
            "kl_base_cur": {"mean": [0.0, 0.05, 0.1, 0.15, 0.2], "sd": [0.01] * 5},
            "entropy": {"mean": [4.0] * 5, "sd": [0.1] * 5},
            "val_loss": {"mean": [2.0] * 5, "sd": [0.01] * 5},
            "spearman_in_domain": stat(1.0, 0.0),
            "spearman_ood": stat(0.9, 0.05),
            "monotonic_in_domain_fraction": 1.0,
            "monotonic_ood_fraction": 1.0,
            "max_kl_mean": 0.2,
        },
    }
    return {
        "experiment": "mechanistic_anatomy_v2",
        "runtime": {"model_name": "toy", "git_commit": "test", "device": "cpu", "dtype": "float32"},
        "config": {"svd_only": False, "seeds_1d": [42], "seeds_2d": [42], "runs_1d_dir": "x", "runs_2d_dir": "y"},
        "weight_analysis": {
            "target_layers": list(range(10, 26)),
            "per_layer_norms": per_layer,
            "spectrum_summary": spec,
        },
        "behavior_ablation": {
            "evaluated": True,
            "1d": {"summary": s1},
            "2d": {"summary": s2},
        },
        "interpolation": interp,
        "verification": {"base_weights_strictly_immutable": True},
        "total_elapsed_sec": 1.0,
    }


def test_plot_mechanistic_anatomy_writes_png(tmp_path: Path) -> None:
    report = _synthetic_report()
    json_path = tmp_path / "report.json"
    png_path = tmp_path / "fig.png"
    json_path.write_text(json.dumps(report), encoding="utf-8")
    out = plot_mechanistic_anatomy(json_path, png_path)
    assert out == png_path
    assert png_path.is_file()
    assert png_path.stat().st_size > 5000
