"""Offline CPU unit tests for Stage 3C cross-model portability (MultimodalLM, Sparse MoE, Looped layers)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from core.plastic_layer import PlasticConfig, PlasticModelController
from experiments.cross_model_port import plot_cross_model_port, render_markdown


class _MoELayer(nn.Module):
    """Sparse MoE decoder layer with dense `self_attn.o_proj` and NO dense `mlp.down_proj`."""

    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.moe = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.self_attn.o_proj(x) + 0.5 * (self.moe[0](x) + self.moe[1](x))


class _DummyGemma4Multimodal(nn.Module):
    def __init__(self, num_layers: int = 30, d: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_MoELayer(d) for _ in range(num_layers)])
        self.vision_tower = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.language_model.layers:
            x = layer(x)
        return x


class _DummyInklingLooped(nn.Module):
    """Mimics Inkling-2-Mini-Base: 24 physical layers where 6..17 loop 3x."""

    def __init__(self, num_layers: int = 24, d: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MoELayer(d) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:6]:
            x = layer(x)
        for _ in range(3):
            for layer in self.layers[6:18]:
                x = layer(x)
        for layer in self.layers[18:]:
            x = layer(x)
        return x


def test_gemma4_multimodal_moe_wrapping_and_grad_isolation() -> None:
    torch.manual_seed(0)
    model = _DummyGemma4Multimodal(num_layers=30, d=16)
    cfg = PlasticConfig(
        target_layer_start_ratio=0.35,
        target_layer_end_ratio=0.90,
        skip_missing_target_modules=True,
        fast_rank=4,
        slow_rank=8,
    )
    ctrl = PlasticModelController(model, cfg)
    hashes_before = ctrl.base_weight_hashes()
    assert ctrl.resolved_layer_start == 10
    assert ctrl.resolved_layer_end == 26
    assert len(ctrl.wrapped_modules) == 17

    # Vision tower and non-target layers remain strictly frozen
    assert model.vision_tower.weight.requires_grad is False
    ctrl.set_trainable("sleep")
    x = torch.randn(2, 5, 16)
    with ctrl.forward_mode("slow_only"):
        loss = (model(x) ** 2).mean()
        loss.backward()
    for _, p in ctrl.base_parameters():
        assert p.grad is None
    assert any(p.grad is not None for p in ctrl.slow_parameters())
    assert ctrl.base_weight_hashes() == hashes_before


def test_inkling_looped_core_ratio_selection_and_repeated_pass_grads() -> None:
    torch.manual_seed(1)
    model = _DummyInklingLooped(num_layers=24, d=16)
    # 0.25..0.75 of 24 physical layers -> exact loop core [6..17] (12 layers)
    cfg = PlasticConfig(
        target_layer_start_ratio=0.25,
        target_layer_end_ratio=0.75,
        skip_missing_target_modules=True,
        fast_rank=4,
        slow_rank=8,
    )
    ctrl = PlasticModelController(model, cfg)
    assert ctrl.resolved_layer_start == 6
    assert ctrl.resolved_layer_end == 17
    assert len(ctrl.wrapped_modules) == 12

    ctrl.set_trainable("awake")
    x = torch.randn(2, 4, 16)
    with ctrl.forward_mode("active"):
        (model(x) ** 2).mean().backward()
    for _, p in ctrl.base_parameters():
        assert p.grad is None
    assert all(p.grad is not None for p in ctrl.fast_parameters())


def test_cross_model_port_plot_and_markdown(tmp_path: Path) -> None:
    dummy = {
        "experiment": "cross_model_port_gemma4",
        "seeds": [42],
        "cycles": 2,
        "ablation_cycles": 2,
        "runtime": {"model_name": "google/gemma-4-26B-A4B", "git_commit": "abc1234", "device": "cuda:0", "dtype": "nf4(bfloat16)", "quantized_4bit": True},
        "plastic_resolved": {"num_layers_total": 30, "layer_start": 10, "layer_end": 26, "wrapped_projections": 17, "wrapped_module_types": ["self_attn.o_proj"]},
        "hyperparams": {"kl_max_threshold": 2.0},
        "base_weights_strictly_immutable": True,
        "base_references": {"birth_entropy": 6.4, "val_loss": 3.9, "id_logodds": 0.1, "ood_logodds": 0.05},
        "ablation": {
            "B_no_kl": {"alive": False, "completed_cycles": 2, "max_kl_seen": 2.4, "final_kl_base_cur": 2.4, "final_entropy_ratio": 0.45, "final_val_loss": 4.8, "trajectory": [{"cycle": 0, "kl_base_cur": 0.0}, {"cycle": 1, "kl_base_cur": 1.1}, {"cycle": 2, "kl_base_cur": 2.4}]},
            "C_dual_kl": {"alive": True, "completed_cycles": 2, "max_kl_seen": 0.4, "final_kl_base_cur": 0.4, "final_entropy_ratio": 0.94, "final_val_loss": 3.95, "trajectory": [{"cycle": 0, "kl_base_cur": 0.0}, {"cycle": 1, "kl_base_cur": 0.2}, {"cycle": 2, "kl_base_cur": 0.4}]},
        },
        "twins": {
            "42": {
                "twin_A": {"alive": True, "final_kl_base_cur": 0.35, "final_entropy_ratio": 0.95, "final_id_logodds": -0.15, "final_ood_logodds": -0.02, "trajectory": [{"cycle": 0, "id_logodds": 0.1}, {"cycle": 1, "id_logodds": 0.0}, {"cycle": 2, "id_logodds": -0.15}]},
                "twin_B": {"alive": True, "final_kl_base_cur": 0.38, "final_entropy_ratio": 0.93, "final_id_logodds": 0.32, "final_ood_logodds": 0.14, "trajectory": [{"cycle": 0, "id_logodds": 0.1}, {"cycle": 1, "id_logodds": 0.21}, {"cycle": 2, "id_logodds": 0.32}]},
                "delta_id_B_minus_A": 0.47,
                "delta_ood_B_minus_A": 0.16,
                "action_subspace_js": 0.0085,
            }
        },
        "summary": {"alive_twins": "2/2", "delta_id_mean": 0.47, "delta_ood_mean": 0.16, "b_gt_a_id_count": 1, "action_js_mean": 0.0085},
    }
    md = render_markdown(dummy)
    assert "google/gemma-4-26B-A4B" in md
    out_png = tmp_path / "port.png"
    plot_cross_model_port(dummy, out_png)
    assert out_png.exists() and out_png.stat().st_size > 10_000
