"""Unit tests for core.plastic_layer (gradient isolation, zero Base drift, decay, overwrite)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from core.plastic_layer import DualPlasticLinear, PlasticConfig, PlasticModelController


class _ToyAttn(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(torch.tanh(self.q_proj(x)))


class _ToyMLP(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.down_proj = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.up_proj(x)))


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.self_attn = _ToyAttn(hidden)
        self.mlp = _ToyMLP(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.1 * self.self_attn(x)
        x = x + 0.1 * self.mlp(x)
        return x


class _ToyInnerModel(nn.Module):
    def __init__(self, num_layers: int = 28, hidden: int = 32, vocab: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_ToyLayer(hidden) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class _ToyCausalLM(nn.Module):
    """Lightweight 28-layer Qwen3-like causal LM for fast deterministic unit tests."""

    def __init__(self, num_layers: int = 28, hidden: int = 32, vocab: int = 64) -> None:
        super().__init__()
        self.model = _ToyInnerModel(num_layers=num_layers, hidden=hidden, vocab=vocab)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))


def _make_controller(seed: int = 42) -> tuple[_ToyCausalLM, PlasticModelController]:
    torch.manual_seed(seed)
    model = _ToyCausalLM(num_layers=28, hidden=32, vocab=64)
    cfg = PlasticConfig(
        target_layer_start=10,
        target_layer_end=25,
        fast_rank=4,
        fast_alpha=8.0,
        slow_rank=8,
        slow_alpha=16.0,
    )
    ctrl = PlasticModelController(model, config=cfg)
    return model, ctrl


def test_only_layers_10_to_25_wrapped() -> None:
    model, ctrl = _make_controller()
    assert len(ctrl.wrapped_modules) == 32  # 16 layers * 2 projections

    for idx in range(28):
        layer = model.model.layers[idx]
        if 10 <= idx <= 25:
            assert isinstance(layer.self_attn.o_proj, DualPlasticLinear)
            assert isinstance(layer.mlp.down_proj, DualPlasticLinear)
        else:
            assert isinstance(layer.self_attn.o_proj, nn.Linear)
            assert isinstance(layer.mlp.down_proj, nn.Linear)
        assert isinstance(layer.self_attn.q_proj, nn.Linear)
        assert isinstance(layer.mlp.up_proj, nn.Linear)


def test_birth_equivalence_to_base() -> None:
    model, ctrl = _make_controller()
    x = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        with ctrl.forward_mode("base"):
            out_base = model(x)
        with ctrl.forward_mode("active"):
            out_active = model(x)
        with ctrl.forward_mode("slow_only"):
            out_slow = model(x)
    assert torch.allclose(out_base, out_active, atol=1e-6)
    assert torch.allclose(out_base, out_slow, atol=1e-6)


def test_awake_only_fast_grads_and_zero_base_diff() -> None:
    model, ctrl = _make_controller()
    base_before = {name: p.detach().clone() for name, p in ctrl.base_parameters()}
    hashes_before = ctrl.base_weight_hashes()

    ctrl.set_trainable("awake")
    opt = torch.optim.SGD(ctrl.fast_parameters(), lr=1e-2)
    x = torch.randint(0, 64, (2, 8))

    with ctrl.forward_mode("active"):
        logits = model(x)
        loss = logits.pow(2).mean()
        loss.backward()

    fast_grad_norms = [p.grad.abs().sum().item() for p in ctrl.fast_parameters() if p.grad is not None]
    assert len(fast_grad_norms) == len(ctrl.fast_parameters())
    assert any(g > 0.0 for g in fast_grad_norms)
    assert all(p.grad is None for p in ctrl.slow_parameters())
    assert all(p.grad is None for _, p in ctrl.base_parameters())

    opt.step()
    opt.zero_grad()

    for name, p in ctrl.base_parameters():
        assert torch.max(torch.abs(p.detach() - base_before[name])).item() == 0.0
    assert ctrl.base_weight_hashes() == hashes_before
    assert ctrl.plastic_norms()["fast_fro_norm"] > 0.0
    assert ctrl.plastic_norms()["slow_fro_norm"] == 0.0


def test_sleep_only_slow_grads_and_zero_base_diff() -> None:
    model, ctrl = _make_controller()
    base_before = {name: p.detach().clone() for name, p in ctrl.base_parameters()}
    hashes_before = ctrl.base_weight_hashes()

    ctrl.set_trainable("sleep")
    opt = torch.optim.AdamW(ctrl.slow_parameters(), lr=1e-2)
    x = torch.randint(0, 64, (2, 8))

    with ctrl.forward_mode("slow_only"):
        logits = model(x)
        loss = logits.pow(2).mean()
        loss.backward()

    slow_grad_norms = [p.grad.abs().sum().item() for p in ctrl.slow_parameters() if p.grad is not None]
    assert len(slow_grad_norms) == len(ctrl.slow_parameters())
    assert any(g > 0.0 for g in slow_grad_norms)
    assert all(p.grad is None for p in ctrl.fast_parameters())
    assert all(p.grad is None for _, p in ctrl.base_parameters())

    opt.step()
    opt.zero_grad()

    for name, p in ctrl.base_parameters():
        assert torch.max(torch.abs(p.detach() - base_before[name])).item() == 0.0
    assert ctrl.base_weight_hashes() == hashes_before
    assert ctrl.plastic_norms()["slow_fro_norm"] > 0.0


def test_exact_fast_decay_and_washout() -> None:
    model, ctrl = _make_controller()
    ctrl.set_trainable("awake")
    opt = torch.optim.SGD(ctrl.fast_parameters(), lr=5e-2)
    x = torch.randint(0, 64, (2, 6))
    with ctrl.forward_mode("active"):
        model(x).pow(2).mean().backward()
    opt.step()
    opt.zero_grad()

    before = {k: m.fast_delta_matrix().clone() for k, m in ctrl.wrapped_modules.items()}
    ctrl.decay_fast(0.90)
    for k, m in ctrl.wrapped_modules.items():
        assert torch.allclose(m.fast_delta_matrix(), before[k] * 0.90, atol=1e-6)

    after_decay = {k: m.fast_delta_matrix().clone() for k, m in ctrl.wrapped_modules.items()}
    ctrl.washout_fast(0.20)
    for k, m in ctrl.wrapped_modules.items():
        assert torch.allclose(m.fast_delta_matrix(), after_decay[k] * 0.20, atol=1e-6)


def test_prev_slow_snapshot_and_mode_isolation() -> None:
    model, ctrl = _make_controller()
    x = torch.randint(0, 64, (2, 6))

    ctrl.snapshot_prev_slow()
    with torch.no_grad(), ctrl.forward_mode("prev_slow"):
        prev_out_before = model(x)

    ctrl.set_trainable("sleep")
    opt = torch.optim.SGD(ctrl.slow_parameters(), lr=5e-2)
    with ctrl.forward_mode("slow_only"):
        model(x).pow(2).mean().backward()
    opt.step()
    opt.zero_grad()

    with torch.no_grad():
        with ctrl.forward_mode("prev_slow"):
            prev_out_after = model(x)
        with ctrl.forward_mode("slow_only"):
            new_slow_out = model(x)
        with ctrl.forward_mode("base"):
            base_out = model(x)

    assert torch.allclose(prev_out_before, prev_out_after, atol=1e-6)
    assert torch.allclose(prev_out_before, base_out, atol=1e-6)
    assert not torch.allclose(new_slow_out, base_out, atol=1e-5)

    ctrl.clear_prev_slow()
    with pytest.raises(RuntimeError):
        with ctrl.forward_mode("prev_slow"):
            model(x)


def test_irreversible_save_overwrite_and_reload(tmp_path: Path) -> None:
    model, ctrl = _make_controller()
    x = torch.randint(0, 64, (2, 6))
    save_file = tmp_path / "plastic_weights.pt"

    ctrl.set_trainable("sleep")
    opt = torch.optim.SGD(ctrl.slow_parameters(), lr=5e-2)
    with ctrl.forward_mode("slow_only"):
        model(x).pow(2).mean().backward()
    opt.step()
    opt.zero_grad()
    ctrl.save_plastic_state(save_file, metadata={"sleep_cycle": 1})

    with ctrl.forward_mode("slow_only"):
        model(x).pow(2).mean().backward()
    opt.step()
    opt.zero_grad()
    ctrl.save_plastic_state(save_file, metadata={"sleep_cycle": 2})

    files_in_dir = [p.name for p in tmp_path.iterdir()]
    assert files_in_dir == ["plastic_weights.pt"]

    with torch.no_grad(), ctrl.forward_mode("active"):
        expected_out = model(x)

    hashes_before = ctrl.base_weight_hashes()
    ctrl.reset_plastic_layers(seed=999)
    meta = ctrl.load_plastic_state(save_file)
    assert meta["sleep_cycle"] == 2
    assert ctrl.base_weight_hashes() == hashes_before

    with torch.no_grad(), ctrl.forward_mode("active"):
        reloaded_out = model(x)
    assert torch.allclose(expected_out, reloaded_out, atol=1e-6)


def test_fused_inference_cache_equivalence_and_auto_invalidation() -> None:
    model, ctrl = _make_controller(seed=7)
    x = torch.randint(0, 64, (2, 6))

    # Populate both Fast and Slow with non-zero weights.
    with torch.no_grad():
        for mod in ctrl.wrapped_modules.values():
            mod.fast_B.normal_(0.0, 0.05)
            mod.slow_B.normal_(0.0, 0.05)

    # Compare autograd-enabled FP32 reference path vs inference_mode fused cache path.
    with ctrl.forward_mode("active"):
        ref_active = model(x).detach()
    with torch.inference_mode(), ctrl.forward_mode("active"):
        fast_active = model(x)
    assert torch.allclose(ref_active, fast_active, atol=1e-5)

    with ctrl.forward_mode("slow_only"):
        ref_slow = model(x).detach()
    with torch.inference_mode(), ctrl.forward_mode("slow_only"):
        fast_slow = model(x)
    assert torch.allclose(ref_slow, fast_slow, atol=1e-5)

    # Mutate fast_B via decay_fast and verify version-based auto-invalidation updates output immediately.
    ctrl.decay_fast(0.5)
    with ctrl.forward_mode("active"):
        ref_after_decay = model(x).detach()
    with torch.inference_mode(), ctrl.forward_mode("active"):
        fast_after_decay = model(x)
    assert torch.allclose(ref_after_decay, fast_after_decay, atol=1e-5)
    assert not torch.allclose(fast_active, fast_after_decay, atol=1e-5)

