"""Offline CPU unit tests for v2.0 Input-Gated Multi-Expert Slow, 16-domain env, and cross-model layer resolution."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from core.plastic_layer import PlasticConfig, PlasticModelController
from core.sleep import SleepConfig, SleepConsolidator
from core.neuromod import ReplayItem
from envs.conditional_env import (
    CONDITIONAL_OOD_PAIRS,
    TRAINING_DOMAINS,
    TRAINING_DOMAINS_V2,
    ConditionalTacitEnv,
)


class _DummyBlock(nn.Module):
    def __init__(self, d: int = 16, include_down: bool = True) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        if include_down:
            self.mlp.down_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn.o_proj(x)
        if hasattr(self.mlp, "down_proj"):
            h = self.mlp.down_proj(h)
        return h


class _DummyCausalLM(nn.Module):
    def __init__(self, num_layers: int = 28, d: int = 16, include_down: bool = True) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyBlock(d, include_down=include_down) for _ in range(num_layers)])
        self.embed = nn.Embedding(64, d)
        self.lm_head = nn.Linear(d, 64, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = x + layer(x)
        logits = self.lm_head(x)

        class _Out:
            pass

        out = _Out()
        out.logits = logits
        return out


class _DummyMultimodalMoELM(nn.Module):
    """Mimics Gemma 4 multimodal hierarchy (`model.language_model.layers`) with Sparse MoE (no `mlp.down_proj`)."""

    def __init__(self, num_layers: int = 30, d: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_DummyBlock(d, include_down=False) for _ in range(num_layers)])


def test_gated_slow_birth_exact_base_equivalence_and_grad_isolation(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = _DummyCausalLM(num_layers=14, d=16)
    cfg = PlasticConfig(
        target_layer_start=10,
        target_layer_end=11,
        fast_rank=4,
        slow_rank=8,
        slow_num_experts=2,
        slow_router_temp=1.0,
    )
    ctrl = PlasticModelController(model, cfg)
    hashes_before = ctrl.base_weight_hashes()
    ids = torch.randint(0, 64, (2, 8))

    # At birth (slow_B == 0), active/slow_only must match base bit-for-bit.
    with torch.no_grad():
        with ctrl.forward_mode("base"):
            y_base = model(ids).logits
        with ctrl.forward_mode("slow_only"):
            y_slow = model(ids).logits
    assert torch.allclose(y_base, y_slow, atol=1e-6)

    # Sleep trainable mode: gradients flow to slow_A, slow_B, AND slow_router (once slow_B != 0), never Base.
    ctrl.set_trainable("sleep")
    with torch.no_grad():
        for mod in ctrl.wrapped_modules.values():
            mod.slow_B.data.normal_(0.0, 0.05)

    with ctrl.forward_mode("slow_only"):
        out = model(ids).logits
        lb = ctrl.collect_router_load_balance_loss(clear=True)
        assert lb is not None and lb.requires_grad
        loss = (out ** 2).mean() + 0.05 * lb
        loss.backward()

    for _, p in ctrl.base_parameters():
        assert p.grad is None
    for p in ctrl.fast_parameters():
        assert p.grad is None
    for mod in ctrl.wrapped_modules.values():
        assert mod.slow_A.grad is not None
        assert mod.slow_B.grad is not None
        assert mod.slow_router is not None and mod.slow_router.weight.grad is not None

    # Save / load roundtrip preserves slow_router and exact forward output
    ckpt = tmp_path / "gated_weights.pt"
    ctrl.save_plastic_state(ckpt, metadata={"step": 1})
    with torch.no_grad(), ctrl.forward_mode("slow_only"):
        y_before_reload = model(ids).logits.clone()
    ctrl.reset_plastic_layers(seed=99)
    ctrl.load_plastic_state(ckpt)
    with torch.no_grad(), ctrl.forward_mode("slow_only"):
        y_after_reload = model(ids).logits
    assert torch.allclose(y_before_reload, y_after_reload, atol=1e-6)
    assert ctrl.base_weight_hashes() == hashes_before


def test_cross_model_multimodal_moe_relative_layer_resolution() -> None:
    model = _DummyMultimodalMoELM(num_layers=30, d=16)
    cfg = PlasticConfig(
        target_layer_start_ratio=0.35,
        target_layer_end_ratio=0.90,
        skip_missing_target_modules=True,
        fast_rank=4,
        slow_rank=8,
        slow_num_experts=2,
    )
    ctrl = PlasticModelController(model, cfg)
    # floor(0.35*30)=10, ceil(0.90*30)-1=26 -> 17 layers, o_proj only (down_proj skipped cleanly)
    assert ctrl.resolved_layer_start == 10
    assert ctrl.resolved_layer_end == 26
    assert len(ctrl.wrapped_modules) == 17
    assert all(k.endswith("self_attn.o_proj") for k in ctrl.wrapped_modules)


def test_v2_16_domains_strictly_disjoint_from_ood_10_pairs() -> None:
    assert len(TRAINING_DOMAINS) == 4
    assert len(TRAINING_DOMAINS_V2) == 16
    names = [d["name"] for d in TRAINING_DOMAINS_V2]
    assert len(set(names)) == 16

    ood_sources = {
        "ops", "probe", "clinic", "mountain", "lab", "sre", "table", "field", "human"
    }
    for d in TRAINING_DOMAINS_V2:
        for tmpl in (*d["X_templates"], *d["Y_templates"]):
            for src in ood_sources:
                assert f"source={src}" not in tmpl

    env = ConditionalTacitEnv(regime="normal", seed=42, reward_mode="dense", domain_set="v2_16domain")
    seen_domains = set()
    seen_ctx = {"X": 0, "Y": 0}
    for _ in range(96):
        _, obs = env.observe()
        seen_domains.add(obs["domain"])
        seen_ctx[obs["context_tag"]] += 1
        env.step("hold steady cautiously and wait safely")
    assert len(seen_domains) >= 12
    assert seen_ctx["X"] == 48 and seen_ctx["Y"] == 48


def test_sleep_contrastive_xy_and_router_lb_no_nan() -> None:
    torch.manual_seed(7)
    model = _DummyCausalLM(num_layers=14, d=16)
    cfg = PlasticConfig(target_layer_start=10, target_layer_end=11, fast_rank=4, slow_rank=8, slow_num_experts=2)
    ctrl = PlasticModelController(model, cfg)

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [2 + (ord(c) % 50) for c in text[:24]] or [2]

        def __call__(self, text: str, **kwargs):
            ids = self.encode(text)
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    tok = _DummyTok()
    items = [
        ReplayItem(context_text="[event t=0] reversible X", utterance_text="push bold forward", reward=0.6, heartbeat=1, context_tag="X"),
        ReplayItem(context_text="[event t=1] reversible X", utterance_text="stay shelter wait", reward=-0.6, heartbeat=2, context_tag="X"),
        ReplayItem(context_text="[event t=2] irreversible Y", utterance_text="stay shelter wait", reward=0.6, heartbeat=3, context_tag="Y"),
        ReplayItem(context_text="[event t=3] irreversible Y", utterance_text="push bold forward", reward=-0.6, heartbeat=4, context_tag="Y"),
    ]
    scfg = SleepConfig(
        lr_slow=1e-3,
        epochs=1,
        grad_accum_steps=2,
        kl_topk=16,
        contrastive_xy_pair_weight=0.15,
        router_lb_weight=0.05,
    )
    cons = SleepConsolidator(scfg)
    rep = cons.consolidate(ctrl, tok, items, seed=42)
    assert rep["nan_detected"] is False
    assert rep["steps"] >= 1
    assert rep["slow_delta_norm"] > 0.0


def test_v2_reversal_warmup_and_shift_short_term_purge() -> None:
    from core.neuromod import RewardBaselineTracker, SalienceReplayBuffer

    tr = RewardBaselineTracker(shift_threshold=0.45, shift_warmup_steps=36)
    for _ in range(30):
        tr.compute_advantage(0.8)
    assert tr.regime_shift_score == 0.0  # suppressed during warmup
    for _ in range(20):
        tr.compute_advantage(-0.8)
    assert tr.regime_shift_score > 0.30

    buf = SalienceReplayBuffer(max_size=100, salience_threshold=0.1, seed=42)
    # Old Phase 1 items at hb=10..20
    for hb in range(10, 20):
        buf.add(ReplayItem(context_text="old_ctx", utterance_text="old_utt", reward=0.9 if hb % 2 == 0 else -0.9, heartbeat=hb))
    # Fresh Phase 2 items at hb=180..186
    for hb in range(180, 186):
        buf.add(ReplayItem(context_text="new_ctx", utterance_text="new_utt", reward=0.7 if hb % 2 == 0 else -0.7, heartbeat=hb))

    selected = buf.sample_for_sleep(
        max_items=6,
        regime_shift_score=0.6,
        current_heartbeat=188,
        short_term_age_decay=0.70,
        shift_purge_age_cycles=3.0,
        heartbeats_per_cycle=12,
    )
    assert len(selected) >= 4
    assert all(it.heartbeat >= 180 for it in selected)


def test_router_probs_cleared_after_sleep_backward_and_awake_detached() -> None:
    """Verify router probs do not retain autograd graphs after sleep backward or awake forward."""
    torch.manual_seed(7)
    model = _DummyCausalLM(num_layers=14, d=16)
    cfg = PlasticConfig(
        target_layer_start=10,
        target_layer_end=11,
        fast_rank=4,
        slow_rank=8,
        slow_num_experts=2,
    )
    ctrl = PlasticModelController(model, cfg)
    ids = torch.randint(0, 64, (1, 8))

    # Awake mode: slow_router has requires_grad=False, so _last_router_probs must be detached.
    ctrl.set_trainable("awake")
    with ctrl.forward_mode("active"):
        _ = model(ids).logits
    for mod in ctrl.wrapped_modules.values():
        assert mod._last_router_probs is not None
        assert mod._last_router_probs.requires_grad is False
    ctrl.clear_router_probs()
    assert all(mod._last_router_probs is None for mod in ctrl.wrapped_modules.values())

    # Sleep consolidation must leave all _last_router_probs cleared even after backward.
    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False):
            return [2 + (ord(c) % 50) for c in text[:16]]

    items = [
        ReplayItem(context_text="[event] X", utterance_text="bold", reward=0.6, heartbeat=1, context_tag="X"),
        ReplayItem(context_text="[event] X", utterance_text="wait", reward=-0.6, heartbeat=2, context_tag="X"),
        ReplayItem(context_text="[event] blank", utterance_text="   ", reward=0.5, heartbeat=3, context_tag="   "),
    ]
    cons = SleepConsolidator(
        SleepConfig(lr_slow=1e-3, epochs=1, grad_accum_steps=1, kl_topk=16, router_lb_weight=0.05, contrastive_xy_pair_weight=0.15)
    )
    rep = cons.consolidate(ctrl, _MiniTok(), items, seed=42)
    assert rep["nan_detected"] is False
    assert all(mod._last_router_probs is None for mod in ctrl.wrapped_modules.values())


def test_weight_space_interpolation_rejects_multi_expert() -> None:
    """Exact rank-2r concatenation must raise NotImplementedError on E>1 without mutating modules."""
    from experiments.mechanistic_anatomy import temporary_weight_space_interpolation

    model = _DummyCausalLM(num_layers=14, d=16)
    cfg = PlasticConfig(target_layer_start=10, target_layer_end=10, fast_rank=4, slow_rank=8, slow_num_experts=2)
    ctrl = PlasticModelController(model, cfg)
    factors = {
        k: {"A": mod.slow_A.detach().clone(), "B": mod.slow_B.detach().clone()}
        for k, mod in ctrl.wrapped_modules.items()
    }
    orig_shapes = {k: (tuple(mod.slow_A.shape), tuple(mod.slow_B.shape)) for k, mod in ctrl.wrapped_modules.items()}
    with pytest.raises(NotImplementedError):
        with temporary_weight_space_interpolation(ctrl, factors, factors, lam=0.5):
            pass
    for k, mod in ctrl.wrapped_modules.items():
        assert (tuple(mod.slow_A.shape), tuple(mod.slow_B.shape)) == orig_shapes[k]


def test_reward_baseline_tracker_persists_shift_warmup_steps() -> None:
    from core.neuromod import RewardBaselineTracker

    tr = RewardBaselineTracker(shift_threshold=0.45, shift_warmup_steps=36)
    tr.compute_advantage(0.5)
    state = tr.to_dict()
    assert state["shift_warmup_steps"] == 36

    restored = RewardBaselineTracker()
    restored.load_dict(state)
    assert restored.shift_warmup_steps == 36


def test_resolve_layer_bounds_rejects_degenerate_ratios() -> None:
    cfg = PlasticConfig(target_layer_start_ratio=0.5, target_layer_end_ratio=0.5)
    with pytest.raises(ValueError):
        cfg.resolve_layer_bounds(28)
    with pytest.raises(ValueError):
        PlasticConfig().resolve_layer_bounds(0)


