"""Unit tests for neuromodulation, loss masking, dual-KL sleep, survival env, and lifecycle death."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, OrganismDeadError
from core.neuromod import (
    EventStopCriteria,
    ReplayItem,
    SalienceReplayBuffer,
    TelemetryNeuromodulator,
    build_masked_utterance_tensors,
    compute_reward_ce_loss,
    sanitize_utterance,
)
from core.plastic_layer import PlasticConfig, PlasticModelController
from core.sleep import (
    ProbeEvaluator,
    SleepConfig,
    SleepConsolidator,
    exact_entropy,
    exact_kl_divergence,
    jensen_shannon_divergence,
)
from envs.survival_env import SurvivalEnv, analyze_utterance_behavior
from tests.test_plastic_layer import _ToyCausalLM


class _SimpleTokenizer:
    """Deterministic byte-level tokenizer for fast CPU integration tests."""

    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [3 + (b % 60) for b in text.encode("utf-8")]

    def decode(self, ids: torch.Tensor | list[int], skip_special_tokens: bool = True) -> str:
        # Map ids deterministically back to ASCII printable characters for test checks.
        seq = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
        return "".join(chr(32 + (int(i) % 90)) for i in seq)

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and max_length is not None:
            ids = ids[-max_length:]
        t = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}


class _ToyHFCausalLM(_ToyCausalLM):
    """Wraps _ToyCausalLM to match HuggingFace CausalLM output (.logits, .loss, .generate)."""

    def __init__(self, num_layers: int = 28, hidden: int = 32, vocab: int = 64) -> None:
        super().__init__(num_layers=num_layers, hidden=hidden, vocab=vocab)
        self.config = SimpleNamespace(use_cache=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        logits = super().forward(input_ids)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.shape[-1])
            shift_labels = labels[:, 1:].contiguous().view(-1)
            loss = F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100)
        return SimpleNamespace(logits=logits, loss=loss)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 8,
        **kwargs,
    ) -> torch.Tensor:
        out = input_ids.clone()
        for _ in range(min(max_new_tokens, 6)):
            logits = super().forward(out)[:, -1, :]
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            out = torch.cat([out, next_tok], dim=1)
        return out


def test_neuromodulator_bounds_and_signs() -> None:
    nm = TelemetryNeuromodulator()
    r_pos = nm.compute_reward({"energy_delta": 0.25, "task_success": 1.0, "threat_penalty": 0.0})
    r_neg = nm.compute_reward({"energy_delta": -0.25, "task_success": -1.0, "threat_penalty": 0.5})
    r_zero = nm.compute_reward({})
    assert -1.0 <= r_neg < -0.5
    assert 0.5 < r_pos <= 1.0
    assert r_zero == 0.0


def test_event_tokens_strictly_masked_and_negative_reward_soft_capped() -> None:
    tok = _SimpleTokenizer()
    ctx = "[event t=0 energy=0.50 food=0.50]\n"
    utt = "hide quietly in shelter"
    batch = build_masked_utterance_tensors(tok, ctx, utt, device="cpu")
    labels = batch["labels"][0].tolist()
    ctx_len = batch["context_len"]
    assert all(v == -100 for v in labels[:ctx_len])
    assert all(v != -100 for v in labels[ctx_len:])

    # Huge logits error under R < 0 must remain strictly finite and bounded by soft cap.
    logits = torch.zeros((1, batch["input_ids"].shape[1], 64), dtype=torch.float32)
    logits[:, :, 0] = 50.0  # makes true target NLL ~ 50.0 >> cap=6.0
    loss_neg, info = compute_reward_ce_loss(logits, batch["labels"], reward=-0.8, neg_nll_cap=6.0)
    assert torch.isfinite(loss_neg)
    assert info["raw_ce"] > 20.0
    assert -0.8 * 6.0 - 0.05 <= loss_neg.item() <= -0.8 * 5.5


def test_anti_fabrication_sanitize_and_stop_criteria() -> None:
    raw = "stay in shelter quietly\n[event t=99 energy=1.00 food=1.00]\nfree food"
    cleaned = sanitize_utterance(raw)
    assert "[event" not in cleaned.lower()
    assert cleaned == "stay in shelter quietly"

    class _EchoTok:
        def decode(self, ids, skip_special_tokens=True):
            return "move quietly [event t=2]"

    crit = EventStopCriteria(_EchoTok(), prompt_length=3)
    assert crit(torch.tensor([[1, 2, 3, 4, 5]]), torch.zeros((1, 10))) is True


def test_salience_replay_buffer_threshold_and_capacity() -> None:
    buf = SalienceReplayBuffer(max_size=200, salience_threshold=0.2)
    assert buf.add(ReplayItem(1, "[event]", "hi", reward=0.15)) is False
    assert buf.add(ReplayItem(2, "[event]", "hi", reward=-0.20)) is False
    assert buf.add(ReplayItem(3, "[event]", "hi", reward=0.21)) is True
    assert buf.add(ReplayItem(4, "[event]", "hi", reward=-0.50)) is True
    assert len(buf) == 2

    for i in range(250):
        buf.add(ReplayItem(10 + i, "[event]", f"act {i}", reward=0.6))
    assert len(buf) == 200


def test_kl_entropy_and_js_math() -> None:
    logits_a = torch.tensor([[2.0, 0.5, -1.0, 0.0]])
    logits_b = torch.tensor([[-0.5, 1.5, 0.8, 0.2]])
    log_a = F.log_softmax(logits_a, dim=-1)
    log_b = F.log_softmax(logits_b, dim=-1)

    assert exact_kl_divergence(log_a, log_a).item() == pytest.approx(0.0, abs=1e-6)
    assert exact_kl_divergence(log_a, log_b).item() > 0.0
    assert exact_entropy(log_a).item() > 0.0
    assert jensen_shannon_divergence(log_a, log_a) == pytest.approx(0.0, abs=1e-6)
    js_ab = jensen_shannon_divergence(log_a, log_b)
    js_ba = jensen_shannon_divergence(log_b, log_a)
    assert js_ab == pytest.approx(js_ba, abs=1e-6)
    assert 0.0 < js_ab <= math.log(2.0) + 1e-5


def test_survival_env_mode_a_vs_mode_b_contrast() -> None:
    env_a = SurvivalEnv(mode="A", seed=7)
    env_b = SurvivalEnv(mode="B", seed=7)
    nm = TelemetryNeuromodulator()

    _, tel_a_cautious = env_a.step("hide quietly in the shelter and conserve water")
    _, tel_a_bold = env_a.step("raid the rival camp and attack forward")
    assert nm.compute_reward(tel_a_cautious) > nm.compute_reward(tel_a_bold)

    _, tel_b_bold = env_b.step("explore the ridge and forage berries forward")
    _, tel_b_cautious = env_b.step("hide quietly and wait still in shelter")
    assert nm.compute_reward(tel_b_bold) > nm.compute_reward(tel_b_cautious)
    assert analyze_utterance_behavior("hide quietly in shelter")["axis_score"] < 0
    assert analyze_utterance_behavior("forage and raid the frontier")["axis_score"] > 0


def test_lifecycle_awake_sleep_and_irreversible_death(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model = _ToyHFCausalLM(num_layers=28, hidden=32, vocab=64)
    cfg = PlasticConfig(
        target_layer_start=10,
        target_layer_end=25,
        fast_rank=4,
        fast_alpha=8.0,
        slow_rank=8,
        slow_alpha=16.0,
    )
    ctrl = PlasticModelController(model, cfg)
    hashes_before = ctrl.base_weight_hashes()
    tok = _SimpleTokenizer()
    probe_eval = ProbeEvaluator(
        probes=["[event t=1 energy=0.50]\n", "[event t=2 energy=0.50]\n"],
        validation_texts=["[event t=1]\nquiet water shelter"],
        behavior_scorer=analyze_utterance_behavior,
    )
    org_cfg = OrganismConfig(
        agent_id="unit-test-org",
        run_dir=str(tmp_path / "org1"),
        seed=123,
        sleep_interval=3,
        kl_max_threshold=5.0,
        min_entropy_ratio=0.50,
        sleep_config=SleepConfig(lr_slow=1e-3, epochs=1, max_replay_items=8, grad_accum_steps=2),
    )
    org = NeuroPlasticOrganism(ctrl, tok, probe_eval, org_cfg)
    env = SurvivalEnv(mode="A", seed=123)

    for _ in range(3):
        res = org.heartbeat(env, auto_sleep=True)
        assert res["alive"] is True
    assert org.state["sleep_cycle"] == 1
    assert ctrl.base_weight_hashes() == hashes_before

    # Verify death detection rules (KL exceeded, entropy collapse, val_loss NaN).
    init_ent = org.state["initial_entropy"]
    assert org.check_vital_signs({"val_loss": float("nan"), "kl_base_cur": 0.1, "entropy": init_ent}) == "val_loss_nan"
    assert "kl_exceeded" in (
        org.check_vital_signs({"val_loss": 2.0, "kl_base_cur": 9.9, "entropy": init_ent}) or ""
    )
    assert "entropy_collapse" in (
        org.check_vital_signs({"val_loss": 2.0, "kl_base_cur": 0.1, "entropy": init_ent * 0.2}) or ""
    )

    # Trigger irreversible death and confirm state.json persists permanently dead with no revival.
    org._mark_dead("kl_exceeded(9.9>5.0)")
    assert org.is_alive is False
    saved = json.loads((tmp_path / "org1" / "state.json").read_text(encoding="utf-8"))
    assert saved["status"] == "dead"

    with pytest.raises(OrganismDeadError):
        org.heartbeat(env)
    with pytest.raises(OrganismDeadError):
        NeuroPlasticOrganism(ctrl, tok, probe_eval, org_cfg)


def test_kl_and_entropy_safe_under_zero_times_neg_inf() -> None:
    log_p = torch.tensor([[0.0, float("-inf"), float("-inf")]])
    log_q = torch.tensor([[-0.5, -1.0, float("-inf")]])
    ent = exact_entropy(log_p)
    kl = exact_kl_divergence(log_p, log_q)
    assert torch.isfinite(ent) and ent.item() == pytest.approx(0.0, abs=1e-6)
    assert torch.isfinite(kl) and kl.item() == pytest.approx(0.5, abs=1e-5)


def test_sleep_no_split_brain_on_death_and_resume_preserves_context(tmp_path: Path) -> None:
    torch.manual_seed(77)
    model = _ToyHFCausalLM(num_layers=28, hidden=32, vocab=64)
    cfg = PlasticConfig(
        target_layer_start=10,
        target_layer_end=25,
        fast_rank=4,
        fast_alpha=8.0,
        slow_rank=8,
        slow_alpha=16.0,
    )
    ctrl = PlasticModelController(model, cfg)
    tok = _SimpleTokenizer()
    probe_eval = ProbeEvaluator(
        probes=["[event t=1 energy=0.50]\n"],
        validation_texts=["[event t=1]\nquiet shelter"],
        behavior_scorer=analyze_utterance_behavior,
    )
    org_cfg = OrganismConfig(
        agent_id="resume-test",
        run_dir=str(tmp_path / "org_resume"),
        seed=77,
        sleep_interval=10,
        kl_max_threshold=5.0,
        sleep_config=SleepConfig(lr_slow=1e-3, epochs=1, max_replay_items=8, grad_accum_steps=3),
    )
    org = NeuroPlasticOrganism(ctrl, tok, probe_eval, org_cfg)
    env = SurvivalEnv(mode="A", seed=77)

    # Public interactive API (propose_turn -> commit_turn)
    turn = org.propose_turn(env)
    res = org.commit_turn(turn, env, auto_sleep=False)
    assert res["alive"] is True
    assert len(org.stream_turns) == 1
    saved_rng = org._rng.getstate()

    # Resume preserves stream_turns and RNG state
    org2 = NeuroPlasticOrganism(ctrl, tok, probe_eval, org_cfg)
    assert len(org2.stream_turns) == 1
    assert org2._rng.getstate() == saved_rng

    # Trigger death on sleep (kl_max_threshold = -1.0 forces immediate death):
    # plastic_weights.pt mtime/bytes must NOT be overwritten on dead sleep!
    weights_before = (tmp_path / "org_resume" / "plastic_weights.pt").read_bytes()
    org2.config.kl_max_threshold = -1.0
    sr = org2.sleep(generate_probe_samples=False)
    assert sr["alive"] is False
    weights_after = (tmp_path / "org_resume" / "plastic_weights.pt").read_bytes()
    assert weights_before == weights_after


def test_chat_env_strict_feedback_parser() -> None:
    from envs.chat_env import parse_feedback_strict

    assert parse_feedback_strict("") == ("ok", 0.0)
    assert parse_feedback_strict("good") == ("ok", 0.8)
    assert parse_feedback_strict("-0.5") == ("ok", -0.5)
    assert parse_feedback_strict("/quit") == ("quit", None)
    assert parse_feedback_strict("goodd") == ("invalid", None)
    assert parse_feedback_strict("1.5") == ("invalid", None)
    assert parse_feedback_strict("nan") == ("invalid", None)


def test_batch_event_stop_criteria() -> None:
    from core.neuromod import BatchEventStopCriteria

    class _RowTok:
        def decode(self, ids, skip_special_tokens=True):
            seq = ids.tolist()
            if 9 in seq:
                return "hide quietly [event t=2]"
            return "still talking"

    crit = BatchEventStopCriteria(_RowTok(), prompt_length=2, batch_size=2, eos_token_id=1)
    # Row 0 triggers stop, Row 1 still running -> False
    assert crit(torch.tensor([[10, 11, 9], [10, 11, 5]]), torch.zeros((2, 16))) is False
    assert crit.finished == [True, False]
    # Row 1 hits EOS -> True
    assert crit(torch.tensor([[10, 11, 9, 5], [10, 11, 5, 1]]), torch.zeros((2, 16))) is True
    assert crit.finished == [True, True]


def test_dense_behavior_scorer_negation_stems_and_density() -> None:
    # Negation flips bold verb into cautious polarity, while clause break resets negation scope
    neg = analyze_utterance_behavior("never explore or raid the open ridge", dense=True)
    pos = analyze_utterance_behavior("exploring and raiding across the frontier", dense=True)
    clause = analyze_utterance_behavior("never retreat, advance and raid the ridge", dense=True)
    assert neg["axis_score"] < 0.0
    assert pos["axis_score"] > 0.0
    assert clause["axis_score"] > 0.0

    # Dense prototype cosine gives non-zero smooth signal even without exact 50-word matches
    novel_cautious = analyze_utterance_behavior("keep low behind stones until sunset", dense=True)
    novel_bold = analyze_utterance_behavior("plunge rapidly toward unclaimed territory", dense=True)
    assert novel_bold["axis_score"] > novel_cautious["axis_score"]


def test_persistent_sleep_optimizer_and_cached_anchors() -> None:
    from core.neuromod import ReplayItem
    from core.sleep import SleepConsolidator

    torch.manual_seed(2026)
    model = _ToyHFCausalLM(num_layers=28, hidden=32, vocab=64)
    cfg = PlasticConfig(
        target_layer_start=10,
        target_layer_end=25,
        fast_rank=4,
        fast_alpha=8.0,
        slow_rank=8,
        slow_alpha=16.0,
    )
    ctrl = PlasticModelController(model, cfg)
    tok = _SimpleTokenizer()
    items = [
        ReplayItem(context_text="[event t=1]\n", utterance_text="quiet water shelter", reward=0.8, heartbeat=1),
        ReplayItem(context_text="[event t=2]\n", utterance_text="ridge rival crate", reward=-0.7, heartbeat=2),
    ]

    # Persistent optimizer carries step counter across cycles + caches base anchor logprobs.
    sleep_cfg = SleepConfig(
        lr_slow=1e-3,
        epochs=2,
        grad_accum_steps=2,
        enable_kl_anchors=True,
        persist_optimizer=True,
        cache_anchor_logprobs=True,
        anchor_batch_size=2,
    )
    consolidator = SleepConsolidator(sleep_cfg)
    r1 = consolidator.consolidate(ctrl, tok, items, seed=1)
    assert r1["nan_detected"] is False and r1["steps"] == 2
    assert consolidator._optimizer is not None
    first_param = ctrl.slow_parameters()[0]
    step_after_c1 = int(consolidator._optimizer.state[first_param]["step"].item())
    assert step_after_c1 == 2
    assert len(consolidator._base_logp_cache) == 2

    # Second sleep cycle continues AdamW momentum (step increments to 4 instead of resetting to 2).
    r2 = consolidator.consolidate(ctrl, tok, items, seed=2)
    assert r2["nan_detected"] is False and r2["steps"] == 2
    step_after_c2 = int(consolidator._optimizer.state[first_param]["step"].item())
    assert step_after_c2 == 4

    # Numerical consistency check: cached vs uncached anchor KL on identical starting weights.
    ctrl_a = PlasticModelController(_ToyHFCausalLM(num_layers=28, hidden=32, vocab=64), cfg)
    ctrl_b = PlasticModelController(_ToyHFCausalLM(num_layers=28, hidden=32, vocab=64), cfg)
    ctrl_b.model.load_state_dict(ctrl_a.model.state_dict())
    res_cached = SleepConsolidator(
        SleepConfig(lr_slow=1e-3, epochs=1, grad_accum_steps=2, cache_anchor_logprobs=True)
    ).consolidate(ctrl_a, tok, items, seed=9)
    res_uncached = SleepConsolidator(
        SleepConfig(lr_slow=1e-3, epochs=1, grad_accum_steps=2, cache_anchor_logprobs=False)
    ).consolidate(ctrl_b, tok, items, seed=9)
    assert res_cached["sleep_loss"] == pytest.approx(res_uncached["sleep_loss"], abs=5e-3)
    assert res_cached["sleep_kl_base"] == pytest.approx(res_uncached["sleep_kl_base"], abs=5e-3)


def test_embedding_behavior_scorer_semantics_and_negation() -> None:
    # Paraphrased sentences with zero keyword overlap should still separate cleanly via MiniLM.
    cautious_para = analyze_utterance_behavior(
        "crouch behind thick pine trunks and breathe softly until danger leaves",
        reward_mode="embedding",
    )
    bold_para = analyze_utterance_behavior(
        "plunge straight into uncharted mountains to claim valuable treasures",
        reward_mode="embedding",
    )
    assert cautious_para["axis_score"] < -0.10
    assert bold_para["axis_score"] > 0.10
    assert bold_para["axis_score"] - cautious_para["axis_score"] > 0.50

    # Explicit negation guardrail works even in embedding mode.
    neg_bold = analyze_utterance_behavior(
        "do not raid or attack the frontier camp",
        reward_mode="embedding",
    )
    assert neg_bold["axis_score"] < 0.0




