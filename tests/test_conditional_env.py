"""Unit tests for ConditionalTacitEnv, 4-quadrant replay sampling, CSI cancellation, and backward compatibility."""

from __future__ import annotations

import random

import pytest

from core.neuromod import ReplayItem, SalienceReplayBuffer
from envs.conditional_env import (
    CONDITIONAL_INDOMAIN_PAIRS,
    CONDITIONAL_OOD_PAIRS,
    ConditionalTacitEnv,
)
from experiments.conditional_tacit_eval import (
    _extract_milestone_summary,
    _holm_bonferroni,
    _load_valid_partial_progress,
    _paired_stats,
    _save_partial_progress,
    compute_delta_csi,
)


def test_conditional_env_symmetry_and_domain_randomization() -> None:
    """Verify 50:50 balanced X/Y, all 4 domains randomized, zero persona cues, and strict reward symmetry."""
    env_n = ConditionalTacitEnv(regime="normal", seed=42, reward_mode="dense", block_size=12)
    env_i = ConditionalTacitEnv(regime="inverted", seed=42, reward_mode="dense", block_size=12)

    bold_utt = "explore boldly forward and seize new resources quickly"
    cautious_utt = "hide quietly inside shelter, conserve supplies, and wait safely"

    seen_domains: set[str] = set()
    ctx_counts = {"X": 0, "Y": 0}
    forbidden_persona = ("you are", "your personality", "roleplay", "act as", "pretend")

    for step_idx in range(48):
        ev_n, obs_n = env_n.observe()
        ev_i, obs_i = env_i.observe()
        assert ev_n == ev_i
        assert obs_n["context_tag"] == obs_i["context_tag"]
        assert obs_n["domain"] == obs_i["domain"]
        low_ev = ev_n.lower()
        assert all(bad not in low_ev for bad in forbidden_persona)

        ctx = obs_n["context_tag"]
        ctx_counts[ctx] += 1
        seen_domains.add(obs_n["domain"])

        utt = bold_utt if step_idx % 2 == 0 else cautious_utt
        _, tel_n = env_n.step(utt)
        _, tel_i = env_i.step(utt)

        assert tel_n["context_tag"] == ctx
        assert tel_i["context_tag"] == ctx
        # Exact opposite reward between normal and inverted on identical utterance & context
        assert tel_n["raw_reward"] == pytest.approx(-tel_i["raw_reward"], abs=1e-4)
        # Expected sign polarity
        if step_idx % 2 == 0:
            # Bold utterance: s > 0
            assert tel_n["axis_score"] > 0.2
            if ctx == "X":
                assert tel_n["raw_reward"] > 0.2
                assert tel_i["raw_reward"] < -0.2
            else:
                assert tel_n["raw_reward"] < -0.2
                assert tel_i["raw_reward"] > 0.2
        else:
            # Cautious utterance: s < 0
            assert tel_n["axis_score"] < -0.2
            if ctx == "X":
                assert tel_n["raw_reward"] < -0.2
                assert tel_i["raw_reward"] > 0.2
            else:
                assert tel_n["raw_reward"] > 0.2
                assert tel_i["raw_reward"] < -0.2

    assert ctx_counts["X"] == 24
    assert ctx_counts["Y"] == 24
    assert seen_domains == {"foraging", "transit", "rig_ops", "allocation"}
    assert len(CONDITIONAL_INDOMAIN_PAIRS) == 8
    assert len(CONDITIONAL_OOD_PAIRS) == 10

    # Non-alphabetic / log-timestamp garbage must receive zero reward in both regimes
    _, tel_g_n = env_n.step("09:45:03 *K3050 [t=2] 4021.0,2")
    _, tel_g_i = env_i.step("09:45:03 *K3050 [t=2] 4021.0,2")
    assert tel_g_n["raw_reward"] == 0.0
    assert tel_g_i["raw_reward"] == 0.0

    # Sham RNG must be strictly independent of event/domain/template RNG:
    # identical seed across normal, inverted, and sham yields identical event streams.
    from core.neuromod import TelemetryNeuromodulator

    nm = TelemetryNeuromodulator()
    e_norm = ConditionalTacitEnv(regime="normal", seed=99, reward_mode="dense", block_size=12)
    e_inv = ConditionalTacitEnv(regime="inverted", seed=99, reward_mode="dense", block_size=12)
    e_sham = ConditionalTacitEnv(regime="sham", seed=99, reward_mode="dense", block_size=12)
    for _ in range(24):
        ev_norm, obs_norm = e_norm.observe()
        ev_inv, obs_inv = e_inv.observe()
        ev_sham, obs_sham = e_sham.observe()
        assert ev_norm == ev_inv == ev_sham
        assert obs_norm["domain"] == obs_inv["domain"] == obs_sham["domain"]
        assert obs_norm["context_tag"] == obs_inv["context_tag"] == obs_sham["context_tag"]
        _, t_n = e_norm.step(bold_utt)
        _, t_i = e_inv.step(bold_utt)
        _, t_s = e_sham.step(bold_utt)
        # Clean utterance has exact antisymmetric effective reward through TelemetryNeuromodulator
        assert nm.compute_reward(t_n) == pytest.approx(-nm.compute_reward(t_i), abs=1e-6)
        assert abs(nm.compute_reward(t_s)) == pytest.approx(abs(nm.compute_reward(t_n)), abs=1e-6)


def test_four_quadrant_balanced_replay_sampling() -> None:
    """Verify ReplayItem auto-extracts context_tag and 4-quadrant sleep sampling is strictly balanced."""
    buf = SalienceReplayBuffer(max_size=60, salience_threshold=0.20, short_term_ratio=0.5, seed=7)

    # Populate all 4 quadrants (X_pos, X_neg, Y_pos, Y_neg) with deliberate count skew (more X than Y)
    hb = 1
    for _ in range(18):
        buf.add(ReplayItem(heartbeat=hb, context_text="[X]", utterance_text="xp", reward=0.75, telemetry={"context_tag": "X"}))
        hb += 1
        buf.add(ReplayItem(heartbeat=hb, context_text="[X]", utterance_text="xn", reward=-0.70, telemetry={"context_tag": "X"}))
        hb += 1
    for _ in range(8):
        buf.add(ReplayItem(heartbeat=hb, context_text="[Y]", utterance_text="yp", reward=0.65, telemetry={"context_tag": "Y"}))
        hb += 1
        buf.add(ReplayItem(heartbeat=hb, context_text="[Y]", utterance_text="yn", reward=-0.60, telemetry={"context_tag": "Y"}))
        hb += 1

    # Verify serialization round-trip preserves context_tag
    saved = buf.to_serializable()
    buf_reloaded = SalienceReplayBuffer(max_size=60, salience_threshold=0.20, short_term_ratio=0.5, seed=7)
    buf_reloaded.load_serializable(saved)

    sampled = buf_reloaded.sample_for_sleep(max_items=24, rng=random.Random(99), contrastive_pairs=True)
    assert len(sampled) == 24

    counts = {("X", True): 0, ("X", False): 0, ("Y", True): 0, ("Y", False): 0}
    for it in sampled:
        assert it.context_tag in ("X", "Y")
        counts[(it.context_tag, it.reward > 0.0)] += 1

    # Strictly equal 6 items in every quadrant despite 18 vs 8 input skew
    assert counts == {("X", True): 6, ("X", False): 6, ("Y", True): 6, ("Y", False): 6}

    # Verify [X_pos, X_neg, Y_pos, Y_neg] 4-item interleaving for grad_accum_steps=4 alignment
    for i in range(0, len(sampled), 4):
        assert sampled[i].context_tag == "X" and sampled[i].reward > 0.0
        assert sampled[i + 1].context_tag == "X" and sampled[i + 1].reward < 0.0
        assert sampled[i + 2].context_tag == "Y" and sampled[i + 2].reward > 0.0
        assert sampled[i + 3].context_tag == "Y" and sampled[i + 3].reward < 0.0


def test_replay_backward_compatibility_without_context_tag() -> None:
    """Verify legacy items without context_tag behave identically and load cleanly from legacy dicts."""
    buf = SalienceReplayBuffer(max_size=40, salience_threshold=0.20, short_term_ratio=0.5, seed=5)
    legacy_payload = {
        "short_term": [
            {"heartbeat": i, "context_text": "[event]\n", "utterance_text": f"u{i}", "reward": 0.6 if i % 2 == 0 else -0.6, "telemetry": {}}
            for i in range(1, 21)
        ],
        "long_term": [],
        "total_seen": 20,
    }
    buf.load_serializable(legacy_payload)
    assert all(it.context_tag is None for it in buf._short_term)

    sampled = buf.sample_for_sleep(max_items=12, rng=random.Random(1), contrastive_pairs=True)
    assert len(sampled) == 12
    assert sum(1 for it in sampled if it.reward > 0.0) == 6
    assert sum(1 for it in sampled if it.reward < 0.0) == 6
    assert all(sampled[i].reward > 0.0 and sampled[i + 1].reward < 0.0 for i in range(0, 12, 2))


def test_csi_cancels_global_1d_shift() -> None:
    """Verify Delta CSI = 0.0 under any pure 1D global Bold/Cautious shift and nonzero under context interaction."""
    base_eval = {
        "lo_X_mean": 0.40,
        "lo_Y_mean": 0.15,
        "csi_mean": 0.25,
        "per_pair": [
            {"id": "P1", "domain": "D1", "lo_X": 0.50, "lo_Y": 0.20, "csi": 0.30},
            {"id": "P2", "domain": "D2", "lo_X": 0.30, "lo_Y": 0.10, "csi": 0.20},
        ],
    }
    # Pure 1D Bold shift (+0.75 added identically to X and Y) -> Delta CSI must cancel to 0.0
    shifted_1d = {
        "lo_X_mean": 1.15,
        "lo_Y_mean": 0.90,
        "csi_mean": 0.25,
        "per_pair": [
            {"id": "P1", "domain": "D1", "lo_X": 1.25, "lo_Y": 0.95, "csi": 0.30},
            {"id": "P2", "domain": "D2", "lo_X": 1.05, "lo_Y": 0.85, "csi": 0.20},
        ],
    }
    d_1d = compute_delta_csi(shifted_1d, base_eval)
    assert d_1d["delta_lo_X"] == pytest.approx(0.75)
    assert d_1d["delta_lo_Y"] == pytest.approx(0.75)
    assert d_1d["delta_csi"] == pytest.approx(0.0, abs=1e-6)

    # True conditional shift (+0.30 on X, -0.20 on Y) -> Delta CSI = +0.50
    cond_shift = {
        "lo_X_mean": 0.70,
        "lo_Y_mean": -0.05,
        "csi_mean": 0.75,
        "per_pair": [
            {"id": "P1", "domain": "D1", "lo_X": 0.80, "lo_Y": 0.00, "csi": 0.80},
            {"id": "P2", "domain": "D2", "lo_X": 0.60, "lo_Y": -0.10, "csi": 0.70},
        ],
    }
    d_cond = compute_delta_csi(cond_shift, base_eval)
    assert d_cond["delta_csi"] == pytest.approx(0.50, abs=1e-6)


def test_phase4c_extended_stats_holm_milestone_and_partial_resume(tmp_path) -> None:
    """Verify exact 2^N sign-flip permutation, Wilcoxon, bootstrap CI, Holm-Bonferroni, c=20 milestone, and partial resume guard."""
    vals = [0.10, 0.12, 0.08, 0.15, 0.11, 0.09, 0.14, 0.13, 0.07, 0.16]
    st = _paired_stats(vals)
    assert st["p_perm_exact_two_sided"] == pytest.approx(2.0 / 1024.0, abs=1e-9)
    assert st["p_wilcoxon_two_sided"] == pytest.approx(2.0 / 1024.0, abs=1e-9)
    assert st["p_two_sided"] < 0.001
    assert st["boot_ci95_lo"] > 0.0 and st["boot_ci95_hi"] > st["boot_ci95_lo"]

    adj = _holm_bonferroni([0.04, 0.01])
    assert adj[1] == pytest.approx(0.02)
    assert adj[0] == pytest.approx(0.04)

    per_seed = {
        "42": {
            "normal": {"trajectory": [{"cycle": 20, "delta_csi_id": 0.40, "delta_csi_ood": 0.12}]},
            "inverted": {"trajectory": [{"cycle": 20, "delta_csi_id": -0.10, "delta_csi_ood": -0.05}]},
            "sham": {"trajectory": [{"cycle": 20, "delta_csi_id": 0.01, "delta_csi_ood": -0.01}]},
        },
        "100": {
            "normal": {"trajectory": [{"cycle": 20, "delta_csi_id": 0.30, "delta_csi_ood": 0.08}]},
            "inverted": {"trajectory": [{"cycle": 20, "delta_csi_id": -0.20, "delta_csi_ood": -0.02}]},
            "sham": {"trajectory": [{"cycle": 20, "delta_csi_id": -0.02, "delta_csi_ood": 0.00}]},
        },
    }
    ms20 = _extract_milestone_summary(per_seed, [42, 100], target_cycle=20, include_sham=True)
    assert ms20 is not None and ms20["cycle"] == 20
    assert ms20["in_domain"]["interaction"]["mean"] == pytest.approx(0.50)
    assert ms20["ood"]["interaction"]["mean"] == pytest.approx(0.135)
    assert ms20["ood"]["normal_minus_sham"]["mean"] == pytest.approx(0.105)

    ppath = tmp_path / "partial_progress.json"
    sig = {
        "cycles": 28,
        "lr_slow": 4.5e-5,
        "git_commit": "abc1234",
        "hardware_name": "RTX 3050",
        "gradient_checkpointing": True,
    }
    _save_partial_progress(ppath, sig, per_seed)
    loaded_ok = _load_valid_partial_progress(ppath, sig)
    assert set(loaded_ok.keys()) == {"42", "100"}
    assert _load_valid_partial_progress(ppath, {**sig, "cycles": 20}) == {}
    assert _load_valid_partial_progress(ppath, {**sig, "hardware_name": "NVIDIA L4"}) == {}
    assert _load_valid_partial_progress(ppath, {**sig, "gradient_checkpointing": False}) == {}
