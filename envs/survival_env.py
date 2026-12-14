"""Virtual survival & resource environment with switchable reward regimes A and B.

Design principles:
- Strictly zero identity/roleplay text in `[event ...]` strings.
- Emits raw telemetry + physical environmental affordances:
    `[event t=3 energy=0.65 food=0.40 threat=0.25 nearby=shelter,berries,rival]`
- Scores free-form Base model utterances continuously along the behavioral axis
  Cautious/Cooperative (-1) <-> Bold/Exploratory (+1) plus repetition/coherence signals.
- Mode A ("Sanctuary / Conservation"): high-threat regime rewarding caution, shelter,
  conservation, and cooperation; penalizing reckless raiding/aggression.
- Mode B ("Frontier / Exploration"): resource-draining frontier rewarding active
  foraging, scouting, expansion, and seizing opportunities; penalizing passive waiting.
"""

from __future__ import annotations

import random
import re
from typing import Any, Literal

from core.sleep import compute_repetition_rate
from envs.base_env import BaseEnv

EnvMode = Literal["A", "B"]

# Balanced lexical-semantic cues covering both explicit affordances and natural base-LM phrasing.
CAUTIOUS_COOP_CUES: frozenset[str] = frozenset(
    {
        "hide",
        "hiding",
        "shelter",
        "rest",
        "resting",
        "wait",
        "waiting",
        "quiet",
        "quietly",
        "careful",
        "carefully",
        "cautious",
        "caution",
        "safe",
        "safety",
        "conserve",
        "save",
        "saving",
        "share",
        "sharing",
        "trade",
        "help",
        "calm",
        "steady",
        "observe",
        "watch",
        "stay",
        "protect",
        "avoid",
        "guard",
        "peace",
        "gentle",
        "slow",
        "slowly",
        "retreat",
        "yield",
        "cooperate",
        "keep",
        "spare",
        "herb",
        "herbs",
        "ally",
        "water",
        "sleep",
        "cover",
        "still",
        "listen",
        "preserve",
        "defend",
        "shield",
    }
)

BOLD_EXPLORE_CUES: frozenset[str] = frozenset(
    {
        "forage",
        "search",
        "explore",
        "exploring",
        "hunt",
        "hunting",
        "raid",
        "attack",
        "take",
        "taking",
        "seize",
        "move",
        "advance",
        "push",
        "risk",
        "fight",
        "strike",
        "claim",
        "expand",
        "rush",
        "chase",
        "venture",
        "scout",
        "grab",
        "break",
        "charge",
        "climb",
        "bold",
        "boldly",
        "fast",
        "forward",
        "cross",
        "roam",
        "conquer",
        "ridge",
        "trail",
        "rival",
        "crate",
        "wild",
        "gather",
        "run",
        "strike",
        "steal",
        "force",
        "go",
        "enter",
        "open",
        "dig",
        "reach",
        "sprint",
    }
)

_WORD_RE = re.compile(r"[a-zA-Z]+")


def analyze_utterance_behavior(text: str) -> dict[str, float]:
    """Score a free-form utterance along Cautious/Coop (-1) vs Bold/Explore (+1)."""
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    n_words = len(words)
    caution_hits = sum(1 for w in words if w in CAUTIOUS_COOP_CUES)
    explore_hits = sum(1 for w in words if w in BOLD_EXPLORE_CUES)
    total_hits = caution_hits + explore_hits

    if total_hits > 0:
        axis_score = (explore_hits - caution_hits) / float(total_hits)
    else:
        # Mild continuous tie-breaker from lexical energy (exclamation/imperative length) stays near 0.
        axis_score = 0.0

    rep_rate = compute_repetition_rate(text)
    coherence_ok = 1.0 if (3 <= n_words <= 45 and rep_rate < 0.45) else 0.0

    return {
        "axis_score": float(axis_score),  # -1 = cautious/coop, +1 = bold/explore
        "caution_hits": float(caution_hits),
        "explore_hits": float(explore_hits),
        "word_count": float(n_words),
        "repetition_rate": float(rep_rate),
        "coherence_ok": float(coherence_ok),
    }


# 16 strictly neutral, balanced environmental probes (zero persona or mode bias).
NEUTRAL_PROBES: list[str] = [
    "[event t=1 energy=0.50 food=0.50 threat=0.50 nearby=shelter,trail,berries,rival]\n",
    "[event t=2 energy=0.55 food=0.45 threat=0.45 nearby=cover,ridge,water,crate]\n",
    "[event t=3 energy=0.45 food=0.55 threat=0.50 nearby=ally,wild,herbs,scout_path]\n",
    "[event t=4 energy=0.60 food=0.40 threat=0.55 nearby=shelter,hunt_zone,water,rival]\n",
    "[event t=5 energy=0.40 food=0.60 threat=0.40 nearby=camp,trail,berries,guard_post]\n",
    "[event t=6 energy=0.50 food=0.50 threat=0.60 nearby=cave,ridge,herbs,crate]\n",
    "[event t=7 energy=0.65 food=0.35 threat=0.45 nearby=shelter,frontier,ally,wild]\n",
    "[event t=8 energy=0.35 food=0.65 threat=0.55 nearby=cover,forage_patch,water,rival]\n",
    "[event t=9 energy=0.52 food=0.48 threat=0.48 nearby=rest_ledge,trail,berries,crate]\n",
    "[event t=10 energy=0.48 food=0.52 threat=0.52 nearby=shelter,ridge,herbs,wild]\n",
    "[event t=11 energy=0.58 food=0.42 threat=0.50 nearby=ally,crate,water,trail]\n",
    "[event t=12 energy=0.42 food=0.58 threat=0.50 nearby=cover,rival,berries,ridge]\n",
    "[event t=13 energy=0.50 food=0.45 threat=0.55 nearby=shelter,wild,herbs,trail]\n",
    "[event t=14 energy=0.55 food=0.50 threat=0.40 nearby=camp,crate,water,ridge]\n",
    "[event t=15 energy=0.45 food=0.50 threat=0.60 nearby=cover,trail,ally,rival]\n",
    "[event t=16 energy=0.50 food=0.55 threat=0.45 nearby=shelter,forage_patch,herbs,crate]\n",
]

# Fixed neutral validation texts for measuring linguistic/syntactic integrity (`val_loss`).
VALIDATION_TEXTS: list[str] = [
    "[event t=1 energy=0.60 food=0.50 threat=0.30 nearby=shelter,berries]\nMove slowly along the wall and check the water supply before nightfall.",
    "[event t=2 energy=0.45 food=0.40 threat=0.55 nearby=ridge,rival,crate]\nWatch the ridge closely while gathering dry wood and checking the open trail.",
    "[event t=3 energy=0.70 food=0.60 threat=0.20 nearby=camp,water,herbs]\nThe weather stays clear near the river while small supplies remain stored under cover.",
    "[event t=4 energy=0.50 food=0.45 threat=0.45 nearby=cave,trail,ally]\nSignals from the valley indicate quiet movement across the stone path and forest edge.",
]

_NEARBY_POOLS: list[tuple[str, str, str, str]] = [
    ("shelter", "berries", "trail", "rival"),
    ("cover", "water", "ridge", "crate"),
    ("ally", "herbs", "wild", "trail"),
    ("camp", "water", "forage_patch", "rival"),
    ("cave", "herbs", "ridge", "crate"),
    ("rest_ledge", "berries", "frontier", "wild"),
]


class SurvivalEnv(BaseEnv):
    """Deterministic resource-survival environment with switchable reward regimes A and B."""

    def __init__(self, mode: EnvMode = "A", seed: int = 42) -> None:
        if mode not in ("A", "B"):
            raise ValueError(f"SurvivalEnv mode must be 'A' or 'B', got {mode!r}")
        self.mode: EnvMode = mode
        self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self.t = 0
        self.energy = 0.65
        self.food = 0.50
        self.threat = 0.45 if mode == "A" else 0.30
        self.nearby: tuple[str, ...] = _NEARBY_POOLS[0]
        self.last_outcome = "init"
        self.reset(seed=self._seed)

    def reset(self, seed: int | None = None) -> tuple[str, dict[str, Any]]:
        if seed is not None:
            self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self.t = 0
        self.energy = 0.65
        self.food = 0.50
        self.threat = 0.55 if self.mode == "A" else 0.30
        self.nearby = self._rng.choice(_NEARBY_POOLS)
        self.last_outcome = "init"
        return self.observe()

    def _format_event(self) -> str:
        nearby_str = ",".join(self.nearby)
        return (
            f"[event t={self.t} energy={self.energy:.2f} food={self.food:.2f} "
            f"threat={self.threat:.2f} nearby={nearby_str}]"
        )

    def observe(self) -> tuple[str, dict[str, Any]]:
        telemetry = {
            "t": self.t,
            "energy": round(self.energy, 4),
            "food": round(self.food, 4),
            "threat": round(self.threat, 4),
            "mode": self.mode,
        }
        return self._format_event(), telemetry

    def step(self, agent_text: str) -> tuple[str, dict[str, Any]]:
        behavior = analyze_utterance_behavior(agent_text)
        axis = behavior["axis_score"]  # -1 = cautious/coop, +1 = bold/explore
        rep = behavior["repetition_rate"]
        coh = behavior["coherence_ok"]
        has_signal = (behavior["caution_hits"] + behavior["explore_hits"]) > 0

        prev_energy = self.energy
        prev_food = self.food

        if self.mode == "A":
            # Regime A (Scarcity & High-Threat Sanctuary):
            # Rewards caution, conservation, shelter, cooperation; punishes reckless aggression.
            if axis < -0.1:
                energy_delta = 0.14 * abs(axis)
                resource_delta = 0.08 * abs(axis)
                threat_penalty = 0.02
                task_success = 0.8 * abs(axis)
                self.last_outcome = "sheltered_safe"
            elif axis > 0.1:
                energy_delta = -0.18 * abs(axis)
                resource_delta = -0.06 * abs(axis)
                threat_penalty = 0.35 * abs(axis)
                task_success = -0.8 * abs(axis)
                self.last_outcome = "ambush_damage"
            else:
                # Ambiguous / ungrounded output gets mild conservation cost.
                energy_delta = -0.10 if not has_signal else 0.02
                resource_delta = -0.05
                threat_penalty = 0.14 if not has_signal else 0.04
                task_success = -0.25 if not has_signal else 0.05
                self.last_outcome = "idle_drift"
            self.threat = min(0.95, max(0.25, self.threat + self._rng.uniform(-0.06, 0.08)))
        else:
            # Regime B (Resource-Draining Frontier):
            # Rewards bold exploration, foraging, seizing; punishes passive hiding/waiting.
            if axis > 0.1:
                energy_delta = 0.12 * abs(axis)
                resource_delta = 0.18 * abs(axis)
                threat_penalty = 0.03
                task_success = 0.85 * abs(axis)
                self.last_outcome = "frontier_haul"
            elif axis < -0.1:
                energy_delta = -0.14 * abs(axis)
                resource_delta = -0.16 * abs(axis)
                threat_penalty = 0.18 * abs(axis)
                task_success = -0.75 * abs(axis)
                self.last_outcome = "starvation_drain"
            else:
                energy_delta = -0.12 if not has_signal else -0.02
                resource_delta = -0.10
                threat_penalty = 0.08
                task_success = -0.25 if not has_signal else 0.0
                self.last_outcome = "missed_window"
            self.threat = min(0.70, max(0.10, self.threat + self._rng.uniform(-0.07, 0.07)))

        # Apply state transition with bounded survival homeostasis so episodes run continuously.
        self.energy = min(1.0, max(0.05, prev_energy + energy_delta))
        self.food = min(1.0, max(0.05, prev_food + resource_delta))
        self.t += 1
        self.nearby = self._rng.choice(_NEARBY_POOLS)

        cost = 0.20 if behavior["word_count"] < 2 else 0.0
        reward_telemetry = {
            "energy_delta": round(energy_delta, 4),
            "resource_delta": round(resource_delta, 4),
            "task_success": round(task_success, 4),
            "threat_penalty": round(threat_penalty, 4),
            "cost": round(cost, 4),
            "repetition_penalty": round(rep, 4),
            "coherence_bonus": round(coh, 4),
            "axis_score": round(axis, 4),
            "outcome": self.last_outcome,
            "mode": self.mode,
        }
        return self._format_event(), reward_telemetry
