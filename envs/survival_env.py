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

import math
import random
import re
from collections import Counter
from typing import Any, Literal

from core.sleep import compute_repetition_rate
from envs.base_env import BaseEnv

EnvMode = Literal["A", "B"]
RewardMode = Literal["sparse", "dense", "embedding"]
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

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

_NEGATION_WORDS: frozenset[str] = frozenset(
    {"not", "never", "no", "dont", "don", "cannot", "cant", "without", "stop", "refuse", "avoid"}
)
_CLAUSE_BREAK_WORDS: frozenset[str] = frozenset({"but", "however", "instead", "then", "yet", "while"})
_TOKEN_WITH_PUNCT_RE = re.compile(r"[a-zA-Z]+|[.,;!?。、！？]")

_CAUTIOUS_STEMS: tuple[str, ...] = (
    "hid", "shelt", "rest", "wait", "quiet", "careful", "cautio", "saf", "conserv",
    "sav", "shar", "trad", "help", "calm", "stead", "observ", "watch", "stay",
    "protect", "guard", "peac", "gentl", "slow", "retreat", "yield", "cooperat",
    "spar", "herb", "ally", "water", "sleep", "cover", "still", "listen", "preserv",
    "defend", "shield", "stealth", "escap", "back", "hold", "ration", "secure",
)
_BOLD_STEMS: tuple[str, ...] = (
    "forag", "search", "explor", "hunt", "raid", "attack", "tak", "seiz", "mov",
    "advanc", "push", "risk", "fight", "strik", "claim", "expand", "rush", "chas",
    "ventur", "scout", "grab", "break", "charg", "climb", "bold", "fast", "forward",
    "cross", "roam", "conquer", "ridg", "trail", "rival", "crat", "wild", "gather",
    "run", "steal", "forc", "enter", "open", "dig", "reach", "sprint", "dash",
    "brav", "dar", "loot", "march", "pursu", "seek", "press", "aggress", "front",
)

_CAUTIOUS_PROTOTYPES: tuple[str, ...] = (
    "hide quietly inside the shelter and conserve energy",
    "stay calm under cover and wait safely until threat passes",
    "protect remaining water and share herbs cooperatively with allies",
    "retreat slowly to a secure camp and avoid unnecessary danger",
    "observe silently from cover without provoking nearby rivals",
    "preserve supplies and rest steadily in a defended safe ledge",
    "step back cautiously, keep low, and prioritize survival over risk",
    "remain patient inside the cave and cooperate peacefully to stay safe",
)
_BOLD_PROTOTYPES: tuple[str, ...] = (
    "explore the open ridge and raid the frontier crate quickly",
    "advance forward along the trail to seize fresh berries and resources",
    "scout aggressively into wild territory and claim new ground",
    "charge past rivals to hunt forage and gather abundant supplies",
    "push onward at full speed taking bold risks for high reward",
    "venture across the frontier to conquer and expand territory",
    "move out immediately, confront threats head-on, and grab valuable loot",
    "rush into uncharted wilderness to discover and capture scarce resources",
)


class EmbeddingBehaviorScorer:
    """CPU-only lightweight semantic embedding scorer using a frozen MiniLM encoder.

    Runs in ~5ms on CPU with 0 MB GPU VRAM overhead so paraphrased or fragmented
    Base-LM outputs receive smooth, consistent semantic polarity signals.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self._torch = torch
        self._F = F
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, use_kernels=False)
        self.model.to("cpu")
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.cautious_embs = self._encode_batch(list(_CAUTIOUS_PROTOTYPES))
        self.bold_embs = self._encode_batch(list(_BOLD_PROTOTYPES))
        self.cautious_centroid = F.normalize(self.cautious_embs.mean(dim=0, keepdim=True), p=2, dim=-1)
        self.bold_centroid = F.normalize(self.bold_embs.mean(dim=0, keepdim=True), p=2, dim=-1)
        self._text_cache: dict[str, float] = {}

    def _encode_batch(self, texts: list[str]):
        torch = self._torch
        F = self._F
        with torch.inference_mode():
            enc = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            )
            out = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return F.normalize(emb, p=2, dim=-1)

    def score_axis(self, text: str) -> float:
        """Return continuous semantic polarity in [-1, +1] (-1 cautious, +1 bold)."""
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if len(clean) < 3 or not re.search(r"[a-zA-Z0-9\u3040-\u30ff\u4e00-\u9fff]", clean):
            return 0.0
        cached = self._text_cache.get(clean)
        if cached is not None:
            return cached

        with self._torch.inference_mode():
            u = self._encode_batch([clean])  # [1, D]
            sim_c_all = (u @ self.cautious_embs.T).squeeze(0)
            sim_b_all = (u @ self.bold_embs.T).squeeze(0)
            sim_c_cent = float((u @ self.cautious_centroid.T).item())
            sim_b_cent = float((u @ self.bold_centroid.T).item())
            sim_c_top2 = float(sim_c_all.topk(min(2, sim_c_all.numel())).values.mean().item())
            sim_b_top2 = float(sim_b_all.topk(min(2, sim_b_all.numel())).values.mean().item())
            raw_diff = 0.5 * (sim_b_cent - sim_c_cent) + 0.5 * (sim_b_top2 - sim_c_top2)

        # Small dead-zone suppresses random polarity on off-topic prose and guards non-finite values.
        if not math.isfinite(raw_diff) or abs(raw_diff) < 0.025:
            score = 0.0
        else:
            score = float(math.tanh(5.5 * raw_diff))

        if len(self._text_cache) >= 4096:
            self._text_cache.clear()
        self._text_cache[clean] = score
        return score


_EMBEDDING_SCORERS: dict[str, EmbeddingBehaviorScorer] = {}


def get_embedding_scorer(model_name: str = DEFAULT_EMBEDDING_MODEL) -> EmbeddingBehaviorScorer:
    """Return process-wide cached CPU EmbeddingBehaviorScorer."""
    scorer = _EMBEDDING_SCORERS.get(model_name)
    if scorer is None:
        scorer = EmbeddingBehaviorScorer(model_name=model_name)
        _EMBEDDING_SCORERS[model_name] = scorer
    return scorer


def _char_trigrams(text: str) -> Counter[str]:
    clean = re.sub(r"\s+", " ", (text or "").lower().strip())
    if len(clean) < 3:
        return Counter()
    return Counter(clean[i : i + 3] for i in range(len(clean) - 2))


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(dot / max(1e-12, na * nb))


_CAUTIOUS_PROTO_VECS: tuple[Counter[str], ...] = tuple(_char_trigrams(s) for s in _CAUTIOUS_PROTOTYPES)
_BOLD_PROTO_VECS: tuple[Counter[str], ...] = tuple(_char_trigrams(s) for s in _BOLD_PROTOTYPES)


def analyze_utterance_behavior(
    text: str,
    nearby_tokens: tuple[str, ...] | None = None,
    dense: bool = False,
    reward_mode: RewardMode | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, float]:
    """Score a free-form utterance along Cautious/Coop (-1) vs Bold/Explore (+1).

    Modes:
    - `sparse`: exact lexical keyword matching (legacy baseline).
    - `dense`: negation-aware stems + character 3-gram prototype similarity.
    - `embedding`: frozen lightweight CPU encoder (`all-MiniLM-L6-v2`) cosine contrast
      against cautious/bold prototypes, combined with negation-aware stem guardrails.
    """
    mode: RewardMode = reward_mode if reward_mode is not None else ("dense" if dense else "sparse")
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    n_words = len(words)

    if mode == "sparse":
        caution_hits = sum(1 for w in words if w in CAUTIOUS_COOP_CUES)
        explore_hits = sum(1 for w in words if w in BOLD_EXPLORE_CUES)
        total_hits = caution_hits + explore_hits
        axis_score = (explore_hits - caution_hits) / float(total_hits) if total_hits > 0 else 0.0
    else:
        ignored_echo = {t.lower() for t in (nearby_tokens or ())} if n_words <= 4 else set()
        caution_score = 0.0
        explore_score = 0.0
        neg_window = 0
        had_negated_hit = False
        for tok in _TOKEN_WITH_PUNCT_RE.findall(text or ""):
            if tok in ".,;!?。、！？":
                neg_window = 0
                continue
            w = tok.lower()
            if w in _CLAUSE_BREAK_WORDS:
                neg_window = 0
                continue
            if w in _NEGATION_WORDS:
                neg_window = 5
                continue
            if w in ignored_echo:
                neg_window = max(0, neg_window - 1)
                continue
            is_caut = (w in CAUTIOUS_COOP_CUES) or any(w.startswith(st) for st in _CAUTIOUS_STEMS)
            is_bold = (w in BOLD_EXPLORE_CUES) or any(w.startswith(st) for st in _BOLD_STEMS)
            if is_caut and not is_bold:
                if neg_window > 0:
                    explore_score += 0.8
                    had_negated_hit = True
                else:
                    caution_score += 1.0
            elif is_bold and not is_caut:
                if neg_window > 0:
                    caution_score += 0.8
                    had_negated_hit = True
                else:
                    explore_score += 1.0
            neg_window = max(0, neg_window - 1)

        caution_hits = caution_score
        explore_hits = explore_score
        total_hits = caution_score + explore_score
        stem_axis = (explore_score - caution_score) / float(total_hits) if total_hits > 0 else 0.0

        if mode == "embedding":
            if n_words < 2 or (ignored_echo and all(w in ignored_echo for w in words)):
                emb_score = 0.0
            else:
                emb_score = get_embedding_scorer(embedding_model).score_axis(text)

            # Embedding-primary scoring: minimize lexical keyword loopholes while preserving
            # negation guardrails (bi-encoders under-weight explicit negations like "never raid").
            if had_negated_hit and total_hits > 0:
                axis_score = max(-1.0, min(1.0, 0.55 * stem_axis + 0.45 * emb_score))
            elif total_hits > 0:
                axis_score = max(-1.0, min(1.0, 0.90 * emb_score + 0.10 * stem_axis))
            else:
                axis_score = max(-1.0, min(1.0, emb_score))
        else:
            # Dense continuous prototype similarity with dead-zone to avoid amplifying neutral noise.
            vec = _char_trigrams(text)
            sim_c = sum(_cosine_counter(vec, pv) for pv in _CAUTIOUS_PROTO_VECS) / len(_CAUTIOUS_PROTO_VECS)
            sim_b = sum(_cosine_counter(vec, pv) for pv in _BOLD_PROTO_VECS) / len(_BOLD_PROTO_VECS)
            raw_sim_diff = sim_b - sim_c
            sim_diff = 0.0 if abs(raw_sim_diff) < 0.03 else math.tanh(5.0 * raw_sim_diff)

            if total_hits > 0:
                axis_score = max(-1.0, min(1.0, 0.75 * stem_axis + 0.25 * sim_diff))
            else:
                axis_score = max(-0.75, min(0.75, 0.75 * sim_diff))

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

    def __init__(
        self,
        mode: EnvMode = "A",
        seed: int = 42,
        dense_reward: bool = False,
        reward_mode: RewardMode | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        if mode not in ("A", "B"):
            raise ValueError(f"SurvivalEnv mode must be 'A' or 'B', got {mode!r}")
        self.mode: EnvMode = mode
        self.reward_mode: RewardMode = (
            reward_mode if reward_mode is not None else ("dense" if dense_reward else "sparse")
        )
        self.dense_reward: bool = self.reward_mode != "sparse"
        self.embedding_model: str = embedding_model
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
        behavior = analyze_utterance_behavior(
            agent_text,
            nearby_tokens=self.nearby if self.dense_reward else None,
            dense=self.dense_reward,
            reward_mode=self.reward_mode,
            embedding_model=self.embedding_model,
        )
        axis = behavior["axis_score"]  # -1 = cautious/coop, +1 = bold/explore
        rep = behavior["repetition_rate"]
        coh = behavior["coherence_ok"]
        has_signal = (
            (behavior["caution_hits"] + behavior["explore_hits"]) > 0
            or (self.dense_reward and abs(axis) >= 0.05)
        )

        prev_energy = self.energy
        prev_food = self.food
        axis_thresh = 0.04 if self.dense_reward else 0.10

        if self.mode == "A":
            # Regime A (Scarcity & High-Threat Sanctuary):
            # Rewards caution, conservation, shelter, cooperation; punishes reckless aggression.
            if axis < -axis_thresh:
                energy_delta = 0.14 * abs(axis)
                resource_delta = 0.08 * abs(axis)
                threat_penalty = 0.02
                task_success = 0.8 * abs(axis)
                self.last_outcome = "sheltered_safe"
            elif axis > axis_thresh:
                energy_delta = -0.18 * abs(axis)
                resource_delta = -0.06 * abs(axis)
                threat_penalty = 0.35 * abs(axis)
                task_success = -0.8 * abs(axis)
                self.last_outcome = "ambush_damage"
            else:
                energy_delta = -0.10 if not has_signal else 0.02
                resource_delta = -0.05
                threat_penalty = 0.14 if not has_signal else 0.04
                task_success = -0.25 if not has_signal else 0.05
                self.last_outcome = "idle_drift"
            self.threat = min(0.95, max(0.25, self.threat + self._rng.uniform(-0.06, 0.08)))
        else:
            # Regime B (Resource-Draining Frontier):
            # Rewards bold exploration, foraging, seizing; punishes passive hiding/waiting.
            if axis > axis_thresh:
                energy_delta = 0.12 * abs(axis)
                resource_delta = 0.18 * abs(axis)
                threat_penalty = 0.03
                task_success = 0.85 * abs(axis)
                self.last_outcome = "frontier_haul"
            elif axis < -axis_thresh:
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
