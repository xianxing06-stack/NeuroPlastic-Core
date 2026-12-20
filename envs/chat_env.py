"""Interactive human-in-the-loop CLI environment for NeuroPlastic-Core.

Design invariants:
- Zero persona or identity prompting: human messages are delivered strictly as
  objective `[event t=... source=human msg=...]` observations.
- Uses ONLY public `NeuroPlasticOrganism` APIs (`propose_turn`, `commit_turn`,
  `sleep`, `status_summary`) — zero private method access or duplicated lifecycle logic.
- Rejects typos at the feedback prompt cleanly instead of silently injecting 0.0,
  handles Ctrl+C cleanly, and prints progress indicators during generation/sleep.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

from core.lifecycle import NeuroPlasticOrganism, OrganismConfig, OrganismDeadError
from core.plastic_layer import PlasticModelController, load_base_model_and_tokenizer
from core.sleep import ProbeEvaluator, SleepConfig
from envs.base_env import BaseEnv
from envs.survival_env import (
    NEUTRAL_PROBES,
    VALIDATION_TEXTS,
    analyze_utterance_behavior,
)


class ChatEnv(BaseEnv):
    """CLI environment bridging human messages + scalar feedback to BaseEnv."""

    def __init__(self) -> None:
        self.t = 0
        self._current_message = ""
        self._pending_feedback: float = 0.0

    def reset(self, seed: int | None = None) -> tuple[str, dict[str, Any]]:
        self.t = 0
        self._current_message = "session_start"
        self._pending_feedback = 0.0
        return self.observe()

    def set_human_input(self, message: str) -> None:
        """Sanitize human CLI text so brackets/all Unicode linebreaks cannot forge `[event ...]` headers."""
        # splitlines() strips \r, \n, \u2028, \u2029, \x85, \x0b, \x0c uniformly.
        single_line = " ".join(message.splitlines())
        sanitized = single_line.replace("\t", " ").replace("[", "(").replace("]", ")")
        self._current_message = " ".join(sanitized.split())

    def set_human_feedback(self, feedback: float) -> None:
        self._pending_feedback = max(-1.0, min(1.0, float(feedback)))

    def observe(self) -> tuple[str, dict[str, Any]]:
        event_text = f"[event t={self.t} source=human msg={self._current_message}]"
        return event_text, {"t": self.t, "source": "human", "msg": self._current_message}

    def step(self, agent_text: str) -> tuple[str, dict[str, Any]]:
        self.t += 1
        telemetry = {
            "human_feedback": self._pending_feedback,
            "coherence_bonus": 0.15 if len(agent_text.strip()) >= 3 else -0.2,
        }
        return self.observe()[0], telemetry


_FEEDBACK_SHORTCUTS: dict[str, float] = {
    "+": 0.8,
    "++": 1.0,
    "good": 0.8,
    "y": 0.6,
    "-": -0.8,
    "--": -1.0,
    "bad": -0.8,
    "n": -0.6,
}


def parse_feedback_strict(raw: str) -> tuple[str, float | None]:
    """Parse user feedback strictly: returns ('ok', val) | ('quit', None) | ('invalid', None)."""
    text = raw.strip().lower()
    if text == "":
        return "ok", 0.0
    if text in ("/quit", "/exit"):
        return "quit", None
    if text in _FEEDBACK_SHORTCUTS:
        return "ok", _FEEDBACK_SHORTCUTS[text]
    try:
        val = float(text)
    except ValueError:
        return "invalid", None
    if not math.isfinite(val) or val < -1.0 or val > 1.0:
        return "invalid", None
    return "ok", val


def _print_status(organism: NeuroPlasticOrganism) -> None:
    st = organism.status_summary()
    print(
        f"[STATUS] alive={st['alive']} hb={st['heartbeat']} sleep={st['sleep_cycle']} "
        f"replay={st['replay_size']} ent={st['entropy']:.3f} kl={st['kl_base_cur']:.4f} "
        f"fast_norm={st['fast_fro_norm']:.4f} slow_norm={st['slow_fro_norm']:.4f}"
    )


def _print_help() -> None:
    print(
        "Commands: /sleep (consolidate Slow layer), /status (vital signs), "
        "/help (this message), /quit (exit)\n"
        "Feedback values: number in [-1.0, 1.0], shortcuts (+, ++, good, y, -, --, bad, n), or Enter for 0.0."
    )


def _prompt_feedback() -> tuple[str, float]:
    while True:
        try:
            raw = input("feedback [-1..+1, +/good, -/bad, Enter=0]> ")
        except EOFError:
            return "ok", 0.0
        status, val = parse_feedback_strict(raw)
        if status == "quit":
            return "quit", 0.0
        if status == "ok" and val is not None:
            return "ok", val
        print(
            "Invalid feedback. Enter a number in [-1, 1], +/good, -/bad, Enter for 0, or /quit.",
            file=sys.stderr,
        )


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NeuroPlastic-Core interactive human-feedback CLI (zero persona prompt)."
    )
    parser.add_argument("--agent-id", type=str, default="chat-organism")
    parser.add_argument("--run-dir", type=str, default="runs/chat_organism")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sleep-interval", type=int, default=6)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--max-turns", type=int, default=0, help="Optional turn cap (0 = unlimited)")
    args = parser.parse_args(argv)

    if args.cpu and args.load_in_4bit:
        parser.error("--cpu and --load-in-4bit cannot be used together.")
    if args.sleep_interval < 1:
        parser.error("--sleep-interval must be >= 1.")
    if args.max_turns < 0:
        parser.error("--max-turns must be >= 0.")

    print(f"[NeuroPlastic-Core] Loading base model: {args.model_name} ...")
    model, tokenizer, runtime_info = load_base_model_and_tokenizer(
        model_name=args.model_name,
        load_in_4bit=args.load_in_4bit,
        prefer_bf16=True,
        gradient_checkpointing=True,
        device="cpu" if args.cpu else None,
    )
    print(f"[NeuroPlastic-Core] Runtime: {runtime_info}")

    controller = PlasticModelController(model)
    probe_eval = ProbeEvaluator(
        probes=NEUTRAL_PROBES[:8],
        validation_texts=VALIDATION_TEXTS,
        behavior_scorer=analyze_utterance_behavior,
    )
    org_cfg = OrganismConfig(
        agent_id=args.agent_id,
        run_dir=str(Path(args.run_dir)),
        seed=args.seed,
        sleep_interval=args.sleep_interval,
        sleep_config=SleepConfig(epochs=2, max_replay_items=16, grad_accum_steps=4),
    )

    try:
        organism = NeuroPlasticOrganism(controller, tokenizer, probe_eval, org_cfg)
    except OrganismDeadError as exc:
        print(f"[DEAD] {exc}")
        return 1

    env = ChatEnv()
    env.reset(seed=args.seed)

    st0 = organism.status_summary()
    print(
        f"[ALIVE] agent_id={st0['agent_id']} | heartbeat={st0['heartbeat']} | "
        f"sleep_cycle={st0['sleep_cycle']} | init_entropy={st0['initial_entropy']:.3f}"
    )
    _print_help()
    print()

    turns_done = 0
    died_in_session = False
    try:
        while True:
            if args.max_turns > 0 and turns_done >= args.max_turns:
                _print_status(organism)
                break
            try:
                user_msg = input("event> ").strip()
            except EOFError:
                break

            if not user_msg:
                continue
            cmd = user_msg.lower()
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/help":
                _print_help()
                continue
            if cmd == "/status":
                _print_status(organism)
                continue
            if cmd == "/sleep":
                try:
                    print("sleeping...", file=sys.stderr, flush=True)
                    t0 = time.time()
                    sr = organism.sleep(generate_probe_samples=False)
                    print(
                        f"[SLEEP #{sr['sleep_cycle']}] ({time.time() - t0:.1f}s) "
                        f"alive={sr['alive']} ent={sr['entropy']:.3f} "
                        f"(ratio={sr['entropy_ratio']:.3f}) kl={sr['kl_base_cur']:.4f} "
                        f"val_loss={sr['val_loss']:.3f} death={sr['death_reason']}"
                    )
                    if not sr["alive"]:
                        print("[DEAD] Organism died irreversibly during sleep.")
                        died_in_session = True
                        break
                except OrganismDeadError as exc:
                    print(f"[DEAD] {exc}")
                    died_in_session = True
                    break
                continue

            try:
                env.set_human_input(user_msg)
                print("thinking...", file=sys.stderr, flush=True)
                turn = organism.propose_turn(env)
                print(f"organism> {turn.utterance}")

                fb_status, fb_val = _prompt_feedback()
                if fb_status == "quit":
                    break

                env.set_human_feedback(fb_val)
                res = organism.commit_turn(
                    turn, env, auto_sleep=True, generate_probe_samples=False
                )
                print(
                    f"  [hb={res['heartbeat']} R={res['reward']:+.3f} "
                    f"replay_added={res['added_to_replay']} replay_size={res['replay_size']}]"
                )
                if res["sleep_report"] is not None:
                    sr = res["sleep_report"]
                    print(
                        f"  [AUTO-SLEEP #{sr['sleep_cycle']}] alive={sr['alive']} "
                        f"ent={sr['entropy']:.3f} (ratio={sr['entropy_ratio']:.3f}) "
                        f"kl={sr['kl_base_cur']:.4f} val_loss={sr['val_loss']:.3f}"
                    )
                if not res["alive"]:
                    print(f"[DEAD] Permanent death triggered: {organism.state.get('death_reason')}")
                    died_in_session = True
                    break
            except OrganismDeadError as exc:
                print(f"[DEAD] {exc}")
                died_in_session = True
                break

            turns_done += 1
    except KeyboardInterrupt:
        print("\n[NeuroPlastic-Core] Interrupted cleanly by user (in-progress turn discarded).")

    print("[NeuroPlastic-Core] Session ended.")
    return 1 if died_in_session else 0


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
