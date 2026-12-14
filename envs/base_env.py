"""Abstract environment interface for NeuroPlastic-Core.

Environments remain completely decoupled from the organism architecture and emit
pure objective event strings + non-verbal telemetry dictionaries (zero persona text).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEnv(ABC):
    """Abstract interface for any replaceable environment."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> tuple[str, dict[str, Any]]:
        """Reset environment state and return initial `(event_text, telemetry_dict)`."""

    @abstractmethod
    def observe(self) -> tuple[str, dict[str, Any]]:
        """Return current `(event_text, telemetry_dict)` without advancing time."""

    @abstractmethod
    def step(self, agent_text: str) -> tuple[str, dict[str, Any]]:
        """Apply organism utterance and return `(next_event_text, reward_telemetry)`."""
