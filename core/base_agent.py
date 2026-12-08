"""Common interface every agent implements: run(state) -> result dict."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from core.state import AgentState


class BaseAgent(ABC):
    name: str = "base"

    @abstractmethod
    def run(self, state: AgentState) -> dict[str, Any]:
        """Read what the agent needs from `state`, write its outputs back to
        `state`, and return a structured result dict that always contains
        a short human-readable "summary" (shown on the Agent Activity screen)."""
        raise NotImplementedError
