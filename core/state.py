"""Shared state passed between all agents.

NOTE FOR THE TEAM: this is the shared contract. Member 1 (Supervisor) owns it.
Change it only after the team agrees, because every agent reads from it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    page: int | None
    text: str
    score: float = 0.0


@dataclass
class AgentState:
    session_id: str
    question: str
    history: list[dict] = field(default_factory=list)  # [{"role": "user"|"assistant", "content": str}]

    # Router output
    route: str | None = None                 # "general" | "knowledge" | "clarify"
    route_summary: str | None = None
    clarification_question: str | None = None

    # Planner / Rewriter
    subquestions: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    past_queries: set[str] = field(default_factory=set)

    # Retrieval
    candidates: list[Chunk] = field(default_factory=list)
    evidence: list[Chunk] = field(default_factory=list)

    # Grading / generation / verification
    grade: dict | None = None
    answer: str | None = None
    verification: dict | None = None

    # Bookkeeping
    retries: dict[str, int] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
