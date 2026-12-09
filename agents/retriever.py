"""Retriever Agent (Agent 5 in the PDF spec).

Wraps the `knowledge_base` indexing/search pipeline and integrates it 
with the shared `AgentState`.
"""
from __future__ import annotations

import time
from typing import Any

from core.base_agent import BaseAgent
from knowledge_base.knowledge_base import KnowledgeBase

class RetrieverAgent(BaseAgent):
    name = "Retriever"
    description = "Executes semantic and keyword searches over the knowledge base."

    def __init__(self, kb: KnowledgeBase, top_k: int = 5, mode: str = "hybrid"):
        self.kb = kb
        self.top_k = top_k
        self.mode = mode
        self.max_rounds = 3

    def run(self, state: Any) -> dict:
        start = time.perf_counter()
        
        # 1. Check retry limits
        round_no = int(getattr(state, "retrieval_round", 0) or 0)
        if round_no >= self.max_rounds:
            return {"ok": False, "summary": "Retrieval round limit reached", "error": "max_rounds"}

        # 2. Gather queries (prefer rewritten/subquestions, fallback to original)
        queries = self._collect_queries(state)
        if not queries:
            return {"ok": False, "summary": "No query available", "error": "no_query"}

        # 3. Filter out queries we already tried
        past = getattr(state, "past_queries", [])
        past_set = {self._norm(q) for q in past}
        new_queries = [q for q in queries if self._norm(q) not in past_set]
        
        if not new_queries:
            return {"ok": False, "summary": "All candidate queries already tried", "error": "no_new_query"}

        # 4. Execute your existing KnowledgeBase search
        try:
            results = self.kb.search_many(new_queries, top_k=self.top_k, mode=self.mode)
        except Exception as e:
            return {"ok": False, "summary": f"Search failed: {e}", "error": str(e)}

        # 5. Deduplicate and merge results
        merged = {}
        degraded = False
        for res in results:
            degraded = degraded or res.degraded
            for hit in res.hits:
                if hit.chunk.chunk_id not in merged or hit.chunk.score > merged[hit.chunk.chunk_id].chunk.score:
                    merged[hit.chunk.chunk_id] = hit

        # Sort by score and take top_k
        top_hits = sorted(merged.values(), key=lambda h: -h.chunk.score)[:self.top_k]

        # 6. Update shared state
        if hasattr(state, "past_queries") and hasattr(state.past_queries, "extend"):
            state.past_queries.extend(new_queries)
        if hasattr(state, "evidence") and hasattr(state.evidence, "extend"):
            state.evidence.extend(h.chunk for h in top_hits)
        if hasattr(state, "retrieval_round"):
            state.retrieval_round = round_no + 1
            
        # 7. Log event for GUI (Screen 4)
        ms = (time.perf_counter() - start) * 1000.0
        summary = f"Found {len(top_hits)} unique chunks in round {round_no + 1}"
        if hasattr(state, "events") and hasattr(state.events, "append"):
            state.events.append({
                "agent": self.name, "duration_ms": ms, 
                "summary": summary, "queries": new_queries
            })

        # 8. Return structured dict
        return {
            "ok": bool(top_hits),
            "summary": summary,
            "chunks": [h.to_dict(include_text=True) for h in top_hits],
            "degraded": degraded,
            "duration_ms": ms
        }

    @staticmethod
    def _norm(q: str) -> str:
        return " ".join(str(q).split()).casefold()

    def _collect_queries(self, state: Any) -> list[str]:
        for attr in ("rewritten_queries", "subquestions", "current_queries"):
            val = getattr(state, attr, None)
            if val:
                return [str(q).strip() for q in val if str(q).strip()]
        q = getattr(state, "question", None) or getattr(state, "user_question", None)
        return [q.strip()] if isinstance(q, str) and q.strip() else []