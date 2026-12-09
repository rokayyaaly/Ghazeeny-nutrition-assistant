"""Planner agent (Member 3).

Responsibility
    Decide whether a knowledge-base question is simple or complex. For a
    complex question, break it into self-contained, independently searchable
    subquestions and produce an ordered retrieval plan.

Input  (read from AgentState)
    state.question  - the user's latest message
    state.history   - previous turns [{"role", "content"}], for follow-ups
    state.route     - Router's decision; only "knowledge" (or None) is planned

Output (written to AgentState and returned as a dict)
    state.subquestions  generated subquestions; [] for a simple question
    state.queries       ordered retrieval queries; one per subquestion, or the
                        original/resolved question for a simple question
    return dict:
        complexity      "simple" | "complex" (None only when skipped)
        subquestions    list of generated subquestions
        retrieval_plan  ordered [{"step", "query", "purpose"}, ...]
        summary         one short sentence explaining the decision
        method          "rule" | "llm" | "fallback" | "skipped"
        llm_calls       number of LLM calls used (efficiency metric)
        skipped         True when no planning was performed
        degraded        True when the LLM plan failed and one original-question
                        query was used instead; complexity is then not a
                        reliable quality signal
        queries         retrieval queries for this turn; [] when skipped

How it decides
    1. Route guard: general/clarify requests are not knowledge questions.
    2. Empty or non-text input is handled safely without an LLM call.
    3. Conservative rules classify clearly simple questions without an LLM.
    4. Otherwise ask Gemini for a JSON plan. If the parsed JSON is structurally
       invalid, retry once with an explanation. Malformed JSON and API/network
       errors are not retried here; they fall back immediately. GeminiLLM has
       its own network retry logic.
    5. If the LLM is unavailable or still invalid, fall back to the original
       question as one retrieval target. State is written only after the
       result has been validated, so a bad response cannot corrupt AgentState.

Integration requirements (owned by downstream agents, not implemented here)
    - Routing: the Router does not emit a complexity label. The Supervisor
      MUST call the Planner for every "knowledge" route; otherwise the
      Planner's simple/complex classification is never applied.
    - Degraded results: the Supervisor MUST inspect the returned "degraded"
      field before trusting complexity or the plan. degraded=True means the
      result is a single original-question fallback, not a normal simple plan.
    - Skipped results: when the returned dict has skipped=True, the Supervisor
      MUST stop processing the current turn. It MUST NOT consume stale
      state.subquestions or state.queries from an earlier turn. The returned
      "queries" value is authoritative and is [] for skipped results.
    - Simple results: state.subquestions is [] by design. Consumers such as
      the Grader and Rewriter must treat that as "use state.queries (or
      state.question)" rather than as missing coverage. This contract has not
      been confirmed with those agents yet.
    - Execution order: the Planner is a single planning step per user turn.
      Call run() once, before the Rewriter. Re-running it overwrites
      state.subquestions and state.queries and may discard Rewriter
      improvements. The supported retry path is Grader -> Rewriter/Retriever,
      not Planner re-execution.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from core.base_agent import BaseAgent
from core.state import AgentState

COMPLEXITIES = ("simple", "complex")

_SIMPLE_MAX_WORDS = 20
_SHORT_QUESTION_WORDS = 3
_MAX_SUBQUESTIONS = 6
_MAX_SUBQUESTION_CHARS = 400
_MAX_QUERY_CHARS = 400
_MAX_PURPOSE_CHARS = 240

# Cues that a question may have more than one information need. Any of these
# sends the question to the LLM instead of the conservative simple shortcut.
_COMPLEX_CUES_RE = re.compile(
    r"\b(compare[sd]?|comparing|comparison[s]?|contrast(?:s|ed|ing)?|"
    r"versus|vs\.?|difference[s]?|differ(?:s|ed|ing)?|different\s+from|"
    r"differentiat(?:e|es|ed|ing)|distinction[s]?|"
    r"rather\s+than|instead\s+of|"
    r"distinguish(?:es|ed|ing)?|similarit(?:y|ies)|relationship[s]?|"
    r"related\s+to|better\s+than|worse\s+than|healthier\s+than|"
    r"relative\s+to|as\s+opposed\s+to|in\s+contrast\s+to|"
    r"advantages?\s+and\s+disadvantages?|pros?\s+and\s+cons?|"
    r"explain|discuss|analy[sz]e|evaluate|both|respectively)\b",
    re.IGNORECASE,
)
_COMPARISON_PREP_RE = re.compile(
    r"\b(?:benefits?|advantages?)\s+of\b[^.!?]{0,100}"
    r"\b(?:over|compared\s+to|versus|vs\.?)\b",
    re.IGNORECASE,
)
_CONJUNCTION_RE = re.compile(r"\b(and|or|as\s+well\s+as|also|plus)\b", re.IGNORECASE)
_SEPARATOR_RE = re.compile(r"[&/+]")
_LIST_RE = re.compile(
    r"(^\s*(?:\d+[.)]|[-*•])\s+|\n\s*[-*•]\s+|;)", re.MULTILINE)
_MULTI_SENTENCE_RE = re.compile(r"[.!?;]\s+\S")

# Short follow-ups such as "what about brown rice?" are simple in shape but
# need history to become self-contained, so they must go to the LLM.
_REFERENCE_RE = re.compile(
    r"\b(it|this|that|these|those|they|them|its|their|the\s+same|same|above|"
    r"previous|one|ones|what\s+about|how\s+about|what\s+if|why\s+not|"
    r"how\s+so|what\s+else|anything\s+else)\b",
    re.IGNORECASE,
)
_VAGUE_COMPARATIVE_RE = re.compile(
    r"\b(better|best|worse|worst|healthier|healthiest|prefer|preferred|"
    r"preferable)\b",
    re.IGNORECASE,
)
_GENERIC_FOLLOWUP_RE = re.compile(
    r"^\s*(?:"
    r"what\s+(?:are|is)\s+the\s+"
    r"(?:benefits?|sources?|risks?|side\s+effects?|details?|functions?|"
    r"effects?|options?|alternatives?)"
    r"|tell\s+me\s+more(?:\s+about(?:\s+the)?\s+"
    r"(?:benefits?|sources?|risks?|side\s+effects?|details?|functions?|"
    r"effects?|options?|alternatives?))?"
    r")\s*[?.!]?\s*$",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[A-Za-z0-9\u0600-\u07BF][A-Za-z0-9\u0600-\u07BF'-]*")
_TRIM_CHARS = "?.! \u061f"


def _has_text(value: str) -> bool:
    """True when the value contains at least one letter or digit."""
    return any(ch.isalnum() for ch in value)


def _history_has_content(history: list[dict] | None) -> bool:
    """True when history contains at least one non-empty turn."""
    if not history:
        return False
    return any(
        isinstance(turn, dict) and str(turn.get("content", "")).strip()
        for turn in history
    )

SYSTEM_PROMPT = """You are the Planner in an agentic retrieval-augmented question answering system.
Your job is to decide whether a knowledge-base question is "simple" or "complex"
and, for complex questions, to break it into smaller independently searchable
subquestions and an ordered retrieval plan.

You never answer the user's question. You never invent facts, evidence, citations,
document names, or missing context.

Definitions:
- "simple": one focused information need that a single search can satisfy, even
  if the answer is detailed. Examples: "What is vitamin C?", "What are the
  sources of protein?", "How many calories are in an egg?"
- "complex": two or more distinct information needs, a comparison, a causal
  explanation spanning several nutrients/foods/processes, or any question whose
  parts need separate evidence. Examples: "Compare animal and plant protein
  sources in terms of nutritional value", "Explain how carbohydrates, proteins
  and fats contribute to energy production", "Compare vitamin D and calcium in
  terms of their roles in bone health".

Rules:
- Read the conversation history only to understand the latest question. Resolve
  a follow-up reference (for example "What about brown rice?") into a
  self-contained question when the history supports it. Do not invent context
  that is not present.
- If the latest question is an incomplete fragment and the history does not
  contain the missing context, do not guess: keep the original wording as the
  retrieval query.
- For a simple question: return an empty subquestions list and exactly one
  retrieval step whose query is the original question, or its resolved
  self-contained form for a follow-up.
- For a complex question: return 2-6 self-contained subquestions. They must be
  clear, independently searchable, non-overlapping and non-duplicate, and
  together cover every meaningful part of the original question. Preserve the
  user's intent.
- The retrieval plan must have exactly one step per subquestion, in the same
  order. Each step has a short search query and a short purpose.
- Keep every subquestion and retrieval query under 400 characters and every
  purpose under 240 characters.
- Do not include answers, facts, explanations or citations.
- Return ONLY a valid JSON object with this shape:
{
  "complexity": "simple" | "complex",
  "subquestions": ["...", "..."],
  "retrieval_plan": [
    {"step": 1, "query": "...", "purpose": "..."},
    {"step": 2, "query": "...", "purpose": "..."}
  ],
  "summary": "one short sentence explaining the planning decision"
}"""


class LLMClient(Protocol):
    def generate_json(self, prompt: str, system: str | None = None) -> dict[str, Any]: ...


@dataclass
class RetrievalStep:
    step: int
    query: str
    purpose: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlannerResult:
    complexity: str | None
    subquestions: list[str]
    retrieval_plan: list[RetrievalStep]
    summary: str
    method: str = "llm"
    llm_calls: int = 0
    skipped: bool = False
    degraded: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["queries"] = [step.query for step in self.retrieval_plan]
        return data


class PlannerValidationError(ValueError):
    pass


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _dedupe(items: list[str]) -> list[str]:
    """Remove case-insensitive duplicates while preserving the first spelling."""
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        key = item.casefold().rstrip(_TRIM_CHARS)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _normalise_subquestions(raw: Any) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise PlannerValidationError("subquestions must be a list of strings")

    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise PlannerValidationError("subquestions must contain only strings")
        text = _clean_text(item)
        if len(text) > _MAX_SUBQUESTION_CHARS:
            raise PlannerValidationError(
                f"subquestion exceeds {_MAX_SUBQUESTION_CHARS} characters")
        if text:
            cleaned.append(text)
    return _dedupe(cleaned)


def _normalise_plan(raw: Any, default_purpose: str) -> list[RetrievalStep]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise PlannerValidationError("retrieval_plan must be a list")

    steps: list[RetrievalStep] = []
    for index, item in enumerate(raw, start=1):
        if isinstance(item, str):
            query = _clean_text(item)
            purpose = default_purpose
        elif isinstance(item, dict):
            query = _clean_text(item.get("query"))
            purpose = _clean_text(item.get("purpose")) or default_purpose
        else:
            raise PlannerValidationError(
                "each retrieval step must be a string or an object with a query")

        if not query:
            raise PlannerValidationError(f"retrieval step {index} has an empty query")
        if len(query) > _MAX_QUERY_CHARS:
            raise PlannerValidationError(
                f"retrieval step {index} query exceeds {_MAX_QUERY_CHARS} characters")
        purpose = purpose[:_MAX_PURPOSE_CHARS].strip()
        if not purpose:
            purpose = default_purpose[:_MAX_PURPOSE_CHARS]
        steps.append(RetrievalStep(step=index, query=query, purpose=purpose))
    return steps


def _has_duplicate_queries(steps: list[RetrievalStep]) -> bool:
    seen: set[str] = set()
    for step in steps:
        key = step.query.casefold().rstrip(_TRIM_CHARS)
        if key in seen:
            return True
        seen.add(key)
    return False


def validate_planner_output(data: Any) -> PlannerResult:
    """Validate and normalise the LLM's JSON. Raises PlannerValidationError."""
    if not isinstance(data, dict):
        raise PlannerValidationError("output is not a JSON object")

    raw_complexity = data.get("complexity")
    if not isinstance(raw_complexity, str):
        raise PlannerValidationError(
            f"complexity must be one of {COMPLEXITIES}, got {raw_complexity!r}")
    complexity = raw_complexity.strip().lower()
    if complexity not in COMPLEXITIES:
        raise PlannerValidationError(
            f"complexity must be one of {COMPLEXITIES}, got {raw_complexity!r}")

    subquestions = _normalise_subquestions(data.get("subquestions"))

    if complexity == "simple":
        default_purpose = "Answer the single information need directly."
        if subquestions:
            raise PlannerValidationError("a simple question must not have subquestions")
    else:
        default_purpose = "Retrieve evidence for this subquestion."
        if len(subquestions) < 2:
            raise PlannerValidationError(
                "a complex question needs at least two distinct subquestions")
        if len(subquestions) > _MAX_SUBQUESTIONS:
            raise PlannerValidationError(
                f"a complex question may have at most {_MAX_SUBQUESTIONS} "
                "subquestions")

    steps = _normalise_plan(data.get("retrieval_plan"), default_purpose)
    if not steps:
        raise PlannerValidationError("retrieval_plan is missing or empty")

    if complexity == "simple":
        if len(steps) != 1:
            raise PlannerValidationError(
                "a simple question must have exactly one retrieval step")
    elif len(steps) != len(subquestions):
        raise PlannerValidationError(
            f"retrieval_plan has {len(steps)} step(s) but there are "
            f"{len(subquestions)} subquestion(s)")

    if _has_duplicate_queries(steps):
        raise PlannerValidationError("retrieval_plan contains duplicate queries")

    summary = _clean_text(data.get("summary"))[:240]
    if not summary:
        if complexity == "simple":
            summary = "Simple question: one focused information need; no decomposition needed."
        else:
            summary = f"Complex question: planned {len(steps)} independent retrieval steps."

    return PlannerResult(
        complexity=complexity,
        subquestions=subquestions,
        retrieval_plan=steps,
        summary=summary,
        method="llm",
    )


class PlannerAgent(BaseAgent):
    name = "planner"

    def __init__(self, llm: LLMClient | None = None, history_turns: int = 6,
                 max_llm_attempts: int = 2):
        """
        llm              object with generate_json(prompt, system); defaults to GeminiLLM.
                         If Gemini cannot be created (no key / no SDK), the planner
                         still works using rules and a safe fallback.
        history_turns    number of recent turns sent to the model for follow-ups.
        max_llm_attempts maximum LLM calls, including one retry when the parsed
                         JSON fails structural validation. Malformed JSON and
                         API/network errors fall back immediately.
        """
        self.llm_error: str | None = None
        if llm is None:
            try:
                from core.llm import GeminiLLM
                llm = GeminiLLM()
            except Exception as e:  # missing key / SDK: degrade gracefully
                self.llm_error = str(e)
                llm = None
        self.llm = llm
        self.history_turns = max(0, history_turns)
        self.max_llm_attempts = max(1, max_llm_attempts)

    # ------------------------------------------------------------------ public

    def run(self, state: AgentState) -> dict[str, Any]:
        """Run the Planner for exactly one turn.

        The Planner is a one-shot planning step. Calling it again overwrites
        ``state.subquestions`` and ``state.queries`` and may discard Query
        Rewriter improvements. When the result has ``skipped=True``, the
        Supervisor must stop the turn and must not consume stale planning
        state; the returned ``queries`` value is [] in that case.
        """
        result = self.plan(state.question, state.history, state.route)
        if not result.skipped:
            # Write only the Planner's own outputs, and only after validation.
            state.subquestions = list(result.subquestions)
            state.queries = [step.query for step in result.retrieval_plan]
        return result.to_dict()

    def plan(self, question: str, history: list[dict] | None = None,
             route: str | None = "knowledge") -> PlannerResult:
        history = history or []
        raw = question or ""
        q = " ".join(raw.split())

        route_key = str(route).strip().lower() if route is not None else ""
        if route_key in ("general", "clarify"):
            return PlannerResult(
                complexity=None,
                subquestions=[],
                retrieval_plan=[],
                summary=f"Planner skipped: route is '{route_key}'.",
                method="skipped",
                skipped=True,
            )

        if not q or not _has_text(q):
            return PlannerResult(
                complexity=None,
                subquestions=[],
                retrieval_plan=[],
                summary="Planner skipped: the question is empty or has no text.",
                method="skipped",
                skipped=True,
            )

        ruled = self._apply_simple_rule(q, raw, history)
        if ruled is not None:
            return ruled

        calls = 0
        failure_note = ""

        if self.llm is not None:
            prompt = self._build_prompt(q, history)
            error_note = ""
            for _ in range(self.max_llm_attempts):
                calls += 1
                try:
                    data = self.llm.generate_json(prompt + error_note, system=SYSTEM_PROMPT)
                    result = validate_planner_output(data)
                    result.llm_calls = calls
                    return result
                except PlannerValidationError as e:
                    failure_note = f"invalid LLM output ({e})"
                    error_note = (
                        f"\n\nYour previous answer was invalid ({e}). "
                        "Return only the JSON object described, with exactly one "
                        "retrieval step per subquestion.")
                except Exception as e:  # network/API failure: GeminiLLM already retries
                    self.llm_error = str(e)
                    failure_note = f"LLM unavailable ({e})"
                    break
        else:
            failure_note = (f"LLM unavailable ({self.llm_error})"
                            if self.llm_error else "LLM unavailable")

        return self._fallback(q, calls, failure_note)

    # ----------------------------------------------------------------- helpers

    def _apply_simple_rule(self, question: str, original: str | None = None,
                           history: list[dict] | None = None) -> PlannerResult | None:
        detection_text = original if original is not None else question
        if not self._is_clearly_simple(detection_text, history):
            return None
        return PlannerResult(
            complexity="simple",
            subquestions=[],
            retrieval_plan=[RetrievalStep(
                step=1,
                query=question,
                purpose="Answer the single information need directly.",
            )],
            summary="Simple question: one focused information need; no decomposition needed.",
            method="rule",
        )

    def _is_clearly_simple(self, question: str,
                           history: list[dict] | None = None) -> bool:
        """Conservative shortcut: only questions that cannot be multi-part."""
        # The cue patterns are English-only. For other scripts the rules cannot
        # judge complexity reliably, so let the LLM decide.
        if any(ord(ch) > 127 for ch in question if ch.isalpha()):
            return False
        # Run complexity detection on the original text so newlines and bullets
        # are not lost to whitespace normalisation.
        if len([line for line in question.splitlines() if line.strip()]) > 1:
            return False
        words = _WORD_RE.findall(question)
        if len(words) > _SIMPLE_MAX_WORDS:
            return False
        if len(words) <= _SHORT_QUESTION_WORDS:
            return False
        if _GENERIC_FOLLOWUP_RE.match(question) and _history_has_content(history):
            # A generic "what are the benefits?" depends on the prior topic.
            return False
        if question.count("?") > 1:
            return False
        if _COMPLEX_CUES_RE.search(question) or _COMPARISON_PREP_RE.search(question):
            return False
        if _CONJUNCTION_RE.search(question) or _SEPARATOR_RE.search(question):
            return False
        if "," in question or _LIST_RE.search(question):
            return False
        if _MULTI_SENTENCE_RE.search(question):
            return False
        if _REFERENCE_RE.search(question):
            # Elliptical or deictic questions need the LLM/history to resolve.
            return False
        if _VAGUE_COMPARATIVE_RE.search(question):
            # "Which option is better?" needs the LLM to identify the options.
            return False
        return True

    def _build_prompt(self, question: str, history: list[dict]) -> str:
        recent = history[-self.history_turns:] if self.history_turns else []
        lines: list[str] = []
        for turn in recent:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role", "user"))
            content = " ".join(str(turn.get("content", "")).split())[:400]
            if content:
                lines.append(f"{role}: {content}")
        hist = "\n".join(lines) if lines else "(no previous messages)"

        return (f"Conversation history (oldest first):\n{hist}\n\n"
                f"Latest user question: {question}")

    def _fallback(self, question: str, calls: int, note: str) -> PlannerResult:
        """Safe degradation: one search for the original question, no invention."""
        summary = "Fallback: using the original question as a single retrieval target"
        if note:
            summary += f" ({note[:120]})"
        summary += "."

        return PlannerResult(
            complexity="simple",
            subquestions=[],
            retrieval_plan=[RetrievalStep(
                step=1,
                query=question,
                purpose="Search the original question without an LLM decomposition.",
            )],
            summary=summary,
            method="fallback",
            llm_calls=calls,
            degraded=True,
        )
