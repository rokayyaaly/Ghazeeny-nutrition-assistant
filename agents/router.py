"""Router agent (Member 2).

Responsibility
    Classify each user request as one of:
      - "knowledge": should be answered from the knowledge-base documents
      - "general":   greeting / chit-chat / general knowledge outside the KB
      - "clarify":   too vague or ambiguous to act on; ask the user first
    and return the route plus a short decision summary.

Input  (read from AgentState)
    state.question  - the user's latest message
    state.history   - previous turns [{"role", "content"}], for follow-ups

Output (written to AgentState and returned as a dict)
    route                   "general" | "knowledge" | "clarify"
    summary                 one-sentence reason (shown on the Agent Activity screen)
    clarification_question  question to show the user (only when route == "clarify")
    confidence              0.0 - 1.0
    method                  "rule" | "llm" | "fallback"  (how the decision was made)
    llm_calls               number of LLM calls used (for the efficiency metric)

How it decides
    1. Cheap rules first (empty input, pure greetings, dangling "it/that" with
       no history) - no LLM call needed.
    2. Otherwise ask Gemini for a JSON decision and validate it.
       Invalid JSON -> one retry that tells the model what was wrong.
    3. If the LLM is unavailable or still invalid, use a keyword-overlap
       fallback that never crashes, so the pipeline keeps running.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from core.base_agent import BaseAgent
from core.state import AgentState

ROUTES = ("general", "knowledge", "clarify")

# Synonyms the model sometimes uses instead of the exact labels.
_ROUTE_ALIASES = {
    "general": "general", "general_knowledge": "general", "chitchat": "general",
    "chit-chat": "general", "small_talk": "general",
    "knowledge": "knowledge", "knowledge-based": "knowledge", "knowledge_based": "knowledge",
    "kb": "knowledge", "retrieval": "knowledge", "document": "knowledge", "documents": "knowledge",
    "clarify": "clarify", "clarification": "clarify", "needs_clarification": "clarify",
    "requires_clarification": "clarify", "ambiguous": "clarify",
}

_GREETING_RE = re.compile(
    r"^\s*(hi+|hello+|hey+|hiya|yo|good\s+(morning|afternoon|evening)|"
    r"thanks?|thank\s+you( so much| very much)?|thx|ty|ok(ay)?|cool|great|"
    r"bye|goodbye|see\s+you|who\s+are\s+you|what\s+can\s+you\s+do|how\s+are\s+you)"
    r"[\s!.?,:)]*(there|again|bot|assistant)?[\s!.?,:)]*$",
    re.IGNORECASE,
)

_REFERENCE_WORDS = {"it", "this", "that", "they", "them", "those", "these", "he", "she",
                    "its", "their", "his", "her", "one", "ones", "same", "above", "previous"}

# Judgement words that carry no topic on their own ("is it good?", "is that healthy?").
_VAGUE_WORDS = {"good", "bad", "healthy", "unhealthy", "better", "worse", "best", "worst",
                "ok", "okay", "fine", "safe", "true", "right", "wrong", "enough", "important",
                "useful", "harmful", "really", "much", "many", "work", "works"}

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "by",
    "with", "about", "from", "as", "is", "are", "was", "were", "be", "been", "do", "does",
    "did", "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "tell", "me",
    "explain", "more", "please", "i", "you", "we", "my", "your", "our", "so", "then",
    "also", "again", "there", "here", "any", "some", "all", "not", "no", "yes", "than",
    "describe", "give", "show", "say", "said", "mean", "means", "meant", "know", "want",
}

SYSTEM_PROMPT = """You are the Router in a retrieval-augmented question answering system.
Classify the user's latest message into exactly one route:

- "knowledge": the message asks for information that could be found in the knowledge base
  described below, including follow-up questions that continue an earlier knowledge-base topic.
  A question about a topic inside the knowledge base's domain is "knowledge" even if the
  answer is common knowledge (e.g. "what is vitamin C?" for a nutrition book), because the
  answer must come from the documents with citations.
  If you are unsure between "general" and "knowledge", choose "knowledge"
  (a later step will check whether the documents really contain the answer).
- "general": greetings, thanks, small talk, questions about the assistant itself, or
  general-knowledge questions clearly unrelated to the knowledge base's domain.
- "clarify": the request cannot be acted on even after reading the conversation history,
  e.g. it refers to "it"/"that" with nothing to refer to, it is so broad that no single
  search makes sense, or it has several plausible meanings that would give different answers.
  Do not over-use "clarify": if a reasonable interpretation exists, pick it.

Return ONLY a JSON object with these keys:
{"route": "knowledge" | "general" | "clarify",
 "confidence": number between 0 and 1,
 "summary": "one short sentence explaining the decision (max 25 words)",
 "clarification_question": "a question to ask the user if route is clarify, otherwise null"}"""


class LLMClient(Protocol):
    def generate_json(self, prompt: str, system: str | None = None) -> dict[str, Any]: ...


@dataclass
class RouterResult:
    route: str
    summary: str
    clarification_question: str | None = None
    confidence: float = 0.5
    method: str = "llm"
    llm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RouterValidationError(ValueError):
    pass


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def validate_router_output(data: Any) -> RouterResult:
    """Validate and normalise the LLM's JSON. Raises RouterValidationError."""
    if not isinstance(data, dict):
        raise RouterValidationError("output is not a JSON object")

    raw_route = str(data.get("route", "")).strip().lower().replace(" ", "_")
    route = _ROUTE_ALIASES.get(raw_route)
    if route is None:
        raise RouterValidationError(f"route must be one of {ROUTES}, got {data.get('route')!r}")

    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = min(max(confidence, 0.0), 1.0)

    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = f"Classified as {route}."
    summary = " ".join(summary.split())[:240]

    cq = data.get("clarification_question")
    cq = cq.strip() if isinstance(cq, str) and cq.strip() and cq.strip().lower() != "null" else None
    if route == "clarify" and not cq:
        cq = "Could you give a bit more detail about what you are asking?"
    if route != "clarify":
        cq = None

    return RouterResult(route=route, summary=summary, clarification_question=cq,
                        confidence=confidence, method="llm")


class RouterAgent(BaseAgent):
    name = "router"

    def __init__(self, llm: LLMClient | None = None, kb_description: str = "",
                 doc_names: list[str] | None = None, keywords: list[str] | None = None,
                 history_turns: int = 6, max_llm_attempts: int = 2):
        """
        llm             object with generate_json(prompt, system); defaults to GeminiLLM.
                        If Gemini cannot be created (no key / no SDK), the router still
                        works using its rules and keyword fallback.
        kb_description  one or two sentences about the knowledge base's domain,
                        e.g. "A nutrition textbook covering macronutrients, vitamins...".
        doc_names       titles of the indexed documents (helps the decision).
        keywords        main topic words of the domain (e.g. "protein", "vitamin");
                        shown to the LLM and used by the keyword fallback.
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
        self.history_turns = history_turns
        self.max_llm_attempts = max(1, max_llm_attempts)
        self.kb_description = ""
        self.doc_names: list[str] = []
        self.keywords: list[str] = []
        self._kb_vocab: set[str] = set()
        self.set_knowledge_base(kb_description, doc_names or [], keywords)

    # ------------------------------------------------------------------ public

    def set_knowledge_base(self, description: str, doc_names: list[str],
                           keywords: list[str] | None = None) -> None:
        """Call this whenever documents are added/removed (Supervisor/GUI).
        If keywords is None, the previously set keywords are kept."""
        self.kb_description = description.strip()
        self.doc_names = list(doc_names)
        if keywords is not None:
            self.keywords = [k.strip() for k in keywords if k and k.strip()]
        text = " ".join([self.kb_description, *self.doc_names, *self.keywords])
        vocab = set()
        for t in _tokens(text):
            if t in _STOPWORDS or len(t) <= 2:
                continue
            vocab.add(t)
            if t.endswith("s") and len(t) > 3:   # "vitamins" also matches "vitamin"
                vocab.add(t[:-1])
            else:
                vocab.add(t + "s")
        self._kb_vocab = vocab

    def run(self, state: AgentState) -> dict[str, Any]:
        result = self.route(state.question, state.history)
        state.route = result.route
        state.route_summary = result.summary
        state.clarification_question = result.clarification_question
        return result.to_dict()

    def route(self, question: str, history: list[dict] | None = None) -> RouterResult:
        history = history or []
        rule = self._apply_rules(question, history)
        if rule is not None:
            return rule

        calls = 0
        if self.llm is not None:
            prompt = self._build_prompt(question, history)
            error_note = ""
            for _ in range(self.max_llm_attempts):
                calls += 1
                try:
                    data = self.llm.generate_json(prompt + error_note, system=SYSTEM_PROMPT)
                    result = validate_router_output(data)
                    result.llm_calls = calls
                    return result
                except RouterValidationError as e:
                    error_note = (f"\n\nYour previous answer was invalid ({e}). "
                                  "Return only the JSON object described.")
                except Exception as e:  # LLM/network failure: don't retry here,
                    self.llm_error = str(e)  # GeminiLLM already retries internally
                    break

        result = self._fallback(question, history)
        result.llm_calls = calls
        return result

    # ----------------------------------------------------------------- helpers

    def _apply_rules(self, question: str, history: list[dict]) -> RouterResult | None:
        q = (question or "").strip()
        if not q or not re.search(r"[A-Za-z0-9؀-ۿ]", q):
            return RouterResult(
                route="clarify", method="rule", confidence=1.0,
                summary="Empty or non-text message.",
                clarification_question="Your message seems empty. What would you like to ask?")

        if _GREETING_RE.match(q):
            return RouterResult(route="general", method="rule", confidence=0.95,
                                summary="Greeting or small talk; no documents needed.")

        toks = _tokens(q)
        content = [t for t in toks if t not in _STOPWORDS and t not in _REFERENCE_WORDS
                   and t not in _VAGUE_WORDS]
        has_reference = any(t in _REFERENCE_WORDS for t in toks)
        if not history and has_reference and not content:
            return RouterResult(
                route="clarify", method="rule", confidence=0.9,
                summary="Refers to something ('it'/'that') but there is no earlier conversation.",
                clarification_question="What are you referring to? Please name the topic "
                                       "or document you mean.")
        return None

    def _build_prompt(self, question: str, history: list[dict]) -> str:
        kb = self.kb_description or "(no description provided)"
        docs = ", ".join(self.doc_names[:40]) if self.doc_names else "(none listed)"
        if len(self.doc_names) > 40:
            docs += f", ... ({len(self.doc_names) - 40} more)"

        recent = history[-self.history_turns:] if self.history_turns else []
        lines = []
        for turn in recent:
            role = str(turn.get("role", "user"))
            content = " ".join(str(turn.get("content", "")).split())[:400]
            lines.append(f"{role}: {content}")
        hist = "\n".join(lines) if lines else "(no previous messages)"

        topics = ", ".join(self.keywords[:60]) if self.keywords else "(none listed)"

        return (f"Knowledge base domain: {kb}\n"
                f"Main topics: {topics}\n"
                f"Documents in the knowledge base: {docs}\n\n"
                f"Conversation history (oldest first):\n{hist}\n\n"
                f"Latest user message: {question.strip()}")

    def _fallback(self, question: str, history: list[dict]) -> RouterResult:
        """Used only when the LLM is unavailable or keeps returning invalid output."""
        toks = set(_tokens(question))
        overlap = sorted(toks & self._kb_vocab)
        reason = f" (LLM unavailable: {self.llm_error[:80]})" if self.llm_error else ""
        if overlap:
            return RouterResult(route="knowledge", method="fallback", confidence=0.6,
                                summary=f"Mentions knowledge-base terms: {', '.join(overlap[:5])}{reason}.")
        if history:
            return RouterResult(route="knowledge", method="fallback", confidence=0.4,
                                summary=f"Treated as a follow-up to the conversation{reason}.")
        return RouterResult(route="knowledge", method="fallback", confidence=0.3,
                            summary=f"Defaulted to document search; the Grader will check the evidence{reason}.")
