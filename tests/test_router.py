"""Unit tests for the Router agent. No network or API key needed.

Run:  python -m pytest tests/test_router.py -v
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from agents.router import RouterAgent, RouterValidationError, validate_router_output
from core.llm import LLMError, parse_json
from core.state import AgentState

from core.kb_config import KB_DESCRIPTION as KB, KB_KEYWORDS as KEYWORDS
DOCS = ["Ch06 Proteins.pdf", "Ch09 Vitamins.pdf", "Ch12 Minerals.pdf"]


class FakeLLM:
    """Returns queued responses and records each prompt it received."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def generate_json(self, prompt, system=None):
        self.prompts.append(prompt)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def make_router(*responses):
    llm = FakeLLM(*responses)
    return RouterAgent(llm=llm, kb_description=KB, doc_names=DOCS, keywords=KEYWORDS), llm


# ---------------------------------------------------------------- rules (no LLM)

@pytest.mark.parametrize("q", ["", "   ", "???", "..."])
def test_empty_input_asks_for_clarification(q):
    router, llm = make_router()
    r = router.route(q)
    assert r.route == "clarify" and r.method == "rule"
    assert r.clarification_question
    assert llm.prompts == []


@pytest.mark.parametrize("q", ["hi", "Hello!", "thanks", "thank you so much", "good morning",
                               "who are you?", "hey there"])
def test_greetings_are_general_without_llm(q):
    router, llm = make_router()
    r = router.route(q)
    assert r.route == "general" and r.method == "rule"
    assert llm.prompts == []


@pytest.mark.parametrize("q", ["what about it?", "explain this", "and that?",
                               "is it good?", "is that healthy?"])
def test_dangling_reference_without_history_is_clarify(q):
    router, llm = make_router()
    r = router.route(q, history=[])
    assert r.route == "clarify" and r.method == "rule"


def test_dangling_reference_with_history_goes_to_llm():
    router, llm = make_router({"route": "knowledge", "confidence": 0.8,
                               "summary": "Follow-up about protein needs."})
    history = [{"role": "user", "content": "How much protein does an adult need?"},
               {"role": "assistant", "content": "About 0.8 g per kg of body weight."}]
    r = router.route("what about it for athletes?", history)
    assert r.route == "knowledge" and r.method == "llm"
    assert "How much protein" in llm.prompts[0]  # history was sent to the model


# ------------------------------------------------------------------- LLM path

def test_llm_knowledge_route_and_state_update():
    router, llm = make_router({"route": "knowledge", "confidence": 0.9,
                               "summary": "Asks about vitamin functions.",
                               "clarification_question": None})
    state = AgentState(session_id="s1", question="What does vitamin C do?")
    out = router.run(state)
    assert out["route"] == "knowledge"
    assert out["llm_calls"] == 1
    assert state.route == "knowledge"
    assert state.route_summary == "Asks about vitamin functions."
    assert state.clarification_question is None
    assert "Ch09 Vitamins.pdf" in llm.prompts[0] and "protein" in llm.prompts[0]  # KB info reaches the prompt


def test_llm_general_route():
    router, _ = make_router({"route": "general", "confidence": 0.85,
                             "summary": "Geography question unrelated to nutrition."})
    assert router.route("What is the capital of Japan?").route == "general"


def test_llm_clarify_route_keeps_question():
    router, _ = make_router({"route": "clarify", "confidence": 0.7, "summary": "Too broad.",
                             "clarification_question": "Which food or nutrient are you asking about?"})
    state = AgentState(session_id="s1", question="tell me about food")
    router.run(state)
    assert state.route == "clarify"
    assert state.clarification_question == "Which food or nutrient are you asking about?"


def test_invalid_output_is_retried_once_then_accepted():
    router, llm = make_router({"route": "banana"},
                              {"route": "knowledge", "summary": "Mineral question."})
    r = router.route("Which foods are rich in iron?")
    assert r.route == "knowledge" and r.llm_calls == 2
    assert "previous answer was invalid" in llm.prompts[1]


def test_repeated_invalid_output_falls_back():
    router, _ = make_router({"route": "x"}, {"oops": 1})
    r = router.route("What are the symptoms of iron deficiency?")
    assert r.method == "fallback" and r.route == "knowledge"
    assert "iron" in r.summary


def test_llm_exception_falls_back_without_crashing():
    router, _ = make_router(LLMError("quota exceeded"))
    r = router.route("How many calories are in fat?")
    assert r.method == "fallback" and r.route == "knowledge"
    assert "quota exceeded" in r.summary


def test_no_llm_at_all_still_works():
    router = RouterAgent(llm=None, kb_description=KB, doc_names=DOCS, keywords=KEYWORDS)
    router.llm = None  # simulate no API key
    r = router.route("Why do we need calcium?")
    assert r.route == "knowledge" and r.method == "fallback"


def test_fallback_matches_plural_keywords():
    router = RouterAgent(llm=None, kb_description=KB, keywords=KEYWORDS)
    router.llm = None
    r = router.route("Which vitamins dissolve in fat?")
    assert r.route == "knowledge" and "vitamin" in r.summary


def test_set_knowledge_base_updates_fallback_vocabulary():
    router = RouterAgent(llm=None)
    router.llm = None
    router.set_knowledge_base("Python standard library documentation", ["asyncio.pdf"])
    assert "asyncio" in router.route("How does asyncio work?").summary


# ------------------------------------------------------------------ validation

def test_validation_normalises_aliases_and_clamps():
    r = validate_router_output({"route": "Knowledge-Based", "confidence": 7, "summary": "  x  "})
    assert r.route == "knowledge" and r.confidence == 1.0 and r.summary == "x"


def test_validation_fills_missing_clarification_question():
    r = validate_router_output({"route": "clarification", "summary": "vague"})
    assert r.route == "clarify" and r.clarification_question


def test_validation_drops_clarification_for_other_routes():
    r = validate_router_output({"route": "general", "clarification_question": "why?"})
    assert r.clarification_question is None


@pytest.mark.parametrize("bad", [None, [], "knowledge", {"route": None}, {}])
def test_validation_rejects_bad_output(bad):
    with pytest.raises(RouterValidationError):
        validate_router_output(bad)


def test_parse_json_handles_code_fences_and_extra_text():
    assert parse_json('```json\n{"route": "general"}\n```') == {"route": "general"}
    assert parse_json('Sure! {"route": "clarify"} hope that helps') == {"route": "clarify"}
    with pytest.raises(LLMError):
        parse_json("no json here")
