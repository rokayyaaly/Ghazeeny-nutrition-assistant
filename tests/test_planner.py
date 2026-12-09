"""Unit tests for the Planner agent. No network or API key needed.

Run:  python -m pytest tests/test_planner.py -v
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from agents.planner import (
    PlannerAgent,
    PlannerValidationError,
    RetrievalStep,
    validate_planner_output,
)
from core.base_agent import BaseAgent
from core.llm import LLMError
from core.state import AgentState


class FakeLLM:
    """Returns queued responses and records each prompt it received."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []
        self.systems = []

    def generate_json(self, prompt, system=None):
        self.prompts.append(prompt)
        self.systems.append(system)
        if not self.responses:
            raise AssertionError("FakeLLM ran out of queued responses")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def make_planner(*responses, **kwargs):
    llm = FakeLLM(*responses)
    return PlannerAgent(llm=llm, **kwargs), llm


COMPLEX_QUESTION = (
    "Compare animal and plant protein sources in terms of nutritional value."
)
SIMPLE_QUESTION = "What is vitamin C?"
FOLLOW_UP_HISTORY = [
    {"role": "user", "content": "What are the benefits of oats?"},
    {"role": "assistant",
     "content": "Oats are a good source of fiber, especially beta-glucan."},
]


def complex_response():
    return {
        "complexity": "complex",
        "subquestions": [
            "What is the nutritional value of animal protein sources?",
            "What is the nutritional value of plant protein sources?",
        ],
        "retrieval_plan": [
            {"step": 1, "query": "animal protein sources nutritional value",
             "purpose": "Cover the animal-protein side of the comparison."},
            {"step": 2, "query": "plant protein sources nutritional value",
             "purpose": "Cover the plant-protein side of the comparison."},
        ],
        "summary": "Complex comparison: two independent searches are needed.",
    }


def simple_response(query="What is vitamin C?"):
    return {
        "complexity": "simple",
        "subquestions": [],
        "retrieval_plan": [{
            "step": 1,
            "query": query,
            "purpose": "Answer the single information need directly.",
        }],
        "summary": "Simple question: one focused information need.",
    }


def over_limit_response():
    return {
        "complexity": "complex",
        "subquestions": [f"subquestion {i}" for i in range(7)],
        "retrieval_plan": [f"query {i}" for i in range(7)],
        "summary": "Too many subquestions.",
    }


# ------------------------------------------------------- rules (no LLM call)

@pytest.mark.parametrize("question", [
    "What is vitamin C?",
    "What are the sources of protein?",
    "How many calories are in an egg?",
])
def test_simple_questions_use_rules_without_llm(question):
    planner, llm = make_planner()
    state = AgentState(session_id="s1", question=question, route="knowledge")

    out = planner.run(state)

    assert out["complexity"] == "simple"
    assert out["method"] == "rule"
    assert out["llm_calls"] == 0
    assert out["skipped"] is False
    assert out["subquestions"] == []
    assert len(out["retrieval_plan"]) == 1
    assert out["retrieval_plan"][0]["query"] == question
    assert out["summary"]
    assert llm.prompts == []
    assert state.subquestions == []
    assert state.queries == [question]


# ------------------------------------------------------------------- LLM path

def test_complex_question_is_classified_and_decomposed():
    planner, llm = make_planner(complex_response())
    state = AgentState(session_id="s1", question=COMPLEX_QUESTION, route="knowledge")

    out = planner.run(state)

    assert out["complexity"] == "complex"
    assert out["method"] == "llm"
    assert out["llm_calls"] == 1
    assert out["skipped"] is False
    assert len(out["subquestions"]) == 2
    assert [step["step"] for step in out["retrieval_plan"]] == [1, 2]
    assert [step["query"] for step in out["retrieval_plan"]] == [
        "animal protein sources nutritional value",
        "plant protein sources nutritional value",
    ]
    assert all(step["purpose"] for step in out["retrieval_plan"])
    assert out["summary"] == "Complex comparison: two independent searches are needed."

    assert state.subquestions == out["subquestions"]
    assert state.queries == [step["query"] for step in out["retrieval_plan"]]
    assert all(isinstance(query, str) and query for query in state.queries)

    assert COMPLEX_QUESTION in llm.prompts[0]
    assert llm.systems[0]  # the system prompt was sent


def test_comma_separated_multi_topic_question_uses_llm():
    response = {
        "complexity": "complex",
        "subquestions": [
            "What are the functions of vitamin A?",
            "What are the functions of vitamin C?",
            "What are the functions of vitamin E?",
        ],
        "retrieval_plan": [
            {"step": 1, "query": "vitamin A functions"},
            {"step": 2, "query": "vitamin C functions"},
            {"step": 3, "query": "vitamin E functions"},
        ],
        "summary": "Three nutrients need separate searches.",
    }
    planner, llm = make_planner(response)

    out = planner.plan("What are the functions of vitamins A, C, E?")

    assert out.method == "llm"
    assert out.complexity == "complex"
    assert len(out.subquestions) == 3
    assert len(llm.prompts) == 1


def test_subquestions_are_independent_and_non_empty():
    planner, _ = make_planner(complex_response())

    out = planner.plan(COMPLEX_QUESTION)

    assert all(isinstance(q, str) and q.strip() for q in out.subquestions)
    assert len({q.casefold() for q in out.subquestions}) == len(out.subquestions)
    assert all(isinstance(step.query, str) and step.query.strip()
               for step in out.retrieval_plan)


def test_duplicate_subquestions_are_deduplicated():
    data = complex_response()
    data["subquestions"] = [
        "What is the nutritional value of animal protein sources?",
        "what is the nutritional value of ANIMAL protein sources?",
        "What is the nutritional value of plant protein sources?",
    ]
    # The plan follows the two unique ideas, so validation succeeds after dedupe.
    data["retrieval_plan"] = data["retrieval_plan"][:2]
    planner, _ = make_planner(data)

    out = planner.plan(COMPLEX_QUESTION)

    assert out.complexity == "complex"
    assert out.method == "llm"
    assert out.subquestions == [
        "What is the nutritional value of animal protein sources?",
        "What is the nutritional value of plant protein sources?",
    ]
    assert len(out.retrieval_plan) == 2


def test_only_duplicate_subquestions_retry_then_fall_back():
    bad = {
        "complexity": "complex",
        "subquestions": ["What is protein?", "what is PROTEIN?"],
        "retrieval_plan": ["protein query one", "protein query two"],
        "summary": "Duplicate parts.",
    }
    planner, llm = make_planner(bad, bad)

    out = planner.plan(COMPLEX_QUESTION)

    assert out.method == "fallback"
    assert out.complexity == "simple"
    assert out.llm_calls == 2
    assert len(llm.prompts) == 2
    assert "previous answer was invalid" in llm.prompts[1]
    assert out.retrieval_plan[0].query == COMPLEX_QUESTION


def test_non_english_question_is_not_shortcut_by_english_rules():
    # The simple-question cue patterns are English-only; other scripts go to
    # the LLM so a multi-part question cannot be misclassified as simple.
    response = {
        "complexity": "simple",
        "subquestions": [],
        "retrieval_plan": [{
            "step": 1,
            "query": "ما هو فيتامين سي؟",
            "purpose": "Answer the single information need directly.",
        }],
        "summary": "Simple question about vitamin C.",
    }
    planner, llm = make_planner(response)

    out = planner.plan("ما هو فيتامين سي؟")

    assert out.method == "llm"
    assert len(llm.prompts) == 1
    assert "ما هو فيتامين سي؟" in llm.prompts[0]


def test_follow_up_uses_history_and_resolves_reference():
    response = {
        "complexity": "simple",
        "subquestions": [],
        "retrieval_plan": [{
            "step": 1,
            "query": "What are the nutritional benefits of brown rice?",
            "purpose": "Answer the follow-up about brown rice.",
        }],
        "summary": "Simple follow-up: the topic changes from oats to brown rice.",
    }
    planner, llm = make_planner(response)
    state = AgentState(
        session_id="s1",
        question="What about brown rice?",
        history=FOLLOW_UP_HISTORY,
        route="knowledge",
    )

    out = planner.run(state)

    assert out["complexity"] == "simple"
    assert state.queries == ["What are the nutritional benefits of brown rice?"]
    assert state.subquestions == []
    assert "benefits of oats" in llm.prompts[0]
    assert "What about brown rice?" in llm.prompts[0]


# ------------------------------------------------------------ edge cases

@pytest.mark.parametrize("question", ["", "   ", "???", "..."])
def test_empty_question_is_handled_safely(question):
    planner, llm = make_planner()
    state = AgentState(
        session_id="s1",
        question=question,
        route="knowledge",
        subquestions=["existing subquestion"],
        queries=["existing query"],
    )

    out = planner.run(state)

    assert out["skipped"] is True
    assert out["complexity"] is None
    assert out["llm_calls"] == 0
    assert out["summary"]
    assert llm.prompts == []
    # A no-op must not clear state written by an earlier successful run.
    assert state.subquestions == ["existing subquestion"]
    assert state.queries == ["existing query"]


def test_invalid_complexity_label_retries_then_recovers():
    planner, llm = make_planner({"complexity": "banana"}, complex_response())

    out = planner.plan(COMPLEX_QUESTION)

    assert out.complexity == "complex"
    assert out.method == "llm"
    assert out.llm_calls == 2
    assert len(llm.prompts) == 2
    assert "previous answer was invalid" in llm.prompts[1]


def test_invalid_structure_retries_then_falls_back():
    bad = {
        "complexity": "complex",
        "subquestions": "not a list",
        "retrieval_plan": [],
    }
    planner, llm = make_planner(bad, bad)

    out = planner.plan(COMPLEX_QUESTION)

    assert out.method == "fallback"
    assert out.complexity == "simple"
    assert out.llm_calls == 2
    assert len(llm.prompts) == 2


def test_missing_fields_retry_then_fall_back():
    planner, llm = make_planner({"summary": "only a summary"}, {"complexity": "complex"})

    out = planner.plan(COMPLEX_QUESTION)

    assert out.method == "fallback"
    assert out.llm_calls == 2
    assert len(llm.prompts) == 2


def test_llm_exception_falls_back_without_crashing():
    planner, _ = make_planner(LLMError("quota exceeded"))
    state = AgentState(session_id="s1", question=COMPLEX_QUESTION, route="knowledge")

    out = planner.run(state)

    assert out["method"] == "fallback"
    assert out["complexity"] == "simple"
    assert out["llm_calls"] == 1
    assert "quota exceeded" in out["summary"]
    assert state.subquestions == []
    assert state.queries == [COMPLEX_QUESTION]
    assert out["retrieval_plan"][0]["query"] == COMPLEX_QUESTION


def test_no_llm_at_all_still_works():
    planner = PlannerAgent(llm=FakeLLM())
    planner.llm = None  # simulate a missing API key after construction

    out = planner.plan("Compare vitamin D and calcium in terms of bone health.")

    assert out.method == "fallback"
    assert out.complexity == "simple"
    assert out.retrieval_plan[0].query == (
        "Compare vitamin D and calcium in terms of bone health.")
    assert out.summary


# ------------------------------------------------------------------- state

def test_state_updates_leave_other_fields_untouched():
    planner, _ = make_planner(complex_response())
    state = AgentState(
        session_id="s1",
        question=COMPLEX_QUESTION,
        route="knowledge",
        route_summary="A nutrition question.",
        past_queries={"already searched"},
    )
    state.retries["retriever"] = 1

    out = planner.run(state)

    assert state.route == "knowledge"
    assert state.route_summary == "A nutrition question."
    assert state.past_queries == {"already searched"}
    assert state.retries == {"retriever": 1}
    assert state.subquestions == out["subquestions"]
    assert state.queries == [step["query"] for step in out["retrieval_plan"]]


@pytest.mark.parametrize("route", ["general", "clarify"])
def test_general_and_clarify_routes_are_skipped(route):
    planner, llm = make_planner()
    state = AgentState(
        session_id="s1",
        question="hello",
        route=route,
        subquestions=["keep me"],
        queries=["keep me too"],
    )

    out = planner.run(state)

    assert out["skipped"] is True
    assert out["complexity"] is None
    assert out["method"] == "skipped"
    assert out["llm_calls"] == 0
    assert llm.prompts == []
    assert state.subquestions == ["keep me"]
    assert state.queries == ["keep me too"]


def test_planner_follows_base_agent_interface():
    planner = PlannerAgent(llm=FakeLLM())
    state = AgentState(session_id="s1", question=SIMPLE_QUESTION)

    assert isinstance(planner, BaseAgent)
    assert planner.name == "planner"
    result = planner.run(state)
    assert isinstance(result, dict)
    assert result["summary"]


# -------------------------------------------------------------- validation

def test_validation_accepts_simple_string_plan():
    result = validate_planner_output({
        "complexity": "Simple",
        "subquestions": [],
        "retrieval_plan": ["What is vitamin C?"],
        "summary": "  one need  ",
    })

    assert result.complexity == "simple"
    assert result.subquestions == []
    assert result.retrieval_plan == [RetrievalStep(
        step=1,
        query="What is vitamin C?",
        purpose="Answer the single information need directly.",
    )]
    assert result.summary == "one need"
    assert result.method == "llm"


def test_validation_allows_missing_subquestions_for_simple():
    result = validate_planner_output({
        "complexity": "simple",
        "retrieval_plan": ["What is protein?"],
    })

    assert result.subquestions == []
    assert result.summary


def test_validation_normalises_plan_objects_and_renumbers_steps():
    result = validate_planner_output({
        "complexity": "complex",
        "subquestions": ["first?", "second?"],
        "retrieval_plan": [
            {"step": 99, "query": "  query one  ", "purpose": ""},
            {"step": 3, "query": "query two", "purpose": " second purpose "},
        ],
    })

    assert [step.step for step in result.retrieval_plan] == [1, 2]
    assert result.retrieval_plan[0].query == "query one"
    assert result.retrieval_plan[0].purpose == "Retrieve evidence for this subquestion."
    assert result.retrieval_plan[1].purpose == "second purpose"


def test_validation_defaults_missing_summary():
    result = validate_planner_output({
        "complexity": "complex",
        "subquestions": ["first?", "second?"],
        "retrieval_plan": ["query one", "query two"],
    })

    assert result.summary
    assert "2" in result.summary


@pytest.mark.parametrize("bad", [
    None,
    [],
    "complex",
    {},
    {"complexity": "banana", "subquestions": [], "retrieval_plan": ["x"]},
    {"complexity": None, "subquestions": [], "retrieval_plan": ["x"]},
    {"complexity": "simple", "subquestions": ["unnecessary"],
     "retrieval_plan": ["x"]},
    {"complexity": "simple", "subquestions": [], "retrieval_plan": []},
    {"complexity": "simple", "subquestions": [],
     "retrieval_plan": ["one", "two"]},
    {"complexity": "complex", "subquestions": ["only one"],
     "retrieval_plan": ["one"]},
    {"complexity": "complex", "subquestions": ["first?", "second?"],
     "retrieval_plan": ["only one"]},
    {"complexity": "complex", "subquestions": ["first?", "second?"],
     "retrieval_plan": [{"query": ""}, {"query": "second"}]},
    {"complexity": "complex", "subquestions": ["first?", "second?"],
     "retrieval_plan": ["same query", "same query"]},
    {"complexity": "complex", "subquestions": ["first?", "second?"],
     "retrieval_plan": [1, 2]},
])
def test_validation_rejects_bad_output(bad):
    with pytest.raises(PlannerValidationError):
        validate_planner_output(bad)


# ------------------------------------------------- expanded complexity cues

@pytest.mark.parametrize("question", [
    "What are the benefits of oats compared to brown rice?",
    "Is a vegan diet better than a vegetarian diet?",
    "How does HDL differ from LDL?",
    "What distinguishes HDL from LDL?",
    "What is the difference between HDL and LDL?",
    "What are the benefits of oats over brown rice?",
    "What are the advantages of olive oil relative to butter?",
])
def test_comparison_questions_use_llm(question):
    planner, llm = make_planner(simple_response(query=question))

    out = planner.plan(question)

    assert out.method == "llm"
    assert out.complexity == "simple"
    assert len(llm.prompts) == 1


@pytest.mark.parametrize("question", [
    "Define vitamin C. List three food sources.",
    "What are the sources of protein. What are the sources of fat.",
    "What are the sources of protein & fat?",
    "What are the benefits of oats / brown rice?",
    "What are the sources of protein; fat?",
])
def test_multi_part_and_separator_questions_use_llm(question):
    planner, llm = make_planner(simple_response(query=question))

    out = planner.plan(question)

    assert out.method == "llm"
    assert len(llm.prompts) == 1


@pytest.mark.parametrize("question", [
    "What are the sources of these nutrients?\n- protein\n- fat",
    "List these nutrients:\n1. protein\n2. fat",
])
def test_bullet_and_numbered_lists_use_llm(question):
    planner, llm = make_planner(simple_response(query="protein and fat sources"))

    out = planner.plan(question)

    assert out.method == "llm"
    assert "protein" in llm.prompts[0]
    assert "fat" in llm.prompts[0]


def test_simple_rule_path_still_skips_llm():
    planner, llm = make_planner()

    out = planner.plan("What is vitamin C?")

    assert out.method == "rule"
    assert out.llm_calls == 0
    assert out.to_dict()["queries"] == ["What is vitamin C?"]
    assert llm.prompts == []


# --------------------------------------------- short vs vague follow-ups

def test_short_question_fragment_uses_llm():
    # "Brown rice?" has no reference marker or comparative keyword; only the
    # short-question guard can classify it, so this isolates that reason.
    planner, llm = make_planner(simple_response(query="brown rice nutrition"))

    out = planner.plan("Brown rice?")

    assert out.method == "llm"
    assert len(llm.prompts) == 1


def test_vague_comparative_uses_llm():
    # Four words, so the short-question guard does not apply. "Which option is
    # better?" is caught by the vague-comparative guard alone.
    planner, llm = make_planner(simple_response(query="compare the two options"))

    out = planner.plan("Which option is better?")

    assert out.method == "llm"
    assert len(llm.prompts) == 1


@pytest.mark.parametrize("question", [
    "Brown rice?",
    "Which one is best?",
    "Which is better?",
])
def test_elliptical_followups_use_history(question):
    planner, llm = make_planner(simple_response(query=f"resolved: {question}"))

    out = planner.plan(question, FOLLOW_UP_HISTORY)

    assert out.method == "llm"
    assert "benefits of oats" in llm.prompts[0]
    assert question in llm.prompts[0]
    assert out.retrieval_plan[0].query == f"resolved: {question}"


@pytest.mark.parametrize("question", ["Brown rice?", "Which is better?"])
def test_elliptical_question_without_history_does_not_invent_context(question):
    planner, _ = make_planner(LLMError("offline"))

    out = planner.plan(question)

    assert out.method == "fallback"
    assert out.degraded is True
    assert out.retrieval_plan[0].query == question
    assert "oats" not in out.retrieval_plan[0].query


def test_self_contained_question_with_history_still_uses_rules():
    planner, llm = make_planner()

    out = planner.plan("What is vitamin C?", FOLLOW_UP_HISTORY)

    assert out.method == "rule"
    assert llm.prompts == []


# ------------------------------------------------------- degraded fallback

def test_fallback_is_marked_degraded():
    planner, _ = make_planner(LLMError("quota exceeded"))

    out = planner.plan(COMPLEX_QUESTION)

    assert out.method == "fallback"
    assert out.degraded is True
    assert out.complexity == "simple"


def test_non_fallback_results_are_not_degraded():
    rule_planner, _ = make_planner()
    assert rule_planner.plan("What is vitamin C?").degraded is False

    llm_planner, _ = make_planner(complex_response())
    assert llm_planner.plan(COMPLEX_QUESTION).degraded is False


def test_validation_result_is_not_degraded():
    result = validate_planner_output(simple_response())

    assert result.degraded is False


# --------------------------------------------------------- output limits

def test_validation_accepts_six_subquestions():
    data = {
        "complexity": "complex",
        "subquestions": [f"subquestion {i}" for i in range(6)],
        "retrieval_plan": [f"query {i}" for i in range(6)],
    }

    result = validate_planner_output(data)

    assert len(result.subquestions) == 6
    assert len(result.retrieval_plan) == 6


def test_validation_rejects_seven_subquestions():
    with pytest.raises(PlannerValidationError):
        validate_planner_output(over_limit_response())


def test_validation_rejects_overlong_query():
    data = {
        "complexity": "complex",
        "subquestions": ["first?", "second?"],
        "retrieval_plan": ["q" * 401, "second query"],
    }

    with pytest.raises(PlannerValidationError):
        validate_planner_output(data)


def test_validation_rejects_overlong_subquestion():
    data = {
        "complexity": "complex",
        "subquestions": ["s" * 401, "second?"],
        "retrieval_plan": ["first query", "second query"],
    }

    with pytest.raises(PlannerValidationError):
        validate_planner_output(data)


def test_validation_truncates_overlong_purpose():
    data = {
        "complexity": "simple",
        "subquestions": [],
        "retrieval_plan": [{"query": "query", "purpose": "p" * 300}],
    }

    result = validate_planner_output(data)

    assert len(result.retrieval_plan[0].purpose) == 240
    assert result.retrieval_plan[0].purpose


def test_validation_keeps_default_purpose_when_truncation_would_empty_it():
    result = validate_planner_output({
        "complexity": "simple",
        "retrieval_plan": [{"query": "query", "purpose": "   "}],
    })

    assert result.retrieval_plan[0].purpose


def test_over_limit_llm_output_retries_then_falls_back():
    planner, llm = make_planner(over_limit_response(), over_limit_response())

    out = planner.plan(COMPLEX_QUESTION)

    assert out.method == "fallback"
    assert out.degraded is True
    assert out.llm_calls == 2
    assert len(llm.prompts) == 2


# ------------------------------------------------------- skipped state

def test_skipped_result_has_no_active_queries():
    planner, llm = make_planner()
    state = AgentState(
        session_id="s1",
        question="hello",
        route="general",
        subquestions=["stale subquestion"],
        queries=["stale query"],
    )

    out = planner.run(state)

    assert out["skipped"] is True
    assert out["queries"] == []
    assert out["complexity"] is None
    assert llm.prompts == []
    assert state.subquestions == ["stale subquestion"]
    assert state.queries == ["stale query"]


def test_rule_and_llm_results_expose_queries():
    rule_planner, _ = make_planner()
    rule_state = AgentState(
        session_id="s1", question="What is vitamin C?", route="knowledge")
    rule_out = rule_planner.run(rule_state)
    assert rule_out["queries"] == ["What is vitamin C?"]

    llm_planner, _ = make_planner(complex_response())
    llm_state = AgentState(
        session_id="s1", question=COMPLEX_QUESTION, route="knowledge")
    llm_out = llm_planner.run(llm_state)
    assert llm_out["queries"] == llm_state.queries
    assert llm_out["queries"]


# ------------------------------------------------------- one-shot contract

def test_replanning_overwrites_queries_by_contract():
    planner, _ = make_planner(complex_response())
    state = AgentState(
        session_id="s1",
        question="What is vitamin C?",
        route="knowledge",
        past_queries={"already searched"},
    )

    first = planner.run(state)
    assert first["queries"] == ["What is vitamin C?"]

    state.question = COMPLEX_QUESTION
    second = planner.run(state)

    assert second["queries"] == [
        "animal protein sources nutritional value",
        "plant protein sources nutritional value",
    ]
    assert state.queries == second["queries"]
    assert state.past_queries == {"already searched"}


# ------------------------------------- Arabic and mixed-language coverage

def test_mixed_arabic_english_question_uses_llm():
    question = "ما هي فوائد oats compared to brown rice؟"
    planner, llm = make_planner(simple_response(query="فوائد الشوفان والأرز البني"))

    out = planner.plan(question)

    assert out.method == "llm"
    assert "oats" in llm.prompts[0]
    assert "ما هي فوائد" in llm.prompts[0]


@pytest.mark.parametrize("question", ["؟", "؟؟؟"])
def test_arabic_punctuation_only_question_is_skipped(question):
    planner, llm = make_planner()
    state = AgentState(
        session_id="s1",
        question=question,
        route="knowledge",
        subquestions=["stale subquestion"],
        queries=["stale query"],
    )

    out = planner.run(state)

    assert out["skipped"] is True
    assert out["complexity"] is None
    assert out["method"] == "skipped"
    assert out["llm_calls"] == 0
    assert out["queries"] == []
    assert llm.prompts == []
    assert state.subquestions == ["stale subquestion"]
    assert state.queries == ["stale query"]


def test_arabic_question_mark_is_normalized_for_dedupe():
    response = {
        "complexity": "complex",
        "subquestions": [
            "ما هو فيتامين سي؟",
            "ما هو فيتامين سي",
            "ما هي فوائد فيتامين د؟",
        ],
        "retrieval_plan": ["فيتامين سي", "فيتامين د"],
        "summary": "Arabic decomposition with a duplicate question.",
    }
    planner, _ = make_planner(response)

    out = planner.plan("ما هو فيتامين سي وما هي فوائد فيتامين د؟")

    assert out.method == "llm"
    assert out.subquestions == [
        "ما هو فيتامين سي؟",
        "ما هي فوائد فيتامين د؟",
    ]
    assert len(out.retrieval_plan) == 2


def test_arabic_question_mark_is_normalized_for_query_dedupe():
    data = {
        "complexity": "complex",
        "subquestions": ["ما هو فيتامين سي؟", "ما هي فوائد فيتامين د؟"],
        "retrieval_plan": ["فيتامين سي؟", "فيتامين سي"],
    }

    with pytest.raises(PlannerValidationError):
        validate_planner_output(data)


# ------------------------------------ generic history-dependent follow-ups

GENERIC_FOLLOWUPS = [
    "What are the benefits?",
    "What are the sources?",
    "What are the side effects?",
    "What are the risks?",
    "Tell me more about the benefits.",
]


@pytest.mark.parametrize("question", GENERIC_FOLLOWUPS)
def test_generic_followups_use_history(question):
    planner, llm = make_planner(simple_response(query=f"resolved: {question}"))

    out = planner.plan(question, FOLLOW_UP_HISTORY)

    assert out.method == "llm"
    assert "benefits of oats" in llm.prompts[0]
    assert question in llm.prompts[0]
    assert out.retrieval_plan[0].query == f"resolved: {question}"


@pytest.mark.parametrize("question", GENERIC_FOLLOWUPS)
def test_generic_followups_without_history_do_not_invent_context(question):
    planner, llm = make_planner()

    out = planner.plan(question)

    assert out.method == "rule"
    assert out.retrieval_plan[0].query == question
    assert "oats" not in out.retrieval_plan[0].query
    assert llm.prompts == []


def test_blank_history_does_not_enable_generic_followup_resolution():
    planner, llm = make_planner()

    out = planner.plan(
        "What are the benefits?",
        [{"role": "user", "content": "   "}],
    )

    assert out.method == "rule"
    assert out.retrieval_plan[0].query == "What are the benefits?"
    assert llm.prompts == []


# --------------------------------------- remaining comparison phrasings

@pytest.mark.parametrize("question", [
    "What differentiates HDL from LDL?",
    "Differentiate HDL from LDL.",
    "What are the benefits of oats rather than rice?",
    "What are the benefits of oats instead of rice?",
    "What is the distinction between HDL and LDL?",
])
def test_remaining_comparison_phrasings_use_llm(question):
    planner, llm = make_planner(simple_response(query=question))

    out = planner.plan(question)

    assert out.method == "llm"
    assert len(llm.prompts) == 1


def test_fallback_result_exposes_queries_through_run():
    planner, _ = make_planner(LLMError("quota exceeded"))
    state = AgentState(
        session_id="s1", question=COMPLEX_QUESTION, route="knowledge")

    out = planner.run(state)

    assert out["method"] == "fallback"
    assert out["degraded"] is True
    assert out["queries"] == [COMPLEX_QUESTION]
    assert out["queries"] == state.queries
