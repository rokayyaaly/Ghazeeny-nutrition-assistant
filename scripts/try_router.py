"""Try the Router against the real Gemini API.

Usage (from the project root):
    python scripts/try_router.py                      # runs the sample questions
    python scripts/try_router.py "your question here"  # routes one question
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.router import RouterAgent
from core.kb_config import KB_DESCRIPTION, KB_KEYWORDS

# Placeholder names: at runtime the Supervisor passes the real indexed documents.
DOC_NAMES = ["Ch01 Introduction to Nutrition.pdf", "Ch04 Carbohydrates.pdf",
             "Ch05 Lipids.pdf", "Ch06 Proteins.pdf", "Ch09 Vitamins.pdf",
             "Ch12 Minerals.pdf", "Ch14 Sports Nutrition.pdf"]

HISTORY = [{"role": "user", "content": "How much protein does an adult need per day?"},
           {"role": "assistant", "content": "About 0.8 g of protein per kg of body weight."}]

SAMPLES = [
    # (question, history, expected route)
    ("hello!", [], "general"),
    ("What are the functions of vitamin C?", [], "knowledge"),
    ("How many calories are in one gram of fat?", [], "knowledge"),
    ("What is the difference between saturated and unsaturated fats, "
     "and how do they affect cholesterol?", [], "knowledge"),
    ("Which minerals are important for bone health?", [], "knowledge"),
    ("What's the capital of Japan?", [], "general"),
    ("Who won the 2022 World Cup?", [], "general"),
    ("tell me about it", [], "clarify"),
    ("is it good?", [], "clarify"),
    ("food", [], "clarify"),
    ("and what about athletes?", HISTORY, "knowledge"),
    ("is that the same for pregnant women?", HISTORY, "knowledge"),
]


def main() -> None:
    router = RouterAgent(kb_description=KB_DESCRIPTION, doc_names=DOC_NAMES,
                         keywords=KB_KEYWORDS)
    if router.llm is None:
        print(f"WARNING: Gemini not available ({router.llm_error}); using fallback only.\n")

    if len(sys.argv) > 1:
        cases = [(" ".join(sys.argv[1:]), [], None)]
    else:
        cases = SAMPLES

    correct = 0
    for question, history, expected in cases:
        start = time.perf_counter()
        r = router.route(question, history)
        ms = (time.perf_counter() - start) * 1000
        mark = "" if expected is None else ("  OK" if r.route == expected else f"  (expected {expected})")
        correct += expected is not None and r.route == expected
        print(f"Q: {question!r}" + ("  [with history]" if history else ""))
        print(f"   -> {r.route.upper():9} conf={r.confidence:.2f}  via {r.method}  ({ms:.0f} ms){mark}")
        print(f"      {r.summary}")
        if r.clarification_question:
            print(f"      ask user: {r.clarification_question}")
        print()

    if len(sys.argv) == 1:
        print(f"Matched expected route: {correct}/{len(cases)}")


if __name__ == "__main__":
    main()
