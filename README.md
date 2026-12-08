# Ghazeeny-nutrition-assistant

Ghazeeny 🥗 (غذّيني, "nourish me"): An agentic RAG assistant that answers nutrition questions from a textbook, with citations. Built with 9 custom agents and the Gemini API.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your Gemini API key in .env
python -m pytest tests -v   # run the tests (no API key needed)
```

Get a Gemini API key at https://aistudio.google.com. Never commit `.env`.

## Project structure

```
core/
  state.py        shared AgentState and Chunk (owned by Supervisor, Member 1)
  base_agent.py   BaseAgent interface: run(state) -> dict
  llm.py          Gemini wrapper with JSON parsing, shared by all agents
  kb_config.py    nutrition-book description and topic keywords
agents/
  router.py       Router agent (Member 2)
tests/            one test file per agent, using a fake LLM
scripts/          small scripts to try agents against the real API
```

## Team responsibilities

| # | Responsibility |
|---|---|
| 1 | Supervisor + integration + GUI |
| 2 | Router |
| 3 | Planner + Query Rewriter |
| 4 | Retriever + indexing pipeline |
| 5 | Reranker |
| 6 | Grader |
| 7 | Generator + memory |
| 8 | Verifier + evaluation |

## Rules

- Not allowed: LangChain, LangGraph, CrewAI, AutoGen, LlamaIndex.
- Every agent subclasses `BaseAgent`, validates any JSON from the LLM, and returns a dict with a short `summary`.
- Work on your own branch (e.g. `router`, `retriever`) and merge through pull requests.

## Router

Classifies each message as `knowledge`, `general` or `clarify`.

```python
from agents.router import RouterAgent
from core.kb_config import KB_DESCRIPTION, KB_KEYWORDS

router = RouterAgent(kb_description=KB_DESCRIPTION, keywords=KB_KEYWORDS)
router.set_knowledge_base(KB_DESCRIPTION, doc_names)  # call when documents change
result = router.run(state)  # sets state.route, state.route_summary, state.clarification_question
```

Try it: `python scripts/try_router.py "What are the functions of vitamin C?"`
