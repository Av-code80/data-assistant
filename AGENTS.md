# AGENTS.md

Instructions for AI coding agents working on this repository. Human contributors: see
`README.md`.

## Project

Data Assistant: a business user asks a question in French and gets verified numbers from the
company database, the SQL that produced them, and a chart suggestion. Pipeline: hybrid RAG over
the business glossary → question interpretation (structured output) → hand-written ReAct SQL
agent (`run_sql` / `submit_answer`) → French explanation (SSE). Architecture, routes and
results: `README.md`.

## Setup and commands

Python 3.12, managed by `uv` (pinned in `.python-version`). Always run code through `uv run`.

```bash
uv sync
cp .env.example .env                                 # needs ANTHROPIC_API_KEY; never commit .env
uv run python scripts/generate_data.py               # source tables -> data/shop.duckdb
uv run python scripts/build_analytics.py             # view layer    -> data/analytics.duckdb
uv run pytest --ignore=tests/test_integration.py     # free test suite: run after every change
```

## Paid API calls

Real Claude calls cost money. The default check is the free suite above, which uses the fake
client in `tests/fakes.py`.

- `tests/test_integration.py` calls the real model: run it only when a prompt, the catalog or
  the knowledge base changes, and only once.
- `uv run python -m evals.agent` costs about 0.40 USD: ask the maintainer before running it.
- Never add a real API call to a unit test.

## Conventions

- Everything in the repository is in English: names, comments, docstrings, error messages,
  docs, commit messages. Only the knowledge base (`knowledge/*.md`) and user-facing answers are
  in French.
- Commit messages follow Conventional Commits (`feat:`, `fix:`, `ci:`, `docs:`, `chore:`,
  `test:`, `refactor:`).
- Type hints everywhere; HTTP payloads and LLM output shapes are Pydantic models in
  `app/schemas.py`.
- Settings come from the environment through `app/config.py`; no hard-coded keys or paths.
- Only `app/llm.py` and `app/agent.py` talk to the LLM. Log through `app/logging_config.py`
  (JSON, one line per event).
- Prompts live in `app/prompts.py`. Bump the prompt's version constant on every change.
- Business metrics and dimensions are defined once, in `app/catalog.py`.
- Every new behavior comes with a test in `tests/`.

## Safety rules: do not weaken

- `app/sql_tool.py`: a single `SELECT` only, read-only database, file and network access
  disabled, query timeout.
- The agent reads only the view layer built by `app/analytics.py`, never the source tables.
- The server re-runs the agent's final query: returned rows never come from model text.
- At most `agent_max_steps` LLM calls per question (`app/config.py`).
