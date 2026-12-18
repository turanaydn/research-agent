# Contributing

Thanks for your interest! The project aims to stay small and readable: the agent loop is written
by hand on purpose.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install        # editable install + dev tools + pre-commit hooks
cp .env.example .env
```

## Workflow

1. Create a branch: `git checkout -b feat/my-change`.
2. Make your change, with tests. LLM and HTTP calls **must be mocked** (see `tests/helpers.py`);
   the test-suite must run without API keys or network access.
3. Run `make check` (ruff, ruff format, mypy --strict, pytest).
4. Commit using [Conventional Commits](https://www.conventionalcommits.org/)
   (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).
5. Open a pull request and fill in the template.

## Guidelines

- Type hints and docstrings on public functions.
- Model names never go in code; they come from `.env`.
- New tools: add a `make_<name>_tool` factory in `src/research_agent/tools/`, register it in
  `tools/__init__.py`, and cover it with tests.
- New LLM providers: implement `LLMProvider` in `src/research_agent/llm/` and add it to the factory.
- Never commit secrets.
