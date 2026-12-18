.PHONY: install lint format typecheck test check run

PYTHON ?= python
TOPIC ?= recent advances in solar cell efficiency

install:
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

lint:
	ruff check .
	ruff format --check .
	mypy

format:
	ruff check --fix .
	ruff format .

typecheck:
	mypy

test:
	pytest -q

check: lint test

run:
	research-agent "$(TOPIC)" --depth 3 --max-sources 8 --lang en --output reports/
