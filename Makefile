.PHONY: install dev lint format typecheck test security build clean

install:
	pip install .

dev:
	pip install -e ".[dev]"

lint:
	ruff check src tests examples

format:
	ruff format src tests examples
	ruff check --fix src tests examples

typecheck:
	mypy src/ghemud_agentkit

test:
	pytest -q

security:
	pytest -m security -q

build: clean
	python -m build

clean:
	rm -rf dist build *.egg-info .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
