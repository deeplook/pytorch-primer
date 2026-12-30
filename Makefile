.DEFAULT_GOAL := help

EXAMPLE ?= examples/01_tensors.py

.PHONY: help install format lint test live-test typecheck run check-all clean test-makefile

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Create the locked environment and install all dependencies
	uv sync --all-groups

format:  ## Auto-format Python files
	uv run ruff format .
	uv run ruff check --fix .

lint:  ## Run Ruff lint checks
	uv run ruff check .

test: install  ## Install dependencies and run the complete example smoke suite
	uv run python -m pytest -q

typecheck:  ## Type-check examples and tests
	uv run mypy examples tests

run:  ## Run one lesson (override with EXAMPLE=examples/05_linear_regression.py)
	uv run $(EXAMPLE) $(ARGS)

live-test:  ## Run opt-in network tests (downloads a small HF model)
	PYTORCH_NETWORK_TESTS=1 uv run pytest -q -m network

check-all:  ## Verify formatting, lint, types, and tests
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy examples tests
	uv run pytest -q

test-makefile:  ## Execute every safe Makefile target for real
	uv run python tools/check_make_targets.py

clean:  ## Remove generated caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +