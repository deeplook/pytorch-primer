.DEFAULT_GOAL := help

EXAMPLE ?= examples/01_tensors.py

.PHONY: help install format lint test typecheck run check-all clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

install:  ## Create the locked environment and install all dependencies
	uv sync --all-groups

format:  ## Auto-format Python files
	uv run ruff format examples tests

lint:  ## Run Ruff lint checks
	uv run ruff check .

test:  ## Run the complete example smoke suite
	uv run pytest -q

typecheck:  ## Type-check examples and tests
	uv run mypy examples tests

run:  ## Run one lesson (override with EXAMPLE=examples/05_linear_regression.py)
	uv run $(EXAMPLE)

check-all:  ## Verify formatting, lint, types, and tests
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy examples tests
	uv run pytest -q

clean:  ## Remove generated caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +