.DEFAULT_GOAL := help
.PHONY: help setup data inject lint test record eval api

help: ## Show the available targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

setup: ## Create .venv, install dependencies and the git hooks
	uv sync
	uv run pre-commit install

data: ## Download the public datasets into data/raw and verify checksums
	uv run python -m dq_copilot.datasets

inject: ## Inject known errors into the datasets for the evaluation (needs make data)
	uv run python -m dq_copilot.evaluation.inject

lint: ## Check lint (ruff) and formatting (black) without changing files
	uv run ruff check .
	uv run black --check .

test: ## Run the unit tests (no LLM calls)
	uv run pytest

record: ## Record real LLM answers for the replay tests (needs Ollama and make data)
	uv run python -m dq_copilot.llm.recording

eval: ## Run the evaluation suite with real LLM calls
	@echo "Not implemented yet: the evaluation suite arrives in phase 4." >&2
	@exit 1

api: ## Run the API locally
	@echo "Not implemented yet: the API arrives in phase 5." >&2
	@exit 1
