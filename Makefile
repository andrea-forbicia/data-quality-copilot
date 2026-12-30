.DEFAULT_GOAL := help
.PHONY: help setup qwen4 qwen4-download data inject lint test record eval score api coverage compose-up compose-up-gpu compose-down

# A new folder for each evaluation; `make score EVAL_OUT=...` scores an old one.
EVAL_OUT ?= eval/results/$(shell date -u +%Y%m%dT%H%M%SZ)
API_HOST ?= 127.0.0.1
API_PORT ?= 8000
# The API image runs as this user, so that it can write in logs/ (D57).
export HOST_UID ?= $(shell id -u)
COMPOSE_GPU = docker compose -f docker-compose.yml -f docker-compose.gpu.yml

help: ## Show the available targets
	@grep -E '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-15s %s\n", $$1, $$2}'

setup: ## Create .venv, install dependencies and the git hooks
	uv sync
	uv run pre-commit install

qwen4: qwen4-download ## Download qwen4:35b-iq2s (25.5 GB) and create it in the local Ollama
	scripts/qwen4.sh create

qwen4-download: ## Only download and verify the files of qwen4 (needed by compose-up)
	scripts/qwen4.sh download

data: ## Download the public datasets into data/raw and verify checksums
	uv run python -m dq_copilot.datasets

inject: ## Inject known errors into the datasets for the evaluation (needs make data)
	uv run python -m dq_copilot.evaluation.inject

lint: ## Check lint (ruff) and formatting (black) without changing files
	uv run ruff check .
	uv run black --check .

test: ## Run the unit tests (no LLM calls)
	uv run pytest

coverage: ## Run the unit tests and show the branch coverage, line by line
	uv run pytest --cov --cov-report=term-missing

record: ## Record real LLM answers for the replay tests (needs Ollama and make data)
	uv run python -m dq_copilot.llm.recording

eval: ## Ask every model for rules on every dataset, then score them (needs Ollama and make inject)
	uv run python -m dq_copilot.evaluation.generate --out $(EVAL_OUT)
	uv run python -m dq_copilot.evaluation.score $(EVAL_OUT)

score: ## Score saved evaluation runs again, no LLM call (EVAL_OUT=folder)
	uv run python -m dq_copilot.evaluation.score $(EVAL_OUT)

api: ## Run the API locally on API_HOST:API_PORT (default 127.0.0.1:8000), docs at /docs
	uv run uvicorn --factory dq_copilot.api.app:create_app --host $(API_HOST) --port $(API_PORT)

compose-up: ## Build and start the API and Ollama in Docker, on the CPU (needs make qwen4-download)
	docker compose up --build --detach --wait

compose-up-gpu: ## Same as compose-up, with Ollama on the NVIDIA GPU
	$(COMPOSE_GPU) up --build --detach --wait

compose-down: ## Stop and remove the containers (the model volume stays)
	docker compose down
