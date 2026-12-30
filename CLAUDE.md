# CLAUDE.md

Instructions for Claude Code in this repository. This file holds only what applies to every session; phases and checklists live in `docs/roadmap.md`.

## Project

**Data Quality Copilot:** an LLM-based assistant that analyzes a dataset, proposes data quality rules as structured output, runs them and explains the anomalies it finds. It is a small portfolio project for AI Engineer / Data & AI Engineer interviews.

Flow: dataset (CSV or Parquet) → profiling → LLM with tool calling → JSON rules validated with Pydantic → rule execution → report with explained anomalies → evaluation on datasets with known errors.

Skills to demonstrate: validated structured output, tool calling, evaluation and model comparison, guardrails, observability, containerized API.

## Current status

Update this section at the end of every session.

- **Current phase:** 6, environment update and move to qwen4
- **Last completed step:** 6.5
- **Next step:** 6.6. Phases 0-5 and a general code review (D53-D59) are done.
- **Open notes:** phase 7 (semicolon CSV files) is planned, on its own branch after the pull request of phase 6.

## How to work with me

The project is first of all a **learning** exercise: in an interview I must be able to explain every part and every choice without looking at the code.

1. **One phase and one step at a time**, in the order of `docs/roadmap.md`. Read only the current phase.
2. **Before each phase:** explain the new concepts in a few lines, point me to the official documentation to read (20-30 minutes at most) and flag the open choices.
3. **Technical choices:** propose two options with pros and cons and wait for my decision. Once I decide, you record it in `docs/decisions.md` (context, decision, rationale, rejected alternatives).
4. **Review:** check correctness, readability, tests and edge cases, and explain the reason behind every remark.
5. **After each step:** tests and lint green, box ticked in `docs/roadmap.md`, commit.
6. Do not add features outside the roadmap and do not invent commands, results or numbers. Real numbers go in `docs/metrics.md`; the README and the CV contain only measured values.

## Constraints

- **Zero cost, fully local.** LLMs run with Ollama, no paid APIs.
- **Public or synthetic data only.** No customer, employer or personal data.
- **The LLM does not execute code.** It proposes rules only from a fixed catalog of types (see below). The code that runs them is mine and never derives from LLM-generated text: no `eval`, `exec`, or generated SQL executed without validation.
- **Output is always validated.** Every LLM response goes through a Pydantic model; if invalid, it is retried up to a maximum number of attempts and then the error is logged.
- **Every LLM call is logged** (model, prompt, response, latency, tokens, validation outcome) in a JSONL log.
- **No secrets in the repository.** Only environment variables and a git-ignored `.env`, with a `.env.example`.
- **Reproducible.** Anyone who clones the repository can run everything with the commands in the README.

## Actions that require my explicit confirmation

- Deleting datasets, evaluation results or logs.
- Downloading Ollama models larger than 10 GB.
- `git push --force`, history rewrites, branch deletion.
- Using paid services or APIs.

## Development machine

- **Desktop PC:** Intel Core i7-12700K (12 cores, 20 threads), 32 GB RAM (24 GB for WSL2, D60), NVIDIA RTX 4060 Ti with 16 GB VRAM, 1 TB NVMe SSD.
- **System:** Windows; development and Ollama in WSL2; PyCharm as IDE; `.venv` virtual environment managed by uv.
- **Models:** pick models that Ollama runs on 16 GB of VRAM and that support tool calling. `qwen4:35b-iq2s` is 25 GB on disk: about 13 GB go to the GPU, the rest is mapped from the file (D60).
- **Watch out for:** LF line endings (`.gitattributes`); project and data on the WSL2 filesystem, not under `C:\`.

## Stack

Once a choice is made, replace the alternatives with the chosen tool and its version.

| Component | Tool | Status |
| --- | --- | --- |
| Language | Python 3.12 | decided |
| Environment and dependencies | uv 0.13 (`.venv`, `uv.lock`) | decided |
| Profiling and rule execution | Polars 2.2.0 (fastexcel 0.21.0 only in `make data`) | decided |
| LLM | Ollama 0.40.26 (CUDA): `qwen4:35b-iq2s` (JSON mode, installed by `make qwen4`), the only model in use since D64; `qwen3.5:9b`, `gemma4:12b`, `llama3.1:8b` only in the committed evaluations; temperature 0.3, fixed seed | decided |
| LLM client | `ollama` 0.6.4 Python library | decided |
| Configuration | pydantic-settings 2.16.3 (`DQ_` environment variables, `.env`) | decided |
| Validation | Pydantic 2.14.4 | decided |
| API | FastAPI 0.165.2, uvicorn 0.55.0, python-multipart 0.0.34 | decided |
| Container | Docker, Docker Compose | decided |
| Tests | pytest 9.2.0; httpx2 2.18.1 for FastAPI's TestClient; pytest-cov 7.1.0 (branch coverage) | decided |
| Code quality | ruff 0.17.6 (lint), black 26.10.1 (format), pre-commit 4.7.0 | decided |
| CI | GitHub Actions | decided |

No LLM frameworks (LangChain, LlamaIndex) in the main version: the goal is to understand what happens underneath.

## Rule catalog

The LLM may propose only these rule types, each with its parameters validated by Pydantic:

- `not_null`: the column has no null values (with an optional percentage threshold)
- `unique`: values are unique
- `range`: value between a minimum and a maximum
- `allowed_values`: value from an allowed list
- `regex`: value matches a regular expression
- `type`: expected data type
- `row_count`: number of rows within a range

Add a new type only after discussing it with me.

## Conventions

- **Language:** everything in the repository is in English: code, comments, commits, README and documentation. Communicate with me in Italian.
- **Python:** ruff and black, type hints on public functions, `logging` instead of `print`.
- **Tests:** pytest; every new module has at least one test. Unit tests never call the LLM: they use recorded or fake responses. Real calls live only in the evaluation suite.
- **Prompts:** in separate files under `prompts/`, versioned, never written inside the code.
- **Commits:** small, in the `type: description` format (`feat`, `fix`, `docs`, `test`, `chore`, `refactor`).
- **Branches and PRs:** one branch per feature and a pull request with a description, even when working alone.
- **Configuration:** no hard-coded values (model, Ollama URL, max attempts); dependencies with pinned versions.

## Commands

`Makefile` targets (run `make` alone to list them):

- `make setup`: `uv sync` and install the pre-commit hooks
- `make qwen4`: download `qwen4:35b-iq2s` from Hugging Face into `models/qwen4/` (25.5 GB, resumable, SHA-256 verified) and create it in the local Ollama; `make qwen4-download` only downloads it, for Docker
- `make data`: download the public datasets into `data/raw/`, verify their checksums and convert Excel files and the headerless Adult CSV to Parquet
- `make inject`: write the datasets with injected errors and the list of every error into `eval/data/` (needs `make data`); update `eval/injected.json`
- `uv run python -m dq_copilot.profiling FILE [--null-values NA] [--out PATH]`: write the compact JSON profile the LLM reads
- `uv run python -m dq_copilot.report DATASET RULES [--null-values NA] [--format markdown|json] [--out PATH] [--explain]`: run a rule file and write the violations report; `--explain` adds the LLM's explanation of every failed rule (real Ollama call)
- `vhs demo/demo.tape`: render the demo GIF of the README (needs VHS, the API running and Ollama; real LLM calls)
- `make lint`: ruff and black in check mode
- `make test`: unit tests, no LLM calls
- `make coverage`: unit tests with branch coverage and the missing lines (no threshold)
- `make record`: record real LLM answers into `tests/fixtures/llm/` for the replay tests (needs Ollama and `make data`; run it after changing a prompt version, a view, a schema or a tool; `--tasks` records only some tasks)
- `make eval`: ask the model (or those of `--models`) for rules on every dataset with injected errors, with and without tools, into a new `eval/results/<timestamp>/`, then score them (needs Ollama and `make inject`; real LLM calls). `--models`, `--modes`, `--datasets` on `python -m dq_copilot.evaluation.generate` run a part of the grid; `--repeats N` (default 5) sets the repetitions, with seeds from `DQ_SEED`
- `make score EVAL_OUT=eval/results/<timestamp>`: compute the metrics of saved runs again, no LLM call; writes `scores.jsonl` and the tables of `summary.md` in the folder
- `make api`: run the API locally on `API_HOST`:`API_PORT` (default 127.0.0.1:8000), docs at `/docs`; endpoints `/health`, `/profile`, `/suggest-rules`, `/check`
- `make compose-up-gpu` / `make compose-up`: build and start the API and Ollama in Docker Compose, Ollama on the NVIDIA GPU or on the CPU; the first run needs `make qwen4-download` and creates the model in the `ollama_models` volume. `make compose-down` stops them and keeps the volume
- Single test: `uv run pytest tests/path/test_file.py::test_name`

## Repository layout

```
src/dq_copilot/
  profiling/   dataset profile
  rules/       Pydantic rule models and execution
  llm/         client, tool calling, retries, call logging
  report/      anomaly report
  evaluation/  error injection, metrics and model comparison
  api/         FastAPI
  settings.py  runtime settings from DQ_ environment variables and .env
  logical_types.py  logical types shared by profile, LLM view and type rule
  datasets.py  download and verify the public datasets, convert Excel and headerless CSV to Parquet
data/
  sources.toml dataset manifest: URL, SHA-256, license
  raw/         downloaded files (git-ignored)
prompts/       versioned prompts
models/qwen4/  Modelfile and checksums of qwen4; its GGUF files are git-ignored
scripts/       qwen4.sh: download and create the model
logs/          JSONL log of every LLM call (content git-ignored)
examples/rules/ JSON rule files for the demo datasets, hand-written or proposed by the LLM
examples/reports/ sample report of the README
demo/          VHS script and demo GIF of the README
eval/          injection config and summary; data/ with injected errors (git-ignored); results
tests/
docs/          reference documents (see below)
```

## Reference documents

Read only when needed.

- `docs/roadmap.md`: phases, steps and checklists. Read only the current phase.
- `docs/decisions.md`: technical choices with rationale and rejected alternatives; also my study material for interviews, so explain the reasoning clearly.
- `docs/metrics.md`: real measured numbers.
- `docs/usage.md`: full usage reference (commands, configuration, datasets, evaluation, API, Docker); the README keeps only the overview.
