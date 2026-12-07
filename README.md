# Data Quality Copilot

An LLM-powered assistant that profiles a dataset, proposes data quality rules as validated structured output, runs them and explains the anomalies it finds. It runs fully locally with [Ollama](https://ollama.com).

> **Status:** work in progress. Phases 1 (profiling, rule engine and report, no AI) and 2 (LLM with validated structured output, retries, call log and explanations) are complete; next is phase 3, tool calling. See [`docs/roadmap.md`](docs/roadmap.md).

## How it works

```
dataset (CSV / Parquet / DuckDB)
  → profiling
  → LLM with tool calling
  → JSON rules validated with Pydantic
  → rule execution
  → report with explained anomalies
```

The LLM never executes code. It can only propose rules from a fixed catalog (`not_null`, `unique`, `range`, `allowed_values`, `regex`, `type`, `row_count`), and every response is validated against a Pydantic schema before anything runs. Every LLM call is logged, and an evaluation suite measures how many injected errors the proposed rules catch across different models.

## Stack

Python 3.12, uv, Ollama, Pydantic v2, FastAPI, Docker, pytest, ruff, black, GitHub Actions.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and GNU Make (Linux or WSL2).

```bash
make setup   # create .venv, install dependencies and git hooks
make lint    # ruff + black checks
make test    # unit tests
make coverage  # unit tests with branch coverage, line by line
```

Run `make` to list all targets.

On every pull request, [GitHub Actions](.github/workflows/ci.yml) runs the lint and the unit tests and, in parallel, builds the Docker image and starts it to check that `/health` answers.

The LLM settings (Ollama URL, model, timeout) are read from `DQ_` environment variables or from a `.env` file: copy [`.env.example`](.env.example) to `.env` to change them.

## Data

`make data` downloads the public datasets listed in [`data/sources.toml`](data/sources.toml) into `data/raw/`, verifies their SHA-256 checksums and converts Excel files and the headerless Adult CSV to Parquet.

`make inject` writes copies of the datasets with known errors into `eval/data/` (nulls, out-of-range values, wrong formats, unexpected categories and duplicate rows), with the list of every injected error. The errors are configured in [`eval/injection.toml`](eval/injection.toml) with a fixed seed; [`eval/injected.json`](eval/injected.json) holds the counts and checksums, so a run that leaves it unchanged produced identical files.

`make eval` then asks every model for rules on every dataset with injected errors, with and without tool calling, five times with a different sampling seed each time (`--repeats`, starting from `DQ_SEED`), and saves the rules and call logs into a new `eval/results/<timestamp>/`; it then scores them (recall of the injected errors, false alarms on the source data, valid answers at the first attempt, tokens and latency) into `scores.jsonl` in the same folder, with their mean and spread over the repetitions in `summary.md`. `make score EVAL_OUT=<folder>` scores saved runs again without calling the LLM. The results are committed with their call logs; the measured numbers are in [`docs/metrics.md`](docs/metrics.md). It needs Ollama with the three models pulled.

To see the compact profile the LLM reads for a dataset:

```bash
uv run python -m dq_copilot.profiling data/raw/penguins/penguins.csv --null-values NA
```

To run a hand-written rule file and get the violations report (Markdown by default, `--format json` for the structured version):

```bash
uv run python -m dq_copilot.report data/raw/penguins/penguins.csv examples/rules/penguins.json --null-values NA
uv run python -m dq_copilot.report "data/raw/online_retail/Online Retail.parquet" examples/rules/online_retail.json
```

Add `--explain` to have the local LLM (Ollama, model from `DQ_MODEL`) explain every failed rule from its example rows. The explanations are added to the report, and every LLM call is appended to `logs/llm_calls.jsonl`:

```bash
uv run python -m dq_copilot.report "data/raw/online_retail/Online Retail.parquet" examples/rules/online_retail.json --explain
```

| Dataset | Source | License |
| --- | --- | --- |
| Online Retail | Chen, D. (2015). UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33 | CC BY 4.0 |
| Adult | Becker, B. & Kohavi, R. (1996). UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 | CC BY 4.0 |
| Palmer Penguins | Horst, A. M., Hill, A. P. & Gorman, K. B. (2020). palmerpenguins R package. https://allisonhorst.github.io/palmerpenguins/ | CC0 |

## API

`make api` starts the HTTP API on `http://127.0.0.1:8000` (`API_HOST` and `API_PORT` change it); the generated documentation is at `/docs`. Every request uploads its own dataset (CSV or Parquet), and the server keeps nothing between requests:

```bash
curl http://127.0.0.1:8000/health
curl -F file=@data/raw/penguins/penguins.csv -F null_values=NA http://127.0.0.1:8000/profile
curl -F file=@data/raw/penguins/penguins.csv -F null_values=NA http://127.0.0.1:8000/suggest-rules
curl -F file=@data/raw/penguins/penguins.csv -F null_values=NA -F rules=@examples/rules/penguins.json http://127.0.0.1:8000/check
```

`/suggest-rules` uses the compact profile by default; `-F mode=tools` lets the model explore the data with tools first, which in the evaluation found about as many errors for several times the tokens (see [`docs/metrics.md`](docs/metrics.md)). `/check` takes `-F explain=true` to add the LLM's explanation of every failed rule. The LLM calls wait for the answer: about 15 seconds for `/suggest-rules` on Penguins with `qwen3.5:9b`.

Errors come back as `{"detail": ...}`: 413 for a request larger than `DQ_MAX_UPLOAD_MB` (50 MB by default), 415 for a file that is not CSV or Parquet, 422 for a file or rule file that cannot be read (with the location of each rule error), 503 if Ollama cannot be reached, 504 if it does not answer in time and 502 for an error answer, such as a model that is not pulled. If the explanations of `/check` fail, the report still comes back, with `explanations: []` and the reason in `explanation_error`.

## Docker

The API and Ollama also run in Docker Compose, with nothing installed on the host but Docker:

```bash
make compose-up-gpu
```

```bash
make compose-down
```

`make compose-up-gpu` builds the API image, starts Ollama on the NVIDIA GPU (it needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)), pulls `DQ_MODEL` into the `ollama_models` volume and waits until the API answers on `http://127.0.0.1:8000` (`API_PORT` changes it); the `curl` commands above work unchanged. Without an NVIDIA GPU, `make compose-up` runs Ollama on the CPU, much slower. The first start downloads the model (6.6 GB for `qwen3.5:9b`); the next ones find it in the volume, which `make compose-down` keeps. The API reads the `DQ_` settings from `.env`, except the Ollama URL, and appends its LLM calls to `logs/llm_calls.jsonl` on the host.

The Ollama container publishes no port, so it does not clash with an Ollama installed on the host; the two share the GPU memory, though, so stop the host one (`sudo systemctl stop ollama`) while the containers run.

## License

[MIT](LICENSE)
