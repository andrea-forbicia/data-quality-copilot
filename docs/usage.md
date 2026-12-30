# Usage

The full reference for running the project: development commands, configuration, datasets, command line, evaluation, API and Docker. The [README](../README.md) has the overview and the quick start.

Requirements: [uv](https://docs.astral.sh/uv/) and GNU Make (Linux or WSL2); [Ollama](https://ollama.com) with a model for everything that calls the LLM. Docker is optional, to run the [API in a container](#docker).

## Development

```bash
make setup   # create .venv, install dependencies and git hooks
make lint    # ruff + black checks
make test    # unit tests, no LLM call
make coverage  # unit tests with branch coverage, line by line
```

Run `make` to list all targets. A single test runs with `uv run pytest tests/path/test_file.py::test_name`.

On every pull request, [GitHub Actions](../.github/workflows/ci.yml) runs the lint and the unit tests and, in parallel, builds the Docker image and starts it to check that `/health` answers and that the call log is written on the host.

The unit tests never call the LLM: they replay real answers recorded in `tests/fixtures/llm/`. After changing a prompt version, a view, a schema or a tool, `make record` records them again (it needs Ollama and `make data`).

## Configuration

The LLM settings (Ollama URL, model, temperature, seed, timeouts, retries, prompt versions) are read from `DQ_` environment variables or from a `.env` file: copy [`.env.example`](../.env.example) to `.env` to change them. Every variable is documented there, with its default. A variable set in the shell wins over `.env`.

`DQ_MODEL` is the only one with no default: write there any model of `ollama list` (D66, D69). The settings are read at start-up, so restart the API after a change. `qwen4:35b-iq2s`, the best of the evaluation, is not in the Ollama library: `make qwen4` downloads it from Hugging Face (25.5 GB), verifies its checksums and creates it in Ollama; the files in `models/qwen4/` can then be deleted. If no model is chosen, or it is not installed, the error lists the installed ones (D67).

## Data

`make data` downloads the public datasets listed in [`data/sources.toml`](../data/sources.toml) into `data/raw/`, verifies their SHA-256 checksums and converts Excel files and the headerless Adult CSV to Parquet.

| Dataset | Source | License |
| --- | --- | --- |
| Online Retail | Chen, D. (2015). UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33 | CC BY 4.0 |
| Adult | Becker, B. & Kohavi, R. (1996). UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 | CC BY 4.0 |
| Palmer Penguins | Horst, A. M., Hill, A. P. & Gorman, K. B. (2020). palmerpenguins R package. https://allisonhorst.github.io/palmerpenguins/ | CC0 |

`make inject` writes copies of the datasets with known errors into `eval/data/` (nulls, out-of-range values, wrong formats, unexpected categories and duplicate rows), with the list of every injected error. The errors are configured in [`eval/injection.toml`](../eval/injection.toml) with a fixed seed; [`eval/injected.json`](../eval/injected.json) holds the counts and checksums, so a run that leaves it unchanged produced identical files.

## Command line

The types of a CSV file are inferred from every row: a column where every value is an ISO date (`2024-01-31`) or datetime becomes one, and a column of numbers with leading zeros (`00123`) stays text. Other date formats, and a column with an impossible date, stay text; Parquet files keep their own types.

To see the compact profile the LLM reads for a dataset:

```bash
uv run python -m dq_copilot.profiling data/raw/penguins/penguins.csv --null-values NA
```

To run a rule file and get the violations report (Markdown by default, `--format json` for the structured version):

```bash
uv run python -m dq_copilot.report data/raw/penguins/penguins.csv examples/rules/penguins.json --null-values NA
uv run python -m dq_copilot.report "data/raw/online_retail/Online Retail.parquet" examples/rules/online_retail.json
```

Add `--explain` to have the local LLM (model from `DQ_MODEL`) explain every failed rule from its example rows. The explanations are added to the report, and every LLM call is appended to `logs/llm_calls.jsonl`:

```bash
uv run python -m dq_copilot.report "data/raw/online_retail/Online Retail.parquet" examples/rules/online_retail.json --explain
```

The sample report of the README, [`examples/reports/penguins_llm.md`](../examples/reports/penguins_llm.md), runs the rules that `qwen4:35b-iq2s` proposed with tools on the source Penguins dataset, [`examples/rules/penguins_llm.json`](../examples/rules/penguins_llm.json), on the copy with injected errors (D49). After `make data` and `make inject`:

```bash
uv run python -m dq_copilot.report eval/data/penguins/penguins.parquet examples/rules/penguins_llm.json --explain --out examples/reports/penguins_llm.md
```

The violations are the same at every run; the explanations come from the LLM and may change with the model or the hardware.

## Demo

The GIF of the README is rendered from the script [`demo/demo.tape`](../demo/demo.tape) with [VHS](https://github.com/charmbracelet/vhs) (D51, D52). VHS, `ttyd`, `ffmpeg` and `jq` are installed in WSL2 with apt, VHS from Charm's repository as its README describes. With the API running on `127.0.0.1:8000`, Ollama with `DQ_MODEL`, `make data` and `make inject`, from the repository root:

```bash
vhs demo/demo.tape
```

It takes about a minute and a half, because it waits for the real LLM answers, and writes `demo/demo.gif`. The rules and the explanations come from the LLM, so a new render may differ in its details.

## Evaluation

`make eval` asks the model, or every model given with `--models`, for rules on every dataset with injected errors, with and without tool calling, five times with a different sampling seed each time (`--repeats`, starting from `DQ_SEED`), and saves the rules and call logs into a new `eval/results/<timestamp>/`. It then scores them (recall of the injected errors, false alarms on the source data, valid answers at the first attempt, tokens and latency) into `scores.jsonl` in the same folder, with their mean and spread over the repetitions in `summary.md`. It needs Ollama with the model (`make qwen4`) and `make inject`. The committed comparison of four models used `--models` with the names of the other three, pulled with `ollama pull`.

`--models`, `--modes` and `--datasets` on `uv run python -m dq_copilot.evaluation.generate` run a part of the grid. `make score EVAL_OUT=<folder>` scores saved runs again without calling the LLM.

The results are committed with their call logs; the measured numbers are in [`metrics.md`](metrics.md).

## API

`make api` starts the HTTP API on `http://127.0.0.1:8000` (`API_HOST` and `API_PORT` change it); the generated documentation is at `/docs`. Every request uploads its own dataset (CSV or Parquet), and the server keeps nothing between requests. A CSV file must be UTF-8 and may be separated by commas or by semicolons, with decimal commas (`1,50`), as Excel writes it with Italian settings; the command line reads the same files (D65):

```bash
curl http://127.0.0.1:8000/health
curl -F file=@data/raw/penguins/penguins.csv -F null_values=NA http://127.0.0.1:8000/profile
curl -F file=@data/raw/penguins/penguins.csv -F null_values=NA http://127.0.0.1:8000/suggest-rules
curl -F file=@data/raw/penguins/penguins.csv -F null_values=NA -F rules=@examples/rules/penguins.json http://127.0.0.1:8000/check
```

`/suggest-rules` lets the model explore the data with tools by default, which with `qwen4:35b-iq2s` found the most errors in the evaluation; `-F mode=profile` uses the compact profile only, faster and with fewer tokens, and is the better choice with the other models (see [`metrics.md`](metrics.md)). `/check` takes `-F explain=true` to add the LLM's explanation of every failed rule. The LLM calls wait for the answer: about 10 seconds for `/suggest-rules` on Penguins with `qwen4:35b-iq2s`, plus the load of the model at the first call.

Errors come back as `{"detail": ...}`: 413 for a request larger than `DQ_MAX_UPLOAD_MB` (50 MB by default) or a Parquet file with more than `DQ_MAX_CELLS` cells (rows times columns, 50 million by default), 415 for a file that is not CSV or Parquet, 422 for a file or rule file that cannot be read (with the location of each rule error), 503 if Ollama cannot be reached, 504 if it does not answer in time and 502 for an error answer, such as a model that is not installed (the message lists the installed ones). If the explanations of `/check` fail, the report still comes back, with `explanations: []` and the reason in `explanation_error`.

## Docker

The API also runs in a container. The model does not: the container uses the Ollama of the machine (D66, D68).

```bash
make compose-up
```

```bash
make compose-down
```

`make compose-up` builds the image and waits until the API answers on `http://127.0.0.1:8000` (`API_PORT` changes it); the `curl` commands above work unchanged. The settings come from `.env`, and `DQ_MODEL` and `DQ_OLLAMA_URL` also from the shell. The LLM calls are appended to `logs/llm_calls.jsonl` on the host. `make` builds the image with your user ID, so that it can write there; if you run `docker compose` directly and `id -u` is not 1000, set `HOST_UID`.

The container shares the network of the host, so it reaches an Ollama that listens only on `127.0.0.1`, as it does by default, and the API too listens only on `127.0.0.1`. This was checked with Docker Engine on WSL2. Docker Desktop needs host networking enabled in its settings, and was not tried. The container and `make api` use the same port: stop one before starting the other.
