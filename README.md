# Data Quality Copilot

An LLM-powered assistant that profiles a dataset, proposes data quality rules as validated structured output, runs them and explains the anomalies it finds. It runs fully locally with [Ollama](https://ollama.com), and an evaluation on datasets with known errors measures how good the proposed rules are.

![Demo: the LLM proposes rules on a clean dataset, then the rules run on a batch with injected errors and the LLM explains each failure](demo/demo.gif)

_The demo cuts the two LLM waits, about 15 and 20 seconds on an RTX 4060 Ti; the second one is printed in the log line._

## The problem

Every table that feeds a report or a model needs checks: no nulls where a value is required, numbers in a plausible range, categories from a known list. Writing those checks by hand for every new dataset is slow, and the ones nobody thought of are the ones that let bad data through.

An LLM can read a profile of the data and propose the checks, but its output cannot be trusted as it is: it may invent columns, write malformed rules or answer with text that is not a rule at all. Running code an LLM wrote on your data is not an option either.

Data Quality Copilot lets the LLM propose rules only from a fixed catalog, validates every answer with Pydantic before anything runs, executes the rules with its own code, and measures on datasets with injected errors how many of those errors the proposed rules catch.

## How it works

```mermaid
flowchart LR
    D[("Dataset<br/>CSV, Parquet, DuckDB")] --> P["Profiling<br/>(Polars)"]
    P -- compact profile --> L["LLM on Ollama<br/>proposes rules"]
    L -. "tools mode" .-> T["Tools<br/>profile_column, sample_rows, test_rule"]
    T -. reads .-> D
    L -- JSON --> V{"Pydantic<br/>validation"}
    V -- "invalid: retry with the errors" --> L
    V -- valid rules --> E["Rule engine<br/>(Polars)"]
    D --> E
    E -- violations --> R["Report<br/>Markdown or JSON"]
    R -- failed rules --> X["LLM explains<br/>each failed rule"]
    X --> R
    L & X -. every call .-> G[("JSONL call log")]
```

- **The LLM never executes code.** It can only propose rules from a fixed catalog: `not_null`, `unique`, `range`, `allowed_values`, `regex`, `type` and `row_count`. A rule is data, never code: the engine that runs it is plain Polars code, with no `eval`, `exec` or generated SQL.
- **Every answer is validated.** The JSON must match a Pydantic schema and name existing columns. An invalid rule goes back to the model with its errors, up to `DQ_MAX_ATTEMPTS` calls; rules still invalid are dropped and reported.
- **Two ways to propose rules.** By default the model reads a compact profile of the dataset. In `tools` mode it first explores the data with tool calls (column details, sample rows, trying a rule) within fixed limits on calls and context, then writes its rules.
- **Every LLM call is logged** to a JSONL file: model, prompt, response, latency, tokens and validation outcome.
- **The same pipeline runs from the command line, a FastAPI service and the evaluation**, so the measured numbers describe the code the API serves.

## Quick start

With Docker and an NVIDIA GPU ([NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)), from a clone of the repository:

```bash
make compose-up-gpu
```

The first start pulls `qwen3.5:9b` (6.6 GB) into a Docker volume. Then ask for rules on any CSV or Parquet file and keep the `rules` object of the answer (here with [jq](https://jqlang.org)):

```bash
curl -s -F file=@data.csv http://127.0.0.1:8000/suggest-rules | jq .rules > rules.json
```

Run them, on the same file or on a new batch, with an LLM explanation of every failed rule:

```bash
curl -F file=@data.csv -F rules=@rules.json -F explain=true http://127.0.0.1:8000/check
```

The interactive API documentation is at `http://127.0.0.1:8000/docs`; `make compose-down` stops everything. Without an NVIDIA GPU, `make compose-up` runs Ollama on the CPU, much slower.

To run it without Docker, with [uv](https://docs.astral.sh/uv/) and Ollama installed:

```bash
make setup
```

```bash
ollama pull qwen3.5:9b
```

```bash
make api
```

[`docs/usage.md`](docs/usage.md) covers everything else: the public datasets, the command line, the evaluation, the configuration and the API errors.

## Sample report

`qwen3.5:9b` proposed eight rules on the [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) dataset ([`examples/rules/penguins_llm.json`](examples/rules/penguins_llm.json)). Run on a new batch of the same data with injected errors, four of them fail. An excerpt of the [full report](examples/reports/penguins_llm.md), which also lists example rows for every failed rule:

> 349 rows, 8 columns. 8 rules: 4 passed, 4 failed, 0 errors.
>
> | # | Rule | Column | Parameters | Outcome | Violating rows |
> | --- | --- | --- | --- | --- | --- |
> | 1 | allowed_values | species | values=Adelie, Gentoo, Chinstrap | passed | 0 (0.00%) |
> | 2 | allowed_values | island | values=Biscoe, Dream, Torgersen | **failed** | 5 (1.43%) |
> | 3 | range | bill_length_mm | min=32.1, max=59.6 | passed | 0 (0.00%) |
> | 4 | range | bill_depth_mm | min=13.1, max=21.5 | passed | 0 (0.00%) |
> | 5 | range | flipper_length_mm | min=172, max=231 | **failed** | 5 (1.43%) |
> | 6 | range | body_mass_g | min=2700, max=6300 | **failed** | 5 (1.43%) |
> | 7 | allowed_values | sex | values=male, female | **failed** | 5 (1.43%) |
> | 8 | range | year | min=2007, max=2009 | passed | 0 (0.00%) |
>
> **2. allowed_values on island: 5 (1.43%) violating rows**
>
> - **What:** Some penguins are recorded on islands like 'Atlantis', 'biscoe', or 'Torgersen Island', which do not match the expected values of 'Biscoe', 'Dream', or 'Torgersen'.
> - **Likely cause:** Data entry inconsistencies, such as typos (e.g., 'biscoe' vs 'Biscoe'), extra words (e.g., 'Torgersen Island'), or fictional names ('Atlantis') were introduced during data collection or cleaning.
> - **Suggestion:** Standardize the island names by trimming whitespace and removing suffixes like 'Island', then update the rule to include valid variations or correct the source data.

## Evaluation results

Three public datasets (Penguins, Adult, Online Retail) with errors injected cell by cell from a fixed seed: nulls, out-of-range values, wrong formats and unexpected categories. Each of the three models proposed rules on each dataset, with and without tools, five times with a different seed: 90 runs. Values are averaged over the datasets, then mean ± standard deviation over the five seeds.

| Model | Mode | Recall | False alarm rate | Valid at 1st attempt | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:9b` | profile | 0.63 ± 0.06 | 0.33 | 100% | 3,514 | 17.7 |
| `qwen3.5:9b` | tools | 0.63 ± 0.02 | 0.24 | 100% | 11,700 | 28.0 |
| `gemma4:12b` | profile | 0.56 ± 0.03 | 0.12 | 100% | 3,418 | 8.9 |
| `gemma4:12b` | tools | 0.56 ± 0.04 | 0.08 | 100% | 21,489 | 16.5 |
| `llama3.1:8b` | profile | 0.46 ± 0.11 | 0.26 | 100% | 2,953 | 9.9 |
| `llama3.1:8b` | tools | 0.26 ± 0.08 | 0.18 | 87% | 7,107 | 16.7 |

**Recall** is the share of injected errors that a proposed rule flags without also flagging the original value of the same cell, so a rule that flags everything scores nothing; the **false alarm rate** is the share of proposed rules that fail on the source dataset, before injection. Ollama 0.40.19 on an RTX 4060 Ti 16 GB.

- **Prompt v2 came from an error analysis** of the first evaluation and clearly raised the recall of `qwen3.5:9b` and `gemma4:12b`: `qwen3.5:9b` went from 0.45 to 0.63 without tools and from 0.35 to 0.63 with tools.
- **Tools do not pay off yet:** `qwen3.5:9b` and `gemma4:12b` reach the same recall with and without them, for 3.3 and 6.3 times the tokens, and `llama3.1:8b` does much worse with them. The API therefore uses the compact profile by default.
- **`gemma4:12b` raises the fewest false alarms** and is the fastest; `qwen3.5:9b` has the highest mean recall.
- **The metric was corrected after a review:** the first version of the recall also rewarded rules that flag nearly every row, and gave 0.51 and 0.70 instead of 0.45 and 0.63 ([D53](docs/decisions.md)).

Every number comes from a committed folder of `eval/results/` and can be recomputed without calling the LLM. The results by dataset, the v1 to v2 comparison and the setup are in [`docs/metrics.md`](docs/metrics.md).

## Limitations

- **Small evaluation:** three datasets and synthetic errors of five kinds. Prompt v2 was written after looking at the misses on these same datasets, so the gain may be smaller on other data.
- **The false alarm rate is an upper bound:** a correct rule that catches an error already present in the source dataset counts as a false alarm.
- **Rules learned from one batch fit that batch:** the model takes ranges and allowed values from the profile, so the rules pass on the data they came from and are meant for the data that arrives next. A legitimate new value is flagged too.
- **Tables up to about 60 columns:** the profile of every column goes into one prompt, and with the default context (`DQ_NUM_CTX=8192`) it is full at about that width. A wider table gets an explicit error, never a silently shortened prompt; a larger context needs more GPU memory.
- **A fixed catalog of seven rule types:** no rules across columns or tables, no checks over time; duplicate rows are not caught, because `unique` checks one column.
- **The explanations are written by an LLM** from a few example rows. They are a starting point to check, not a diagnosis.
- **A local, single-user service:** synchronous requests of 10 to 30 seconds, no authentication, one model per server and uploads up to 50 MB by default.

## Documentation

- [`docs/usage.md`](docs/usage.md): commands, configuration, datasets, evaluation, API and Docker.
- [`docs/metrics.md`](docs/metrics.md): every measured number.
- [`docs/decisions.md`](docs/decisions.md): every technical choice with its rationale and the rejected alternatives.
- [`docs/roadmap.md`](docs/roadmap.md): phases and steps of the project.

## Stack

Python 3.12, uv, Polars, Ollama (`qwen3.5:9b`, `gemma4:12b`, `llama3.1:8b`), Pydantic v2, FastAPI, Docker Compose, pytest, ruff, black, GitHub Actions. No LLM framework: the tool calling loop, the retries and the call log are written directly on the `ollama` client.

## License

[MIT](LICENSE). The datasets keep their own licenses, listed in [`docs/usage.md`](docs/usage.md#data).
