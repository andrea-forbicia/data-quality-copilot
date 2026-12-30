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
    D[("Dataset<br/>CSV or Parquet")] --> P["Profiling<br/>(Polars)"]
    P -- compact profile --> L["LLM on Ollama<br/>proposes rules"]
    L -. "explores" .-> T["Tools<br/>profile_column, sample_rows, test_rule"]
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
- **Two ways to propose rules.** The model starts from a compact profile of the dataset. By default it then explores the data with tool calls (column details, sample rows, trying a rule) within fixed limits on calls and context, and writes its rules. In `profile` mode it writes them from the profile alone, which is faster.
- **Every LLM call is logged** to a JSONL file: model, prompt, response, latency, tokens and validation outcome.
- **The same pipeline runs from the command line, a FastAPI service and the evaluation**, so the measured numbers describe the code the API serves.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with a model of your choice. From a clone of the repository:

```bash
make setup
```

Start the API with the name of a model you already have (`ollama list` shows them); to keep the choice, write it in a `.env` file instead (see [`.env.example`](.env.example)):

```bash
DQ_MODEL=llama3.1:8b make api
```

From another terminal, ask for rules on any CSV or Parquet file and keep the `rules` object of the answer (here with [jq](https://jqlang.org)):

```bash
curl -s -F file=@data.csv http://127.0.0.1:8000/suggest-rules | jq .rules > rules.json
```

Run them, on the same file or on a new batch, with an LLM explanation of every failed rule:

```bash
curl -F file=@data.csv -F rules=@rules.json -F explain=true http://127.0.0.1:8000/check
```

The interactive API documentation is at `http://127.0.0.1:8000/docs`.

**Which model:** any model in Ollama can be used, but the quality of the rules depends on it: the [evaluation](#evaluation-results) measured four. Without `DQ_MODEL` the API uses the best of them, `qwen4:35b-iq2s`, which was run on a GPU with 16 GB of memory; `make qwen4` installs it (25.5 GB to download). The default mode needs a model with tool calling; add `-F mode=profile` to `/suggest-rules` for the others.

**With Docker:** `make compose-up` runs the API in a container, still with the Ollama of your machine ([details](docs/usage.md#docker)).

[`docs/usage.md`](docs/usage.md) covers everything else: the public datasets, the command line, the evaluation, the configuration and the API errors.

## Sample report

`qwen4:35b-iq2s` explored the [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) dataset with tools and proposed 17 rules ([`examples/rules/penguins_llm.json`](examples/rules/penguins_llm.json)). Run on a new batch of the same data with injected errors, nine of them fail: five catch the injected errors, and the four on missing measurements catch two incomplete rows that the original dataset already has. An excerpt of the [full report](examples/reports/penguins_llm.md), with the failed rules only:

> 349 rows, 8 columns. 17 rules: 8 passed, 9 failed, 0 errors.
>
> | # | Rule | Column | Parameters | Outcome | Violating rows |
> | --- | --- | --- | --- | --- | --- |
> | 2 | not_null | species | max_null_pct=0.0 | **failed** | 5 (1.43%) |
> | 5 | allowed_values | island | values=Biscoe, Dream, Torgersen | **failed** | 5 (1.43%) |
> | 6 | not_null | bill_length_mm | max_null_pct=0.0 | **failed** | 2 (0.57%) |
> | 8 | not_null | bill_depth_mm | max_null_pct=0.0 | **failed** | 2 (0.57%) |
> | 10 | not_null | flipper_length_mm | max_null_pct=0.0 | **failed** | 2 (0.57%) |
> | 11 | range | flipper_length_mm | min=170, max=235 | **failed** | 5 (1.43%) |
> | 12 | not_null | body_mass_g | max_null_pct=0.0 | **failed** | 2 (0.57%) |
> | 13 | range | body_mass_g | min=2500, max=6500 | **failed** | 5 (1.43%) |
> | 15 | allowed_values | sex | values=male, female | **failed** | 5 (1.43%) |
>
> **11. range on flipper_length_mm: 5 (1.43%) violating rows**
>
> - **What:** The flipper_length_mm column has values of -190 and 2100, which fall far outside the expected range of 170–235 mm. The value -190 appears to be a sign error, and 2100 looks like a unit or decimal-place mistake.
> - **Likely cause:** The -190 values are probably a negation error (the true value may be 190), and the 2100 values are possibly a decimal-point shift (the true value may be 210 mm).
> - **Suggestion:** Correct the -190 values to 190 and the 2100 values to 210, or investigate the data pipeline for systematic sign and scaling errors that may affect more rows.

## Evaluation results

Three public datasets (Penguins, Adult, Online Retail) with errors injected cell by cell from a fixed seed: nulls, out-of-range values, wrong formats and unexpected categories. Each of the four models proposed rules on each dataset, with and without tools, five times with a different seed: 120 runs. Values are averaged over the datasets, then mean ± standard deviation over the five seeds.

| Model | Mode | Recall | False alarm rate | Valid at 1st attempt | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen4:35b-iq2s` | profile | 0.74 ± 0.03 | 0.19 | 100% | 3,231 | 7.0 |
| `qwen4:35b-iq2s` | tools | 0.90 ± 0.05 | 0.22 | 100% | 9,999 | 12.1 |
| `qwen3.5:9b` | profile | 0.60 ± 0.07 | 0.35 | 100% | 3,493 | 16.4 |
| `qwen3.5:9b` | tools | 0.60 ± 0.09 | 0.24 | 100% | 12,371 | 25.8 |
| `gemma4:12b` | profile | 0.56 ± 0.04 | 0.12 | 100% | 3,418 | 9.1 |
| `gemma4:12b` | tools | 0.56 ± 0.04 | 0.08 | 100% | 21,489 | 17.6 |
| `llama3.1:8b` | profile | 0.46 ± 0.11 | 0.26 | 100% | 2,953 | 9.8 |
| `llama3.1:8b` | tools | 0.26 ± 0.08 | 0.18 | 87% | 7,107 | 16.7 |

**Recall** is the share of injected errors that a proposed rule flags without also flagging the original value of the same cell, so a rule that flags everything scores nothing; the **false alarm rate** is the share of proposed rules that fail on the source dataset, before injection. Ollama 0.40.26 on an RTX 4060 Ti 16 GB.

- **`qwen4:35b-iq2s` finds the most errors**, 0.90 with tools: its worst seed (0.82) is better than the best seed of any other model (0.70). It is the default model ([D62](docs/decisions.md)).
- **Tools pay off only with the strongest model:** they take `qwen4:35b-iq2s` from 0.74 to 0.90 for 3.1 times the tokens and 5 more seconds, change nothing for `qwen3.5:9b` and `gemma4:12b`, and hurt `llama3.1:8b`. The API uses them by default ([D63](docs/decisions.md)).
- **`gemma4:12b` raises the fewest false alarms**, 0.08 with tools, but finds 0.56 of the errors.
- **Prompt v2 came from an error analysis** of the first evaluation, and raised the recall of `qwen3.5:9b` from 0.45 to 0.63 without tools and from 0.35 to 0.63 with tools (measured on Ollama 0.40.19).
- **The metric was corrected after a review:** the first version of the recall also rewarded rules that flag nearly every row, and gave 0.51 and 0.70 instead of 0.45 and 0.63 ([D53](docs/decisions.md)).

Every number comes from a committed folder of `eval/results/` and can be recomputed without calling the LLM. The results by dataset, the earlier evaluations and the setup are in [`docs/metrics.md`](docs/metrics.md).

## Limitations

- **Small evaluation:** three datasets and synthetic errors of five kinds. The datasets are public and well known, so a model may have seen them in training. Prompt v2 was written after looking at the misses on these same datasets, so the gain may be smaller on other data.
- **The false alarm rate is an upper bound:** a correct rule that catches an error already present in the source dataset counts as a false alarm.
- **Rules learned from one batch fit that batch:** the model reads ranges and allowed values from one profile, and the rules are meant for the data that arrives next. A legitimate value that the batch did not have is flagged too.
- **Tables up to about 60 columns:** the profile of every column goes into one prompt, and with the default context (`DQ_NUM_CTX=8192`) it is full at about that width. A wider table gets an explicit error, never a silently shortened prompt; a larger context needs more GPU memory.
- **A fixed catalog of seven rule types:** no rules across columns or tables, no checks over time; duplicate rows are not caught, because `unique` checks one column.
- **The explanations are written by an LLM** from a few example rows. They are a starting point to check, not a diagnosis.
- **The best results need a large model:** `qwen4:35b-iq2s` is 25.5 GB to download and was tried only on a 16 GB GPU. A smaller one such as `qwen3.5:9b` (6.6 GB) found fewer errors in the evaluation, and a model outside the evaluation may do better or worse.
- **A local, single-user service:** synchronous requests of about 10 to 20 seconds, no authentication, one model per server and uploads up to 50 MB by default.

## Documentation

- [`docs/usage.md`](docs/usage.md): commands, configuration, datasets, evaluation, API and Docker.
- [`docs/metrics.md`](docs/metrics.md): every measured number.
- [`docs/decisions.md`](docs/decisions.md): every technical choice with its rationale and the rejected alternatives.
- [`docs/roadmap.md`](docs/roadmap.md): phases and steps of the project.

## Stack

Python 3.12, uv, Polars, Ollama (`qwen4:35b-iq2s`, `qwen3.5:9b`, `gemma4:12b`, `llama3.1:8b`), Pydantic v2, FastAPI, Docker Compose, pytest, ruff, black, GitHub Actions. No LLM framework: the tool calling loop, the retries and the call log are written directly on the `ollama` client.

## License

[MIT](LICENSE). The datasets keep their own licenses, listed in [`docs/usage.md`](docs/usage.md#data).
