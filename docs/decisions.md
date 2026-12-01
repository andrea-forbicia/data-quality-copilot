# Decisions

Technical choices with their rationale and the alternatives that were rejected. Newest at the bottom.

## D1 - Python 3.12 (2026-11-30, step 0.3)

**Context:** the WSL2 system Python is 3.14 and has no `venv`/`ensurepip`.

**Decision:** Python 3.12, pinned in `.python-version` and `requires-python = ">=3.12,<3.13"`.

**Rationale:** it is mature and supported by all the planned libraries (Polars, Pydantic, FastAPI), and stable Docker base images are available.

**Rejected:** Python 3.14 (system). It is already installed, but some libraries could lack prebuilt wheels, and it would differ from the version used in Docker.

## D2 - uv for environment and dependencies (2026-11-30, step 0.3)

**Decision:** uv 0.13 manages the Python install, `.venv` and the `uv.lock` lockfile.

**Rationale:** one tool installs Python, creates the environment and pins every dependency in a lockfile, which makes installs reproducible locally and in CI (`uv sync --locked`). It is also fast.

**Rejected:** `venv` + `pip`. These are standard tools, but they need `sudo apt install python3.14-venv` and have no lockfile, so pinned versions would have to be maintained by hand.

## D3 - Polars for profiling and rule execution (2026-12-01, step 0.8.1)

**Decision:** Polars. DuckDB is used only to read DuckDB tables, which are converted to Polars DataFrames.

**Rationale:**
- Each catalog rule maps to a Polars expression (for example `range` → `pl.col(c).is_between(lo, hi)`). Values proposed by the LLM (column names, bounds, patterns) are passed as validated Python values and are never parsed as a language. This removes the SQL-injection class of risks and reinforces the "the LLM does not execute code" constraint.
- The seven rule types become small functions that are easy to unit test with tiny DataFrames.
- Polars reads CSV and Parquet natively.

**Rejected:** DuckDB as the main engine. Its strengths are standard SQL, native reads of CSV, Parquet and DuckDB files, and `SUMMARIZE` for a quick profile. However, rules would become SQL built from LLM output, which requires careful identifier quoting and parameter binding.

## D4 - Ollama models to compare (2026-12-01, step 0.8.2)

**Decision:**

| Model | Role | Size | Capabilities |
| --- | --- | --- | --- |
| `qwen3.5:9b` | general-purpose, recent | ~6.6 GB | tools, thinking, vision |
| `gemma4:12b` | general-purpose, recent | ~7.7 GB | tools, thinking, vision, audio |
| `llama3.1:8b` | older baseline | 4.9 GB | tools |

Sizes are as listed on the Ollama library pages on 2026-12-01.

**Rationale:**
- All three support tool calling and fit entirely in 16 GB of VRAM.
- `qwen3.5:9b` and `gemma4:12b` come from two different vendors and are also useful as everyday models for other Data & AI projects, since Ollama models are shared system-wide.
- `llama3.1:8b` is used only in the evaluation, to measure how much a recent model with thinking improves the results.

**Rejected:** `qwen3:8b` + `qwen3:14b` + `gemma4:12b`. This set would isolate the effect of model size within one family, but `qwen3` is a year older and less useful for other projects.

## D5 - Evaluation datasets (2026-12-01, step 0.8.3)

**Decision:**

| Dataset | License | Rows | Profile |
| --- | --- | --- | --- |
| [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) | CC BY 4.0 | 541,909 | dates, amounts, quantities, product descriptions, countries |
| [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) | CC BY 4.0 | 48,842 | categories, integers, missing values in `workclass` and `occupation` |
| [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) | CC0 | 344 | categories, measurements, NA values; small enough for fast prompt iteration |

**Rationale:** the three datasets have different shapes, as the roadmap asks (one with dates and amounts, one with categories), and include one tiny dataset for quick experiments. All are public with explicit licenses. The CC BY datasets require attribution in the README.

**Rejected:**
- NYC TLC trip records: no license is stated on the official page, and the files are large.
- Using only Online Retail and Adult: less variety, and no small dataset for fast iteration.

## D6 - Datasets fetched by a download script (2026-12-01, phase 1)

**Decision:** `make data` runs `python -m dq_copilot.datasets`. It downloads every source listed in `data/sources.toml` into `data/raw/<name>/` (git-ignored), checks each file against a pinned SHA-256 and extracts zip archives. The GitHub URL for Palmer Penguins is pinned to a commit, so the file cannot change.

**Rationale:**
- Git versions the way to get the data, not the data itself. The repository stays light.
- The checksum guarantees that everyone works on identical files, which keeps the "Reproducible" constraint.
- Source URLs and licenses are explicit in one committed file.
- The download is written to a `.part` file and renamed only after the checksum matches, so a broken or tampered download never looks valid. A second run skips files that are already verified.
- Only the standard library is used (`urllib`, `hashlib`, `zipfile`, `tomllib`), so no new dependency.

**Rejected:** committing the files to `data/raw/`. This works offline, but adds about 27 MB of binaries to the Git history forever, including the 22.6 MB Online Retail `.xlsx`.
