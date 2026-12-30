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

**Decision:** Polars. The plan was to use DuckDB only to read DuckDB tables, but it was never needed and is not a dependency (D59).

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

## D7 - Excel converted to Parquet in `make data` (2026-12-01, step 1.1)

**Context:** UCI Online Retail ships as a 22.6 MB `.xlsx`. Polars reads Excel only through the extra `fastexcel` library.

**Decision:** `make data` converts every downloaded `.xlsx` to a Parquet file next to it, once. The profiler and the rule engine read only CSV and Parquet.

**Rationale:**
- The slow Excel parse happens once; reading the Parquet copy is much faster on every later run.
- Parquet stores the column types, so every run sees the same schema.
- The rest of the code supports one format fewer.
- Lesson learned while doing it: by default Polars infers Excel column types from the first rows only. `InvoiceNo` starts with numbers, so it was read as an integer and the 9,288 cancellation invoices (`C536379`, ...) silently became nulls. The conversion therefore infers types from all rows (`infer_schema_length=None`), and so does the CSV reader. A silent data loss like this is exactly the kind of problem the project wants to catch.

**Rejected:** reading `.xlsx` directly in the profiler with `pl.read_excel`. It is simpler, but every run re-parses the Excel file and a fourth input format is added outside the planned flow.

## D8 - Dataset profile as Pydantic models (2026-12-01, step 1.1)

**Decision:** `DatasetProfile`, `ColumnProfile` and `ValueCount` in `dq_copilot.profiling.profile` are frozen Pydantic models.

**Rationale:**
- Step 1.2 needs the profile as JSON: Pydantic serializes dates, datetimes and decimals with `model_dump_json`, with no hand-written conversion.
- The rules in step 1.3 also use Pydantic, so the project uses one modelling tool.
- The field types document the profile shape; `frozen=True` stops code from changing a profile after it is computed.

**Rejected:** standard-library dataclasses (like `Source` in `datasets.py`). They are lighter, but the JSON serialization of non-JSON types would have to be written by hand.

**Profile choices worth knowing:**
- Nulls are counted once, in `null_count` and `null_pct`; every other statistic ignores them (`distinct_count` does not count null as a value).
- `min` and `max` only for numeric and temporal columns: the alphabetical minimum of a text column says little.
- Most frequent values are sorted by count, with ties broken by value, so the profile is identical on every run.
- Nested, binary and object columns get only counts, no values.
- Missing-value markers such as `NA` are passed explicitly (`null_values`); there is no default list, because `NA` can be a real value (Namibia's country code).

## D9 - Separate compact view of the profile for the LLM (2026-12-01, step 1.2)

**Context:** the full profile as JSON was already small (2,947 characters for Online Retail), but it carried noise for a model: percentages such as `0.5813953488372093`, type names such as `Datetime(time_unit='ms', time_zone=None)`, and fields that are empty or derivable (`null_count` from `null_pct` and the row count).

**Decision:** `dq_copilot.profiling.llm_view` builds a separate `LlmProfile` from the `DatasetProfile` and writes it as JSON with no extra whitespace (`to_llm_json`). The view:
- rounds percentages to 2 decimals;
- keeps only the base type name (`Datetime`, `Int64`, `String`), so it does not decide in advance how the `type` rule will name types (step 1.3). Replaced by logical types in D11;
- truncates text values longer than 80 characters;
- leaves out the most frequent values when no value repeats (top count 1, as in an ID column), because they are then an arbitrary sample;
- leaves out empty fields.

With these rules Online Retail goes from 2,947 to 2,595 characters and Palmer Penguins from 2,208 to 1,874.

**Rationale:**
- The full profile stays exact for the rule engine and the report.
- The view belongs to the prompt: it can change with the prompt versions (and be compared in the evaluation of phase 4) without touching the profile or its tests.
- Fewer tokens and less noise help small local models.

**Rejected:** rounding and truncating inside the profile models (Pydantic serializers). It means one schema and less code, but the code would lose precision and every prompt change would change the profile too.

**Known limit:** examples are the first distinct values, so they can miss a minority format. In Online Retail the examples of `InvoiceNo` are all numeric and do not show cancellation invoices such as `C536379`. To revisit when evaluating the proposed `regex` rules.

## D10 - Command-line export of the profile (2026-12-01, step 1.2)

**Decision:** `python -m dq_copilot.profiling FILE [--null-values NA ...] [--out PATH]` writes the compact JSON to standard output or to a file.

**Rationale:** it shows exactly what the LLM will read, which is useful when iterating on prompts, with no hand-written scripts.

**Rejected:** only the Python function `to_llm_json`. Less code, but looking at the JSON would need a throwaway script until the API of phase 5.

## D11 - Logical types for the `type` rule (2026-12-01, step 1.3)

**Decision:** the `type` rule names types from a closed list of logical types: `integer`, `float`, `decimal`, `string`, `boolean`, `date`, `datetime`, `time`, `duration` (`dq_copilot.logical_types`). A function maps every Polars type to one of them (Int8 ... UInt64 → `integer`, Categorical and Enum → `string`; nested, binary and object types have none). The profile stores both the exact Polars type and the logical type, and the LLM view now shows the logical type (`other` when there is none), so the model reads the same names it must write.

**Rationale:**
- Nine stable names are easy for a small model, and the JSON schema lists them as an enum, so any other name is rejected by validation.
- The rule checks what matters for quality (is this column numbers, text, dates?), not the storage width: a column read as Int32 instead of Int64 is not a data error.
- Rules do not depend on the library: the same rule file would work with another engine.

**Rejected:** Polars type names (`Int64`, `Float64`, `String`, `Datetime`...). They match the profile with no mapping, but the LLM could propose `Int32` for an `Int64` column and create false errors, and the rules would be tied to Polars.

## D12 - Regex rules validated and run with the Polars engine (2026-12-01, step 1.3)

**Decision:** a `regex` pattern uses the syntax of the Polars regex engine (the Rust `regex` crate). The Pydantic model compiles it with Polars during validation and rejects it if it does not compile. The value must match as a whole: the engine wraps the pattern as `^(?:pattern)$`. Patterns are limited to 500 characters.

**Rationale:**
- The pattern is checked by the same engine that will run it, so a rule that passes validation cannot fail at run time because of its syntax.
- The Rust engine always runs in linear time. A badly written pattern cannot hang the program (ReDoS, "catastrophic backtracking"), which matters because the pattern comes from an LLM.
- Matching the whole value is what a format rule means: `[0-9]{6}` should reject `C536379`, not find six digits inside it.

**Rejected:** Python's `re` module. Its syntax is the one models know best (look-around, backreferences), but running it row by row on 541,909 rows is slow and a backtracking pattern could block the program.

**Trade-off to watch:** models often write Python-style regexes; patterns with look-around will be rejected and must be retried (phase 2).

## D13 - Strict validation of rule values (2026-12-01, step 1.3)

**Context:** a quick test showed that Pydantic's default ("lax") conversion changes the meaning of values without an error: JSON `true` becomes `1` in a number field, and the string `"12"` becomes the datetime 1970-01-01 00:00:12 (read as a Unix timestamp), even with strict date types.

**Decision:** rule values are validated strictly:
- numbers must be JSON numbers (no booleans, no numeric strings, no NaN or infinity);
- dates and datetimes must be ISO strings (`YYYY-MM-DD`, `YYYY-MM-DDTHH:MM:SS`), parsed by our own code; datetimes with a time zone are rejected, because the datasets have none;
- `min` and `max` of a `range` must be of the same kind (numbers, dates or datetimes) and `min <= max`;
- unknown fields are rejected (`extra="forbid"`), so an invented parameter such as `"where"` is an error, not silently ignored;
- the `rule` field selects the model (a discriminated union), so each rule validates only its own parameters and errors point to the right one.

**Rationale:** the rules come from an LLM. A value the model got wrong must fail validation (and be retried), never become a different, plausible-looking rule.

## D14 - A rule that does not fit the dataset gets the outcome `error` (2026-12-01, step 1.4)

**Decision:** every rule ends with one of three outcomes: `passed`, `failed` (the data breaks the rule) or `error` (the rule cannot run on this dataset: missing column, or a column type the rule does not support, with the reason in `message`). An `error` never stops the other rules.

**Rationale:**
- One wrong rule from the LLM should not throw away the whole report.
- `failed` is a problem in the data, `error` is a problem in the rule. Keeping them apart lets the evaluation (phase 4) count how many proposed rules were unusable for each model.

**Rejected:** failing fast, checking every rule before running any and raising an exception on the first bad one. Simple and strict, but one bad rule out of 20 would discard all the results.

**Engine notes:**
- The engine checks that rule and column types fit before running. This is necessary, not defensive: Polars compares an integer column with a date without any error, so a `range` with date bounds on a numeric column would silently "pass".
- Nulls are handled only by `not_null`; every other rule ignores them, so a missing value is never counted twice.
- `unique` counts every row involved in a duplicate (both copies), not only the second one.
- `type` and `row_count` check the whole column or dataset, so they have no violating rows (`violating_rows` is None) and explain the result in `message`.
- `allowed_values` with both integers and decimals on an integer column compares everything as floats.
- Tests fail on any warning (`filterwarnings = ["error"]`): a deprecation in Polars (`is_in` with a Series of the same type) was found this way and fixed before it could break.

## D15 - Violating rows shown as whole rows (2026-12-01, step 1.4)

**Decision:** for a failed rule the result keeps the first 5 violating rows, each with its position in the dataset (from 0) and all its values.

**Rationale:** the context explains the anomaly, which is what phase 3 asks the LLM to do. On Online Retail, the first row that breaks `Quantity >= 1` has `InvoiceNo` `C536379` and `Description` `Discount`: it is a cancellation, not a typo. The first negative `UnitPrice` has `Description` `Adjust bad debt`.

**Rejected:** only the position and the value of the checked column. Compact, but the LLM would have no context to explain why the value is anomalous.

**To watch:** on datasets with many columns the examples get long; if needed, the LLM view can trim them later without changing the engine.

## D16 - Report as a JSON model with a Markdown view (2026-12-01, step 1.5)

**Decision:** `dq_copilot.report` builds a `Report` Pydantic model (dataset name, size, column names, a summary of outcomes and every `RuleResult`). It is written as JSON, or rendered as Markdown by `to_markdown`: one summary line, a table with one row per rule, and a table of example rows for each failed rule. The command `python -m dq_copilot.report DATASET RULES` writes Markdown by default and JSON with `--format json`.

**Rationale:**
- The JSON is what the next phases read: the LLM explains the anomalies (phase 3), the evaluation counts outcomes (phase 4), the API returns it (phase 5).
- The Markdown is for people, and costs little because the results were already Pydantic models.
- The JSON is the source of truth; the Markdown only presents it.

**Rejected:** Markdown only. Less code and literally what the roadmap asks, but a structured format would be needed anyway from phase 3.

**Markdown details:** table cells are kept on one line, truncated to 60 characters, and pipes are escaped (a regex such as `A|B` would otherwise split the cell). A share of violating rows below 0.01% is shown as `<0.01%`, so 2 bad rows out of 541,909 do not look like zero. The rule file is validated before the dataset is read, so a broken rule file fails fast.

## D17 - Hand-written rule files in `examples/rules/` (2026-12-01, step 1.5)

**Decision:** hand-written rule files for the demo datasets live in `examples/rules/` (`online_retail.json`, `penguins.json`) and are used in the README.

**Rationale:** the folder has one clear purpose (a demo of the phase 1 result: dataset + hand-written rules → report), and `eval/` stays free for the evaluation design of phase 4.

**Rejected:** `eval/rules/`, as reference rules written by a person to compare with the LLM's. They might become that, but choosing now would anticipate a phase 4 decision and mix demo and evaluation.

## D18 - Rule semantics on edge cases (2026-12-01, step 1.6)

**Context:** step 1.6 added tests for the edge cases of each rule type. Probing them first found two bugs in the engine; both new tests fail on the old code and pass on the fixed one.

**Fixed:**
- **NaN in `range`.** Polars treats NaN as larger than every number, so NaN broke a `max` bound but passed a `min` bound. Now NaN always violates a `range`: it is in no interval.
- **Large integers in `allowed_values`.** A list mixing integers and decimals on an integer column was compared as floats, which cannot tell 2^53 from 2^53 + 1 (IDs can be that large). Now, on an integer column, decimals with a fractional part are dropped (they can never match) and the rest is compared exactly as integers.

**Documented behaviour (tested, not changed):**
- NaN is a float value, not a missing one: `not_null` does not count it; `range` catches it.
- Floats are compared exactly in `allowed_values`: `0.1 + 0.2` is `0.30000000000000004`, so it is not in `[0.3]`. Use `range` for float columns.
- `unique` on text is case-sensitive (`a` and `A` are different values).
- `regex` treats the empty string as a value (it must match), and `\w` matches accented letters (`Zürich`).
- An alternation such as `A|B` is anchored as a whole (`^(?:A|B)$`): `AB` and `xB` are violations.
- `type` sees Categorical columns as `string`, and nested columns as `other`.

## D19 - Official `ollama` Python library as LLM client (2026-12-02, step 2.1)

**Decision:** `dq_copilot.llm.client.OllamaClient` wraps `ollama.Client` (0.6.4). It reads model, URL and timeout from the settings, measures the latency, and returns an `LlmResponse` with the text, the thinking (if any), the input and output token counts and the latency. Every failure (Ollama not running, wrong URL, timeout, model not pulled) becomes an `LlmError`, so callers handle one exception type. The underlying `ollama.Client` can be replaced, so unit tests use a fake and never call the LLM.

**Rationale:**
- It is a thin client, not a framework: one call to `/api/chat`, typed responses (Pydantic models), and it accepts a JSON schema in `format` for structured output (step 2.3).
- Less transport code to write leaves the effort on what the project wants to show: validation, retries and logging.
- Nothing is hidden for observability: the JSONL log (step 2.5) records request and response.

**Rejected:** direct HTTP calls to `/api/chat` with `httpx`. Full control and the protocol explained with no intermediary, but request building, response parsing and HTTP error handling would be written and tested by hand.

**Observed while trying it (not metrics):** with no `think` option, `qwen3.5:9b` and `gemma4:12b` already return a reasoning trace, so thinking is on by default for them; `llama3.1:8b` has none. Whether to keep it on is a step 2.3 decision.

## D20 - Settings with pydantic-settings (2026-12-02, step 2.1)

**Decision:** `dq_copilot.settings.Settings` reads `DQ_OLLAMA_URL`, `DQ_MODEL` and `DQ_REQUEST_TIMEOUT_S` from environment variables or a git-ignored `.env`; `.env.example` lists every variable with its default, and a test checks that it stays complete. Environment variables win over `.env`.

**Rationale:**
- Values are validated at start-up: a malformed URL, a timeout of `abc` or `0`, or an empty model name fail immediately, not in the middle of a run.
- It is the same tool (Pydantic) used everywhere else in the project.
- It meets the "no secrets, `.env` + `.env.example`" and "no hard-coded values" constraints with no hand-written parsing.

**Rejected:** `os.environ` with a small dataclass. No dependency, but type conversion, validation and reading `.env` would be hand-written.

## D21 - Versioned prompt templates in `prompts/` (2026-12-02, step 2.2)

**Context:** the rule proposal prompt must live outside the code, and every logged call (step 2.5) and every evaluation run (phase 4) must say exactly which prompt produced an answer.

**Decision:**
- **One folder per version.** `prompts/propose_rules/v1/` holds `system.md` (role, how to choose rules, the rule catalog, the answer format) and `user.md` (the request with the compact profile). A change to a prompt creates `v2`; `v1` stays. The prompt id written in the logs is `propose_rules/v1`. The version in use comes from `DQ_RULES_PROMPT_VERSION`, the folder from `DQ_PROMPTS_DIR`.
- **`string.Template` placeholders.** `$profile` is filled by the caller and `$$` writes a literal dollar sign. `dq_copilot.llm.prompts.load_prompt` checks the templates when it loads them (a lone `$` fails at once, not at the first call). `Prompt.messages` rejects missing and unexpected values, so a typo in a placeholder name is an error, not an empty field. Prompt name and version must be simple names (`v1`, `v2`, ...), because they become a path.
- **System and user messages.** The fixed instructions go in the system message and the data of one request in the user message.
- **Hand-written catalog, guarded by tests.** The prompt explains each rule type in prose, with when to use it and its pitfalls. Tests check that every rule type of the `Rule` union, every one of its parameters and every logical type appear in the prompt, and that the answer example in the prompt validates as a `RuleSet` and uses every rule type.

**Rationale:**
- Side-by-side versions let phase 4 run `v1` and `v2` in the same evaluation without a git checkout, and the id in the logs cannot drift from the file that was used.
- `string.Template` is in the standard library and has no logic: the prompt stays plain text, easy to read and to compare between versions.
- The prompt explains *meaning*, which a JSON schema cannot: for example, that the data may already contain errors, so observed minimums are evidence and not the rule; that `unique` is for identifiers only; that a regex is anchored automatically and has no look-around. The schema of step 2.3 constrains only the *shape* of the answer.
- The tests keep the prose in step with the Pydantic models, which was the only advantage of generating the catalog from code.

**Rejected:**
- Jinja2 templates: loops and conditions are not needed here, it would be one more dependency, and logic inside the prompt makes it harder to read and to compare.
- A single prompt file versioned only by git: no duplicated text, but running an old version needs a checkout, and a version number written by hand is easy to forget.
- A catalog generated from the models' docstrings and field descriptions: always in sync, but part of the prompt text would live in the code, against the "prompts in `prompts/`" rule, and there would be less room for usage advice.

**Prompt v1 choices:** the answer example uses an invented dataset (orders), not a demo dataset, so the model is not handed rules for the data it will see. It says how to escape a backslash in JSON (`"\\d{6}"`), a likely source of invalid answers. Whether the prompt works on the real models is measured from step 2.3 on, not assumed here.

## D22 - Structured output from the Pydantic schema, `rule` first, thinking off (2026-12-02, step 2.3)

**Context:** Ollama accepts a JSON schema in `format` and turns it into a grammar: at every step the model can only pick tokens that keep the answer inside that shape (constrained decoding). A first try on Penguins with `RuleSet.model_json_schema()` as it was gave a surprise: all three models proposed only `row_count` rules, repeated. The grammar also fixes the **order of the properties**. In every column rule `column` came before `rule` (inherited from `ColumnRule`), while the prompt shows `rule` first. When a model started a rule with `"rule"`, the only branch of the grammar that allowed it was `RowCountRule`. With `rule` moved first, all three models proposed varied rules (`not_null`, `allowed_values`, `range`, `type`, ...).

**Decision:**
- **The schema is derived from the models, unchanged.** `dq_copilot.llm.propose.rule_set_schema()` returns `RuleSet.model_json_schema()`. `propose_rules(client, prompt, profile_json)` fills the prompt, sends the schema, parses the answer with `RuleSet.model_validate_json` and returns a `Proposal` (prompt id, response, rules). A test checks that `rule` is the first property of every rule type.
- **`rule` first in the models.** `BaseRule` declares `rule: str` as its first field and each rule type narrows it to its own `Literal`, so Pydantic keeps it in first position.
- **Generation settings, not hard-coded:** `DQ_TEMPERATURE` (default 0, 0.3 since D36), `DQ_THINK` (default false), `DQ_NUM_CTX` (default 8192), `DQ_NUM_PREDICT` (default 4096).
- **A truncated answer is an error.** If Ollama stops with `done_reason="length"`, the client raises `LlmError`: half a JSON object is not an answer.

**Rationale:**
- Structured output fixes the *shape*: the answer always parses as JSON with the right fields and rule types. It cannot express the *meaning*: `min <= max`, a regex that compiles, an ISO date without a time zone. Pydantic stays the judge, and the retry of step 2.4 handles what it rejects. In the trial, `qwen3.5:9b` on Online Retail wrote a datetime ending in `Z`: a valid string for the grammar, rejected by the model. *(Corrected in D23: the grammar itself forced the `Z`.)*
- Reordering the models keeps a single source of truth: no code rewrites the schema, and rule files and reports also show `rule` first.
- **Thinking off by default:** in the first try `gemma4:12b` with thinking spent the whole context on reasoning and returned empty content. Without thinking, answers are faster and use fewer tokens. It stays a setting, so phase 4 can measure the quality with and without it. `llama3.1:8b` accepts `think=false` and refuses `think=true` (an `LlmError`).
- **Context and output limit:** Ollama's default context (4096 tokens) holds prompt *and* answer. With a ~2,000-token prompt, `gemma4:12b` was cut in the middle of the JSON. Without an output limit, `llama3.1:8b` once repeated rules until the 600 s timeout. 8192 tokens of context leave room for larger profiles, and a limit turns a loop into a fast error.
- **Temperature 0:** answers as repeatable as possible, which helps evaluation and debugging. *Changed by D36:* temperature 0.3 with a fixed seed keeps the repeatability and lets the evaluation measure the variability.

**Rejected:**
- Rewriting the schema in code to move `rule` first: the models stay untouched, but the schema would no longer be derived only from them, and the fix would hide in a transformation.
- Thinking on by default: maybe better rules (not measured), but slower, and it needs more context and a higher output limit.

**Observed in the trial (one run each, not metrics):** with the default settings all three models returned rules that validate on Penguins, and so did `gemma4:12b` and `llama3.1:8b` on Online Retail. Some rules are semantically weak (for example `unique` on `species` from `llama3.1:8b`): measuring this is the job of phase 4.

## D23 - Per-rule validation, retry with the errors, columns checked, datetime schema fixed (2026-12-02, step 2.4)

**Context:** step 2.3 sends the `RuleSet` schema to Ollama, which fixes the shape of the answer but not its meaning. Step 2.4 validates every answer with Pydantic and, when it is invalid, sends the errors back to the model, up to a configurable number of attempts.

**Decision:**
- **Per-rule validation.** `check_answer` reads the `rules` list and validates every rule on its own (`TypeAdapter(Rule).validate_json`, the same strict checks as a rule file). The valid rules are kept; each error becomes one line the model can act on, such as `rules[1].range: min must not be greater than max`. An answer that is not even a JSON object with a `rules` list is one error and no rules.
- **Retry as a continuation of the conversation.** If an answer has errors, the next call adds the model's answer as an assistant message and the errors as a user message (`prompts/propose_rules/v1/retry.md`), asking for the whole corrected list. After `DQ_MAX_ATTEMPTS` calls (default 3) the valid rules of the last answer are kept (since D55, of the best one), and the errors of the rejected ones are logged at ERROR level and returned in `Proposal.rejected`. `Proposal.attempts` keeps every response with its errors, ready for the JSONL log of step 2.5.
- **Only validation errors are retried.** An `LlmError` (Ollama not running, missing model, timeout, truncated answer) stops at once: the same request would fail the same way.
- **Columns checked against the dataset.** `ColumnRule` checks `column` against a list passed as Pydantic validation context (`{"columns": [...]}`), so an invented or misspelled column (`customerid` for `CustomerID`) is a validation error the model can correct. Without context, as for a hand-written rule file, the check is skipped and the engine reports the column as before. `propose_rules` now takes the `LlmProfile` and gets the column names from it.
- **Datetime bounds have their own JSON schema.** The datetime branch of `Bound` declares `{"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(:[0-9]{2})?$"}` with `WithJsonSchema`, instead of Pydantic's default `"format": "date-time"`.

**Rationale:**
- Per rule, as in D14: one badly written date must not discard 14 good rules. The valid rules are what the user needs, and the rejected ones stay visible.
- The model corrects better when it sees its own answer and a precise error. At temperature 0 the same prompt would give the same answer: the retry works because the conversation changes.
- The column check is a cheap guardrail. It goes slightly beyond the letter of step 2.4 (the models alone would not catch it), but without it an invented column would reach the engine with no chance of correction.
- **The datetime bug.** The first real trial with retries showed `qwen3.5:9b` repeating a datetime ending in `Z` on Online Retail across all three attempts, even after an explicit error message. Cause: `"format": "date-time"` is RFC 3339, and Ollama turns it into a grammar where a time zone is mandatory. Asked to return `2011-12-09T12:50:00` with "NO time zone", `llama3.1:8b` still wrote `...Z`. The schema and the validator disagreed, so no answer with a datetime bound could ever be valid. With the pattern, the same request returns `2011-12-09T12:50:00` even when the `Z` is asked for explicitly. A test checks that the schema has no `date-time` format. The error message also says how to fix the value (`write YYYY-MM-DDTHH:MM:SS with no offset and no Z`).

**Rejected:**
- All or nothing: the answer is valid only if the whole `RuleSet` is. Simpler and stricter, but one bad rule would cost all the others.
- Only the Pydantic models, with no column check: the letter of step 2.4, but the model would never get a chance to correct an invented column.
- Accepting `Z` and dropping it: no schema change, but it assumes that UTC means the dataset's local time, allows the same rule to be written in two ways, and would still reject other offsets.

**Observed in the trial (one run each, not metrics):** with the datetime fix, all three models returned only valid rules at the first attempt on both Penguins and Online Retail. The retry path is covered by unit tests with fake answers; the real trials did not need it after the fix.

## D24 - JSONL call log written by the caller, with full messages (2026-12-02, step 2.5)

**Context:** the project constraints ask for every LLM call to be logged (model, prompt, response, latency, tokens, validation outcome), and phase 4 must compute latency, tokens and valid-at-first-attempt rates from real runs.

**Decision:**
- **One JSONL record per call**, appended to `logs/llm_calls.jsonl` (git-ignored, path from `DQ_LLM_LOG_PATH`). The record is the Pydantic model `LlmCallRecord`: UTC timestamp, `run_id`, task, prompt id, model, generation options (temperature, context, output limit, thinking), attempt and maximum, the messages sent, the response and thinking, token counts, latency, outcome (`valid`, `invalid`, `error`) and errors. `read_call_log` reads it back; `polars.read_ndjson` and `jq` work too.
- **Written by the caller.** `propose_rules` takes a `CallLog` as a required argument and writes one record after each attempt, failed calls included (the record is written before the `LlmError` is raised again). The attempts of one proposal share a `run_id`, also returned in `Proposal.run_id`.
- **Full messages in every record**, system prompt included.
- **A failed call keeps what it can.** `LlmError` now carries the latency until the failure and, for an answer cut by the token limit, the partial response, so the log shows the truncated text.
- Writes go through a lock, one `write` per line, so records from concurrent calls (the API of phase 5) do not interleave.

**Rationale:**
- Only the caller knows the prompt id, the attempt number and whether the answer passed validation: written there, each record is complete in one line. Making `call_log` a required argument means a new caller cannot forget it; tests check that every attempt and every failure is logged.
- Full messages make each record self-contained: the exact call can be replayed and debugged without rebuilding anything, and an accidental edit to a prompt version would show in the log. The cost is size, about 9 KB per record with the system prompt repeated, which is irrelevant for a local project.
- JSONL is append-only and line-oriented: a crash loses at most the last line, and the file is read with standard tools.

**Rejected:**
- Logging inside `OllamaClient.chat`: no call could escape, but the client does not know the validation outcome, so it would need a second record or an update, plus prompt and attempt passed in as metadata.
- Prompt id plus only the variable messages: a smaller log, but a record would not be enough on its own, and a changed prompt file would go unnoticed.

**Observed while trying it (not metrics):** real calls with `gemma4:12b` and `llama3.1:8b` on Penguins wrote one `valid` record each. A run with `DQ_NUM_PREDICT=50` wrote an `error` record with the cut JSON text and 50 output tokens. `polars.read_ndjson` reads the file with nested messages and options as structs.

## D25 - Structured explanations per failed rule, `--explain` option, shared retry loop (2026-12-02, step 2.6)

**Context:** step 2.6 asks the LLM to explain in natural language the violations found by the engine. The main risk of generated text is that it states facts the data does not support (invented numbers or causes), and the project constraints ask for every LLM answer to be validated by a Pydantic model.

**Decision:**
- **Structured output, one explanation per failed rule.** The model answers `{"explanations": [...]}`; each item is a `RuleExplanation` with `rule_id` (the rule's number in the report, from 1), `explanation`, `likely_cause` and `suggestion`, each 1 to 800 characters after trimming. `rule_id` is the first field, for the reason in D22.
- **Coverage is checked.** `check_explanations` keeps the valid items and reports as errors an unknown `rule_id`, a rule explained twice and every failed rule left without an explanation. The errors go back to the model like those of rule proposals.
- **A compact, grounded input.** `to_report_view` sends only the failed rules: the rule, violating rows and their share, up to 5 example rows (long text truncated) or the engine's message for `type` and `row_count`, plus the summary. Passed rules and rules that could not be applied are left out. With no failed rule there is no call at all.
- **Numbers come from the engine.** The Markdown shows the counts from the engine's results next to the text, and the prompt tells the model not to write numbers that are not in the input.
- **In the report.** `Report.explanations` is `None` when no explanation was requested and a list otherwise. The Markdown gets an "Explanations" section with a note that an LLM wrote it, and the LLM text is put on one line, so it cannot open a heading or a table.
- **`--explain` option** of `python -m dq_copilot.report`, with model and settings from `DQ_`. If the LLM cannot be reached, the report is still written without explanations, the error is logged and the exit status is 1.
- **Shared retry loop.** The loop of step 2.4 moved from `propose.py` to `dq_copilot.llm.retry.ask_with_retries`, generic over the value a `check` function extracts from an answer; both tasks use it, together with the call log of step 2.5. A new prompt `prompts/explain_violations/v1/` has system, user and retry messages, and `DQ_EXPLAIN_PROMPT_VERSION` selects its version.

**Rationale:**
- Structured explanations can be checked: every failed rule is covered exactly once, and the retry has something precise to correct. Free text could only be checked for being non-empty.
- Keeping the counts out of the model's job removes the most likely hallucination: a wrong number in an otherwise plausible sentence.
- The example rows kept in D15 carry the context: in the trial the models read the `C` prefix of the invoice and the `Adjust bad debt` description from them.
- One retry loop for every task means one place to test and one log format, and phase 3 can reuse it.
- `--explain` shows the result of phase 2 with one command, and without it the command is unchanged and never calls the LLM.

**Rejected:**
- Free Markdown text in a Pydantic wrapper: more natural to read and less code, but coverage cannot be checked, the model writes the numbers itself and a retry has little to correct.
- Only the function, with no command option: less code now, but phase 2 would have no command that uses the LLM, and trying it would need a script.

**Observed in the trial (one run each, not metrics):** with the hand-written rule files, all three models explained every failed rule of Online Retail (4) and Penguins at the first attempt. On Online Retail all three linked negative quantities to returns or cancellations, and `qwen3.5:9b` and `gemma4:12b` tied the negative prices to the `Adjust bad debt` rows. The models still repeat numbers taken from the input (for example `24.93%`), which the prompt allows. One suggestion was not applicable (`qwen3.5:9b`: `min: -infinity`), a reminder that the text is advice to check, as the report says.

## D26 - Recorded LLM answers replayed in unit tests, failing on drift (2026-12-02, step 2.7)

**Context:** the unit tests so far use hand-written fake answers, good for edge cases (a datetime with a time zone, a duplicate explanation) but not proof that the code handles what the real models write. Unit tests must never call the LLM, so CI stays free, fast and deterministic.

**Decision:**
- **Our own recording command.** `make record` (`python -m dq_copilot.llm.recording`) runs both tasks, rule proposal and violation explanation, on Penguins and Online Retail with the three models, using real Ollama calls and the `DQ_` settings. Each run is saved as one file in `tests/fixtures/llm/`, named `<dataset>__<model>__<task>.json`. A `Recording` holds the task input (the compact profile, or the report built from the hand-written rules in `examples/rules/`), the JSON schema sent, and the call log records of every attempt (D24 format: messages, options, answer, tokens, outcome, errors).
- **Replay with a fake Ollama.** `tests/llm/test_recorded.py` runs each task again on the recorded input, with a fake client that returns the recorded answers in order.
- **The tests fail on drift.** The messages, options and schema sent today must be identical to the recorded ones, and validation must give the same outcome and errors, attempt by attempt. A change to a prompt version, to the profile or report views, or to the schemas fails the replay tests, with a message that says to run `make record` or add a prompt version.

**Rationale:**
- The call log already records everything a replay needs, so a recording is just the task input plus its log records: no new format and no new dependency.
- Replaying at the client level tests the real path (prompt building, schema, validation, retry loop, call log), and only the network is faked.
- Failing on drift keeps the recordings honest: a recorded answer is used only with the input that produced it. It also enforces D21: editing `v1` breaks the tests, creating `v2` does not. The cost is brittleness, but a fresh `make record` takes about two minutes.
- The inputs are stored in the recordings, so CI needs neither the datasets nor Ollama. The data is public (D5), and the files total about 250 KB.

**Rejected:**
- HTTP cassettes with `vcrpy` / `pytest-recording`: the standard tool, but two new dependencies, cassettes tied to the HTTP details of Ollama and of the `ollama` library, and the task input would still have to be rebuilt from datasets that are neither in the repository nor in CI.
- Replaying the answers without comparing the messages: more robust to changes, but a recorded answer could outlive the prompt it was recorded for, and an edit to `v1` would go unnoticed.

**Observed while recording (one run each, not metrics):** all 12 runs were valid at the first attempt, so no real invalid answer was captured. The retry path remains covered by the hand-written fakes. Changing one word of `prompts/propose_rules/v1/system.md` made exactly the 6 proposal replays fail; restoring it made them pass.

## D27 - Tool arguments as Pydantic models, flat schemas for Ollama, three tools (2026-12-06, step 3.1)

**Context:** in phase 3 the model can look at the dataset before proposing rules, through tools it calls by name. The arguments of a tool call are LLM output like any other, so they must be validated before anything runs (CLAUDE.md: the LLM does not execute code, output is always validated). Ollama takes each tool as a name, a description and a JSON schema of its parameters.

**Decision:**
- **One Pydantic model per tool's arguments** (`ProfileColumnArgs`, `SampleRowsArgs`), with `extra="forbid"` and strict types as for rules. The column is checked against the dataset with the same validator the rules use (`check_column_in_context`). `test_rule` takes one catalog rule and validates it with the same `Rule` union used for proposed rules. Arguments go through JSON (`validate_json`), as for rules, so the same strict checks apply. Invalid arguments or an unknown tool raise `ToolError`, with a message written for the model (`<tool>.<field>: <error>`, the format of D23).
- **Flat parameter schemas.** The `ollama` 0.6.4 library parses every tool through its own `Tool` model, which keeps only `type`, `items`, `description` and `enum` for each property and **silently drops** `anyOf`, `$ref`, `const` and bounds such as `minimum`. So the Pydantic schema is flattened (`flat_property`): `anyOf` becomes a list of types, `const` a one-value `enum`, `$ref` its definition. Limits the schema cannot carry ("from 1 to 20", the ISO date format) are written in the descriptions. A test checks that every definition comes out of the library unchanged.
- **`test_rule` as one flat object.** A nested rule (a union of models) would not survive the flattening, so `catalog_parameters()` merges the fields of all rule types into one object: `rule` as an enum, then every field once, with its type list and a description that says which rule types use it (`range: Lowest accepted value. row_count: Fewest rows.`). Null fields are dropped before validation, so a model that sends every field with `null` for the unused ones is not rejected.
- **Three tools**, all reading only the DataFrame given to `DatasetTools`: no path, no code, no SQL.
  - `profile_column`: the profile of one column with 20 frequent values and 10 examples instead of 5 and 3, in the compact LLM view.
  - `sample_rows`: `n` rows (default 5, at most 20) drawn at random with a fixed seed, each with its position.
  - `test_rule`: runs the rule with the existing engine and returns outcome, violating rows, message and up to 3 example rows, without echoing the rule. A rule that cannot be applied (regex on a number) is a result with outcome `error`, not a `ToolError`: the arguments were valid, the data says no.
- Text longer than 80 characters is truncated in every result, as in the LLM view.

**Rationale:**
- One source of truth: the schema the model sees and the validation come from the same models, as in D22 and D23, and the catalog fields of `test_rule` are generated, so a new rule parameter appears in the tool without editing it.
- Flattening instead of fighting the library: bypassing the `ollama` client would mean dropping D19. What the schema cannot say is still enforced by Pydantic, which is the real guard anyway; the schema only guides the model.
- A random sample with a fixed seed: the first rows are often sorted or atypical, and a fixed seed keeps tool results (and future recordings) reproducible.
- Tool descriptions live in the code next to their schemas, like the field descriptions of the rules (D22): they describe the contract of the function, not the task. The task instructions stay in `prompts/`.

**Rejected:**
- Passing Python functions as tools (`tools=[profile_column]`), with the schema inferred by the library from type hints and docstrings: less code, but implicit, with no bounds, and the validation would still be separate.
- Starting with only `profile_column` and `sample_rows`: a simpler loop, but `test_rule` is what lets the model check a rule against the data before proposing it, at no extra risk because it reuses the catalog models and the engine.
- `test_rule` with the rule as a JSON string argument: it would survive the library, but the model would have to write JSON inside JSON and the catalog fields would not be described.

## D28 - Agent loop in two phases: explore with tools, then a structured answer (2026-12-06, step 3.2)

**Context:** with the tools of D27 the model can look at the data before proposing rules. It needs a loop that runs its tool calls and gives back the results, and a way to hand over the final rules. In Ollama, `format` (structured output, D22) turns the JSON schema into a grammar that constrains the whole answer, so a call that has both `format` and `tools` leaves the model no room to call a tool.

**Decision:**
- **Two phases** (`llm/agent.py`, `propose_rules_with_tools`).
  - **Explore:** calls with `tools` and without `format`. Each tool call is validated and run by `DatasetTools`. The model's message (with its `tool_calls`) and one `{"role": "tool", "tool_name": ..., "content": ...}` message per result go back into the conversation. An invalid call (`ToolError`) goes back as `error: <message>`, so the model can correct it, and the loop goes on. The phase ends when the model answers without tool calls, or after `DQ_MAX_TOOL_STEPS` calls (default 6).
  - **Answer:** the whole conversation plus the prompt's `final.md` goes through the same `ask_with_retries` path as `propose_rules`: `format` with the `RuleSet` schema, no tools, validation rule by rule, retries.
- **A new prompt, `propose_rules_agent/v1`,** and not `propose_rules/v2` as first planned. It has the same catalog and answer format as `propose_rules/v1`, plus a section on the tools (with the step budget, `$max_steps`), and a new optional prompt file, `final.md`. The call log `task` is the prompt name, so a separate name keeps the runs of the two approaches apart in the log and in the phase 4 comparison. `propose_rules` with `v1` stays available and unchanged, so the recordings of D26 still replay. Its version is `DQ_AGENT_PROMPT_VERSION`.
- **The model starts from the same compact profile** as `propose_rules`; the tools only add detail. The function takes the DataFrame and builds the profile itself, so the profile and the tools always describe the same data.
- **Call log:** two new fields with defaults, so older records still read. `phase` is `explore` or `answer`, and `tool_calls` holds the calls the model asked for. All calls of a run share one `run_id` (`ask_with_retries` now accepts it), and `attempt`/`max_attempts` count the calls within each phase. An explore call is `invalid` when at least one of its tool calls was rejected, and the rejection messages are its `errors`. What each tool returned is logged in step 3.4.
- **Client:** `chat` accepts `tools` and returns `LlmResponse.tool_calls` (name and arguments, not yet validated); a message is now `dict[str, Any]`, because an assistant message can carry tool calls.

**Rationale:**
- The final answer stays constrained by the grammar and reuses the validation and retry of D22 and D23 unchanged: the agent adds a phase in front, it does not replace what already works.
- A `submit_rules` tool would hand over the rules as tool arguments, with no grammar. Its schema (a list of rule objects of different types) is exactly what the `ollama` library drops (D27), so the model would see only `"type": "array"`.
- A step limit is needed from the start: without it a model that keeps calling tools never ends. The other safety limits come in step 3.3.

**Rejected:**
- `submit_rules` tool, for the reasons above.
- `format` and `tools` in the same call: the grammar constrains the whole answer, so the model could not call tools.
- `propose_rules/v2`: it would have put two different tasks under one prompt name and one `task` in the log.

**Observed in one smoke run per model on Penguins (default settings; not metrics):**
- `qwen3.5:9b` called `profile_column` on all 8 columns in a single turn, then wrote its rules as plain text in the second turn and as valid JSON in the answer phase.
- `gemma4:12b` called no tool and wrote its rules at once.
- `llama3.1:8b` wrote a tool call as text in its answer ("I will call the `profile_column` tool ..." followed by JSON), which Ollama did not parse as a tool call, so the loop ended after one call.

All three runs gave valid rules at the first answer attempt. So whether the models use the tools at all is an open question for the evaluation in phase 4, and one turn can ask for many tools (a limit for step 3.3).

## D29 - Safety limits of the explore phase: tool calls per turn, context budget estimated before each call (2026-12-06, step 3.3)

**Context:** in the agent loop (D28) the model decides how many resources to use: how many calls, how many tools per call, how much context. Three limits of the roadmap were already in place: the number of explore calls (`DQ_MAX_TOOL_STEPS`, D28), validated tool arguments and no access outside the dataset (D27). Two risks came out of the smoke runs. `qwen3.5:9b` asked for 8 tools in one turn with nothing to stop it asking for 100. On Online Retail, the 8 results of one turn added about 3600 tokens, and the next prompt reached 7243 of the 8192 tokens of `num_ctx`. A bad or manipulated model (OWASP LLM06 Excessive Agency, LLM10 Unbounded Consumption) could exhaust either.

**Decision:**
- **Tool calls per turn** (`DQ_MAX_TOOL_CALLS_PER_STEP`, default 8): the first N calls of one answer run; each extra call gets the result `error: limit of N tool calls per turn reached; call this tool again in your next turn if you still need it`. Every call still gets exactly one result, in order, and the call log marks that explore call `invalid`.
- **Context budget** (`DQ_EXPLORE_CONTEXT_PCT`, default 60% of `num_ctx`, so 4915 tokens), **estimated before each call**. After a call, the conversation grows by the model's answer and the tool results. The size of the next prompt is estimated as `characters of the new conversation × tokens per character`. The ratio is measured on the call just made: its `prompt_tokens` over the characters of the messages it was sent. The estimate is never below the tokens already measured (prompt plus answer). If it reaches the budget, the explore phase ends without making the call (`ExploreEnd.CONTEXT_BUDGET`) and the answer phase starts, with the results of the last turn still in the conversation.
- The limits are one `ExploreLimits` model built from the settings, and the reason the phase ended is recorded (`finished`, `max_steps`, `context_budget`).
- Tests show that the tools reach nothing outside the dataset: file paths as arguments or columns, SQL or code in place of a column, unknown tools (`run_sql`, `read_file`), rule types outside the catalog, huge samples and patterns are all `ToolError`s.

**Rationale:**
- Extra tool calls get an error instead of rejecting the whole turn: the valid work is kept and the model learns what was skipped, as with invalid rules in D23. Rejecting the turn would waste one call of the budget.
- A measured, not a fixed, ratio: tokens per character depend on the tokenizer and on the content (JSON, numbers, text), so a constant like 4 characters per token would be wrong in different ways per model. The ratio includes the tool definitions and the chat template, which are counted in `prompt_tokens` but not in the characters, so it comes out a little high and the estimate errs on the safe side.
- Checking before the call protects the next prompt, the thing at risk. A check on the tokens after the call (the first version of this step) missed exactly the case seen on Online Retail: the tool results of the last turn were not counted yet.

**Rejected:**
- Rejecting the whole turn when it has too many tool calls: it wastes a call and the valid tool calls.
- A cap on the size of each tool result: it does not bound the total (many small results still fill the context), characters only approximate tokens, and the results are already compact (D27).
- Lower fixed limits (4 calls per turn, 50% budget) with the check after the call: the weight of one turn depends on how wide and wordy the dataset is, so no fixed value is safe for every dataset.

**Observed on Online Retail with `qwen3.5:9b` (one run before and one after the estimate; not metrics):**
- *Before:* the second explore call had a prompt of 7243 tokens, over the budget, because the check ran on the 3667 tokens of the first call.
- *After:* the estimate for the second call was 7125 tokens, so the phase ended without making it. The answer call, which has no tool definitions but has the final message, had a prompt of 6515 tokens and an answer of 278.

**Known limit:** the budget protects the explore phase. When it stops the phase, the last results stay in the conversation, so the answer phase can start above the budget (6515 tokens above). It still has to fit its answer in `num_ctx` (8192). A rule list is a few hundred tokens, so this is not a problem today, but a long answer could still be cut. The client then reports a truncated answer as an `LlmError`, never as partial rules. (Solved by D56.)

## D30 - Tool results logged in the record of the LLM call that asked for them (2026-12-06, step 3.4)

**Context:** since D28 the record of an explore call holds the tool calls the model asked for, and the rejection messages in `errors`. It does not hold what each tool returned, how long it took, or whether a call ran, was rejected or was skipped by the per-turn limit (D29). The results appear only in the messages of the next call, and the results of the last turn only in the answer call. For debugging and for phase 4 we need what the model received, not only what it asked for: an agent often goes wrong because a tool returned something unexpected.

**Decision:**
- **Each explore record has a `tool_results` list**, one item per tool call in the order the model wrote them. Each item has `call` (name and arguments), `status`, `content` and `latency_s`.
  - `status` is `ok` (it ran), `invalid` (unknown tool or invalid arguments: `ToolError`) or `skipped` (over the per-turn limit).
  - `content` is the **full** text the model received: the JSON result, or the error message.
  - `latency_s` is the time to validate and run the call; `null` for a skipped call, which never ran.
- The field has a default (empty list), so older records and the recordings of D26 still read. `ToolResult` and `ToolStatus` live in `call_log.py`, next to the record that holds them.
- The record is written after the tools run, as it already was, so nothing in the order of the loop changes.

**Rationale:**
- **One record per LLM call, with the whole turn:** in this agent tools only run inside a model turn, so the turn is the natural unit. One file is always consistent: there is no second write that a crash could lose. `read_call_log` is unchanged, and the tool results come out with one Polars `explode` (`pl.read_ndjson(...).explode("tool_results").unnest("tool_results")`).
- **Full content, as in D24:** each record is enough on its own. It is also what step 3.5 needs: CI has no datasets, so replaying the loop needs the recorded tool results, just as D26 replays the recorded answers. The cost is size: a `profile_column` result on Online Retail is 0.7-1.4 KB, so the 8 results of one turn add about 7 KB to a record of about 9 KB. The results are also repeated in the messages of the next call, which is fine for a local log.
- **A status instead of a boolean:** "rejected" and "skipped" mean different things in the evaluation. The first is a model error; the second is our limit.

**Rejected:**
- A separate `logs/tool_calls.jsonl` with one record per tool call, joined on `run_id` and step: a cleaner split between the model and the code (the shape of OpenTelemetry spans), but two files to keep consistent, a new setting and a join to rebuild one turn.
- Only a summary per tool call (status, latency, size, error message): a smaller log, but the last turn's results would be missing and step 3.5 would need another recording format.

**Observed in one run on Online Retail with `qwen3.5:9b` (not metrics):** the 8 `profile_column` calls of the first turn took 6-27 ms each, against 10.6 s for the LLM call that asked for them.

## D31 - Agent runs replayed with recorded tool results, no dataset in CI (2026-12-06, step 3.5)

**Context:** the replay tests of D26 cover the single-call tasks. The agent (D28) also runs tools between the LLM calls, and the tools read the dataset, which is not in the repository or in CI. Since D30 every explore record holds the full content of each tool result, so a recording already has everything the model received.

**Decision:**
- **Recorded tool results.** In the replay the tools do not run: `ReplayTools` returns the recorded `content` of each call in order, and raises `ToolError` for a call that was rejected. Calls skipped by the per-turn limit (D29) never reach the tools, so they are not replayed: the loop rebuilds them. The model must ask for the same tool with the same arguments as in the recording, or the test fails.
- **A third task in `make record`:** `propose_rules_agent`, on Penguins and Online Retail with the three models. The recording also holds the tool definitions sent and the `ExploreLimits` of the run. `--tasks` records only some tasks, so a new task does not re-record the old ones.
- **`run_agent`** takes the profile and a `ToolRunner` (a `Protocol` with one `call` method, which `DatasetTools` already has); `propose_rules_with_tools` builds both from the DataFrame and calls it. The answer is checked against the columns of the profile.
- **Drift checks,** on top of those of D26: the tool definitions must equal the recorded ones; explore calls are sent with tools and no `format`, answer calls with `format` and no tools; every recorded tool result must be used. The comparison of the records leaves out each tool's `latency_s`, which changes at every run.
- A test fails if no recording has a tool call that ran, so the explore loop cannot silently lose its coverage when re-recorded.

**Rationale:**
- The subject of the test is the loop: the order of messages, the tool messages, the limits, the call log, the hand-over to the answer phase. The tools have their own tests on small DataFrames (`test_tools.py`).
- Both datasets stay covered. Online Retail (about 540,000 rows) is the one where the context budget of D29 matters, and it could not go into a fixture.
- No new format: a recording is still "task input + call log records", because D30 put the tool results in the log.

**Rejected:**
- The dataset inside the fixture, with the tools run again and their output compared to the recorded one: it would also catch drift in the tools, but it only works for Penguins and would need two replay paths.

**Observed while recording (one run each, not metrics):** all 6 agent runs gave valid rules at the first answer attempt.
- `qwen3.5:9b` called `profile_column` 8 times in one turn on Penguins, and 4 times on Online Retail, where the context budget then ended the phase (estimate 5177 tokens, budget 4915).
- `gemma4:12b` called no tool on Penguins. On Online Retail it made three turns with one tool each (`sample_rows`, then `test_rule` twice) before answering.
- `llama3.1:8b` called no tool on either dataset.

So the recordings cover the three ways the explore phase ends in practice: no tool, several turns, and the context budget. Rejected and skipped tool calls never occurred, so they stay covered by the hand-written fakes of `test_agent.py`. Changing one word of a tool description made exactly the 6 agent replays fail. The 18 recordings total about 590 KB.

## D32 - Adult converted to Parquet by `make data`, described in the manifest (2026-12-06, before step 4.1)

**Context:** the evaluation of phase 4 runs on all the datasets of D5 (step 4.3). UCI Adult could not be read yet. `adult.data` has no header row (the column names are only in the prose of `adult.names`), puts a space after every comma, and writes missing values as `?`. Read as it is, every column would be text: `" 77516"` is not a number.

**Decision:**
- **`make data` converts `adult.data` to `adult.parquet`,** as it already does for the Online Retail Excel file. The rest of the project reads only plain CSV and Parquet.
- **The manifest describes the file.** An optional `[adult.csv]` table in `data/sources.toml` gives the file, the 15 column names (those of `adult.names`, with `income` for the class) and `?` as the null marker. `datasets.py` has a generic `convert_csv` and no Adult-specific code.
- **Reading in two passes:** every value is read as text and stripped, then the stripped table is read again with Polars' type inference on every row (as for Excel, D7) and `?` as null. Rows of nulls only (the trailing blank line) are dropped.
- **Only `adult.data` (32,561 rows),** not `adult.test` (16,281). The test file starts with a junk line (`|1x3 Cross validator`) and writes the class as `<=50K.` with a final dot, so the two files are not one table. The train/test split matters for a classifier, not for data quality rules, and 32,561 rows is already between Penguins (344) and Online Retail (541,909). D5 counted 48,842 rows, both files together.

**Rationale:**
- Converting once at download time keeps a single reader (`read_dataset`) and a single code path for profiling, rules and tools; the file's quirks are handled in one place.
- Column names and the null marker are data about the source, so they belong next to its URL and checksum, not in the code.
- Stripping before inferring lets Polars choose the types, so the numeric columns come out as `Int64` without a hand-written schema.

**Rejected:**
- Options on `read_dataset` (`--no-header`, `--columns`, a separator of two characters): every user of the CLI and of the evaluation would have to repeat them, and Polars accepts only a one-byte separator.
- Evaluating only Penguins and Online Retail: fewer categorical columns to test `allowed_values`, and step 4.3 asks for all the datasets.

**Checked on the converted file:** 32,561 rows and 15 columns; 6 integer columns (`Int64`) and 9 text columns; 1,836 nulls in `workclass`, 1,843 in `occupation` and 583 in `native-country`, the same counts as the `?` in the source.

## D33 - Known errors injected cell by cell, from a hand-written config with a fixed seed (2026-12-06, step 4.1)

**Context:** the evaluation needs datasets whose errors are known, so that the proposed rules can be scored: recall is the share of injected errors that fall in the rows a rule flags. The public datasets are not clean to begin with (Online Retail has null `CustomerID`s, negative quantities and 5,268 duplicate rows; Adult has 24 duplicate rows), so an injected error must be told apart from one that was already there.

**Decision:**
- **The ground truth is a list of every injected error, cell by cell** (`errors.parquet`): `row` (position in the corrupted table), `column`, `error`, `original` and `injected` value (as text), and `source_row` for a duplicate.
- **Generated, not committed.** `make inject` (`python -m dq_copilot.evaluation.inject`) reads `data/raw/` and writes `eval/data/<dataset>/<dataset>.parquet` and `errors.parquet`; `eval/data/` is git-ignored, as `data/raw/` is (D6). What is committed is the config, `eval/injection.toml`, and a summary, `eval/injected.json`, with the counts per column and error and the SHA-256 of the files written. A new run that leaves the summary unchanged in git produced identical files.
- **Hand-written injections per dataset.** Each one is an error type on one column, with realistic values: negative or 999-year ages, `"Narnia"` as a country, `"INV-536365"` as an invoice number, `"M"` for `male`. The config is validated with Pydantic, and every value is checked against the source: an `out_of_range` value must be outside the column's min and max, a `wrong_format` or `unexpected_category` value must not occur in the column. A value that would not be an error is rejected before anything is written.
- **Error types and the catalog rule meant to catch them:** `null` (`not_null`), `out_of_range` (`range`), `wrong_format` (`regex`), `unexpected_category` (`allowed_values`), and `duplicate`.
- **How rows are chosen:** each injection affects 1% of the rows (`fraction`), at least 5 (`min_cells`, for Penguins' 344 rows). Only cells that are not null in the source are chosen, and no row gets two errors, so an error found in a row is attributable to one cell. Rows are drawn with Polars `sample` and seed 42 plus the position of the injection, so adding an injection at the end does not move the earlier ones. The values of an injection are used in turn, with no random choice.
- **Duplicates are injected but kept out of the recall.** A duplicate copies a whole row, with no injected error, to the end of the table, so the cell errors keep the positions of the source. No catalog rule can catch it: `unique` checks one column, and no column of the three datasets is unique. The metrics of step 4.2 report it apart, as "not detectable by the current catalog".

**Rationale:**
- Cell by cell is the only way to compute recall exactly and to separate injected errors from the pre-existing ones; it also gives recall per error type and per column. The cost is size: the Online Retail list has 27,095 entries, 189 KB in Parquet.
- Generated files keep binaries out of the history (the six files total about 4 MB, 3.5 MB of them the corrupted Online Retail, and every change of the config would add a new copy), and a change of a fraction is one line of config. The checksums in the committed summary make the reproducibility checkable. Polars is pinned, and a change in how it samples would show up as a changed checksum.
- Hand-written injections make every error meaningful for its column and easy to explain. An automatic choice by column type would need heuristics of its own (an "out of range" on `fnlwgt`, a sample weight, means nothing) and would hide what was injected.
- One error per row and clean source rows for the copies make attribution unambiguous: a rule that flags a row flags exactly one injected error.
- Duplicates follow the roadmap and make a real limit of the catalog visible, instead of hiding it.

**Rejected:**
- A summary per column (error type and count): simpler, but recall could only be approximated from counts that also include the pre-existing errors.
- Committing the corrupted datasets: reproducible without regenerating, but about 4 MB of binaries in the history for every change of the config, which D6 already rejected for the sources.
- Choosing columns and errors automatically from the column types: no config per dataset, but fragile heuristics and less explainable results.
- No duplicates: a cleaner recall, but it drops an error type of the roadmap. A rule type for duplicate rows would need a discussion of the catalog first (CLAUDE.md).

**Injected (seed 42, `eval/injected.json`):**

| Dataset | Rows after | Cell errors | Duplicate rows |
| --- | --- | --- | --- |
| Penguins | 349 | 25 (5 per injection) | 5 |
| Adult | 32,887 | 1,630 (326 per injection) | 326 |
| Online Retail | 547,328 | 21,676 (5,419 per injection) | 5,419 |

Checked on the real files: the cells that differ from the source are exactly the listed cell errors, the appended rows equal their source rows, no source row of a copy has an injected error, and two runs give the same checksums.

## D34 - Evaluation metrics: same-column recall, false alarms per rule on the source (2026-12-06, step 4.2)

**Context:** step 4.2 defines how the proposed rules and the LLM calls are scored. Since D33 the ground truth is a list of injected cells. The source datasets are not clean, so a flag that is not an injected error may still be a real, pre-existing problem: no definition can tell it from a false alarm without labels we do not have.

**Decision:** `dq_copilot.evaluation.metrics`, pure functions with no LLM call.
- **Flagged cells:** a rule flags the (row, column) cells that break it **only if it failed**. A `not_null` within its threshold passed, so it raises no alarm and flags nothing. `type` and `row_count` check a whole column or table and flag no rows; a rule that could not run flags nothing. The engine has a new `violating_positions`, which reuses the same expression as `run_rule`, because a report needs a few examples and the evaluation needs every row.
- **Recall (4.2.1), corrected by D53: an injected error is caught only when a failed rule on the same column flags its row.** It is computed in total and per injection (column and error type). Duplicate rows are counted apart, as "not detectable by the current catalog" (D33).
- **False alarms (4.2.2): per rule, on the source.** The rules proposed on the corrupted dataset are run on the source dataset. A rule that fails there is a false alarm. The rate is the share among the rules that ran; a rule that could not run is reported but is neither. Each rule also gets the share of source rows it flags.
- **First-attempt validity (4.2.3):** a run is valid at the first attempt when its first `answer` call (attempt 1) passed validation. Explore calls do not count: they are not validated against the schema. The rate is the share of runs.
- **Latency and tokens (4.2.4):** summed over every call of a `run_id`, explore and answer, with the time of the tools kept apart from the time of the LLM. A call that failed has no tokens and counts as zero.

**Rationale:**
- Same-column recall measures whether the model understood the right problem. With "any rule on the row", a `not_null` on Online Retail's `CustomerID`, which is null in about a quarter of the rows before any injection, would "catch" a quarter of the errors injected in other columns by chance. One error per row (D33) makes the attribution exact.
- Counting only failed rules matches what a user sees: a rule that passes raises no alarm, even if some rows break it.
- False alarms per rule match the roadmap ("rules flagging problems on clean data") and what a user experiences, an alarm that fires. They do not depend on how many errors were injected. The rate is an **upper bound**: a correct rule that catches a pre-existing error counts as a false alarm. The flagged share tells a rule that fires on a few rows from one that fires on a quarter of them.
- Validity on the answer call only, because that is the only call with a schema to pass; the retries of D20 are what the metric is meant to expose.

**Rejected:**
- Recall on the row, with any rule: simpler and closer to "the row was flagged", but inflated by rules on columns with many pre-existing errors.
- False alarms as 1 − precision on the flagged cells of the corrupted dataset: the classic metric, paired with recall for an F1, but it depends on the 1% injection rate, and a correct rule on a column with many pre-existing errors would look very poor. The number is hard to explain.

**Checked on the hand-written `examples/rules/penguins.json` (not an LLM output, not a metric):** recall 15 of 25 injected cells (no rule on `species` nulls, and the `flipper_length_mm` range is missing), 5 duplicates apart; on the source, 1 false alarm out of 10 rules: `not_null` on `body_mass_g`, broken by the 2 rows that are null in the original data. That is exactly the upper-bound case described above.

## D35 - Evaluation in two phases, models loaded before timing (2026-12-06, step 4.3)

**Context:** step 4.3 runs the evaluation on the three datasets with injected errors (D33), with the three models of D4, with and without tool calling: 18 runs per repetition. The LLM calls are the slow and costly part (minutes per model on Online Retail); the metrics of D34 are cheap and may still change, in step 4.6 or after a bug. Latency is measured by the client as wall-clock time, and the first call to a model also loads it into GPU memory.

**Decision:**
- **Two phases.** `python -m dq_copilot.evaluation.generate --out DIR` makes the real calls and saves, in a new folder: `manifest.json` (time, grid, datasets, `DQ_` settings, SHA-256 of the injection config), one call log per run in `calls/`, and `runs.jsonl` with the valid rules or the error of each run. `python -m dq_copilot.evaluation.score DIR` reads that folder and writes `scores.jsonl`, with no LLM call. `make eval` runs both into a new `eval/results/<timestamp>/`; `make score EVAL_OUT=DIR` scores again.
- **Two modes:** `propose_rules` (compact profile only) and `propose_rules_agent` (explore with tools, then answer). The model always sees the **corrupted** dataset; the source is used only for the false alarms.
- **Model by model, loaded before timing.** The grid runs all the runs of a model before the next one. Before the first, `OllamaClient.load()` sends a chat request with no messages and the same options (a different `num_ctx` would load the model again), which Ollama treats as "load the model". The load is not in the call log. Ollama keeps a model loaded for 5 minutes after its last request, far longer than the gap between two runs.
- **Failures are results.** A run that fails (`LlmError`) is saved with its error and scored with no rules: it catches nothing. Its calls still count in tokens and latency. A model that cannot be loaded is skipped with a warning. `runs.jsonl` is written after each run, so a crash keeps the finished runs, and `generate` refuses a folder that already has runs, so two evaluations never mix.
- **One call log per run** rather than one per evaluation: a failed run has no `run_id` to join on (the `LlmError` does not carry it), and the file name already says which run it is.

**Rationale:**
- Generate-then-score is the usual structure of LLM evaluations: the expensive, non-deterministic part is done once and kept; the deterministic part can be repeated, reviewed and changed by anyone with the files. Step 4.5 needs the saved results anyway.
- Loading before timing makes latency measure inference, which is what a user with a running server sees. It changes neither the client's `chat` nor the call log format, so the recordings of D26 and D31 stay valid.
- Scoring a failed run as zero recall keeps the comparison honest: a model that often fails must not look better by being scored only on its good runs.

**Rejected:**
- One pass that calls the LLM and computes the metrics at once: simpler, but a change to a metric would mean asking all the models again.
- Recording Ollama's `load_duration` in the call log and subtracting it: exact in any order and it also measures the cold start, but it changes `LlmCallRecord` and the client of phase 2 and invalidates the recordings, for a number the roadmap does not ask for.

**Observed in the first full run (`eval/results/20261206T125100Z`, one repetition, not metrics):** the 18 runs took about 4 minutes of LLM and tool time; all 18 gave a valid answer at the first attempt. Scoring the folder again gave a byte-identical `scores.jsonl`. Recall went from 0 to 0.64. The two runs at 0 are real, not a scoring bug: `qwen3.5:9b` with tools on Online Retail proposed no rule on the four injected columns (only a `not_null` on `Country`, which cannot catch `"Narnia"`), and `llama3.1:8b` with tools on Penguins wrote ranges such as `-4200` to `42000` for `body_mass_g`, which look copied from the min and max of the corrupted profile, so they contain the injected values. This is the main lead for the prompt work of step 4.6.

## D36 - Repetitions with a seed per repetition, temperature 0.3 for the whole system (2026-12-06, step 4.4)

**Context:** step 4.4 repeats each run to account for the variability of the LLM. Until now the whole system ran at temperature 0 (D19): the model always picks the most likely token, so repeating a run gives the same answer or almost (only small numeric differences of the GPU), and the spread would say nothing about how robust the results are. A single run per dataset, model and mode cannot tell a real difference between two models from noise.

**Decision:**
- **One temperature for the whole system: 0.3** (`DQ_TEMPERATURE`, was 0), and a new **`DQ_SEED`** (default 1) sent to Ollama with every call. The seed fixes the random choices of the sampling, so the pipeline stays repeatable: same seed, prompt, model, Ollama version and hardware give the same answer. Every call log records the seed with the other generation options.
- **Repetitions change only the seed.** `generate --repeats N` (default 5) runs the grid with the seeds `DQ_SEED`, `DQ_SEED + 1`, ..., `DQ_SEED + N - 1`: the first repetition is exactly the default configuration. The order is model, then repetition, then dataset and mode, so a crash keeps whole repetitions; each model is still loaded once (D35). The seed is in each run, in its call log name (`..._seed3.jsonl`) and in the manifest (`seeds`).
- **Spread reported over the repetitions.** `score` keeps one line per run in `scores.jsonl` and logs a second table per dataset, model and mode: number of runs, recall mean, sample standard deviation, minimum and maximum, mean false alarm rate, share of valid answers at the first attempt, mean tokens, mean and standard deviation of the latency. A failed run counts with recall 0, as in D35.
- **Old folders stay readable:** `seed` and `seeds` are optional, null for the runs written before D36 at temperature 0.
- **The LLM recordings of the replay tests were taken again** (`make record`) with the new defaults, because the replay tests check that today's options equal the recorded ones.

**Rationale:**
- The evaluation measures **the system that is shipped**, with its own variability, not a different configuration: "the numbers describe the default configuration" is a claim that holds in an interview.
- With a seed the variability is reproducible: anyone can run seed 3 again and get the same answer, so an odd result can be inspected instead of being lost.
- 0.3 is a judgment value, not a measured one: the task is structured output, where correctness matters more than variety, so the temperature stays low and the share of valid answers at the first attempt (18 out of 18 at temperature 0) should stay high; it still gives the sampling real choices to make. Step 4.6 can revise it with the numbers.
- 5 repetitions are the minimum to report a mean and a standard deviation that one sample does not dominate, and the range (min-max), more readable with few samples. About 20 minutes of LLM time for 90 runs, if the time per run stays near the first full run, so the grid can be run again after each prompt change in step 4.6. With 5 samples the spread is a rough estimate: small differences between models will be reported as not distinguishable.

**Rejected:**
- Temperature 0 and N plain repetitions: measures exactly the old system, but the spread would be close to zero and say nothing about robustness.
- Temperature > 0 for the evaluation only, the pipeline at 0: the pipeline does not change, but the numbers would describe a configuration nobody uses, and two temperatures must be kept in line.
- Ollama's default temperature, 0.8: the factory behavior of the models and more visible differences, but high for structured output (more invalid answers, retries and latency) and a larger spread that would need more repetitions.
- 10 repetitions: steadier estimates, but about 40 minutes per grid at every measurement of step 4.6, for a spread that at temperature 0.3 is probably small.

**Observed in the first run with repetitions (`eval/results/20261206T131349Z`, 5 seeds, not yet the metrics of step 4.5):** the 90 runs took about 20 minutes, as estimated; all 90 gave a valid answer at the first attempt, so temperature 0.3 did not hurt validity. The spread is not small: the standard deviation of the recall goes from 0 (`gemma4:12b` without tools on Penguins and on Online Retail, the same rules at every seed) to 0.25 (`llama3.1:8b` without tools on Penguins, recall from 0.20 to 0.88). A single run, as in step 4.3, could therefore rank two models the wrong way. `gemma4:12b` is the most stable model. With tool calling the mean recall is higher in only 2 of the 9 combinations of dataset and model (Adult with `gemma4:12b` and with `llama3.1:8b`); this and the ranges copied from the corrupted profile (D35) are the leads for step 4.6.

## D37 - Evaluation results committed whole, summary as a macro average over the datasets (2026-12-06, step 4.5)

**Context:** step 4.5 saves the evaluation results and writes a summary table in `docs/metrics.md`. Until now `eval/results/` lived only on the development machine, so the numbers could not be checked by anyone else. Two folders exist: the step 4.3 baseline (18 runs, temperature 0, 600 KB) and the step 4.4 run (90 runs, 5 seeds, 2.8 MB), most of it the call logs in `calls/`. The three datasets have very different numbers of injected cell errors: 25 (Penguins), 1,630 (Adult) and 21,676 (Online Retail).

**Decision:**
- **Commit the evaluation folders whole:** `manifest.json`, `runs.jsonl`, `scores.jsonl`, `summary.md` and `calls/`. Both folders are kept; nothing is deleted.
- **`score` also writes `summary.md`** in the folder: the settings it was run with (models, temperature, seeds, prompt versions) and two Markdown tables, generated from the scores and never edited by hand.
- **Headline table: one row per model and mode, a macro average over the datasets.** For each seed the metrics are averaged over the datasets, each weighing the same; mean, sample standard deviation and range are then taken over the seeds, so the spread stays the one between repetitions of D36. The table per dataset, model and mode (D36) stays below it, so the reader sees where each mean comes from.
- **`docs/metrics.md`** holds the setup, the definitions of the metrics, the tables of the step 4.4 run, a few readings of them, and the step 4.3 baseline. Each section names its source folder.

**Rationale:**
- With the call logs, `make score` on a fresh clone gives back the same `scores.jsonl` (tokens and latency come from the call logs), and every answer behind a number can be opened: why a run has recall 0, which tools it called. Git compresses the JSONL well: about 34 KB and 145 KB as `tar.gz`, against 0.6 MB and 2.8 MB on disk.
- Without the call logs, scoring a fresh clone would overwrite `scores.jsonl` without tokens and latency, a trap that would need extra code to guard against.
- Each dataset is a different domain (scientific measurements, census, transactions) and should count the same. A micro average (all caught errors over all injected errors) would be 93% Online Retail: the headline would be the recall on one dataset.
- Tables generated by code and copied into the docs leave no room for a typo in a number that ends up in the README or a CV.

**Rejected:**
- Commit only `manifest.json`, `runs.jsonl` and `scores.jsonl`, with `calls/` git-ignored: a lighter repository, but the answers could not be checked and rescoring would lose tokens and latency.
- A micro average over the datasets: one sentence to explain ("share of all the errors found"), but dominated by the largest dataset.
- Writing the tables of `docs/metrics.md` by hand from the log: no code, but error-prone and not reproducible.

## D38 - Rule prompts v2: three general corrections from an error analysis, applied together (2026-12-06, step 4.6)

**Context:** step 4.6 improves the prompt from the results and measures again. Before changing it, the misses of the step 4.4 run (90 runs, prompts v1) were crossed with the rules each run proposed on the missed column. Three patterns came out:
1. **The model copies the dirty values into its rules.** `allowed_values` lists include the injected categories (all of them, for the `island` column of Penguins in some runs), and ranges repeat the minimum and maximum of the corrupted profile (`body_mass_g` from -4200 to 42000). With tools it is worse: `profile_column` shows the rare values and the model adds them to the list (the unexpected `island` was caught in 2 runs out of 15 with tools, 9 without).
2. **Null thresholds that tolerate the errors.** `max_null_pct` is set above the share of nulls the model sees (2% on `species`, 5% to 50% on `StockCode`), while 1% of the values were nulled: they always pass. The v1 sentence "If some nulls are acceptable, set a threshold" invites this.
3. **Category columns left unchecked.** On `workclass`, `Country` and `StockCode` the model often proposes only `not_null` or `type`, or nothing: the unexpected `workclass` was never caught without tools in 15 runs.

**Decision:**
- **One v2 with the three corrections together**, in both rule prompts (`propose_rules/v2`, `propose_rules_agent/v2`), now the defaults of `DQ_RULES_PROMPT_VERSION` and `DQ_AGENT_PROMPT_VERSION`. The v1 files are unchanged, so both versions can still be run.
  - Bounds come from the meaning of the column, not from the profile's `min` and `max`, which are often errors.
  - Allowed values are the valid ones: a rare value, a variant of a frequent one (case, spacing, spelling, abbreviation) or a placeholder for a missing value is probably an error.
  - Nulls are errors unless the column is optional by nature; the threshold is never set from the share of nulls in the profile.
  - Check the content of every column: `not_null` and `type` do not catch a wrong value.
- **One more sentence in the tool prompt:** rare values seen with `profile_column` and rows that break `test_rule` are candidate errors, not values to accept; a good rule breaks on a few suspicious rows.
- **General guidance only:** no column name or injected value of the evaluation datasets in the prompts; the examples come from other domains (a month between 1 and 12, an optional second address line). An example about ages "in the hundreds" was removed from the draft because Adult has an `age` column with injected values 150 and 999.
- The recordings of the replay tests were taken again with v2.

**Rationale:**
- Error analysis before prompt changes: the corrections answer observed failures, not guesses, and the per-injection counts tell whether each one worked.
- All three at once: with recall standard deviations around 0.1 and 5 seeds, the effect of one sentence could be lost in the noise; together they are more likely to give a measurable change, with one run of about 20 minutes. The per-injection counts still show roughly which correction helped.
- The same guidance in both modes keeps the comparison with and without tools fair: only the access to the data differs.
- General guidance limits overfitting to the evaluation set: a prompt that named "Atlantis" would raise the recall without improving the system.

**Rejected:**
- One correction per version (v2, v3, v4), each measured (ablation): each change attributable, but three runs, about an hour of GPU and 3 MB of results each, effects probably not distinguishable with 5 seeds, and an order-dependent result.
- v2 only for `propose_rules`, the tool prompt left at v1: less work, but the comparison with and without tools would no longer be at parity, and the worst behavior of the tool mode would stay.

**Measured** (`eval/results/20261206T135603Z`, details in `docs/metrics.md`): mean recall over the datasets, v1 → v2, 0.51 → 0.70 and 0.37 → 0.67 for `qwen3.5:9b` without and with tools, 0.49 → 0.64 and 0.45 → 0.61 for `gemma4:12b`, 0.50 → 0.66 and 0.29 → 0.28 for `llama3.1:8b`. For the four `qwen3.5:9b` and `gemma4:12b` combinations the ranges over the seeds do not overlap with v1. The false alarm rate rises without tools (stricter rules also fire on the pre-existing errors of the sources), and one `llama3.1:8b` run with tools was cut at the output token limit. The measure is on the same datasets the analysis looked at, so the gain on other data may be smaller. These recalls use the first definition of D34; D53 corrects them.

## D39 - A synchronous, stateless HTTP API with FastAPI (2026-12-07, step 5.1)

**Context:** step 5.1 exposes the pipeline over HTTP with four endpoints: `/health`, `/profile`, `/suggest-rules` and `/check`. The LLM calls are slow: 7 to 30 seconds per rule proposal in the evaluation, and `/check` with explanations takes a few seconds more. The work under the endpoints (Polars, the `ollama` client) is blocking, and the project runs on one machine with one GPU, for one user at a time.

**Decision:**
- **Synchronous requests:** the client waits and gets the result in the same HTTP response. The endpoints are plain `def` functions: FastAPI runs them in a thread pool, so a slow LLM call does not block the server (checked: `/health` answers while a `/suggest-rules` with tools of about 28 seconds runs).
- **Stateless:** every request uploads its own dataset as `multipart/form-data`, with `null_values` (repeatable, like `--null-values`). The upload is copied into a temporary folder with its extension, read eagerly by `read_dataset` and deleted at the end of the request. `/check` takes the rule file as a second file part, validated with `RuleSet` before the data is read, and `explain` (default false) to add the LLM's explanations.
- **`/suggest-rules` has a `mode`:** `profile` (default) or `tools`, mapped to the two tasks of D35. The answer says which mode, model and prompt version were used, the rules, and the errors of the rules dropped. The model stays `DQ_MODEL`, not a request parameter.
- **`/profile` returns the full profile** (`DatasetProfile`), the readable one, not the compact view sent to the LLM.
- **`/health` says only that the API runs;** it does not call Ollama.
- **The app is built by `create_app(settings, make_client)`** and started with `uvicorn --factory` (`make api`, host and port from `API_HOST` and `API_PORT`). The tests pass their settings and a client with a fake Ollama, so they make no LLM call; no settings are read at import time.
- The proposal by mode (`llm.suggest`) and `add_explanations` (`report.explained`) moved to shared modules, so the CLI, the evaluation and the API run the same code.
- Errors (wrong format, invalid rules, Ollama down) are left to step 5.2: for now they give a 500.

**Rationale:**
- Synchronous: the simplest to use (one `curl`) and to test, with no state between requests; 30 seconds is acceptable for a local, single-user service. One GPU serves one request at a time anyway, so a job queue would not make the answers faster.
- Stateless: coherent with the synchronous choice, nothing to clean up, nothing lost at a container restart. Uploading the same dataset twice costs little at the sizes of the project.
- Default `profile`: in the evaluation with the v2 prompts the recall with tools is close to the one without (0.67 against 0.70 for `qwen3.5:9b`) for 3.3 times the tokens and more time; the default follows the measurements, and tool calling stays available. (With the recall corrected by D53 the two are equal, 0.63: the choice stands.)
- A fixed model: a different model per request would make Ollama load another model into the GPU, seconds of waiting and more memory.

**Rejected:**
- An asynchronous job API (`202` with an id, then `GET /jobs/{id}`): the right pattern for long work in production, but it needs a job store, more endpoints and polling clients, beyond the four endpoints of the roadmap for a single-user service.
- Upload once, then work by dataset id: the file travels once, but the server must store files, expire them and handle unknown ids.
- Tools as the only mode: shows the most interesting part at every call, but against the measurements.

## D40 - API limits and errors: a streaming size limit, clear status codes, explanations that may fail (2026-12-07, step 5.2)

**Context:** step 5.2 limits the uploaded files and handles errors. After step 5.1 a file of any size was accepted, and a wrong format, an invalid rule file or Ollama being down all gave a generic 500. Starlette reads the whole multipart body before the endpoint runs, and writes each uploaded file to a `SpooledTemporaryFile` (in memory up to 1 MB, then on disk); its `max_part_size` limits only text fields, not files (checked in the installed source). The largest file of the project is 3.8 MB (the Adult CSV).

**Decision:**
- **Size limit in an ASGI middleware** (`api/upload_limit.py`), from `DQ_MAX_UPLOAD_MB` (default 50 MB), on the whole request body. It answers 413 at once when `Content-Length` announces too many bytes, and otherwise counts the bytes while they arrive and stops at the limit: the read that passes it raises `HTTPException(413)`, which FastAPI lets through its body parsing. The response says `Connection: close`, since the rest of the body is not read.
- **Format:** the extension of the uploaded name must be `.csv` or `.parquet` (415). A file the reader cannot parse, or with no columns, gets 422 with the reader's message.
- **Rule file:** a `RuleSet` validation error becomes FastAPI's own `RequestValidationError`, so it answers 422 in the same format as the other validation errors, with the location of the error (`["body", "rules", "rules", 0, "range"]`) and the validator message as text.
- **LLM errors** (`LlmError`) go through one exception handler: 503 when Ollama cannot be reached, 504 when it does not answer in time, 502 for an error answer (a model not pulled, an answer cut at the token limit). The status comes from the cause of the `LlmError`.
- **`/check` with `explain=true` keeps the rule results when the LLM fails:** 200 with `explanations: []` and the reason in a new optional `explanation_error` field of `Report`. The CLI fills it too (it used to leave `explanations` null) and the Markdown report says why the explanations are missing.
- **One error format, FastAPI's `{"detail": ...}`:** a string for simple errors, a list for validation errors.

**Rationale:**
- Reject early, before spending resources: a check in the endpoint would protect the memory (Polars never reads the file) but not the disk nor the upload time, because the whole file would already be stored. The middleware stops a 10 GB upload after 50 MB.
- Status codes tell whose fault it is: 4xx asks the client to change the request, 5xx says that a service behind the API failed, and 502, 503 and 504 tell a wrong answer, an unreachable Ollama and a slow one apart.
- The rule results are deterministic and do not depend on the LLM: losing them because the explanations failed would throw away the useful part. The `null` / `[]` distinction already existed in `Report`; the new field says why.
- One error format: the client always reads `detail`, including in the errors FastAPI writes by itself, with no extra code and as the FastAPI documentation describes.

**Rejected:**
- A size check in the endpoint on the received file (`file.size`): a few lines and a limit per file, but too late for the disk and the upload time.
- `/check` failing with 502, 503 or 504 when the explanations fail: coherent with `/suggest-rules` and impossible to miss, but the client loses the rule results and must upload the file again without `explain`.
- Problem Details (RFC 9457, `application/problem+json`): an IETF standard, but FastAPI's own validation errors would have to be rewritten too, or the API would have two formats, for a local single-user API with no client that uses the standard fields.

**Checked by hand** on the running API: a 60 MB CSV gets 413, a `.txt` 415, a broken Parquet 422, a range rule with `min` greater than `max` 422 with its location, `/suggest-rules` with Ollama unreachable 503 and with a model that is not pulled 502, and `/check` with `explain=true` and Ollama unreachable 200 with the rule results and `explanation_error`.


## D41 - API image: multi-stage build with uv (2026-12-07, step 5.3)

**Context:** step 5.3 packs the API in a Docker image, started by Docker Compose next to Ollama. The dependencies are managed by uv 0.13 with a `uv.lock`; the API needs only the runtime dependencies, the code in `src/` and the prompts in `prompts/`.

**Decision:** a two-stage Dockerfile.
- **Builder:** `python:3.12-slim` with the uv binary copied from the official image `ghcr.io/astral-sh/uv:0.13.0`. It copies `pyproject.toml` and `uv.lock` first and runs `uv sync --frozen --no-dev` to install the dependencies, then copies `src/` and installs the project.
- **Runtime:** a clean `python:3.12-slim` that receives only the `.venv`, `src/` and `prompts/`, at the same path as in the builder, and runs as a non-root user.

**Rationale:**
- The final image holds no uv, no uv cache and no build tool: it is smaller and has less to attack.
- Copying the lock file before the code keeps the dependency layer in the build cache: a code change rebuilds only the last layers.
- `--frozen` installs exactly the versions of `uv.lock`, the same as on the development machine, and fails if the lock does not match `pyproject.toml`.

**Rejected:**
- A single stage on `ghcr.io/astral-sh/uv:python3.12-bookworm-slim`: a shorter Dockerfile, but uv and its cache stay in the image the service runs from.

## D42 - Docker Engine inside WSL2, with the NVIDIA Container Toolkit (2026-12-07, step 5.3)

**Context:** step 5.3 needs Docker and Docker Compose on the development machine (Windows with WSL2, Ubuntu with systemd), and the Ollama container needs the RTX 4060 Ti. Docker was not installed.

**Decision:** Docker Engine (`docker-ce`) and the Compose plugin installed from Docker's apt repository inside the WSL2 distribution, and the NVIDIA Container Toolkit configured as a Docker runtime (`nvidia-ctk runtime configure --runtime=docker`), so that Compose can reserve the GPU.

**Rationale:**
- Open source and the same setup as a Linux server: what runs here runs the same way in CI and on a host without Windows.
- Lighter than a Windows application that is always running, and no licence terms to check.
- Every piece is visible (apt repository, systemd service, `docker` group, GPU runtime), so it can be explained.

**Rejected:**
- Docker Desktop for Windows with the WSL2 backend: one installer that brings Compose and GPU support, but a heavy closed application outside WSL2, with a licence that is free only for personal use and small companies.

## D43 - Ollama in Compose: CPU by default, GPU through an override file (2026-12-07, step 5.3)

**Context:** the Compose file starts the API next to an Ollama container. On the development machine Ollama must use the RTX 4060 Ti, which Docker reaches through the NVIDIA Container Toolkit (D42). A Compose service that reserves an NVIDIA GPU does not start on a machine without one, and the README promises that anyone who clones the repository can run everything.

**Decision:** `docker-compose.yml` runs both services on the CPU and works on any machine with Docker. A second file, `docker-compose.gpu.yml`, adds only the GPU reservation of the `ollama` service (`deploy.resources.reservations.devices`, driver `nvidia`). The GPU variant starts with `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up`, behind a `make` target.

**Rationale:**
- The base file starts everywhere: without NVIDIA the models answer slowly, but the whole flow runs.
- Merging several files is Compose's own mechanism for variants: the override holds only what changes, the GPU.
- On the development machine nothing changes: the GPU variant is the one in use.

**Rejected:**
- One file with the GPU always reserved: one file and a short command, but Compose refuses to start on a machine without an NVIDIA GPU and the Container Toolkit.

## D44 - Models of the Ollama container: a named volume filled by a one-shot pull service (2026-12-07, step 5.3)

**Context:** the Ollama container starts with no models. On the development machine a native Ollama already holds the three models of the project (19 GB in `/usr/share/ollama/.ollama/models`, owned by the `ollama` user) and listens on `127.0.0.1:11434`.

**Decision:**
- The models of the container live in a named volume, `ollama_models`, so they survive when the containers are removed and recreated.
- A one-shot service, `ollama-pull`, runs `ollama pull` for `DQ_MODEL` against the `ollama` service and exits. The API starts only after it has completed successfully (`depends_on` with `condition: service_completed_successfully`). When the model is already in the volume the pull only checks it and ends at once.
- The port of the Ollama container is not published on the host: the API reaches it on the Compose network as `http://ollama:11434`, so it does not clash with a native Ollama on port 11434.

**Rationale:**
- Self-contained and the same on every machine: whoever clones the repository needs only Docker, not an Ollama installed on the host.
- The model to pull comes from the same `DQ_MODEL` setting the API uses, so the two cannot disagree.
- The download happens once (6.6 GB for the default `qwen3.5:9b`); disk space is not a constraint on the development machine.

**Rejected:**
- A bind mount of the host's model folder: no download and no second copy, but it depends on a path and an installation that exist only on one machine, the files belong to another user, and two Ollama servers would write the same folder.

**Known limit:** the native Ollama and the container share the 16 GB of VRAM. The native one unloads its model after 5 minutes without requests; stop it (`sudo systemctl stop ollama`) while the Compose services run.

**Checked by hand** with `make compose-up-gpu` on the development machine: the API image is 467 MB; Ollama in the container finds the RTX 4060 Ti and runs `qwen3.5:9b` 100% on the GPU; `/health`, `/profile`, `/suggest-rules` and `/check` with `explain=true` answer 200 on Penguins, and the LLM calls are appended to `logs/llm_calls.jsonl` on the host. The first start took 31 minutes, almost all of it downloading the Ollama image and the model.

## D45 - Branch coverage with pytest-cov, as a tool and not a gate (2026-12-07, step 5.4)

**Context:** step 5.4 asks for API tests with pytest and TestClient. Steps 5.1 and 5.2 had already written 27 of them, so the work was to find what they missed. Reading the code finds the behaviours one thinks of; it does not show a branch nobody noticed.

**Decision:** `pytest-cov` 7.1.0 as a development dependency, with branch coverage on the `dq_copilot` package (`[tool.coverage.run]` in `pyproject.toml`) and a `make coverage` target that prints the missing lines. No minimum threshold: `make test` does not fail on the percentage. The measured numbers go in `docs/metrics.md`.

**Rationale:**
- Measured gaps instead of guessed ones: on the API it showed a branch no test took (a Parquet file with no columns) and the paths of the size limit middleware that FastAPI never reaches, besides the behaviours found by reading the code.
- Branch coverage, not only line coverage: an `if` without an `else` is covered by one test, but only one of its two ways is checked.
- No gate, because coverage says which lines ran, not whether the assertions are good: a threshold invites tests written for the number. The tests were written from behaviours (status, body, calls made to the fake LLM), and coverage only pointed at where to look.

**Rejected:**
- No tool, only the list of cases from reading the code: no dependency, but a branch that was not noticed stays untested and there is no number to show.

## D46 - Docker image build in CI: Docker's official actions with the GitHub Actions cache (2026-12-07, step 5.5)

**Context:** step 5.5 asks the CI to check lint, tests and the Docker image build. The `lint-test` job already ran lint and tests; nothing checked that the Dockerfile still builds. A GitHub runner starts empty on every run, so a build without a cache installs every dependency again.

**Decision:** a `docker` job, in parallel with `lint-test`, that builds the API image with `docker/setup-buildx-action` v4.4.1 and `docker/build-push-action` v7.4.0, with `push: false` and the build cache stored in the GitHub Actions cache (`cache-from: type=gha`, `cache-to: type=gha,mode=max`). The image is not published to any registry: the roadmap asks only to build it.

**Rationale:**
- A separate job runs at the same time as lint and tests, and its failure says at once that the image is broken, not the code.
- The `gha` cache backend keeps the layers between runs, so the order of the Dockerfile (D41) pays off in CI too: when only the code changes, the dependency layer is reused. `mode=max` caches the layers of the builder stage as well, not only those of the final image.
- These are the actions Docker documents for GitHub Actions; their versions are pinned like the other actions of the workflow.

**Rejected:**
- A plain `docker build .` step: no external action and the same command as on the development machine, but every run rebuilds every layer from scratch.

## D47 - Smoke test of the image in CI: start the container and wait for /health (2026-12-07, step 5.5)

**Context:** a Docker image can build without errors and still not start: a file not copied into the runtime stage, a wrong `PATH` to the virtual environment, a folder the non-root user cannot write, an import that fails. The unit tests run on the source tree, not in the image, so they cannot see any of this.

**Decision:** after the build, the `docker` job loads the image into the runner's Docker (`load: true`), starts a container, waits up to 90 seconds for the Dockerfile's `HEALTHCHECK` to report `healthy`, then calls `/health` with `curl`. If a step fails, the container logs are printed. Ollama is not started: `/health` does not use it.

**Rationale:**
- It checks that the image starts, which is exactly what neither the build nor the unit tests check.
- It reuses the `HEALTHCHECK` of the Dockerfile, the same signal that Docker Compose waits for, so CI and Compose agree on what "started" means.
- A few lines of shell and a few seconds per run.

**Rejected:**
- Build only: what the roadmap asks for, and a shorter job, but an image that builds and does not start would pass the CI.

## D48 - README layout: a short README and the usage reference in docs/usage.md (2026-12-07, step 5.6)

**Context:** step 5.6 asks for a README that can be understood in two minutes: the problem, the architecture, startup in a few commands, a sample report, the evaluation results and the limitations. The README so far was mostly a usage manual (data, CLI commands, evaluation, API, Docker), and adding the new sections to it would bring it to about 200 lines.

**Decision:** the README holds only what a first reader needs: the problem, a Mermaid diagram of the architecture, the quick start, a sample report, the results table and the limitations. The detailed usage (datasets, CLI commands, evaluation commands, API endpoints and errors, Docker Compose) moves to `docs/usage.md`, linked from the README.

**Rationale:**
- The first reader, often someone screening the project, sees what it does and what it measured without scrolling past a wall of commands.
- It follows the layout the repository already has: reference material lives in `docs/` (`metrics.md`, `decisions.md`), the README points to it.
- The usage reference keeps every command in one place for whoever wants to run the project.

**Rejected:**
- A single README with the new sections on top and the manual below: everything in one file and no link to follow, but about 200 lines where the two-minute part mixes with the reference.

## D49 - Sample report of the README: rules proposed by the LLM (2026-12-07, step 5.6)

**Context:** step 5.6 asks for a sample report in the README. It can come from the hand-written rule file `examples/rules/penguins.json` or from rules proposed by the LLM; in both cases the explanations come from a real `--explain` run.

**Decision:** the rules are proposed by `qwen3.5:9b` through `/suggest-rules` on the source Penguins dataset (profile mode) and saved to `examples/rules/penguins_llm.json`. They are then run with `python -m dq_copilot.report --explain` on the copy of Penguins with injected errors (`eval/data/penguins/penguins.parquet`, written by `make inject`), presented as a new batch of data. The full report is committed under `examples/reports/`, and the README shows an excerpt.

**Rationale:**
- It shows the whole flow, profile → proposed rules → report → explanations, which is the point of the project; hand-written rules would show only the rule engine and the explanations.
- Saving the proposed rules makes the report reproducible without asking the model again: `report` on the same rule file gives the same violations.
- The rules run on a different batch from the one they were proposed on, which is how they are meant to be used: learned from data known to be good, checked on the data that arrives next. On the source dataset itself every proposed rule passes, because the model takes the ranges and the allowed values from the profile of that same data, so the report would have nothing to explain.
- A false alarm among the proposed rules is shown as it is: it matches the false alarm rate reported in `docs/metrics.md`.

**Rejected:**
- Hand-written rules: the command already documented and a report with only real anomalies, but the rule proposal, the central part of the project, would not appear.

## D50 - Results in the README: the v2 table by model and mode only (2026-12-07, step 5.6)

**Context:** step 5.6 asks for the evaluation results table in the README. `docs/metrics.md` holds several: the current v2 results by model and mode and by dataset, the comparison of prompts v1 and v2, the v1 results and the temperature 0 baseline.

**Decision:** the README shows only the v2 table by model and mode (recall, false alarm rate, valid answers at the first attempt, tokens and seconds per run), a few sentences on what it says, including the gain of v2 over v1 with its measured numbers, and a link to `docs/metrics.md` for everything else.

**Rationale:**
- Six rows answer the first question of a reader: which model, with or without tools, and at what cost.
- The gain from the error analysis stays visible in one sentence, without a second wide table that would make the README harder to read in two minutes.
- One source for the details: the other tables live only in `docs/metrics.md`, so they cannot drift apart.

**Rejected:**
- The v2 table and the v1 to v2 comparison table: it shows the whole improvement loop, but two wide tables lengthen the README and dilute its first reading.

## D51 - Demo recorded in the terminal with VHS, from a versioned script (2026-12-07, step 5.7)

**Context:** step 5.7 asks for a demo GIF or a short video, so that a reader of the README sees the project work in a few seconds without installing anything. The project has no graphical interface: it is a command line and an HTTP API, whose generated documentation (Swagger UI at `/docs`) is the only page in a browser.

**Decision:** a terminal demo recorded with [VHS](https://github.com/charmbracelet/vhs): a `.tape` file in the repository lists the commands to type and the pauses, and `vhs` renders it to a GIF shown in the README. VHS and its dependencies (`ttyd`, `ffmpeg`) are installed in WSL2 with apt, from Charm's repository as the VHS README describes, and `jq` with them for the demo commands.

**Rationale:**
- Reproducible and versioned like the code: the script is reviewed in a pull request, and after a change the GIF is rendered again with one command instead of being recorded again by hand.
- It shows the same flow as the quick start of the README, in the interface the project actually has.
- A mistyped command cannot spoil a take: VHS types exactly what the script says.

**Rejected:**
- The official VHS Docker image, extended with `curl` and `jq` and run by a `make demo` target: nothing installed in WSL2 and the VHS version pinned, but a Dockerfile, a target and a 2.1 GB image only for the demo, which could show the API calls and not the command line.
- A screen recording of Swagger UI in the browser (ScreenToGif on Windows): more visual and nothing to install in WSL2, but every change means recording again by hand, the long JSON answers have to be scrolled, and the Markdown report is not rendered.

## D52 - Demo script: rules from the API, report from the command line, LLM waits cut (2026-12-07, step 5.7)

**Context:** the demo of D51 needs a script. Rules can be proposed only through the API (`/suggest-rules`): the command line has no command for it. The report can come from `/check`, which answers in JSON, or from `python -m dq_copilot.report`, which writes Markdown. Each LLM call takes 15 to 20 seconds on the development machine, too long to watch in a GIF.

**Decision:** the same flow as the sample report of the README (D49), in three commands:
1. `curl` to `/suggest-rules` on the source Penguins dataset, the `rules` object kept with `jq` and printed one rule per line;
2. `python -m dq_copilot.report` with `--explain` on the batch with injected errors, written to a Markdown file;
3. `less` on the report, paged to show the rules table and the explanations.

The script hides the recording while the LLM answers (`Hide`, `Wait`, `Show`): the command is typed on screen and its result appears at once. The report command prints the measured time of its LLM call, so the cut does not hide how long it takes.

**Rationale:**
- The Markdown report is the most readable result to show; the API still appears in the first command, as in the quick start.
- Paging with `less` shows the top of the report (summary and rules table) and its end (explanations); printed whole, the report would scroll past the table.
- A GIF of a minute of waiting would not be watched; cutting the waits keeps it short, and the timing line keeps it honest.

**Rejected:**
- API only, with `/check` and a `jq` filter on its JSON: one interface, identical to the quick start, but JSON output and a long filter command are hard to read in a GIF.

## D53 - Recall counts a catch only if the rule tells the error from the original value (2026-12-28, review of the evaluation)

**Context:** a review of the whole evaluation found that the recall of D34 rewards useless rules. An error counted as caught when a failed rule on its column flagged its cell, no matter how many other cells the rule flagged. Two real cases on Online Retail: `unique` on `InvoiceNo`, which flags 99% of the source rows because an invoice has many lines, and `regex` `^INV-\d+$`, built by the model on an injected value, which flags every valid number. The first scored all the errors of the column, the second two thirds. The false alarm rate counts such a rule as one alarm among many, so it did not balance the recall.

**Decision:** an injected error is caught only when a failed rule on its column flags the cell in the corrupted dataset **and does not flag the same cell in the source**, where it held its original value. The comparison is rule by rule, so a bad rule does not hide a good one on the same column. The three saved evaluations were scored again with `make score`, with no LLM call; `docs/metrics.md` and the README hold the new numbers.

**Rationale:**
- It measures what D34 meant to measure, whether the model understood the problem: a rule that treats the wrong value and the right one the same way has not found the error.
- No threshold to choose or defend: the source holds the original value of every injected cell, in the same position (D33).
- A rule that is only too strict keeps the credit it deserves: a minimum of 3400 on `body_mass_g` still catches 0 where the original was 4200, and loses only the cells whose original it would flag too.
- Generate-then-score (D35) paid off: fixing the metric took seconds and no GPU time.

**Effect:** no run scores higher than before. With the v2 prompts `qwen3.5:9b` goes from 0.70 to 0.63 without tools and from 0.67 to 0.63 with tools, `gemma4:12b` from 0.64 and 0.61 to 0.56 in both modes, `llama3.1:8b` without tools from 0.66 to 0.46. The conclusions on the prompts hold: for `qwen3.5:9b` and `gemma4:12b` the ranges of v1 and v2 still do not overlap. Two readings change: `llama3.1:8b` is no longer close to the other models, and the wrong formats of `InvoiceNo` are almost never caught (one run out of 60, a third of them).

**Also fixed in the same review:**
- `make score` compares the checksums of the corrupted data with `eval/injected.json`, and its config with the manifest of the runs: scoring on other data stops with an error instead of giving wrong numbers.
- `allowed_values` no longer raises on numbers too large for the column, and compares a `Float32` column in 32 bits (`0.1` was reported as not allowed even when listed).
- A `regex` must also compile alone: `a)|(?:b` was accepted, because it is valid only once anchored, where it escapes the anchor.

**Rejected:**
- Keeping the metric and stating the limit: no number changes, but a known flaw in the headline number is hard to defend.
- Ignoring rules that flag more than a share of the source rows (10% or 50%): simple, but the threshold is arbitrary and moves the result (0.59 or 0.64 for `qwen3.5:9b` without tools).
- Ignoring `unique` rules: it fixes the most common case, not the `regex` one.

## D54 - A date bound on a datetime column means the whole day (2026-12-28, review of the rule engine)

**Context:** a `range` rule can have a date with no time as a bound, also on a column of dates and times. Polars compares the two by reading the date as midnight, so `max: 2011-12-09` flagged a sale of 9 December at 12:50 as out of range.

**Decision:** on a datetime column, a bound that is a plain date is compared with the day of the value: `max: 2011-12-09` accepts every time of that day. A bound with a time stays exact, so `2011-12-09T00:00:00` still means midnight. A date `min` is unchanged, because a day starts at midnight.

**Rationale:**
- "Up to 9 December" includes 9 December, for a person and for a model that reads the last day in the profile and writes it as a bound. The midnight reading gives false alarms on correct data.
- Who wants an exact limit can still write the time.
- Comparing days, instead of adding one day to the bound, needs no special case for the last date Python can represent. It also makes date bounds work on columns with a time zone, where they were an error.
- No published number changes: no saved evaluation has such a rule, and scoring the three folders again gives the same files.

**Rejected:**
- Keeping midnight and documenting it: the engine stays as it is and matches SQL, but it is a known trap, and telling the models would mean a new prompt version, new recordings and a new evaluation.

## D55 - When no answer is all valid, keep the best attempt, not the last (2026-12-28, review of the LLM code)

**Context:** D23 validates every rule on its own, so that one bad rule does not discard the good ones. But only the last answer counted, and a retry can make things worse. With 14 valid rules and one invalid in the first answer, all 14 were lost if the second answer was cut at the token limit, if the next ones were not JSON, or if the model repeated only the rule to fix. It never showed in the evaluations: one run out of 198 needed a second attempt, and it worked.

**Decision:** if no answer is free of errors, the one with the most valid items is kept, the latest if several have as many. If a call fails (`LlmError`) after an answer with valid items, those are kept and the failure is logged; the error is raised only when there is nothing to keep. `rejected` holds the errors of the answer that was kept. The same loop serves the explanations.

**Rationale:**
- It extends the principle of D23 from one answer to the whole task.
- One answer is consistent, because the model wrote its rules together, and easy to find in the call log.
- An answer with no errors is still final, even with fewer rules: the retry message tells the model it may remove a rule it cannot correct.

**Rejected:**
- The union of the valid rules of every attempt: nothing is ever lost, but it can mix two versions of the same rule, such as two ranges on one column, and needs more logic to choose.
- Keeping the last answer: simpler, but it contradicts D23 in the cases above.

**Also fixed in the same review:**
- A binary column in a Parquet file made the tools, the explanations, the JSON report and `/check` fail; its values are now shown as `<binary, N bytes>`. NaN and infinity were shown to the model and in the report as `null`, like a missing value; they are now text.
- A long list in one cell was sent to the model whole; it is truncated like text.
- The README states how wide a table can be: with columns like those of Adult the prompt fills the default context at about 60 columns. Ollama refuses a longer prompt with an error, it does not shorten it (checked with a real call).

## D56 - Tool results that leave no room for the answer are dropped (2026-12-28, review of the LLM code)

**Context:** the context budget of D29 ends the explore phase, but the results of the last turn stay in the conversation. One turn within every limit can fill the context: on Adult, 20 sample rows and the profiles of 7 columns gave an answer prompt of 7,689 tokens out of 8,192. The answer was cut after 503 tokens and the whole run was lost.

**Decision:** when the budget ends the phase, the size of the answer prompt is estimated as in D29. While it leaves fewer than `DQ_ANSWER_RESERVE_TOKENS` (default 768) free in `num_ctx`, the longest result of the last turn is replaced by a note: `error: result dropped, it does not fit in the context; answer from what you have already seen`. The call log keeps both sides: the explore record has what the tool returned, the answer record what the model was sent.

**Rationale:**
- It prevents the failure instead of repairing it, and the model keeps everything else it has seen. The longest result first means the fewest results lost.
- The threshold comes from the saved evaluations: an answer takes 434 output tokens at the median and 972 at the 95th percentile. The estimate is 6% to 27% above the real prompt, because the answer call has no tool definitions, so a reserve of 768 leaves in practice more than 1,000.
- With 768, no saved run with tools changes (checked on the logs of all of them), so the published numbers still describe the current code. A reserve of 1,024 would have changed 7.

**Checked:** the same turn on Adult now drops `sample_rows`, sends a prompt of 5,597 tokens and gives 17 valid rules.

**Known limit:** a very long answer (the longest seen is 1,577 tokens) could still be cut after a nearly full prompt.

**Rejected:**
- Asking again with the profile only when the answer is cut: simpler, but it throws away the whole exploration and pays one more call, after waiting for the one that failed.
- Dropping results as soon as the 60% budget is passed: more room, but it takes away results that fit today and would mean measuring the tools mode again.

## D57 - The call log of the containerized API: a committed folder, the UID of the host, a check at start-up (2026-12-28, review of the API)

**Context:** Compose mounts `./logs` in the API container, so that the call log is a normal file on the host. The folder was git-ignored, so a fresh clone did not have it: Docker created it as root, and the API, which runs as a normal user, could not write in it. Whoever followed the README got a 500 from `/suggest-rules`, after waiting for the model download and for the LLM. It never showed on the development machine, where the folder existed, nor in the CI, which only called `/health`.

**Decision:**
- **`logs/` is committed empty** (`logs/.gitkeep`; its content stays ignored), so it belongs to who clones the repository.
- **The image runs with the UID of the host:** the Makefile passes `HOST_UID` (`id -u`) to the `UID` build argument that the Dockerfile already had. The default stays 1000.
- **The API checks the log at start-up** (`CallLog.check_writable`) and does not start if it cannot write it, with a message that says what to look at.
- **The CI starts the container with `logs/` mounted** and checks that the log is on the host.

**Rationale:**
- The log is one of the things the project shows: it must be easy to open with `jq` or an editor.
- Every LLM call must be logged, so an API that cannot log is broken. It is better to say so at start-up than after 15 seconds of LLM time.
- The bug was in the first command of the README, and only a fresh clone could show it: the CI is always one.

**Rejected:**
- A named volume for the logs: the permissions always work, because Docker copies the owner from the image, but the log is no longer a file in the project folder.
- Running the container as root: no permission problem, but more damage from a flaw, and log files owned by root on the host.

**Known limit:** who runs `docker compose` without `make`, with a UID other than 1000, must set `HOST_UID`.

**Checked** on a fresh clone with a new image: `/suggest-rules` on Penguins answers 200 and the log belongs to the user. With a folder owned by root the API stops at start-up with the message above.

**Also fixed in the same review:**
- A rule file that is not UTF-8 (`>` in Windows PowerShell writes UTF-16) and a NaN bound got a 500: now 422. A byte order mark is accepted.
- `/health` needed a thread of the pool, so 45 slow LLM requests made it wait 4.5 seconds, more than the health check of the image allows. It is now `async`.
- A few corrupted Parquet files (5 out of 1,500 damaged at random) make the Rust code of Polars panic, an exception that `except Exception` does not catch: now 422.

## D58 - A limit on the cells of a Parquet file, read from its metadata (2026-12-28, review of the API)

**Context:** the size limit of D40 counts the bytes that arrive, and a Parquet file is compressed. A column of 100 million equal numbers is a file of 0.23 MB, but profiling it took 2.2 GB of memory. A few MB could use all the memory of the machine, and the container has no memory limit.

**Decision:** before reading a Parquet file, the API multiplies its rows by its columns, both written in the metadata, and answers 413 above `DQ_MAX_CELLS` (default 50 million). CSV files are not checked: every value takes room in the file, so the size limit is enough.

**Rationale:**
- The check comes before the cost: the file above is refused in 0.04 seconds with 30 MB of memory.
- The answer says what is wrong and what the limit is.
- Room to spare: Online Retail, the largest dataset of the project, has 4.4 million cells. A table at the limit (10 million rows, 5 integer columns) took about 720 MB.

**Known limit:** cells are an estimate. Long texts weigh more than numbers, and a list in one cell counts as one, so a file built on purpose can still use a lot of memory. The API is a local, single-user service.

**Rejected:**
- A memory limit on the container: one line, and it protects from any cause, but Docker kills the API, so the client gets a closed connection with no reason, the other requests are lost, and `make api` is not covered.

## D59 - ISO dates and codes with leading zeros recognized in CSV files (2026-12-28, review of the profiling)

**Context:** a CSV file has no types, and Polars infers only some of them. Dates stayed text and `00123` became the number 123. On a CSV of 300 orders with one dated 2204, `qwen3.5:9b` proposed the right rules, but the `range` on the date could not run, so the wrong date was missed, and the two `type` rules (a date, a text zip code) were false alarms. The zeros were also lost from the report. The evaluation could not show it: its only CSV file, Penguins, has neither.

**Decision:** `read_dataset` corrects two inferences of Polars on CSV files.
- A text column where **every** value is an ISO date or datetime with no time zone gets that type.
- A numeric column where **any** value has a leading zero is read again as text. A plain `0` and `0.5` are numbers.

**Rationale:**
- Silent data loss is what the project is meant to catch (as in D7), and CSV is the format most people try first.
- ISO only, not Polars' own `try_parse_dates`: that one reads `03/04/2024` as 3 April, which is wrong for a file written in the United States, with no warning.
- One value that does not parse keeps the whole column as text, so an impossible date such as `2024-02-30` is still visible instead of becoming a null.

**Checked:** on the same CSV the wrong date is found and the false alarms are gone. The prompts of the three evaluation datasets and all the scores are identical to the saved ones.

**Known limit:** a batch with one invalid date has a text column, so a date `range` ends with the outcome `error` and flags no row; a `type` rule on the column fails and says why.

**Rejected:**
- Documenting the problem and suggesting Parquet: no code, but the project would fail on the most common format.

**Also fixed in the same review:**
- The README and other documents said that DuckDB files are supported. No code ever read them, so the claim is removed.
- `make data` interrupted while extracting an archive did not extract it again; a download now also has a timeout.
- In the Markdown report a column name with a line break split its title, and a regex `a\|b` was shown as `a|b`.

## D60 - Ollama 0.40.26 and 24 GB of memory for WSL2 (2026-12-30, step 6.1)

**Context:** phase 6 brings in `qwen4:35b-iq2s`, a 25 GB file on a machine with 16 GB of VRAM. The native Ollama was already at 0.40.26, while Docker Compose and the documents still said 0.40.19. WSL2 had 16 GB of the 32 GB of RAM.

**Decision:**
- Ollama 0.40.26 in `docker-compose.yml`, the same version as the native one.
- 24 GB of memory for WSL2 (`memory` under `[wsl2]` in `.wslconfig`, on the Windows side).

**Rationale:**
- One version everywhere: the same model can behave differently in two versions of Ollama, so the evaluation and the container must use the same one.
- The model does not fit in the VRAM as a whole. Ollama puts 12.6 GiB of weights on the GPU and maps the other 10.7 GiB from the file: Linux reads them from disk when they are needed and keeps them in the page cache, as long as there is free memory. More memory for WSL2 leaves room for that cache next to Docker and the datasets.
- 8 GB stay with Windows.

**Observed (one load, not metrics):** `ollama ps` reports 13 GB and "100% GPU" with a context of 8192 tokens. That column does not count the mapped weights, so it does not mean that the whole model is on the GPU. The model also answered with the previous 16 GB: the extra memory is headroom, not a requirement, and its effect on speed was not measured.

**Checked by hand** on Penguins, one seed: `qwen3.5:9b`, `gemma4:12b` and `llama3.1:8b` gave valid rules at the first attempt, with and without tools (6 runs of 6). With `make compose-up-gpu` the container runs `qwen3.5:9b` on the GPU and `/suggest-rules` answers 200: 94 s for the first request, which loads the model, and 15 s for the second.

**Known limit:** the numbers in `docs/metrics.md` and in the README were measured on 0.40.19 and keep that label until the evaluation of step 6.3.

**Rejected:**
- Staying on 0.40.19 in Docker: nothing to check, but the container would differ from the Ollama used for the evaluation.

## D61 - JSON mode without a schema for the models whose schema Ollama reorders (2026-12-30, step 6.2)

**Context:** with the `RuleSet` schema, `qwen4:35b-iq2s` repeated `row_count` rules until the token limit, with every seed tried, at temperature 0.3 and 1, and also with thinking on. Same symptom as in D22, so the order of the properties was the first suspect. A probe asked for an object with `zeta`, `mid` and `alpha`, in this order: `qwen3.5:9b` kept it, `qwen4:35b-iq2s` wrote `alpha`, `mid`, `zeta`. For this model Ollama 0.40.26 sorts the properties alphabetically, so `column` comes before `rule` again. The prompt shows `rule` first, and the only rule type that can start with it is `row_count`, which has no `column`. Declaring `rule` first in the models, the fix of D22, cannot help: the order is lost after the schema is sent.

**Decision:**
- The models listed in `DQ_JSON_MODE_MODELS` (default `["qwen4:35b-iq2s"]`) are called with `format="json"`: the grammar only guarantees well-formed JSON. The other models still get the schema.
- The callers do not change: they always pass the schema, and `OllamaClient` decides what to send. The explore phase of the agent sends no schema, so it stays free text and tool calls.
- The call log writes `json_mode: true` in the options of these calls, and nothing for the others, so the older logs and recordings are still correct.

**Rationale:**
- The guarantee moves, it does not disappear. The schema prevents a wrong shape while the model writes; Pydantic finds it afterwards, and the retry sends the errors back. The second check was already there for every answer, because the schema cannot express the meaning (D22).
- Same prompt for every model, so the comparison of step 6.3 changes one thing only, and says it.
- A list of models and not one switch: the evaluation runs several models in one go, and changing `DQ_MODEL` picks the right mode with nothing else to remember.

**Known limit:** the shape now depends on the model following the prompt, so more retries are possible. The share of valid first answers in step 6.3 will measure it.

**Rejected:**
- The schema with a prompt that shows `column` first: it ends the loop and keeps the shape guaranteed, but it needs a prompt for one model, and `max` sorted before `min` means that a model that writes `min` first can no longer add `max`. In the trial the `range` rules had only the minimum, so values that are too high would be missed.
- One switch for all the models (`DQ_STRUCTURED_OUTPUT`): simpler to read, but the evaluation would need two runs and two folders.

**Observed (one seed, not metrics):** `qwen4:35b-iq2s` gave valid answers at the first attempt in all 6 runs of the evaluation grid (three datasets, with and without tools) and in the explanations of Penguins and Online Retail.

## D62 - `qwen4:35b-iq2s` is the default model (2026-12-30, step 6.4)

**Context:** step 6.3 measured the four models on the same Ollama version, prompts, datasets and seeds ([metrics](metrics.md)). The default was `qwen3.5:9b`.

**Decision:** `DQ_MODEL` defaults to `qwen4:35b-iq2s`. `qwen3.5:9b` is documented as the light alternative. *(Changed by D64: `qwen4:35b-iq2s` is the only model of the project.)* Settings, Docker Compose, README, sample report and demo change in step 6.5.

**Rationale:**
- It finds more of the injected errors: recall 0.74 against 0.60 without tools, 0.90 against 0.60 with tools. With tools its worst seed is better than the best seed of any other model.
- It is faster (7.0 s against 16.4 s per run without tools) and raises fewer false alarms than `qwen3.5:9b` (0.19 against 0.35 without tools, 0.22 against 0.24 with tools).

**Price:**
- The first start downloads 25 GB instead of 6.6 GB, and the model takes about 13 GB of VRAM plus memory for the weights that stay on the file (D60). It was tried only on a 16 GB GPU, never on the CPU or on a smaller one.
- It needs JSON mode (D61), so the shape of its answers is checked only after they are written.

**Rejected:**
- Keeping `qwen3.5:9b`: a small download that runs on more machines, but the project would start with a model that finds fewer errors and is slower. One variable, `DQ_MODEL`, still selects it.
- `gemma4:12b`: the fewest false alarms (0.12 and 0.08), but recall 0.56.

## D63 - Tools are the default mode of `/suggest-rules` (2026-12-30, step 6.5)

**Context:** D39 made `profile` the default because tools did not raise the recall and cost more. That was measured with `qwen3.5:9b`. With `qwen4:35b-iq2s`, the default model since D62, the evaluation of step 6.3 says the opposite.

**Decision:** `/suggest-rules` uses `mode=tools` unless the request asks for `mode=profile`. The sample report of the README (D49) is generated again with this default.

**Rationale:**
- Recall 0.90 against 0.74, with ranges of the seeds that do not overlap. The gain comes almost all from Online Retail (0.30 → 0.73); Penguins is equal and Adult almost.
- The price is 5 seconds per run and 3.1 times the tokens, which cost only time on a local model. False alarms go from 0.19 to 0.22.
- The rule is the same as in D39, the default follows the measurements: the model changed, and the answer with it.

**Known limit:** with the other models tools do not raise the mean recall in the evaluation, so whoever changes `DQ_MODEL` should also send `mode=profile`. The usage guide says so.

**Rejected:**
- Keeping `profile`: faster and simpler, but the API would miss by default errors that the model can find.
- A default that depends on the model: the best mode for each one, but the same request would behave differently after a change of `DQ_MODEL`, which is hard to explain and to test.

## D64 - qwen4 is the only model, installed from Hugging Face by a script (2026-12-30, step 6.5)

**Context:** the Docker test of step 6.5 failed: `qwen4:35b-iq2s` is not in the Ollama registry. The local model had been built by hand with `ollama create` from two GGUF files that Unsloth publishes on Hugging Face (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ2_S`). Ollama can pull from Hugging Face, but not a model split into several files: the registry answers with an error that says so. On a clean machine the default of D62 could not start. In the meantime the other three models are being removed from the development machine.

**Decision:**
- `qwen4:35b-iq2s` is the default for everyone and the only model that `make eval` and `make record` use without `--models`.
- `scripts/qwen4.sh download` gets the two files from a fixed commit of the repository, resumes an interrupted download and accepts a file only if its SHA-256 matches `models/qwen4/SHA256SUMS`. `scripts/qwen4.sh create` builds the model from `models/qwen4/Modelfile`. `make qwen4` does both.
- In Docker Compose the one-shot service of D44 is now `ollama-model`: it creates qwen4 from the files mounted from the host, or pulls any other `DQ_MODEL`. If the files are missing it stops and says which command to run.
- The API container receives `DQ_MODEL` from Compose. Before, a value set in the shell reached the service that pulls the model but not the API.

**Rationale:**
- The checksums are those of the files behind the local model, so whoever clones the repository gets the model that was measured in step 6.3.
- A fixed commit and a checksum, as for the datasets (D6): the publisher can update the repository without changing what the project uses.
- The download is a separate command and not a step of `compose-up`: 25.5 GB should not start by surprise.
- Plain `sh` with `curl`: it also runs in the Ollama image, with no Python.

**Price:**
- Two commands instead of one for the first start, and disk space twice, the files and the copy inside Ollama, until the files are deleted.
- Someone with a small GPU has to choose another model by hand.

**What stays of the other models:** the committed evaluations and the recordings of the replay tests, which need no model. After a change to a prompt their recordings cannot be made again without pulling the models: they will have to be deleted then.

**Rejected:**
- `qwen3.5:9b` as the default and qwen4 as an option: a start with one command and 6.6 GB, but the project would run by default a model that finds fewer errors and that is no longer used here.
- Merging the two files into one and publishing it: a plain `ollama pull` would work, but it means hosting and maintaining a copy of someone else's model.

**Checked by hand:** the script resumed a real download and refused to create the model without the files. In the Compose stack the created model has the same ID as the measured one (`faf5da78ee18`), runs on the GPU, and `/suggest-rules` with tools and `/check` with explanations answer 200 on Penguins: 89 s for the first request, which loads the model, 9 s for the second. The full download was not run from start to end: at the 5.8 MB/s of the test it takes a little over an hour.

## D65 - Semicolon CSV files recognized from the header, decimal commas converted by column (2026-12-30, phase 7)

**Context:** where the comma is the decimal separator, as in Italy, Excel separates the columns of a CSV with a semicolon. Such a file was read as a single column with no error, or refused with an unclear message when it had decimal commas (`1,50`).

**Decision:** two rules in `read_dataset`, so they hold for the API, the command line and the evaluation.
- **Separator:** a semicolon if the header line, outside the quotes, has semicolons and no comma. A comma in every other case.
- **Decimals:** in a semicolon file, a text column where every value is a number, at least one with a decimal comma, becomes numeric.

**Rationale:**
- The user does not have to know the format, and forgetting a parameter would bring back the silent error.
- The rule on the header is one sentence and does not depend on the data. A file with commas in its header is read exactly as before.
- Decimals by column, and not with the `decimal_comma` option of Polars: with it, every decimal column of Wine Quality (UCI: semicolons, but points in the numbers) became text.
- One value that is not a number keeps the column as text, as for the dates of D59.

**Checked:** four comma files give the same data as before the change. On Air Quality (UCI, 9,471 rows, semicolons and decimal commas) `qwen4:35b-iq2s` proposed 31 valid rules through the API; they find the 114 empty rows at the end of the file and the `-200` that the dataset uses for a missing measurement.

**Known limits:** a header with both semicolons and commas outside the quotes is read as a comma file. Numbers with a thousands separator (`1.234,50`) and dates such as `30/12/2026` stay text. The file must be UTF-8, "CSV UTF-8" in Excel: another encoding is refused with an error.

**Rejected:**
- An explicit parameter (`separator=;`): no guess and any separator, but whoever forgets it still gets one column and no error.
- `csv.Sniffer` of the standard library: it guesses from the content, so its answer is hard to predict and to explain.

## D66 - The API uses the Ollama and the model of whoever runs it (2026-12-30)

**Context:** the quick start asks for a 25.5 GB download and starts a second Ollama in Docker, even for someone who already has Ollama and a model. The weights are neither in the repository nor in the API image, but the start is too heavy for a small project.

**Decision:**
- Ollama and qwen4 leave Docker Compose. The project uses the Ollama installed on the machine, with the model chosen in `DQ_MODEL`. This replaces D43, D44 and the Docker part of D64.
- Ollama stays the only LLM server supported.

**Rationale:**
- Whoever has Ollama starts with a model already on disk, and there are no longer two Ollama servers sharing the same VRAM.
- The client, the recordings and the committed evaluations stay valid: they all come from the native API of Ollama.
- `num_ctx`, `think` and the JSON format are set on every request. With other servers these options change from one to the next.

**Price:**
- Ollama must be installed by hand: Docker alone is no longer enough.
- Any model can be configured, but the quality is measured only for the four models of the evaluation. The `tools` mode needs a model with tool calling.

**Rejected:**
- Any server with an OpenAI-compatible API (LM Studio, llama.cpp, vLLM): more choice for the user, but the client would have to be rewritten, and the recordings and the evaluation made again.

## D67 - A missing model is an error that lists the installed ones (2026-12-30)

**Context:** with D66 everyone uses their own models, but the default stays `qwen4:35b-iq2s`. Whoever does not have it gets a 502 from `/suggest-rules` that does not say what to do.

**Decision:** when Ollama does not have the model of `DQ_MODEL`, the error names it, lists the installed models and says to set `DQ_MODEL`. The API starts anyway: the error comes only from a request that needs the LLM.

**Rationale:**
- The model changes the quality of the rules, so it is chosen explicitly and it is always clear which one answered.
- `/profile` and `/check` without explanations do not use the LLM, so they must work without a model.

**Price:** whoever does not have qwen4 has to set a variable, once.

**Rejected:**
- Picking an installed model with tool calling automatically: it works with no configuration, but with several models the rule would be arbitrary, and installing a new one could change the results without notice.

## D68 - The API container stays, on the network of the host (2026-12-30)

**Context:** without Ollama (D66), Compose has only the API left. Ollama listens on `127.0.0.1:11434`, the loopback address of the machine. A container with its own network has its own loopback, so it does not reach it: tried on WSL2 with `host.docker.internal`, connection refused.

**Decision:**
- One Compose file with one service, the API, on the network of the host (`network_mode: host`). `docker-compose.gpu.yml` and `make qwen4-download` are removed.
- In Compose the API listens on `127.0.0.1` instead of the `0.0.0.0` of the Dockerfile.
- `make api` is the main way to start; Docker is optional.

**Rationale:**
- The container holds the application; the model is an external dependency, reached at a configurable URL.
- With the network of the host nobody has to change the configuration of Ollama.
- On that network `0.0.0.0` would open the API, which has no authentication, to the local network. With a published port it was Docker that limited it to `127.0.0.1`.
- The image build and its test in the CI (D46, D47) stay as they are.

**Price:** the container is less isolated, because it sees every port of the machine. On Docker Desktop host networking has to be enabled, and it was not tried.

**Rejected:**
- Removing Docker: a simpler repository and one way to start, but the project would lose the containerized API, one of the skills it wants to show.
- A normal container network with Ollama on `0.0.0.0`: better isolation, but everyone would have to reconfigure Ollama and expose it beyond the loopback.

**Checked by hand** on WSL2 with Penguins: the container listens only on `127.0.0.1`; `/suggest-rules` answers 200 with `qwen4:35b-iq2s` and tools, and with `llama3.1:8b` in both modes. With a model that is not installed it answers 502 and lists the installed ones, while `/profile` answers 200.

## D69 - No default model: it is chosen in `.env` (2026-12-30)

**Context:** after D66 the default was still `qwen4:35b-iq2s`, a 25 GB model that few people have. On the development machine too the model changes often.

**Decision:** `DQ_MODEL` has no default. It is written in `.env`, or in the shell for a single run. Without it the API starts, and a request that needs the LLM gets the error of D67, with the installed models. This replaces the default of D62 and D64. `make eval` and `make record` keep `qwen4:35b-iq2s` as the model they use without `--models`.

**Rationale:**
- No model is right for every machine, so the project does not pretend to know it.
- `.env` is git-ignored: changing model does not touch the code or the repository.
- The evaluation is different: it must repeat the same measure, so its model is fixed in the code and not taken from the `.env` of who runs it.

**Price:** one more step before the first start: copy `.env.example` and write one name.

**Rejected:**
- Refusing to start without a model: the error comes earlier, but `/profile` and `/check` without explanations do not need one.
