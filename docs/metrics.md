# Metrics

Real measured numbers only. Every evaluation number below comes from a folder in `eval/results/`, committed with its call logs: `make score EVAL_OUT=<folder>` computes it again from the files, with no LLM call, and writes the same tables to `summary.md` in the folder.

## Setup of the rule proposal evaluations

**Setup**
- **Datasets** with injected errors (`make inject`, D33): Penguins (349 rows), Adult (32,887 rows), Online Retail (547,328 rows). In each one, 1% of the rows (at least 5) get one error per injection: nulls, out-of-range values, wrong formats, unexpected categories and duplicate rows. Duplicate rows are counted apart and kept out of the recall: no rule of the catalog can catch them.
- **Models** (D4): `qwen3.5:9b`, `gemma4:12b`, `llama3.1:8b`, and `qwen4:35b-iq2s` from step 6.3, on an RTX 4060 Ti 16 GB. Ollama 0.40.19 up to step 4.6, 0.40.26 in step 6.3.
- **Modes** (D35): `profile`, the compact profile only (`propose_rules`); `tools`, explore the data with tools, then answer (`propose_rules_agent`). Each section names the prompt version.
- **Repetitions** (D36): 5 seeds (1 to 5) at temperature 0.3, the default configuration: 90 runs per evaluation with three models, 120 with four.

**Metrics** (D34, recall corrected by D53)
- **Recall:** share of the injected cell errors that a proposed rule tells from the original value: the rule flags the cell with the error and does not flag the same cell in the source dataset. A rule that flags nearly every row catches nothing.
- **False alarm rate:** share of the proposed rules that fail on the source dataset, before injection. An upper bound: a correct rule that catches a pre-existing error counts as a false alarm.
- **Valid at 1st attempt:** share of runs whose first answer passed the Pydantic validation.
- **Tokens and seconds per run:** all the LLM calls of a run, prompt and output tokens; seconds are LLM and tool time, with the model already loaded (D35).

Every table by model and mode is a macro average over the datasets (D37): for each seed the metrics are averaged over the three datasets, each weighing the same, then mean, sample standard deviation and range are taken over the 5 seeds. The tables by dataset are over the 5 seeds of each combination.

## Current: four models on Ollama 0.40.26 (step 6.3)

Source: [`eval/results/20261230T091513Z`](../eval/results/20261230T091513Z/summary.md). Same prompts v2, datasets, seeds and settings as step 4.6; what changes is Ollama (0.40.19 → 0.40.26) and the fourth model. `qwen4:35b-iq2s` answers in JSON mode, with no schema, the others with the schema (D61). 120 runs, about 30 minutes.

### By model and mode

| Model | Mode | Recall (mean ± std) | Recall range | False alarm rate | Valid at 1st attempt | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:9b` | profile | 0.60 ± 0.07 | 0.55–0.70 | 0.35 | 100% | 3,493 | 16.4 |
| `qwen3.5:9b` | tools | 0.60 ± 0.09 | 0.48–0.68 | 0.24 | 100% | 12,371 | 25.8 |
| `gemma4:12b` | profile | 0.56 ± 0.04 | 0.52–0.62 | 0.12 | 100% | 3,418 | 9.1 |
| `gemma4:12b` | tools | 0.56 ± 0.04 | 0.52–0.63 | 0.08 | 100% | 21,489 | 17.6 |
| `llama3.1:8b` | profile | 0.46 ± 0.11 | 0.36–0.59 | 0.26 | 100% | 2,953 | 9.8 |
| `llama3.1:8b` | tools | 0.26 ± 0.08 | 0.15–0.35 | 0.18 | 87% | 7,107 | 16.7 |
| `qwen4:35b-iq2s` | profile | 0.74 ± 0.03 | 0.68–0.77 | 0.19 | 100% | 3,231 | 7.0 |
| `qwen4:35b-iq2s` | tools | 0.90 ± 0.05 | 0.82–0.97 | 0.22 | 100% | 9,999 | 12.1 |

### By dataset, model and mode

| Dataset | Model | Mode | Recall (mean ± std) | Recall range | False alarm rate | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| penguins | `qwen3.5:9b` | profile | 0.82 ± 0.06 | 0.76–0.88 | 0.39 | 3,086 | 16.0 |
| penguins | `qwen3.5:9b` | tools | 0.80 ± 0.16 | 0.56–0.92 | 0.25 | 14,815 | 19.6 |
| adult | `qwen3.5:9b` | profile | 0.72 ± 0.11 | 0.60–0.80 | 0.38 | 4,079 | 20.8 |
| adult | `qwen3.5:9b` | tools | 0.84 ± 0.17 | 0.60–1.00 | 0.24 | 11,458 | 37.6 |
| online_retail | `qwen3.5:9b` | profile | 0.25 ± 0.20 | 0.00–0.42 | 0.28 | 3,315 | 12.5 |
| online_retail | `qwen3.5:9b` | tools | 0.15 ± 0.11 | 0.08–0.33 | 0.22 | 10,841 | 20.3 |
| penguins | `gemma4:12b` | profile | 0.66 ± 0.04 | 0.60–0.68 | 0.00 | 2,876 | 7.3 |
| penguins | `gemma4:12b` | tools | 0.81 ± 0.07 | 0.76–0.92 | 0.00 | 26,881 | 23.3 |
| adult | `gemma4:12b` | profile | 0.59 ± 0.09 | 0.55–0.75 | 0.06 | 4,042 | 11.6 |
| adult | `gemma4:12b` | tools | 0.60 ± 0.07 | 0.55–0.68 | 0.05 | 25,917 | 16.7 |
| online_retail | `gemma4:12b` | profile | 0.42 ± 0.00 | 0.42–0.42 | 0.31 | 3,335 | 8.3 |
| online_retail | `gemma4:12b` | tools | 0.28 ± 0.18 | 0.17–0.58 | 0.21 | 11,668 | 12.8 |
| penguins | `llama3.1:8b` | profile | 0.59 ± 0.07 | 0.52–0.64 | 0.25 | 2,574 | 7.7 |
| penguins | `llama3.1:8b` | tools | 0.14 ± 0.09 | 0.00–0.20 | 0.12 | 6,325 | 11.5 |
| adult | `llama3.1:8b` | profile | 0.41 ± 0.23 | 0.12–0.64 | 0.17 | 3,433 | 12.6 |
| adult | `llama3.1:8b` | tools | 0.28 ± 0.26 | 0.00–0.55 | 0.07 | 8,343 | 28.6 |
| online_retail | `llama3.1:8b` | profile | 0.36 ± 0.24 | 0.00–0.58 | 0.35 | 2,851 | 9.1 |
| online_retail | `llama3.1:8b` | tools | 0.35 ± 0.13 | 0.25–0.49 | 0.31 | 6,654 | 10.0 |
| penguins | `qwen4:35b-iq2s` | profile | 1.00 ± 0.00 | 1.00–1.00 | 0.31 | 2,696 | 4.9 |
| penguins | `qwen4:35b-iq2s` | tools | 1.00 ± 0.00 | 1.00–1.00 | 0.22 | 11,079 | 10.2 |
| adult | `qwen4:35b-iq2s` | profile | 0.92 ± 0.11 | 0.80–1.00 | 0.06 | 3,896 | 11.0 |
| adult | `qwen4:35b-iq2s` | tools | 0.96 ± 0.09 | 0.80–1.00 | 0.08 | 9,882 | 16.2 |
| online_retail | `qwen4:35b-iq2s` | profile | 0.30 ± 0.11 | 0.25–0.50 | 0.19 | 3,100 | 5.1 |
| online_retail | `qwen4:35b-iq2s` | tools | 0.73 ± 0.11 | 0.67–0.91 | 0.36 | 9,037 | 9.9 |

### What the numbers say

- **`qwen4:35b-iq2s` finds the most errors:** 0.90 with tools and 0.74 without. With tools its worst seed (0.82) is above the best seed of every other combination (0.70). Without tools its range (0.68–0.77) overlaps only with the best seed of `qwen3.5:9b` (0.70).
- **It is the first model for which tools pay off:** 0.74 → 0.90, with ranges that do not overlap, for 3.1 times the tokens and 5 more seconds per run. Almost all the gain is on Online Retail (0.30 → 0.73): with tools it lists the valid countries in every run and catches all the unexpected ones, without tools it never does.
- **It is also the fastest without tools** (7.0 s per run) and, with tools, faster than any other model with tools (12.1 s).
- **JSON mode costs nothing here:** all its 30 runs gave a valid answer at the first attempt, with no schema.
- **`gemma4:12b` still raises the fewest false alarms** (0.12 and 0.08, against 0.19 and 0.22). Many of those of `qwen4:35b-iq2s` with tools are `not_null` rules on columns with nulls in the source, such as the measurements of Penguins: the rate is an upper bound (D34).
- **What it still misses:** with tools, the wrong formats of `InvoiceNo` (0.60 of them caught), the null `StockCode` (0.60), the out-of-range `CustomerID` (0.73) and the null `education` of Adult (0.80). In 2 runs of 5 on Online Retail it wrote `[A-Z]{1}\d{6}` for `InvoiceNo`, a letter that is there only in cancellations: the rule flags 98% of the source rows.
- **The new Ollama does not change the picture for the old models:** `gemma4:12b` and `llama3.1:8b` have the same recall and tokens as on 0.40.19, up to rounding; `qwen3.5:9b` goes from 0.63 to 0.60 in both modes, with overlapping ranges.
- **Limits:** the datasets are public and well known, so a model may have seen them in training, and a newer one more likely. The prompts were written on the misses of the older models (D38).

## Previous: prompts v2 on Ollama 0.40.19 (step 4.6)

Source: [`eval/results/20261206T135603Z`](../eval/results/20261206T135603Z/summary.md). Prompts `propose_rules/v2` and `propose_rules_agent/v2` (D38), everything else as in step 4.4.

### v1 compared with v2

"Ranges overlap" says whether the ranges of the 5 seeds with v1 and with v2 overlap: when they do not, every v2 seed did better than every v1 seed.

| Model | Mode | Recall v1 | Recall v2 | Ranges overlap | False alarm rate v1 → v2 | Valid at 1st attempt v1 → v2 | Tokens per run v1 → v2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:9b` | profile | 0.45 ± 0.09 | 0.63 ± 0.06 | no | 0.26 → 0.33 | 100% → 100% | 2,992 → 3,514 |
| `qwen3.5:9b` | tools | 0.35 ± 0.06 | 0.63 ± 0.02 | no | 0.20 → 0.24 | 100% → 100% | 9,990 → 11,700 |
| `gemma4:12b` | profile | 0.40 ± 0.04 | 0.56 ± 0.03 | no | 0.07 → 0.12 | 100% → 100% | 2,963 → 3,418 |
| `gemma4:12b` | tools | 0.37 ± 0.05 | 0.56 ± 0.04 | no | 0.12 → 0.08 | 100% → 100% | 19,491 → 21,489 |
| `llama3.1:8b` | profile | 0.32 ± 0.04 | 0.46 ± 0.11 | yes | 0.23 → 0.26 | 100% → 100% | 2,491 → 2,953 |
| `llama3.1:8b` | tools | 0.25 ± 0.07 | 0.26 ± 0.08 | yes | 0.16 → 0.18 | 100% → 87% | 5,821 → 7,107 |

### By model and mode

| Model | Mode | Recall (mean ± std) | Recall range | False alarm rate | Valid at 1st attempt | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:9b` | profile | 0.63 ± 0.06 | 0.57–0.70 | 0.33 | 100% | 3,514 | 17.7 |
| `qwen3.5:9b` | tools | 0.63 ± 0.02 | 0.60–0.66 | 0.24 | 100% | 11,700 | 28.0 |
| `gemma4:12b` | profile | 0.56 ± 0.03 | 0.52–0.62 | 0.12 | 100% | 3,418 | 8.9 |
| `gemma4:12b` | tools | 0.56 ± 0.04 | 0.52–0.63 | 0.08 | 100% | 21,489 | 16.5 |
| `llama3.1:8b` | profile | 0.46 ± 0.11 | 0.36–0.59 | 0.26 | 100% | 2,953 | 9.9 |
| `llama3.1:8b` | tools | 0.26 ± 0.08 | 0.15–0.35 | 0.18 | 87% | 7,107 | 16.7 |

### By dataset, model and mode

| Dataset | Model | Mode | Recall (mean ± std) | Recall range | False alarm rate | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| penguins | `qwen3.5:9b` | profile | 0.82 ± 0.05 | 0.76–0.88 | 0.40 | 3,078 | 16.9 |
| penguins | `qwen3.5:9b` | tools | 0.86 ± 0.07 | 0.76–0.92 | 0.29 | 13,084 | 18.7 |
| adult | `qwen3.5:9b` | profile | 0.72 ± 0.11 | 0.60–0.80 | 0.34 | 3,985 | 19.6 |
| adult | `qwen3.5:9b` | tools | 0.84 ± 0.17 | 0.60–1.00 | 0.23 | 11,272 | 38.8 |
| online_retail | `qwen3.5:9b` | profile | 0.37 ± 0.11 | 0.17–0.42 | 0.27 | 3,480 | 16.7 |
| online_retail | `qwen3.5:9b` | tools | 0.18 ± 0.09 | 0.08–0.33 | 0.20 | 10,746 | 26.4 |
| penguins | `gemma4:12b` | profile | 0.66 ± 0.04 | 0.60–0.68 | 0.00 | 2,876 | 7.0 |
| penguins | `gemma4:12b` | tools | 0.81 ± 0.07 | 0.76–0.92 | 0.00 | 26,881 | 21.1 |
| adult | `gemma4:12b` | profile | 0.59 ± 0.09 | 0.55–0.75 | 0.06 | 4,042 | 11.8 |
| adult | `gemma4:12b` | tools | 0.60 ± 0.07 | 0.55–0.68 | 0.05 | 25,917 | 16.2 |
| online_retail | `gemma4:12b` | profile | 0.42 ± 0.00 | 0.42–0.42 | 0.31 | 3,335 | 8.0 |
| online_retail | `gemma4:12b` | tools | 0.28 ± 0.18 | 0.17–0.58 | 0.21 | 11,668 | 12.1 |
| penguins | `llama3.1:8b` | profile | 0.59 ± 0.07 | 0.52–0.64 | 0.25 | 2,574 | 7.8 |
| penguins | `llama3.1:8b` | tools | 0.14 ± 0.09 | 0.00–0.20 | 0.12 | 6,325 | 11.5 |
| adult | `llama3.1:8b` | profile | 0.42 ± 0.23 | 0.12–0.64 | 0.17 | 3,433 | 12.7 |
| adult | `llama3.1:8b` | tools | 0.28 ± 0.26 | 0.00–0.55 | 0.07 | 8,343 | 28.5 |
| online_retail | `llama3.1:8b` | profile | 0.36 ± 0.24 | 0.00–0.58 | 0.35 | 2,851 | 9.1 |
| online_retail | `llama3.1:8b` | tools | 0.35 ± 0.13 | 0.25–0.49 | 0.31 | 6,654 | 10.1 |

### What the numbers say

- **v2 raises the recall of every combination, four of them clearly:** for `qwen3.5:9b` and `gemma4:12b`, with and without tools, the ranges of the seeds do not overlap with v1. `qwen3.5:9b` goes from 0.45 to 0.63 without tools and from 0.35 to 0.63 with tools. For `llama3.1:8b` the ranges overlap.
- **The gains are where the error analysis pointed** (D38). Out of 15 runs per injection and mode, most of the null `species` of Penguins are caught in 15 runs without tools instead of 8; with tools, the unexpected `island` in 10 instead of 0, and the out-of-range `CustomerID` of Online Retail in 6 instead of 1.
- **The wrong formats of `InvoiceNo` are almost never caught:** of the 60 runs of v1 and v2 on Online Retail, only one, with v2, finds a real share of them (a third, with `^\d+$`). The other rules that flag them are `unique`, on a column where 99% of the source rows repeat a value, or a `regex` built on an injected value (`^INV-\d+$`), which flags every valid invoice number. Before D53 these counted as catches.
- **The price is more false alarms without tools:** 0.26 → 0.33, 0.07 → 0.12 and 0.23 → 0.26. Stricter rules (no null threshold, narrower ranges and lists) also fire on the pre-existing errors of the source datasets, which the rate counts as false alarms (it is an upper bound, D34). With tools the rate drops for `gemma4:12b` (0.12 → 0.08).
- **`llama3.1:8b` with tools barely moves** (0.25 → 0.26) and is the only combination below 100% valid answers at the first attempt: one run needed retries and one was cut at 4,096 output tokens and counts as recall 0 (D35).
- **Tools still do not pay off:** with v2 the recall with tools equals the one without for `qwen3.5:9b` (0.63) and `gemma4:12b` (0.56), for 3.3 and 6.3 times the tokens. The averages hide a pattern: for both models tools do better on Penguins and Adult, and worse on Online Retail.
- **Same datasets as the error analysis:** v2 was written after looking at the misses on these datasets, so the gain may be smaller on other data. The guidance is general (no column name or injected value of these datasets appears in the prompts), which limits the risk without removing it.

## Previous: prompts v1 (step 4.4)

Source: [`eval/results/20261206T131349Z`](../eval/results/20261206T131349Z/summary.md). Prompts `propose_rules/v1` and `propose_rules_agent/v1`.

### By model and mode

| Model | Mode | Recall (mean ± std) | Recall range | False alarm rate | Valid at 1st attempt | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:9b` | profile | 0.45 ± 0.09 | 0.31–0.52 | 0.26 | 100% | 2,992 | 14.0 |
| `qwen3.5:9b` | tools | 0.35 ± 0.06 | 0.32–0.45 | 0.20 | 100% | 9,990 | 20.9 |
| `gemma4:12b` | profile | 0.40 ± 0.04 | 0.37–0.46 | 0.07 | 100% | 2,963 | 7.7 |
| `gemma4:12b` | tools | 0.37 ± 0.05 | 0.31–0.41 | 0.12 | 100% | 19,491 | 19.0 |
| `llama3.1:8b` | profile | 0.32 ± 0.04 | 0.27–0.38 | 0.23 | 100% | 2,491 | 7.4 |
| `llama3.1:8b` | tools | 0.25 ± 0.07 | 0.17–0.33 | 0.16 | 100% | 5,821 | 9.3 |

### By dataset, model and mode

| Dataset | Model | Mode | Recall (mean ± std) | Recall range | False alarm rate | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| penguins | `qwen3.5:9b` | profile | 0.48 ± 0.16 | 0.32–0.68 | 0.03 | 2,693 | 16.5 |
| penguins | `qwen3.5:9b` | tools | 0.34 ± 0.04 | 0.28–0.36 | 0.12 | 10,168 | 17.7 |
| adult | `qwen3.5:9b` | profile | 0.76 ± 0.09 | 0.60–0.80 | 0.28 | 3,500 | 16.6 |
| adult | `qwen3.5:9b` | tools | 0.71 ± 0.17 | 0.60–1.00 | 0.15 | 10,018 | 30.6 |
| online_retail | `qwen3.5:9b` | profile | 0.12 ± 0.09 | 0.00–0.25 | 0.48 | 2,784 | 8.9 |
| online_retail | `qwen3.5:9b` | tools | 0.02 ± 0.04 | 0.00–0.08 | 0.34 | 9,784 | 14.4 |
| penguins | `gemma4:12b` | profile | 0.60 ± 0.00 | 0.60–0.60 | 0.00 | 2,456 | 6.2 |
| penguins | `gemma4:12b` | tools | 0.59 ± 0.07 | 0.52–0.64 | 0.00 | 24,199 | 19.9 |
| adult | `gemma4:12b` | profile | 0.44 ± 0.12 | 0.35–0.60 | 0.01 | 3,495 | 9.5 |
| adult | `gemma4:12b` | tools | 0.47 ± 0.10 | 0.40–0.60 | 0.08 | 15,076 | 21.7 |
| online_retail | `gemma4:12b` | profile | 0.17 ± 0.00 | 0.17–0.17 | 0.21 | 2,939 | 7.5 |
| online_retail | `gemma4:12b` | tools | 0.04 ± 0.07 | 0.00–0.17 | 0.28 | 19,197 | 15.3 |
| penguins | `llama3.1:8b` | profile | 0.26 ± 0.16 | 0.08–0.52 | 0.22 | 2,171 | 6.6 |
| penguins | `llama3.1:8b` | tools | 0.12 ± 0.11 | 0.00–0.20 | 0.14 | 5,237 | 8.8 |
| adult | `llama3.1:8b` | profile | 0.20 ± 0.09 | 0.12–0.32 | 0.11 | 2,841 | 7.6 |
| adult | `llama3.1:8b` | tools | 0.30 ± 0.16 | 0.12–0.55 | 0.09 | 6,580 | 11.4 |
| online_retail | `llama3.1:8b` | profile | 0.49 ± 0.00 | 0.49–0.49 | 0.36 | 2,460 | 8.1 |
| online_retail | `llama3.1:8b` | tools | 0.32 ± 0.15 | 0.25–0.58 | 0.24 | 5,646 | 7.8 |

### What the numbers said

- **Validity is not the problem:** all 90 runs gave a valid answer at the first attempt.
- **Without tools, `qwen3.5:9b` and `gemma4:12b` are not distinguishable on recall:** 0.45 against 0.40, with overlapping ranges; `llama3.1:8b` is lower (0.32). `gemma4:12b` has the lowest false alarm rate (0.07 against 0.23 and 0.26).
- **Tool calling does not pay off with the v1 prompts:** for every model the mean recall with tools is lower than without, while the tokens per run grow 2.3 times (`llama3.1:8b`) to 6.6 times (`gemma4:12b`) and the seconds per run grow too.
- **One run is not enough:** within one dataset, the recall of a combination spans up to 0.44 across seeds (`llama3.1:8b` without tools on Penguins, 0.08 to 0.52).

## Baseline: one run at temperature 0 (step 4.3)

Source: [`eval/results/20261206T125100Z`](../eval/results/20261206T125100Z/summary.md). Same datasets, models, modes and prompts; temperature 0, no seed, one run per combination (18 runs), so there is no spread. Kept as the reference before D36 changed the temperature.

| Model | Mode | Recall | False alarm rate | Valid at 1st attempt | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:9b` | profile | 0.42 | 0.16 | 100% | 3,135 | 18.8 |
| `qwen3.5:9b` | tools | 0.31 | 0.14 | 100% | 12,857 | 23.7 |
| `gemma4:12b` | profile | 0.37 | 0.07 | 100% | 2,888 | 6.0 |
| `gemma4:12b` | tools | 0.35 | 0.09 | 100% | 18,680 | 19.1 |
| `llama3.1:8b` | profile | 0.27 | 0.18 | 100% | 2,519 | 7.9 |
| `llama3.1:8b` | tools | 0.23 | 0.16 | 100% | 5,744 | 8.1 |

## Test coverage (step 5.4)

Measured with `make coverage` (pytest-cov 7.1.0, branch coverage, D45) on 2026-12-07: 394 unit tests, no LLM call. The percentage counts statements and branches together.

| Scope | Statements | Branches | Coverage |
| --- | --- | --- | --- |
| `dq_copilot.api` | 153 | 30 | 100% |
| Whole package | 1996 | 362 | 94% |

Before step 5.4 the API was at 93% (27 tests). Most of what stays uncovered is code that runs only against Ollama or the network, which unit tests never call: the `main` functions of `make record` (`llm/recording.py`, 44%), `make eval` and `make data`.
