# Metrics

Real measured numbers only. Every number below comes from a folder in `eval/results/`, committed with its call logs: `make score EVAL_OUT=<folder>` computes it again from the files, with no LLM call, and writes the same tables to `summary.md` in the folder.

## Rule proposal: evaluation with repetitions (step 4.4)

Source: [`eval/results/20261206T131349Z`](../eval/results/20261206T131349Z/summary.md).

**Setup**
- **Datasets** with injected errors (`make inject`, D33): Penguins (349 rows), Adult (32,887 rows), Online Retail (547,328 rows). In each one, 1% of the rows (at least 5) get one error per injection: nulls, out-of-range values, wrong formats, unexpected categories and duplicate rows. Duplicate rows are counted apart and kept out of the recall: no rule of the catalog can catch them.
- **Models** (D4): `qwen3.5:9b`, `gemma4:12b`, `llama3.1:8b`, on Ollama 0.40.19 with an RTX 4060 Ti 16 GB.
- **Modes** (D35): `profile`, the compact profile only (`propose_rules/v1`); `tools`, explore the data with tools, then answer (`propose_rules_agent/v1`).
- **Repetitions** (D36): 5 seeds (1 to 5) at temperature 0.3, the default configuration. 90 runs.

**Metrics** (D34)
- **Recall:** share of the injected cell errors whose own cell is flagged by a proposed rule.
- **False alarm rate:** share of the proposed rules that fail on the source dataset, before injection. An upper bound: a correct rule that catches a pre-existing error counts as a false alarm.
- **Valid at 1st attempt:** share of runs whose first answer passed the Pydantic validation.
- **Tokens and seconds per run:** all the LLM calls of a run, prompt and output tokens; seconds are LLM and tool time, with the model already loaded (D35).

### By model and mode

Each dataset weighs the same (D37): for each seed the metrics are averaged over the three datasets, then mean, sample standard deviation and range are taken over the 5 seeds.

| Model | Mode | Recall (mean ± std) | Recall range | False alarm rate | Valid at 1st attempt | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:9b` | profile | 0.51 ± 0.12 | 0.31–0.60 | 0.26 | 100% | 2,992 | 14.0 |
| `qwen3.5:9b` | tools | 0.37 ± 0.05 | 0.32–0.45 | 0.20 | 100% | 9,990 | 20.9 |
| `gemma4:12b` | profile | 0.49 ± 0.04 | 0.46–0.54 | 0.07 | 100% | 2,963 | 7.7 |
| `gemma4:12b` | tools | 0.45 ± 0.05 | 0.39–0.50 | 0.12 | 100% | 19,491 | 19.0 |
| `llama3.1:8b` | profile | 0.50 ± 0.13 | 0.36–0.67 | 0.23 | 100% | 2,491 | 7.4 |
| `llama3.1:8b` | tools | 0.29 ± 0.08 | 0.22–0.42 | 0.16 | 100% | 5,821 | 9.3 |

### By dataset, model and mode

Over the 5 seeds of each combination.

| Dataset | Model | Mode | Recall (mean ± std) | Recall range | False alarm rate | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| penguins | `qwen3.5:9b` | profile | 0.50 ± 0.18 | 0.32–0.68 | 0.03 | 2,693 | 16.5 |
| penguins | `qwen3.5:9b` | tools | 0.37 ± 0.02 | 0.36–0.40 | 0.12 | 10,168 | 17.7 |
| adult | `qwen3.5:9b` | profile | 0.76 ± 0.09 | 0.60–0.80 | 0.28 | 3,500 | 16.6 |
| adult | `qwen3.5:9b` | tools | 0.71 ± 0.17 | 0.60–1.00 | 0.15 | 10,018 | 30.6 |
| online_retail | `qwen3.5:9b` | profile | 0.27 ± 0.22 | 0.00–0.50 | 0.48 | 2,784 | 8.9 |
| online_retail | `qwen3.5:9b` | tools | 0.05 ± 0.07 | 0.00–0.17 | 0.34 | 9,784 | 14.4 |
| penguins | `gemma4:12b` | profile | 0.60 ± 0.00 | 0.60–0.60 | 0.00 | 2,456 | 6.2 |
| penguins | `gemma4:12b` | tools | 0.59 ± 0.07 | 0.52–0.64 | 0.00 | 24,199 | 19.9 |
| adult | `gemma4:12b` | profile | 0.44 ± 0.12 | 0.35–0.60 | 0.01 | 3,495 | 9.5 |
| adult | `gemma4:12b` | tools | 0.47 ± 0.10 | 0.40–0.60 | 0.08 | 15,076 | 21.7 |
| online_retail | `gemma4:12b` | profile | 0.42 ± 0.00 | 0.42–0.42 | 0.21 | 2,939 | 7.5 |
| online_retail | `gemma4:12b` | tools | 0.28 ± 0.07 | 0.25–0.42 | 0.28 | 19,197 | 15.3 |
| penguins | `llama3.1:8b` | profile | 0.54 ± 0.25 | 0.20–0.88 | 0.22 | 2,171 | 6.6 |
| penguins | `llama3.1:8b` | tools | 0.26 ± 0.17 | 0.16–0.56 | 0.14 | 5,237 | 8.8 |
| adult | `llama3.1:8b` | profile | 0.20 ± 0.09 | 0.12–0.32 | 0.11 | 2,841 | 7.6 |
| adult | `llama3.1:8b` | tools | 0.30 ± 0.16 | 0.12–0.55 | 0.09 | 6,580 | 11.4 |
| online_retail | `llama3.1:8b` | profile | 0.75 ± 0.25 | 0.50–1.00 | 0.36 | 2,460 | 8.1 |
| online_retail | `llama3.1:8b` | tools | 0.32 ± 0.15 | 0.25–0.58 | 0.24 | 5,646 | 7.8 |

### What the numbers say

- **Validity is not the problem:** all 90 runs gave a valid answer at the first attempt.
- **Without tools, the three models are not distinguishable on recall:** the means (0.49 to 0.51) differ by much less than the standard deviations (0.04 to 0.13). `gemma4:12b` is the most stable (standard deviation 0.04) and has the lowest false alarm rate (0.07 against 0.23 and 0.26).
- **Tool calling does not pay off with the v1 prompts:** for every model the mean recall with tools is lower than without, while the tokens per run grow 2.3 times (`llama3.1:8b`) to 6.6 times (`gemma4:12b`) and the seconds per run grow too.
- **One run is not enough:** within one dataset, the recall of a combination spans up to 0.68 across seeds (`llama3.1:8b` without tools on Penguins, 0.20 to 0.88).

## Baseline: one run at temperature 0 (step 4.3)

Source: [`eval/results/20261206T125100Z`](../eval/results/20261206T125100Z/summary.md). Same datasets, models, modes and prompts; temperature 0, no seed, one run per combination (18 runs), so there is no spread. Kept as the reference before D36 changed the temperature.

| Model | Mode | Recall | False alarm rate | Valid at 1st attempt | Tokens per run | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen3.5:9b` | profile | 0.42 | 0.16 | 100% | 3,135 | 18.8 |
| `qwen3.5:9b` | tools | 0.32 | 0.14 | 100% | 12,857 | 23.7 |
| `gemma4:12b` | profile | 0.46 | 0.07 | 100% | 2,888 | 6.0 |
| `gemma4:12b` | tools | 0.43 | 0.09 | 100% | 18,680 | 19.1 |
| `llama3.1:8b` | profile | 0.33 | 0.18 | 100% | 2,519 | 7.9 |
| `llama3.1:8b` | tools | 0.23 | 0.16 | 100% | 5,744 | 8.1 |
