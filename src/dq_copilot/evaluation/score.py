"""Second phase of the evaluation: compute the metrics of saved runs, no LLM call.

It reads a folder written by ``generate`` and scores each run with the metrics
of D34 and D53: recall on the injected errors, false alarms on the source, validity,
tokens and latency from the run's call log. A failed run has no rules, so it
catches nothing; it is kept in the scores, not dropped.

Output, in the same folder:

- ``scores.jsonl``: one line per run;
- ``summary.md``: two Markdown tables, the source of ``docs/metrics.md`` (D37).
  One row per model and mode, with each dataset weighing the same (a macro
  average over the datasets for each seed, then mean and spread over the
  seeds); and one row per dataset, model and mode over the repetitions (D36).

Usage: ``python -m dq_copilot.evaluation.score DIR``. It needs ``make inject``
(the corrupted datasets and their errors) and the source datasets, and refuses
corrupted datasets that are not the ones the runs were made on.
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from dq_copilot.datasets import sha256_of
from dq_copilot.evaluation.generate import (
    EvalDataset,
    GeneratedRun,
    Manifest,
    Mode,
    read_manifest,
    read_runs,
)
from dq_copilot.evaluation.inject import DEFAULT_SUMMARY
from dq_copilot.evaluation.metrics import (
    FalseAlarms,
    Recall,
    RunCalls,
    false_alarms,
    newly_flagged_cells,
    recall,
    run_calls,
)
from dq_copilot.llm.call_log import read_call_log
from dq_copilot.profiling.profile import read_dataset
from dq_copilot.rules.models import RuleSet

logger = logging.getLogger(__name__)

SCORES_FILE = "scores.jsonl"
SUMMARY_FILE = "summary.md"


class RunScore(BaseModel):
    """The metrics of one run."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    model: str
    mode: Mode
    # None in folders written before D36.
    seed: int | None = None
    prompt_id: str
    error: str | None = None
    rules: int
    rejected: int
    recall: Recall
    false_alarms: FalseAlarms
    # None when no LLM call was logged.
    calls: RunCalls | None = None


@dataclass(frozen=True)
class _Data:
    """The three tables a run is scored on, read once per dataset."""

    corrupted: pl.DataFrame
    errors: pl.DataFrame
    source: pl.DataFrame


def _read(dataset: EvalDataset) -> _Data:
    return _Data(
        corrupted=pl.read_parquet(dataset.data),
        errors=pl.read_parquet(dataset.errors),
        source=read_dataset(dataset.source, dataset.null_values),
    )


def score_run(run: GeneratedRun, data: _Data, out: Path) -> RunScore:
    """Score one run against the tables of its dataset."""
    rule_set = run.rule_set or RuleSet(rules=[])
    calls_path = out / run.calls
    summaries = run_calls(read_call_log(calls_path)) if calls_path.exists() else []
    if len(summaries) > 1:
        raise ValueError(f"{calls_path}: {len(summaries)} runs in one call log")
    return RunScore(
        dataset=run.dataset,
        model=run.model,
        mode=run.mode,
        seed=run.seed,
        prompt_id=run.prompt_id,
        error=run.error,
        rules=len(rule_set.rules),
        rejected=len(run.rejected),
        recall=recall(
            newly_flagged_cells(data.corrupted, data.source, rule_set), data.errors
        ),
        false_alarms=false_alarms(data.source, rule_set),
        calls=summaries[0] if summaries else None,
    )


def check_data(manifest: Manifest, injected: Path) -> None:
    """Raise ``ValueError`` if the data on disk is not what the runs were made on.

    ``injected`` is the summary written by ``make inject``. It must come from the
    injection config of the manifest, and the files must have its checksums:
    otherwise the numbers would be wrong with no sign of it.
    """
    if manifest.injection_config_sha256 is None:
        return
    summary = json.loads(injected.read_text("utf-8"))
    if summary["config_sha256"] != manifest.injection_config_sha256:
        raise ValueError(f"{injected}: not the injection config of these runs")
    for dataset in manifest.datasets:
        expected = summary["datasets"][dataset.name]
        for path, key in (
            (dataset.data, "data_sha256"),
            (dataset.errors, "errors_sha256"),
        ):
            if sha256_of(path) != expected[key]:
                raise ValueError(f"{path}: not the file in {injected}; run make inject")


def score(out: Path, injected: Path = DEFAULT_SUMMARY) -> list[RunScore]:
    """Score every run saved in ``out``; write ``scores.jsonl`` and ``summary.md``."""
    manifest = read_manifest(out)
    check_data(manifest, injected)
    datasets = {d.name: d for d in manifest.datasets}
    data: dict[str, _Data] = {}
    scores = []
    for run in read_runs(out):
        if run.dataset not in data:
            data[run.dataset] = _read(datasets[run.dataset])
        scores.append(score_run(run, data[run.dataset], out))
    lines = "".join(s.model_dump_json() + "\n" for s in scores)
    (out / SCORES_FILE).write_text(lines, encoding="utf-8")
    (out / SUMMARY_FILE).write_text(
        summary_markdown(scores, manifest, out.name), encoding="utf-8"
    )
    return scores


def summary_table(scores: list[RunScore]) -> pl.DataFrame:
    """One row per run with the headline numbers, for a quick look."""
    return pl.DataFrame(
        [
            {
                "dataset": s.dataset,
                "model": s.model,
                "mode": "tools" if s.mode == "propose_rules_agent" else "profile",
                "seed": s.seed,
                "rules": s.rules,
                "recall": s.recall.recall,
                "false_alarms": s.false_alarms.rate,
                "valid_1st": s.calls.valid_first_attempt if s.calls else False,
                "tokens": (
                    s.calls.prompt_tokens + s.calls.output_tokens if s.calls else None
                ),
                "latency_s": s.calls.latency_s if s.calls else None,
            }
            for s in scores
        ]
    )


def repetitions_table(scores: list[RunScore]) -> pl.DataFrame:
    """One row per dataset, model and mode, over the repetitions (seeds).

    The standard deviation is the sample one (``ddof=1``): null with a single
    repetition. A failed run counts with recall 0, as in ``scores.jsonl``.
    """
    return (
        summary_table(scores)
        .group_by("dataset", "model", "mode", maintain_order=True)
        .agg(
            pl.len().alias("runs"),
            pl.col("recall").mean().alias("recall_mean"),
            pl.col("recall").std().alias("recall_std"),
            pl.col("recall").min().alias("recall_min"),
            pl.col("recall").max().alias("recall_max"),
            pl.col("false_alarms").mean().alias("false_alarms_mean"),
            pl.col("valid_1st").mean().alias("valid_1st_share"),
            pl.col("tokens").mean().alias("tokens_mean"),
            pl.col("latency_s").mean().alias("latency_s_mean"),
            pl.col("latency_s").std().alias("latency_s_std"),
        )
    )


def models_table(scores: list[RunScore]) -> pl.DataFrame:
    """One row per model and mode, each dataset weighing the same (D37).

    For each seed, the metrics are averaged over the datasets (a macro
    average: Penguins counts as much as Online Retail, whatever the number of
    injected errors). The spread is then over the seeds, as in
    ``repetitions_table``.
    """
    per_seed = (
        summary_table(scores)
        .group_by("model", "mode", "seed", maintain_order=True)
        .agg(
            pl.len().alias("datasets"),
            pl.col("recall").mean(),
            pl.col("false_alarms").mean(),
            pl.col("valid_1st").mean(),
            pl.col("tokens").mean(),
            pl.col("latency_s").mean(),
        )
    )
    return per_seed.group_by("model", "mode", maintain_order=True).agg(
        pl.len().alias("seeds"),
        pl.col("datasets").max(),
        pl.col("recall").mean().alias("recall_mean"),
        pl.col("recall").std().alias("recall_std"),
        pl.col("recall").min().alias("recall_min"),
        pl.col("recall").max().alias("recall_max"),
        pl.col("false_alarms").mean().alias("false_alarms_mean"),
        pl.col("valid_1st").mean().alias("valid_1st_share"),
        pl.col("tokens").mean().alias("tokens_mean"),
        pl.col("latency_s").mean().alias("latency_s_mean"),
    )


def _markdown(table: pl.DataFrame) -> str:
    with pl.Config(
        tbl_formatting="MARKDOWN",
        tbl_hide_column_data_types=True,
        tbl_hide_dataframe_shape=True,
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=1000,
        float_precision=3,
    ):
        return str(table)


def summary_markdown(scores: list[RunScore], manifest: Manifest, name: str) -> str:
    """The two tables of an evaluation folder, with what they were run with."""
    settings = manifest.settings
    seeds = ", ".join(map(str, manifest.seeds)) if manifest.seeds else "none"
    return (
        f"# Evaluation {name}\n\n"
        f"Generated by `python -m dq_copilot.evaluation.score`; do not edit.\n\n"
        f"- Created: {manifest.created_at.isoformat()}\n"
        f"- Models: {', '.join(manifest.models)}\n"
        f"- Temperature: {settings.get('temperature')}; seeds: {seeds}\n"
        f"- Prompts: propose_rules/{settings.get('rules_prompt_version')}, "
        f"propose_rules_agent/{settings.get('agent_prompt_version')}\n\n"
        "## By model and mode (each dataset weighs the same)\n\n"
        f"{_markdown(models_table(scores))}\n\n"
        "## By dataset, model and mode (over the seeds)\n\n"
        f"{_markdown(repetitions_table(scores))}\n"
    )


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder written by generate")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    scores = score(args.out)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        logger.info("%d runs scored:\n%s", len(scores), summary_table(scores))
        logger.info("over the repetitions:\n%s", repetitions_table(scores))
        logger.info("by model and mode:\n%s", models_table(scores))
    logger.info(
        "scores written to %s and %s",
        args.out / SCORES_FILE,
        args.out / SUMMARY_FILE,
    )


if __name__ == "__main__":
    main()
