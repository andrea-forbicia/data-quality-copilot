"""Second phase of the evaluation: compute the metrics of saved runs, no LLM call.

It reads a folder written by ``generate`` and scores each run with the metrics
of D34: recall on the corrupted dataset, false alarms on the source, validity,
tokens and latency from the run's call log. A failed run has no rules, so it
catches nothing; it is kept in the scores, not dropped.

Output: ``scores.jsonl`` in the same folder, one line per run, and a summary
table in the log.

Usage: ``python -m dq_copilot.evaluation.score DIR``. It needs ``make inject``
(the corrupted datasets and their errors) and the source datasets.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from dq_copilot.evaluation.generate import (
    EvalDataset,
    GeneratedRun,
    Mode,
    read_manifest,
    read_runs,
)
from dq_copilot.evaluation.metrics import (
    FalseAlarms,
    Recall,
    RunCalls,
    false_alarms,
    flagged_cells,
    recall,
    run_calls,
)
from dq_copilot.llm.call_log import read_call_log
from dq_copilot.profiling.profile import read_dataset
from dq_copilot.rules.models import RuleSet

logger = logging.getLogger(__name__)

SCORES_FILE = "scores.jsonl"


class RunScore(BaseModel):
    """The metrics of one run."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    model: str
    mode: Mode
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
        prompt_id=run.prompt_id,
        error=run.error,
        rules=len(rule_set.rules),
        rejected=len(run.rejected),
        recall=recall(flagged_cells(data.corrupted, rule_set), data.errors),
        false_alarms=false_alarms(data.source, rule_set),
        calls=summaries[0] if summaries else None,
    )


def score(out: Path) -> list[RunScore]:
    """Score every run saved in ``out`` and write ``scores.jsonl`` there."""
    datasets = {d.name: d for d in read_manifest(out).datasets}
    data: dict[str, _Data] = {}
    scores = []
    for run in read_runs(out):
        if run.dataset not in data:
            data[run.dataset] = _read(datasets[run.dataset])
        scores.append(score_run(run, data[run.dataset], out))
    lines = "".join(s.model_dump_json() + "\n" for s in scores)
    (out / SCORES_FILE).write_text(lines, encoding="utf-8")
    return scores


def summary_table(scores: list[RunScore]) -> pl.DataFrame:
    """One row per run with the headline numbers, for a quick look."""
    return pl.DataFrame(
        [
            {
                "dataset": s.dataset,
                "model": s.model,
                "mode": "tools" if s.mode == "propose_rules_agent" else "profile",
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


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="folder written by generate")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    scores = score(args.out)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3):
        logger.info("%d runs scored:\n%s", len(scores), summary_table(scores))
    logger.info("scores written to %s", args.out / SCORES_FILE)


if __name__ == "__main__":
    main()
