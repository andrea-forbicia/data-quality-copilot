"""Metrics of the evaluation: how good the proposed rules are, and what they cost.

The definitions are in D34, the recall as corrected by D53:

- **Recall:** the share of injected cell errors that a failed rule on the same
  column tells from the original value: the rule flags the cell with the error
  and does not flag it in the source. A rule that flags nearly every row, such as
  ``unique`` on a column of repeated values, therefore catches nothing. A row
  flagged by a rule on another column does not count, and a rule that passed
  flags nothing (a ``not_null`` within its threshold raises no alarm). ``type``
  and ``row_count`` flag no rows, so they never catch an error. Duplicate rows
  are counted apart: no catalog rule can catch them (D33).
- **False alarms:** the rules, proposed on the corrupted dataset, that fail on
  the source dataset, where nothing was injected. The sources have errors of
  their own, so this is an upper bound; the share of rows each rule flags on
  the source tells a rule that fires on a few rows from one that fires on many.
- **First-attempt validity, latency and tokens:** read from the call log,
  grouped by ``run_id``.
"""

from collections import defaultdict

import polars as pl
from pydantic import BaseModel, ConfigDict, computed_field

from dq_copilot.evaluation.inject import ROW, ErrorType
from dq_copilot.llm.call_log import CallOutcome, CallPhase, LlmCallRecord
from dq_copilot.rules.engine import Outcome, run_rule, violating_positions
from dq_copilot.rules.models import Rule, RuleSet

COLUMN = "column"
ERROR = "error"
INJECTED = "injected"
CAUGHT = "caught"

# The flagged cells: one row per (row, column).
FLAGGED_SCHEMA = {ROW: pl.UInt32, COLUMN: pl.String}


def _ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def newly_flagged_cells(
    corrupted: pl.DataFrame, source: pl.DataFrame, rule_set: RuleSet
) -> pl.DataFrame:
    """Every (row, column) that a rule flags in ``corrupted`` but not in ``source``.

    Only rules that failed on ``corrupted`` flag cells. The comparison is rule by
    rule: a bad rule that flags every row does not hide a good one on the same
    column. The two tables share the row positions (D33); a duplicate appended at
    the end has no original, so any flag on it is new, but the recall leaves
    duplicates out. A cell flagged by two rules on its column appears once.
    """
    frames = [pl.DataFrame(schema=FLAGGED_SCHEMA)]
    for rule in rule_set.rules:
        result = run_rule(corrupted, rule, n_examples=0)
        if result.outcome is not Outcome.FAILED or result.violating_rows is None:
            continue
        before, after = (
            pl.DataFrame(
                {ROW: violating_positions(df, rule), COLUMN: rule.column},
                schema=FLAGGED_SCHEMA,
            )
            for df in (source, corrupted)
        )
        frames.append(after.join(before, on=[ROW, COLUMN], how="anti"))
    return pl.concat(frames).unique()


class ColumnRecall(BaseModel):
    """Recall of one injection: one error type on one column."""

    model_config = ConfigDict(frozen=True)

    column: str
    error: ErrorType
    injected: int
    caught: int

    @computed_field
    @property
    def recall(self) -> float | None:
        return _ratio(self.caught, self.injected)


class Recall(BaseModel):
    """Injected cell errors caught by the rules, in total and per injection."""

    model_config = ConfigDict(frozen=True)

    injected: int
    caught: int
    by_column: list[ColumnRecall]
    # Injected, but not detectable by the catalog: kept out of the recall.
    duplicates: int

    @computed_field
    @property
    def recall(self) -> float | None:
        return _ratio(self.caught, self.injected)


def recall(flagged: pl.DataFrame, errors: pl.DataFrame) -> Recall:
    """Recall of the flagged cells against the list of injected errors.

    ``flagged`` comes from ``newly_flagged_cells``, ``errors`` is the
    ``errors.parquet`` of the dataset. An error is caught when its own cell is
    flagged.
    """
    is_duplicate = pl.col(ERROR) == ErrorType.DUPLICATE
    cells = errors.filter(~is_duplicate).select(ROW, COLUMN, ERROR)
    caught = cells.join(flagged, on=[ROW, COLUMN], how="semi")
    counts = (
        cells.group_by(COLUMN, ERROR)
        .len(INJECTED)
        .join(
            caught.group_by(COLUMN, ERROR).len(CAUGHT),
            on=[COLUMN, ERROR],
            how="left",
        )
        .with_columns(pl.col(CAUGHT).fill_null(0))
        .sort(COLUMN, ERROR)
    )
    return Recall(
        injected=cells.height,
        caught=caught.height,
        by_column=[ColumnRecall(**row) for row in counts.iter_rows(named=True)],
        duplicates=errors.filter(is_duplicate).height,
    )


class RuleAlarm(BaseModel):
    """What one proposed rule did on the source dataset."""

    model_config = ConfigDict(frozen=True)

    rule: Rule
    outcome: Outcome
    # Share of the source rows the rule flags; None for ``type`` and
    # ``row_count``, and for a rule that could not run.
    flagged_share: float | None = None


class FalseAlarms(BaseModel):
    """The proposed rules that fail on the source dataset."""

    model_config = ConfigDict(frozen=True)

    rules: list[RuleAlarm]

    @computed_field
    @property
    def ran(self) -> int:
        """Rules that passed or failed; a rule that could not run is neither."""
        return sum(r.outcome is not Outcome.ERROR for r in self.rules)

    @computed_field
    @property
    def failed(self) -> int:
        return sum(r.outcome is Outcome.FAILED for r in self.rules)

    @computed_field
    @property
    def rate(self) -> float | None:
        return _ratio(self.failed, self.ran)


def false_alarms(source: pl.DataFrame, rule_set: RuleSet) -> FalseAlarms:
    """Run the rules on the source dataset, where no error was injected."""
    alarms = []
    for rule in rule_set.rules:
        result = run_rule(source, rule, n_examples=0)
        share = None
        if result.violating_rows is not None:
            share = _ratio(result.violating_rows, source.height)
        alarms.append(RuleAlarm(rule=rule, outcome=result.outcome, flagged_share=share))
    return FalseAlarms(rules=alarms)


class RunCalls(BaseModel):
    """The LLM calls of one run (one task on one dataset with one model)."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    task: str
    model: str
    calls: int
    # The first answer call passed validation, with no retry.
    valid_first_attempt: bool
    # The last answer call passed validation, after any retries.
    valid: bool
    prompt_tokens: int
    output_tokens: int
    llm_latency_s: float
    tool_latency_s: float

    @computed_field
    @property
    def latency_s(self) -> float:
        """Time spent in the LLM calls and in the tools they asked for."""
        return self.llm_latency_s + self.tool_latency_s


def run_calls(records: list[LlmCallRecord]) -> list[RunCalls]:
    """One summary per ``run_id``, in the order the runs first appear.

    Tokens and latency are summed over every call of the run, explore and
    answer. A call that failed (``error``) has no tokens and counts as zero.
    """
    runs: dict[str, list[LlmCallRecord]] = defaultdict(list)
    for record in records:
        runs[record.run_id].append(record)
    summaries = []
    for run_id, calls in runs.items():
        answers = [c for c in calls if c.phase is CallPhase.ANSWER]
        summaries.append(
            RunCalls(
                run_id=run_id,
                task=calls[0].task,
                model=calls[0].model,
                calls=len(calls),
                valid_first_attempt=any(
                    c.attempt == 1 and c.outcome is CallOutcome.VALID for c in answers
                ),
                valid=bool(answers) and answers[-1].outcome is CallOutcome.VALID,
                prompt_tokens=sum(c.prompt_tokens or 0 for c in calls),
                output_tokens=sum(c.output_tokens or 0 for c in calls),
                llm_latency_s=sum(c.latency_s or 0.0 for c in calls),
                tool_latency_s=sum(
                    t.latency_s or 0.0 for c in calls for t in c.tool_results
                ),
            )
        )
    return summaries


def first_attempt_validity(runs: list[RunCalls]) -> float | None:
    """Share of runs whose first answer was valid."""
    return _ratio(sum(r.valid_first_attempt for r in runs), len(runs))
