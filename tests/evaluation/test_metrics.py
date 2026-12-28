"""Tests for the evaluation metrics, on small DataFrames and hand-made records."""

import polars as pl
import pytest

from dq_copilot.evaluation.inject import ERRORS_SCHEMA, ErrorType
from dq_copilot.evaluation.metrics import (
    ColumnRecall,
    false_alarms,
    first_attempt_validity,
    newly_flagged_cells,
    recall,
    run_calls,
)
from dq_copilot.llm.call_log import (
    CallOutcome,
    CallPhase,
    LlmCallRecord,
    ToolResult,
    ToolStatus,
)
from dq_copilot.llm.client import ToolCall
from dq_copilot.rules.engine import Outcome
from dq_copilot.rules.models import RuleSet

# The source, with one pre-existing error: a null country in row 4.
SOURCE = pl.DataFrame(
    {
        "age": [30, 41, 25, 52, 38, 60],
        "country": ["Italy", "France", "Italy", "Spain", None, "France"],
    }
)
# Injected: age 999 in row 1, "Narnia" in row 2, a null age in row 3; row 6
# duplicates row 0.
CORRUPTED = pl.DataFrame(
    {
        "age": [30, 999, 25, None, 38, 60, 30],
        "country": ["Italy", "France", "Narnia", "Spain", None, "France", "Italy"],
    }
)
ERRORS = pl.DataFrame(
    [
        (1, "age", "out_of_range", "41", "999", None),
        (2, "country", "unexpected_category", "Italy", "Narnia", None),
        (3, "age", "null", "52", None, None),
        (6, None, "duplicate", None, None, 0),
    ],
    schema=ERRORS_SCHEMA,
    orient="row",
)


def rules(*rules: dict) -> RuleSet:
    return RuleSet.model_validate({"rules": list(rules)})


AGE_RANGE = {"rule": "range", "column": "age", "min": 0, "max": 120}
COUNTRIES = {
    "rule": "allowed_values",
    "column": "country",
    "values": ["Italy", "France", "Spain"],
}
AGE_NOT_NULL = {"rule": "not_null", "column": "age"}
COUNTRY_NOT_NULL = {"rule": "not_null", "column": "country"}


def cells(df: pl.DataFrame) -> set[tuple[int, str]]:
    return set(df.iter_rows())


# newly_flagged_cells


def test_failed_row_rules_flag_the_injected_cells() -> None:
    flagged = newly_flagged_cells(
        CORRUPTED, SOURCE, rules(AGE_RANGE, COUNTRIES, COUNTRY_NOT_NULL)
    )

    # The null country in row 4 was already in the source: not newly flagged.
    assert cells(flagged) == {(1, "age"), (2, "country")}


def test_a_rule_that_flags_the_original_value_too_catches_nothing() -> None:
    # Both rules flag "Narnia", but they flag the "Italy" it replaced as well.
    flags_everything = {"rule": "regex", "column": "country", "pattern": "[a-z]+"}
    source = pl.DataFrame({"country": ["Italy", "Italy", "Spain", "Spain"]})
    corrupted = pl.DataFrame({"country": ["Narnia", "Narnia", "Spain", "Spain"]})
    unique = {"rule": "unique", "column": "country"}

    for bad in (flags_everything, unique):
        assert newly_flagged_cells(corrupted, source, rules(bad)).is_empty()


def test_a_bad_rule_does_not_hide_a_good_one_on_the_same_column() -> None:
    flags_everything = {"rule": "regex", "column": "country", "pattern": "[a-z]+"}

    flagged = newly_flagged_cells(CORRUPTED, SOURCE, rules(flags_everything, COUNTRIES))

    # Row 6 is a copy appended by the injection: it has no original to compare
    # with, and duplicates are kept out of the recall.
    assert cells(flagged) == {(2, "country"), (6, "country")}


def test_a_passed_rule_flags_nothing() -> None:
    # One null age in 7 rows is 14%, within the threshold: no alarm.
    within = {"rule": "not_null", "column": "age", "max_null_pct": 20}

    assert newly_flagged_cells(CORRUPTED, SOURCE, rules(within)).is_empty()


def test_whole_column_and_errored_rules_flag_nothing() -> None:
    flagged = newly_flagged_cells(
        CORRUPTED,
        SOURCE,
        rules(
            {"rule": "type", "column": "age", "expected": "string"},
            {"rule": "row_count", "min": 100},
            {"rule": "regex", "column": "age", "pattern": "[0-9]+"},  # not text
        ),
    )

    assert flagged.is_empty()


def test_a_cell_flagged_twice_appears_once() -> None:
    narrow = {"rule": "range", "column": "age", "min": 0, "max": 100}

    flagged = newly_flagged_cells(CORRUPTED, SOURCE, rules(AGE_RANGE, narrow))

    assert flagged.height == 1


# recall


def test_recall_counts_only_the_cell_of_the_error() -> None:
    # The country rule flags row 2 only; a rule on "age" flags row 1. The null
    # age in row 3 is not caught: no not_null on "age".
    flagged = newly_flagged_cells(CORRUPTED, SOURCE, rules(AGE_RANGE, COUNTRIES))

    result = recall(flagged, ERRORS)

    assert (result.injected, result.caught) == (3, 2)
    assert result.recall == pytest.approx(2 / 3)
    assert result.duplicates == 1
    assert result.by_column == [
        ColumnRecall(column="age", error=ErrorType.NULL, injected=1, caught=0),
        ColumnRecall(column="age", error=ErrorType.OUT_OF_RANGE, injected=1, caught=1),
        ColumnRecall(
            column="country",
            error=ErrorType.UNEXPECTED_CATEGORY,
            injected=1,
            caught=1,
        ),
    ]


def test_a_row_flagged_on_another_column_is_not_a_catch() -> None:
    # Row 1 holds an error on "age"; a flag on "country" in row 1 misses it.
    flagged = pl.DataFrame(
        {"row": [1, 3], "column": ["country", "country"]},
        schema={"row": pl.UInt32, "column": pl.String},
    )

    assert recall(flagged, ERRORS).caught == 0


def test_all_caught() -> None:
    flagged = newly_flagged_cells(
        CORRUPTED, SOURCE, rules(AGE_RANGE, COUNTRIES, AGE_NOT_NULL)
    )

    assert recall(flagged, ERRORS).recall == 1.0


def test_recall_with_no_cell_errors_is_none() -> None:
    only_duplicates = ERRORS.filter(pl.col("error") == "duplicate")

    result = recall(
        newly_flagged_cells(CORRUPTED, SOURCE, rules(AGE_RANGE)), only_duplicates
    )

    assert result.recall is None
    assert result.by_column == []


# false_alarms


def test_false_alarms_on_the_source() -> None:
    result = false_alarms(
        SOURCE,
        rules(
            AGE_RANGE,  # passes
            {"rule": "allowed_values", "column": "country", "values": ["Italy"]},
            COUNTRY_NOT_NULL,  # fails on the pre-existing null: counted
            {"rule": "row_count", "min": 7},  # the corrupted table had 7 rows
            {"rule": "regex", "column": "age", "pattern": "x"},  # cannot run
        ),
    )

    outcomes = [r.outcome for r in result.rules]
    assert outcomes == [
        Outcome.PASSED,
        Outcome.FAILED,
        Outcome.FAILED,
        Outcome.FAILED,
        Outcome.ERROR,
    ]
    assert (result.ran, result.failed) == (4, 3)
    assert result.rate == pytest.approx(3 / 4)
    shares = [r.flagged_share for r in result.rules]
    assert shares == [0.0, pytest.approx(3 / 6), pytest.approx(1 / 6), None, None]


def test_no_rule_that_ran_gives_no_rate() -> None:
    assert false_alarms(SOURCE, rules()).rate is None


# run_calls


def call(
    run_id: str,
    attempt: int,
    outcome: CallOutcome,
    phase: CallPhase = CallPhase.ANSWER,
    tokens: tuple[int, int] | None = (100, 10),
    tool_latencies: tuple[float | None, ...] = (),
) -> LlmCallRecord:
    tool = ToolCall(name="profile_column", arguments={"column": "age"})
    return LlmCallRecord(
        run_id=run_id,
        task="propose_rules_agent",
        prompt_id="propose_rules/v1",
        phase=phase,
        model="qwen3.5:9b",
        options={"temperature": 0},
        attempt=attempt,
        max_attempts=3,
        messages=[{"role": "user", "content": "profile"}],
        tool_results=[
            ToolResult(
                call=tool,
                status=ToolStatus.OK if t is not None else ToolStatus.SKIPPED,
                content="{}",
                latency_s=t,
            )
            for t in tool_latencies
        ],
        prompt_tokens=tokens[0] if tokens else None,
        output_tokens=tokens[1] if tokens else None,
        latency_s=2.0 if tokens else None,
        outcome=outcome,
    )


def test_run_calls_sum_every_phase() -> None:
    records = [
        call("a", 1, CallOutcome.VALID, CallPhase.EXPLORE, tool_latencies=(0.5, None)),
        call("a", 1, CallOutcome.INVALID),
        call("a", 2, CallOutcome.ERROR, tokens=None),
        call("a", 3, CallOutcome.VALID),
    ]

    (run,) = run_calls(records)

    assert run.calls == 4
    assert not run.valid_first_attempt
    assert run.valid
    assert (run.prompt_tokens, run.output_tokens) == (300, 30)
    assert run.llm_latency_s == pytest.approx(6.0)
    assert run.tool_latency_s == pytest.approx(0.5)
    assert run.latency_s == pytest.approx(6.5)


def test_explore_calls_are_not_the_first_answer() -> None:
    # A valid explore call at attempt 1 does not make the answer valid.
    records = [
        call("a", 1, CallOutcome.VALID, CallPhase.EXPLORE),
        call("a", 1, CallOutcome.INVALID),
    ]

    (run,) = run_calls(records)

    assert not run.valid_first_attempt
    assert not run.valid


def test_first_attempt_validity_across_runs() -> None:
    records = [
        call("a", 1, CallOutcome.VALID),
        call("b", 1, CallOutcome.INVALID),
        call("b", 2, CallOutcome.VALID),
        call("c", 1, CallOutcome.VALID),
    ]

    runs = run_calls(records)

    assert [r.run_id for r in runs] == ["a", "b", "c"]
    assert [r.valid_first_attempt for r in runs] == [True, False, True]
    assert first_attempt_validity(runs) == pytest.approx(2 / 3)
    assert first_attempt_validity([]) is None
