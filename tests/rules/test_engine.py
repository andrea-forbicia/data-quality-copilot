"""Tests for the rule engine, one small purpose-built DataFrame per case."""

from datetime import date, datetime

import polars as pl
import pytest

from dq_copilot.rules.engine import Outcome, RuleResult, run_rule, run_rules
from dq_copilot.rules.models import Rule, RuleSet

ORDERS = pl.DataFrame(
    {
        "invoice": ["536365", "C536379", "536366", None],
        "qty": [6, -1, 6, 2],
        "price": [2.55, 3.39, None, 0.0],
        "country": ["UK", "France", "UK", "Spain"],
        "day": [date(2010, 12, 1), date(2010, 12, 2), date(2011, 1, 5), None],
        "gift": [True, False, None, True],
    }
)


def rule(**fields: object) -> Rule:
    (parsed,) = RuleSet.model_validate({"rules": [fields]}).rules
    return parsed


def check(df: pl.DataFrame = ORDERS, n_examples: int = 5, **fields: object):
    return run_rule(df, rule(**fields), n_examples)


def rows_of(result: RuleResult) -> list[int]:
    return [e.row for e in result.examples]


# not_null


def test_not_null_fails_with_examples() -> None:
    result = check(rule="not_null", column="invoice")

    assert result.outcome is Outcome.FAILED
    assert result.violating_rows == 1
    assert rows_of(result) == [3]
    assert result.examples[0].values["country"] == "Spain"  # the whole row
    assert result.message == "25.00% nulls, at most 0.0% allowed"


def test_not_null_threshold() -> None:
    passed = check(rule="not_null", column="invoice", max_null_pct=25)
    failed = check(rule="not_null", column="invoice", max_null_pct=24.9)

    assert passed.outcome is Outcome.PASSED and passed.examples == []
    assert failed.outcome is Outcome.FAILED


# unique


def test_unique_counts_every_duplicated_row() -> None:
    result = check(rule="unique", column="qty")

    assert result.outcome is Outcome.FAILED
    assert result.violating_rows == 2
    assert rows_of(result) == [0, 2]


def test_unique_ignores_repeated_nulls() -> None:
    df = pl.DataFrame({"id": [1, None, None]})

    assert check(df, rule="unique", column="id").outcome is Outcome.PASSED


# range


def test_range_numbers_ignore_nulls() -> None:
    result = check(rule="range", column="price", min=0.01)

    assert result.violating_rows == 1  # 0.0, not the null
    assert rows_of(result) == [3]


def test_range_bounds_are_inclusive() -> None:
    result = check(rule="range", column="qty", min=-1, max=6)

    assert result.outcome is Outcome.PASSED


def test_range_dates() -> None:
    result = check(rule="range", column="day", max="2010-12-31")

    assert rows_of(result) == [2]


def test_range_date_bound_on_datetime_column() -> None:
    df = pl.DataFrame({"t": [datetime(2010, 12, 1, 8, 26), datetime(2012, 1, 1)]})

    result = check(df, rule="range", column="t", max="2011-12-31")

    assert rows_of(result) == [1]


# allowed_values


def test_allowed_values_text() -> None:
    result = check(rule="allowed_values", column="country", values=["UK", "France"])

    assert rows_of(result) == [3]


def test_allowed_values_categorical() -> None:
    df = ORDERS.with_columns(pl.col("country").cast(pl.Categorical))

    result = check(df, rule="allowed_values", column="country", values=["UK"])

    assert result.violating_rows == 2


def test_allowed_values_mixed_numbers_on_integer_column() -> None:
    result = check(rule="allowed_values", column="qty", values=[6, 2.0])

    assert rows_of(result) == [1]


def test_allowed_values_booleans_ignore_nulls() -> None:
    result = check(rule="allowed_values", column="gift", values=[True])

    assert rows_of(result) == [1]


# regex


def test_regex_must_match_whole_value() -> None:
    result = check(rule="regex", column="invoice", pattern="[0-9]{6}")

    # "C536379" contains six digits but does not match as a whole; null is skipped.
    assert rows_of(result) == [1]


# type


def test_type_rule() -> None:
    passed = check(rule="type", column="qty", expected="integer")
    failed = check(rule="type", column="qty", expected="string")

    assert passed.outcome is Outcome.PASSED
    assert failed.outcome is Outcome.FAILED
    assert failed.violating_rows is None
    assert failed.message == "column type is integer"


# row_count


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ({"min": 4, "max": 4}, Outcome.PASSED),
        ({"min": 5}, Outcome.FAILED),
        ({"max": 3}, Outcome.FAILED),
    ],
)
def test_row_count(bounds: dict, expected: Outcome) -> None:
    result = check(rule="row_count", **bounds)

    assert result.outcome is expected
    assert result.message == "4 rows"


# rules that cannot run


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"rule": "unique", "column": "missing"}, "not found"),
        ({"rule": "regex", "column": "qty", "pattern": "[0-9]+"}, "regex needs"),
        ({"rule": "range", "column": "qty", "max": "2011-01-01"}, "date bounds"),
        ({"rule": "range", "column": "country", "min": 1}, "numeric bounds"),
        ({"rule": "allowed_values", "column": "qty", "values": ["6"]}, "numbers"),
        ({"rule": "allowed_values", "column": "country", "values": [1]}, "text"),
        ({"rule": "allowed_values", "column": "gift", "values": [1]}, "booleans"),
        ({"rule": "allowed_values", "column": "day", "values": ["x"]}, "support"),
    ],
)
def test_rule_that_does_not_fit_gives_error(fields: dict, reason: str) -> None:
    result = check(**fields)

    assert result.outcome is Outcome.ERROR
    assert reason in result.message
    assert result.violating_rows is None


def test_error_does_not_stop_other_rules() -> None:
    rule_set = RuleSet.model_validate(
        {
            "rules": [
                {"rule": "not_null", "column": "missing"},
                {"rule": "row_count", "min": 1},
            ]
        }
    )

    results = run_rules(ORDERS, rule_set)

    assert [r.outcome for r in results] == [Outcome.ERROR, Outcome.PASSED]


# examples


def test_examples_are_limited() -> None:
    result = check(n_examples=1, rule="allowed_values", column="qty", values=[0])

    assert result.violating_rows == 4
    assert rows_of(result) == [0]


def test_row_index_name_does_not_clash_with_a_column() -> None:
    df = pl.DataFrame({"_row": [1, 1]})

    result = check(df, rule="unique", column="_row")

    assert rows_of(result) == [0, 1]
    assert result.examples[0].values == {"_row": 1}


def test_empty_dataframe() -> None:
    df = pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)})

    assert check(df, rule="not_null", column="a").outcome is Outcome.PASSED
    assert check(df, rule="unique", column="a").violating_rows == 0
