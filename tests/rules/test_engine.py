"""Tests for the rule engine, one small purpose-built DataFrame per case."""

from datetime import date, datetime
from decimal import Decimal

import polars as pl
import pytest

from dq_copilot.rules.engine import (
    Outcome,
    RuleResult,
    run_rule,
    run_rules,
    violating_positions,
)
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


def test_not_null_does_not_count_nan() -> None:
    # NaN is a float value, not a missing one; range rules catch it.
    df = pl.DataFrame({"x": [float("nan"), None, 1.0]})

    assert rows_of(check(df, rule="not_null", column="x")) == [1]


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


def test_unique_text_is_case_sensitive() -> None:
    df = pl.DataFrame({"s": ["a", "A", "a"]})

    assert rows_of(check(df, rule="unique", column="s")) == [0, 2]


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


@pytest.mark.parametrize("bounds", [{"min": 0}, {"max": 10}, {"min": 0, "max": 10}])
def test_range_nan_always_violates(bounds: dict) -> None:
    df = pl.DataFrame({"x": [1.0, float("nan"), None]})

    result = check(df, rule="range", column="x", **bounds)

    assert rows_of(result) == [1]


def test_range_decimal_column() -> None:
    df = pl.DataFrame({"d": pl.Series([Decimal("1.50"), Decimal("2.25")])})

    assert rows_of(check(df, rule="range", column="d", max=2)) == [1]


def test_range_datetime_bound_on_date_column() -> None:
    df = pl.DataFrame({"d": [date(2010, 12, 31), date(2011, 1, 1)]})

    result = check(df, rule="range", column="d", max="2010-12-31T23:00:00")

    assert rows_of(result) == [1]


def test_range_dates() -> None:
    result = check(rule="range", column="day", max="2010-12-31")

    assert rows_of(result) == [2]


def test_range_date_bound_on_datetime_column() -> None:
    df = pl.DataFrame({"t": [datetime(2010, 12, 1, 8, 26), datetime(2012, 1, 1)]})

    result = check(df, rule="range", column="t", max="2011-12-31")

    assert rows_of(result) == [1]


def test_range_date_bounds_include_the_whole_day() -> None:
    times = [
        datetime(2011, 12, 8, 23, 59),
        datetime(2011, 12, 9),
        datetime(2011, 12, 9, 12, 50),
        datetime(2011, 12, 10),
        None,
    ]
    day = {"min": "2011-12-09", "max": "2011-12-09"}

    for zone in (None, "UTC"):
        df = pl.DataFrame({"t": pl.Series(times).dt.replace_time_zone(zone)})
        assert rows_of(check(df, rule="range", column="t", **day)) == [0, 3]


def test_range_datetime_max_stays_exact() -> None:
    df = pl.DataFrame({"t": [datetime(2011, 12, 9), datetime(2011, 12, 9, 12, 50)]})

    result = check(df, rule="range", column="t", max="2011-12-09T00:00:00")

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


def test_allowed_values_large_integers_stay_exact() -> None:
    # 2**53 and 2**53 + 1 are the same number as floats.
    df = pl.DataFrame({"id": [2**53, 2**53 + 1]})

    result = check(df, rule="allowed_values", column="id", values=[2**53 + 1, 1.5])

    assert rows_of(result) == [0]


def test_allowed_values_floats_compare_exactly() -> None:
    df = pl.DataFrame({"f": [0.1 + 0.2, 0.25]})

    result = check(df, rule="allowed_values", column="f", values=[0.3, 0.25])

    # 0.1 + 0.2 is 0.30000000000000004, not 0.3.
    assert rows_of(result) == [0]


@pytest.mark.parametrize("huge", [10**20, 10**400, 1e300])
@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64, pl.Float64, pl.Float32])
def test_allowed_values_too_large_for_the_column(
    huge: float, dtype: pl.DataType
) -> None:
    # A number the column cannot hold matches nothing; it must not raise.
    df = pl.DataFrame({"n": [1, 2]}, schema={"n": dtype})

    result = check(df, rule="allowed_values", column="n", values=[1, huge])

    assert rows_of(result) == [1]


def test_allowed_values_above_the_signed_64_bit_range() -> None:
    df = pl.DataFrame({"n": [2**63 + 5, 7]}, schema={"n": pl.UInt64})

    result = check(df, rule="allowed_values", column="n", values=[2**63 + 5])

    assert rows_of(result) == [1]


def test_allowed_values_on_a_float32_column() -> None:
    df = pl.DataFrame({"f": [0.1, 0.2]}, schema={"f": pl.Float32})

    result = check(df, rule="allowed_values", column="f", values=[0.1])

    assert rows_of(result) == [1]


def test_allowed_values_booleans_ignore_nulls() -> None:
    result = check(rule="allowed_values", column="gift", values=[True])

    assert rows_of(result) == [1]


# regex


def test_regex_must_match_whole_value() -> None:
    result = check(rule="regex", column="invoice", pattern="[0-9]{6}")

    # "C536379" contains six digits but does not match as a whole; null is skipped.
    assert rows_of(result) == [1]


def test_regex_alternation_is_anchored_as_a_whole() -> None:
    # "^A|B$" would accept "AB" and "xB"; "^(?:A|B)$" accepts only "A" and "B".
    df = pl.DataFrame({"s": ["A", "B", "AB", "xB"]})

    result = check(df, rule="regex", column="s", pattern="A|B")

    assert rows_of(result) == [2, 3]


def test_regex_categorical_and_unicode() -> None:
    df = pl.DataFrame({"city": ["Zürich", "Roma", "San Marino"]}).with_columns(
        pl.col("city").cast(pl.Categorical)
    )

    result = check(df, rule="regex", column="city", pattern=r"\w+")

    assert rows_of(result) == [2]  # the space is not a word character


def test_regex_empty_string_is_a_value() -> None:
    df = pl.DataFrame({"s": ["", "a", None]})

    result = check(df, rule="regex", column="s", pattern="[a-z]+")

    assert rows_of(result) == [0]


# type


def test_type_rule() -> None:
    passed = check(rule="type", column="qty", expected="integer")
    failed = check(rule="type", column="qty", expected="string")

    assert passed.outcome is Outcome.PASSED
    assert failed.outcome is Outcome.FAILED
    assert failed.violating_rows is None
    assert failed.message == "column type is integer"


def test_type_categorical_is_string_and_nested_is_other() -> None:
    df = pl.DataFrame({"c": ["a"], "l": [[1]]}).with_columns(
        pl.col("c").cast(pl.Categorical)
    )

    assert check(df, rule="type", column="c", expected="string").outcome is (
        Outcome.PASSED
    )
    nested = check(df, rule="type", column="l", expected="integer")
    assert nested.outcome is Outcome.FAILED
    assert nested.message == "column type is other"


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
    assert check(df, rule="row_count", min=1).message == "0 rows"


# violating_positions


def test_violating_positions_lists_every_row() -> None:
    positions = violating_positions(ORDERS, rule(rule="range", column="qty", min=0))

    assert positions.to_list() == [1]


def test_violating_positions_rejects_whole_column_rules() -> None:
    with pytest.raises(TypeError):
        violating_positions(ORDERS, rule(rule="row_count", min=1))
