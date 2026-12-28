"""Run validated rules on a Polars DataFrame.

Each rule becomes a Polars expression built from the rule's validated values;
nothing from the rule is ever parsed as code or SQL. A rule that cannot be
applied (missing column, incompatible type) gets the outcome ``error`` with the
reason, and the other rules still run.

Nulls are handled by ``not_null`` only: every other rule ignores them, so a
missing value is never counted twice.
"""

import sys
from datetime import date, datetime
from enum import StrEnum
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, field_validator

from dq_copilot.logical_types import LogicalType, json_safe, logical_type
from dq_copilot.rules.models import (
    AllowedValuesRule,
    NotNullRule,
    RangeRule,
    RegexRule,
    RowCountRule,
    Rule,
    RuleSet,
    TypeRule,
    UniqueRule,
)

DEFAULT_EXAMPLES = 5

NUMERIC = {LogicalType.INTEGER, LogicalType.FLOAT, LogicalType.DECIMAL}
TEMPORAL = {LogicalType.DATE, LogicalType.DATETIME}


class Outcome(StrEnum):
    """Result of one rule: the data passed, failed, or the rule could not run."""

    PASSED = "passed"
    FAILED = "failed"
    ERROR = "error"


class Example(BaseModel):
    """One violating row: its position in the dataset (from 0) and its values."""

    model_config = ConfigDict(frozen=True)

    row: int
    values: dict[str, Any]

    @field_validator("values")
    @classmethod
    def values_fit_in_json(cls, values: dict[str, Any]) -> dict[str, Any]:
        # Examples go into the JSON report, the API and the prompts.
        return json_safe(values)


class RuleResult(BaseModel):
    """What happened when a rule ran.

    ``violating_rows`` is None when the rule checks the whole column or dataset
    (``type``, ``row_count``) or when it could not run. ``message`` explains
    errors and failures that are not about single rows.
    """

    model_config = ConfigDict(frozen=True)

    rule: Rule
    outcome: Outcome
    violating_rows: int | None = None
    examples: list[Example] = []
    message: str | None = None


class RuleNotApplicable(Exception):
    """The rule does not fit the dataset (missing column or wrong type)."""


def _column_type(df: pl.DataFrame, column: str) -> LogicalType | None:
    if column not in df.columns:
        raise RuleNotApplicable(f"column {column!r} not found")
    return logical_type(df.schema[column])


def _require(kind: LogicalType | None, allowed: set[LogicalType], what: str) -> None:
    if kind not in allowed:
        names = ", ".join(sorted(allowed))
        raise RuleNotApplicable(f"{what} needs a column of type {names}, got {kind}")


def _range_expr(rule: RangeRule, kind: LogicalType | None) -> pl.Expr:
    bound = rule.min if rule.min is not None else rule.max
    # Polars compares an integer column with a date without any error, so the
    # types must be checked here or the rule would pass for the wrong reason.
    if isinstance(bound, date):
        _require(kind, TEMPORAL, "range with date bounds")
    else:
        _require(kind, NUMERIC, "range with numeric bounds")
    column = pl.col(rule.column)
    is_day = isinstance(bound, date) and not isinstance(bound, datetime)
    if kind == LogicalType.DATETIME and is_day:
        # A date bound means the whole day (D54): Polars would read it as
        # midnight, and a max would flag the rest of that day. min and max are
        # of the same kind, so one bound tells for both.
        column = column.dt.date()
    # Polars treats NaN as larger than every number, so without this NaN would
    # break a max bound but pass a min bound. NaN is in no range: it violates.
    outside = column.is_nan() if kind == LogicalType.FLOAT else pl.lit(False)
    if rule.min is not None:
        outside = outside | (column < rule.min)
    if rule.max is not None:
        outside = outside | (column > rule.max)
    return outside


def _as_list(values: list, dtype: pl.DataType) -> pl.Series:
    """Values as one list of a fixed type, the form ``is_in`` expects."""
    return pl.Series(values, dtype=dtype).implode()


def _as_integers(values: list) -> list[int]:
    """The values an integer column can hold; the others can never match.

    A float with decimals never equals an integer, nor does a number beyond 128
    bits, the widest type the comparison uses.
    """
    integers = [int(v) for v in values if isinstance(v, int) or v.is_integer()]
    return [v for v in integers if -(2**127) <= v < 2**127]


def _as_floats(values: list) -> list[float]:
    """The values as floats, without the integers too large to be one."""
    return [float(v) for v in values if abs(v) <= sys.float_info.max]


def _allowed_values_expr(rule: AllowedValuesRule, dtype: pl.DataType) -> pl.Expr:
    kind = logical_type(dtype)
    values = rule.values
    column = pl.col(rule.column)
    if kind == LogicalType.STRING:
        if not all(isinstance(v, str) for v in values):
            raise RuleNotApplicable("allowed_values on a string column needs text")
        return ~column.cast(pl.String).is_in(_as_list(values, pl.String))
    if kind == LogicalType.BOOLEAN:
        if not all(isinstance(v, bool) for v in values):
            raise RuleNotApplicable("allowed_values on a boolean column needs booleans")
        return ~column.is_in(_as_list(values, pl.Boolean))
    if kind in NUMERIC:
        if any(isinstance(v, bool | str) for v in values):
            raise RuleNotApplicable("allowed_values on a numeric column needs numbers")
        if kind == LogicalType.INTEGER:
            # Compare integers exactly: going through floats would lose precision
            # above 2**53. 128 bits hold every value of a 64-bit column, signed
            # or not.
            integers = _as_list(_as_integers(values), pl.Int128)
            return ~column.cast(pl.Int128).is_in(integers)
        # A Float32 column holds the 32-bit 0.1, which is not the 64-bit 0.1: the
        # values are rounded to the type of the column, not the other way round.
        float_type = dtype if kind == LogicalType.FLOAT else pl.Float64()
        floats = pl.Series(_as_floats(values), dtype=pl.Float64).cast(float_type)
        return ~column.cast(float_type).is_in(floats.implode())
    raise RuleNotApplicable(f"allowed_values does not support columns of type {kind}")


def _violation_expr(rule: Rule, dtype: pl.DataType) -> pl.Expr:
    """Expression that is true on the rows that break a row-level rule."""
    kind = logical_type(dtype)
    column = pl.col(rule.column)
    match rule:
        case NotNullRule():
            return column.is_null()
        case UniqueRule():
            return column.is_duplicated() & column.is_not_null()
        case RangeRule():
            return _range_expr(rule, kind)
        case AllowedValuesRule():
            return _allowed_values_expr(rule, dtype)
        case RegexRule():
            _require(kind, {LogicalType.STRING}, "regex")
            return ~column.cast(pl.String).str.contains(rule.full_pattern)
    raise TypeError(f"not a row-level rule: {rule.rule}")


def row_index_name(df: pl.DataFrame) -> str:
    name = "_row"
    while name in df.columns:
        name = "_" + name
    return name


def _violating(df: pl.DataFrame, rule: Rule, index: str) -> pl.DataFrame:
    """The rows that break a row-level rule, with their position in ``index``."""
    # Nulls in a comparison give null, which means "no violation" here.
    violates = _violation_expr(rule, df.schema[rule.column]).fill_null(False)
    return df.with_row_index(index).filter(violates)


def violating_positions(df: pl.DataFrame, rule: Rule) -> pl.Series:
    """Positions (from 0) of every row that breaks a row-level rule.

    The evaluation needs all of them, where a report needs only a few examples.
    Call it only for a rule that ``run_rule`` ran without error and that has
    ``violating_rows``: it raises ``RuleNotApplicable`` for a rule that does not
    fit the dataset, and ``TypeError`` for ``type`` and ``row_count``.
    """
    if isinstance(rule, RowCountRule | TypeRule):
        raise TypeError(f"not a row-level rule: {rule.rule}")
    index = row_index_name(df)
    _column_type(df, rule.column)  # raises if the column is missing
    return _violating(df, rule, index)[index]


def _check_rows(df: pl.DataFrame, rule: Rule, n_examples: int) -> RuleResult:
    index = row_index_name(df)
    violating = _violating(df, rule, index)
    count = violating.height

    message = None
    if isinstance(rule, NotNullRule):
        null_pct = 100 * count / df.height if df.height else 0.0
        failed = null_pct > rule.max_null_pct
        message = f"{null_pct:.2f}% nulls, at most {rule.max_null_pct}% allowed"
    else:
        failed = count > 0

    examples = []
    if failed:
        for row in violating.head(n_examples).iter_rows(named=True):
            position = row.pop(index)
            examples.append(Example(row=position, values=row))
    return RuleResult(
        rule=rule,
        outcome=Outcome.FAILED if failed else Outcome.PASSED,
        violating_rows=count,
        examples=examples,
        message=message,
    )


def run_rule(
    df: pl.DataFrame, rule: Rule, n_examples: int = DEFAULT_EXAMPLES
) -> RuleResult:
    """Run one rule and return its result. Never raises for a bad rule."""
    try:
        if isinstance(rule, RowCountRule):
            low = rule.min if rule.min is not None else 0
            high = rule.max if rule.max is not None else df.height
            ok = low <= df.height <= high
            return RuleResult(
                rule=rule,
                outcome=Outcome.PASSED if ok else Outcome.FAILED,
                message=f"{df.height} rows",
            )
        kind = _column_type(df, rule.column)
        if isinstance(rule, TypeRule):
            ok = kind == rule.expected
            return RuleResult(
                rule=rule,
                outcome=Outcome.PASSED if ok else Outcome.FAILED,
                message=f"column type is {kind or 'other'}",
            )
        return _check_rows(df, rule, n_examples)
    except (RuleNotApplicable, pl.exceptions.PolarsError) as error:
        # PolarsError is a safety net for combinations not checked above.
        return RuleResult(rule=rule, outcome=Outcome.ERROR, message=str(error))


def run_rules(
    df: pl.DataFrame, rule_set: RuleSet, n_examples: int = DEFAULT_EXAMPLES
) -> list[RuleResult]:
    """Run every rule of a rule set, in order."""
    return [run_rule(df, rule, n_examples) for rule in rule_set.rules]
