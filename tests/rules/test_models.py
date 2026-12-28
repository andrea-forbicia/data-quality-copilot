"""Tests for the rule models: what a rule file may and may not contain."""

import json
from datetime import date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from dq_copilot.logical_types import LogicalType
from dq_copilot.rules.models import (
    COLUMNS_CONTEXT,
    AllowedValuesRule,
    NotNullRule,
    RangeRule,
    RegexRule,
    RowCountRule,
    RuleSet,
    TypeRule,
    UniqueRule,
    load_rules,
)


def parse(*rules: dict) -> RuleSet:
    return RuleSet.model_validate_json(json.dumps({"rules": list(rules)}))


def test_each_rule_type_selects_its_model() -> None:
    rule_set = parse(
        {"rule": "not_null", "column": "a"},
        {"rule": "unique", "column": "a"},
        {"rule": "range", "column": "a", "min": 0},
        {"rule": "allowed_values", "column": "a", "values": ["x"]},
        {"rule": "regex", "column": "a", "pattern": "[A-Z]+"},
        {"rule": "type", "column": "a", "expected": "integer"},
        {"rule": "row_count", "min": 1},
    )

    assert [type(r) for r in rule_set.rules] == [
        NotNullRule,
        UniqueRule,
        RangeRule,
        AllowedValuesRule,
        RegexRule,
        TypeRule,
        RowCountRule,
    ]


def test_not_null_default_threshold_is_zero() -> None:
    (rule,) = parse({"rule": "not_null", "column": "a"}).rules

    assert rule.max_null_pct == 0.0


@pytest.mark.parametrize(
    "rule",
    [
        {"rule": "unknown_rule", "column": "a"},  # not in the catalog
        {"rule": "unique", "column": "a", "where": "x > 1"},  # invented field
        {"rule": "unique"},  # missing column
        {"rule": "unique", "column": ""},  # empty column name
        {"rule": "not_null", "column": "a", "max_null_pct": 101},
        {"rule": "not_null", "column": "a", "max_null_pct": "5"},  # text, not number
        {"rule": "range", "column": "a"},  # no bound at all
        {"rule": "range", "column": "a", "min": 5, "max": 1},  # min > max
        {"rule": "range", "column": "a", "min": True},  # bool is not a number
        {"rule": "range", "column": "a", "min": "12"},  # not an ISO date
        {"rule": "range", "column": "a", "min": 0, "max": "2011-01-01"},  # mixed
        {"rule": "range", "column": "a", "min": "2011-01-01T00:00:00+01:00"},
        {"rule": "allowed_values", "column": "a", "values": []},
        {"rule": "allowed_values", "column": "a", "values": [None]},
        {"rule": "regex", "column": "a", "pattern": "(?=x)"},  # look-around
        {"rule": "regex", "column": "a", "pattern": "("},  # does not compile
        {"rule": "regex", "column": "a", "pattern": "a)|(?:b"},  # escapes the anchor
        {"rule": "regex", "column": "a", "pattern": "a" * 501},  # too long
        {"rule": "type", "column": "a", "expected": "Int64"},  # not a logical type
        {"rule": "row_count", "min": -1},
        {"rule": "row_count", "column": "a", "min": 1},  # row_count has no column
    ],
)
def test_invalid_rules_are_rejected(rule: dict) -> None:
    with pytest.raises(ValidationError):
        parse(rule)


def test_range_bounds_keep_their_type() -> None:
    numbers, dates, datetimes = parse(
        {"rule": "range", "column": "a", "min": 0, "max": 9.5},
        {"rule": "range", "column": "a", "min": "2010-12-01", "max": "2011-12-09"},
        {"rule": "range", "column": "a", "max": "2011-12-09T12:50:00"},
    ).rules

    assert (numbers.min, numbers.max) == (0, 9.5)
    assert (dates.min, dates.max) == (date(2010, 12, 1), date(2011, 12, 9))
    assert datetimes.max == datetime(2011, 12, 9, 12, 50)


def test_allowed_values_keep_their_type() -> None:
    (rule,) = parse(
        {"rule": "allowed_values", "column": "a", "values": [True, 1, 1.5, "1"]}
    ).rules

    assert [type(v) for v in rule.values] == [bool, int, float, str]


def test_regex_must_match_whole_value() -> None:
    (rule,) = parse({"rule": "regex", "column": "a", "pattern": "C?[0-9]{6}"}).rules

    assert rule.full_pattern == "^(?:C?[0-9]{6})$"


def test_type_rule_uses_logical_types() -> None:
    (rule,) = parse({"rule": "type", "column": "a", "expected": "datetime"}).rules

    assert rule.expected is LogicalType.DATETIME


def test_load_rules_from_file(tmp_path: Path) -> None:
    path = tmp_path / "rules.json"
    path.write_text(
        '{"rules": [{"rule": "row_count", "min": 300, "max": 400},'
        ' {"rule": "not_null", "column": "species"}]}'
    )

    assert len(load_rules(path).rules) == 2


def test_columns_context_rejects_unknown_columns() -> None:
    rules = json.dumps({"rules": [{"rule": "unique", "column": "ID"}]})
    context = {COLUMNS_CONTEXT: ["id", "name"]}

    with pytest.raises(ValidationError, match="column 'ID' is not in the dataset"):
        RuleSet.model_validate_json(rules, context=context)

    # Without context (a hand-written file) the engine reports the column instead.
    assert RuleSet.model_validate_json(rules).rules == [
        UniqueRule(rule="unique", column="ID")
    ]


def test_columns_context_accepts_known_columns() -> None:
    rules = json.dumps({"rules": [{"rule": "unique", "column": "id"}]})

    rule_set = RuleSet.model_validate_json(rules, context={COLUMNS_CONTEXT: ["id"]})

    assert rule_set.rules == [UniqueRule(rule="unique", column="id")]
