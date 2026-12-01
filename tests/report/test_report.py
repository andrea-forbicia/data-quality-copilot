"""Tests for the report model, its Markdown view and the report command."""

import json
from datetime import datetime
from pathlib import Path

import polars as pl

from dq_copilot.report.__main__ import main
from dq_copilot.report.report import build_report, to_markdown
from dq_copilot.rules.engine import run_rules
from dq_copilot.rules.models import RuleSet

DF = pl.DataFrame(
    {
        "invoice": ["536365", "C536379", "536366"],
        "qty": [6, -1, 2],
        # Row 1 breaks the rules, so its cells appear in the examples.
        "note": ["ok", "a|b\n" + "x" * 100, "ok"],
        "when": [datetime(2010, 12, 1, 8, 26)] * 3,
    }
)

RULES = RuleSet.model_validate(
    {
        "rules": [
            {"rule": "row_count", "min": 1},
            {"rule": "range", "column": "qty", "min": 1},
            {"rule": "regex", "column": "invoice", "pattern": "[0-9]{6}|X"},
            {"rule": "not_null", "column": "missing"},
        ]
    }
)


def make_report():
    return build_report("orders.csv", DF, run_rules(DF, RULES))


def test_summary_counts_outcomes() -> None:
    report = make_report()

    assert report.rows == 3
    assert report.columns == ["invoice", "qty", "note", "when"]
    assert report.summary.model_dump() == {
        "rules": 4,
        "passed": 1,
        "failed": 2,
        "errors": 1,
    }


def test_markdown_summary_and_rule_table() -> None:
    text = to_markdown(make_report())

    assert text.startswith("# Data quality report: orders.csv\n")
    assert "3 rows, 4 columns. 4 rules: 1 passed, 2 failed, 1 errors." in text
    assert "| 2 | range | qty | min=1 | **failed** | 1 (33.33%) | — |" in text
    assert "| 1 | row_count | — | min=1 | passed | — | 3 rows |" in text
    assert "column 'missing' not found" in text


def test_tiny_share_does_not_look_like_zero() -> None:
    df = pl.DataFrame({"qty": [-1] + [1] * 19_999})
    rules = RuleSet.model_validate(
        {"rules": [{"rule": "range", "column": "qty", "min": 0}]}
    )

    text = to_markdown(build_report("big.csv", df, run_rules(df, rules)))

    assert "| 1 (<0.01%) |" in text


def test_list_parameters_are_plain_text() -> None:
    df = pl.DataFrame({"sex": ["male"]})
    rules = RuleSet.model_validate(
        {
            "rules": [
                {
                    "rule": "allowed_values",
                    "column": "sex",
                    "values": ["female", "male"],
                }
            ]
        }
    )

    text = to_markdown(build_report("p.csv", df, run_rules(df, rules)))

    assert "| values=female, male |" in text


def test_markdown_escapes_cells() -> None:
    text = to_markdown(make_report())

    assert "pattern=[0-9]{6}\\|X" in text  # a pipe would split the cell
    # One line, truncated to 60 characters, pipe escaped after truncation.
    assert "| a\\|b " + "x" * 55 + "… |" in text
    assert "2010-12-01 08:26:00" in text


def test_markdown_lists_examples_of_failed_rules_only() -> None:
    text = to_markdown(make_report())

    assert "### 2. range on qty" in text
    assert "### 3. regex on invoice" in text
    assert "### 1." not in text and "### 4." not in text
    assert "| 1 | C536379 | -1 | a\\|b" in text


def test_report_is_json_serializable() -> None:
    data = json.loads(make_report().model_dump_json())

    assert data["results"][1]["examples"][0]["values"]["when"] == "2010-12-01T08:26:00"


def test_command_writes_markdown_and_json(tmp_path: Path) -> None:
    dataset = tmp_path / "penguins.csv"
    dataset.write_text("mass\n3750\nNA\n")
    rules = tmp_path / "rules.json"
    rules.write_text('{"rules": [{"rule": "not_null", "column": "mass"}]}')

    markdown = tmp_path / "report.md"
    main([str(dataset), str(rules), "--null-values", "NA", "--out", str(markdown)])
    assert "1 rules: 0 passed, 1 failed, 0 errors." in markdown.read_text()

    as_json = tmp_path / "report.json"
    main([str(dataset), str(rules), "--format", "json", "--out", str(as_json)])
    # Without --null-values, "NA" is a value and the rule passes.
    assert json.loads(as_json.read_text())["summary"]["passed"] == 1
