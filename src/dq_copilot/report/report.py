"""Violations report: a JSON model for programs and a Markdown view for people.

The ``Report`` model is the source of truth; later phases read it as JSON (LLM
explanations, evaluation, API). ``to_markdown`` only renders it for a reader.
"""

from datetime import datetime
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict

from dq_copilot.rules.engine import Outcome, RuleResult

MAX_CELL_LENGTH = 60
MISSING = "—"


class Summary(BaseModel):
    """How many rules ended with each outcome."""

    model_config = ConfigDict(frozen=True)

    rules: int
    passed: int
    failed: int
    errors: int


class Report(BaseModel):
    """Results of a rule set on one dataset."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    rows: int
    columns: list[str]
    summary: Summary
    results: list[RuleResult]


def build_report(dataset: str, df: pl.DataFrame, results: list[RuleResult]) -> Report:
    """Collect the engine results and the dataset size into a report."""
    outcomes = [r.outcome for r in results]
    return Report(
        dataset=dataset,
        rows=df.height,
        columns=df.columns,
        summary=Summary(
            rules=len(results),
            passed=outcomes.count(Outcome.PASSED),
            failed=outcomes.count(Outcome.FAILED),
            errors=outcomes.count(Outcome.ERROR),
        ),
        results=results,
    )


def _cell(value: Any) -> str:
    """Format a value for a Markdown table cell, on one line and not too long."""
    if value is None:
        return "null"
    if isinstance(value, datetime):
        text = value.isoformat(sep=" ")
    elif isinstance(value, list):
        text = ", ".join(str(v) for v in value)
    else:
        text = str(value)
    text = " ".join(text.split())  # newlines and repeated spaces
    if len(text) > MAX_CELL_LENGTH:
        text = text[: MAX_CELL_LENGTH - 1] + "…"
    # A pipe would end the cell, for example inside a regex.
    return text.replace("|", "\\|")


def _parameters(result: RuleResult) -> str:
    fields = result.rule.model_dump(exclude={"rule", "column"}, exclude_none=True)
    return ", ".join(f"{name}={_cell(value)}" for name, value in fields.items())


def _violations(result: RuleResult, rows: int) -> str:
    if result.violating_rows is None:
        return MISSING
    count = result.violating_rows
    share = 100 * count / rows if rows else 0.0
    # A few bad rows in a large dataset must not look like zero.
    shown = "<0.01" if 0 < share < 0.01 else f"{share:.2f}"
    return f"{count:,} ({shown}%)"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def to_markdown(report: Report) -> str:
    """Render the report as Markdown: summary, one table of rules, details."""
    s = report.summary
    lines = [
        f"# Data quality report: {report.dataset}",
        "",
        f"{report.rows:,} rows, {len(report.columns)} columns. "
        f"{s.rules} rules: {s.passed} passed, {s.failed} failed, {s.errors} errors.",
        "",
        "## Rules",
        "",
    ]
    lines += _table(
        ["#", "Rule", "Column", "Parameters", "Outcome", "Violating rows", "Message"],
        [
            [
                str(number),
                r.rule.rule,
                _cell(getattr(r.rule, "column", MISSING)),
                _parameters(r) or MISSING,
                f"**{r.outcome}**" if r.outcome != Outcome.PASSED else r.outcome,
                _violations(r, report.rows),
                _cell(r.message) if r.message else MISSING,
            ]
            for number, r in enumerate(report.results, start=1)
        ],
    )

    failed = [
        (number, r)
        for number, r in enumerate(report.results, start=1)
        if r.outcome == Outcome.FAILED and r.examples
    ]
    if failed:
        lines += ["", "## Examples of violating rows"]
    for number, r in failed:
        column = getattr(r.rule, "column", "")
        lines += ["", f"### {number}. {r.rule.rule} on {column}", ""]
        names = list(r.examples[0].values)
        lines += _table(
            ["row", *[_cell(n) for n in names]],
            [[str(e.row), *[_cell(e.values[n]) for n in names]] for e in r.examples],
        )
    return "\n".join(lines) + "\n"
