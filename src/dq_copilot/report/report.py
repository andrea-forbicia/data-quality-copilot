"""Violations report: a JSON model for programs and a Markdown view for people.

The ``Report`` model is the source of truth; later phases read it as JSON (LLM
explanations, evaluation, API). ``to_markdown`` only renders it for a reader.
"""

from datetime import datetime
from typing import Annotated, Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from dq_copilot.rules.engine import Outcome, RuleResult

MAX_CELL_LENGTH = 60
MAX_EXPLANATION_LENGTH = 800
MISSING = "—"

ExplanationText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_EXPLANATION_LENGTH
    ),
]


class Summary(BaseModel):
    """How many rules ended with each outcome."""

    model_config = ConfigDict(frozen=True)

    rules: int
    passed: int
    failed: int
    errors: int


class RuleExplanation(BaseModel):
    """The LLM's explanation of one failed rule (step 2.6).

    ``rule_id`` is the rule's number in the report, from 1. Counts are not part
    of the explanation: the report shows them from the engine's results.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: int = Field(ge=1, description="Number of the failed rule in the report.")
    explanation: ExplanationText = Field(description="What is wrong in the data.")
    likely_cause: ExplanationText = Field(description="Why it probably happened.")
    suggestion: ExplanationText = Field(description="What to do about it.")


class Report(BaseModel):
    """Results of a rule set on one dataset."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    rows: int
    columns: list[str]
    summary: Summary
    results: list[RuleResult]
    # None: no explanation was asked for; []: asked, but none is available.
    explanations: list[RuleExplanation] | None = None
    # Why the explanations that were asked for are missing (D40).
    explanation_error: str | None = None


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
    # A pipe would end the cell, and Markdown drops a backslash before punctuation:
    # the regex a\|b would be shown as a|b, which means something else.
    return text.replace("\\", "\\\\").replace("|", "\\|")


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
        lines += ["", f"### {_one_line(f'{number}. {r.rule.rule} on {column}')}", ""]
        names = list(r.examples[0].values)
        lines += _table(
            ["row", *[_cell(n) for n in names]],
            [[str(e.row), *[_cell(e.values[n]) for n in names]] for e in r.examples],
        )
    lines += _explanations(report)
    return "\n".join(lines) + "\n"


def _one_line(text: str) -> str:
    """Text of the LLM, or a column name, on one line: it cannot break the page."""
    return " ".join(text.split())


def _explanations(report: Report) -> list[str]:
    if report.explanation_error:
        return [
            "",
            "## Explanations",
            "",
            f"_Not available: {_one_line(report.explanation_error)}_",
        ]
    if not report.explanations:
        return []
    lines = [
        "",
        "## Explanations",
        "",
        "_Written by an LLM from the rules and the example rows; "
        "check them before acting._",
    ]
    for e in report.explanations:
        r = report.results[e.rule_id - 1]
        title = f"{e.rule_id}. {r.rule.rule}"
        if column := getattr(r.rule, "column", None):
            title += f" on {column}"
        if r.violating_rows is not None:
            title += f": {_violations(r, report.rows)} violating rows"
        lines += [
            "",
            f"### {_one_line(title)}",
            "",
            f"- **What:** {_one_line(e.explanation)}",
            f"- **Likely cause:** {_one_line(e.likely_cause)}",
            f"- **Suggestion:** {_one_line(e.suggestion)}",
        ]
    return lines
