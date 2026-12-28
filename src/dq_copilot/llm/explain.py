"""Ask the LLM to explain the violations of a report in natural language.

The model sees a compact view of the report: only the failed rules, each with
its violating rows (count and share) and a few example rows. It answers with one
explanation per failed rule, as structured output. Counts are never taken from
the model: the report shows them from the engine's results.

The answer is checked explanation by explanation: each must be well formed, and
together they must cover every failed rule exactly once, with no other rule.
Errors go back to the model through ``ask_with_retries``, like rule proposals.
"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from dq_copilot.llm.call_log import CallLog
from dq_copilot.llm.client import OllamaClient
from dq_copilot.llm.prompts import Prompt
from dq_copilot.llm.retry import (
    Attempt,
    Checked,
    ask_with_retries,
    describe_error,
    items_of,
)
from dq_copilot.profiling.llm_view import MAX_TEXT_LENGTH, shorten
from dq_copilot.report.report import Report, RuleExplanation, Summary
from dq_copilot.rules.engine import Outcome
from dq_copilot.rules.models import Rule

PROMPT_NAME = "explain_violations"
PCT_DECIMALS = 2


class LlmExample(BaseModel):
    """A violating row as the LLM sees it."""

    model_config = ConfigDict(frozen=True)

    row: int
    values: dict[str, Any]


class LlmViolation(BaseModel):
    """One failed rule as the LLM sees it. Fields set to None are not written."""

    model_config = ConfigDict(frozen=True)

    rule_id: int
    rule: Rule
    violating_rows: int | None = None
    violating_pct: float | None = None
    examples: list[LlmExample] | None = None
    message: str | None = None


class LlmReportView(BaseModel):
    """The part of a report the LLM needs to explain its violations."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    rows: int
    summary: Summary
    violations: list[LlmViolation]

    def to_json(self) -> str:
        """The view as JSON with no extra whitespace and no empty fields."""
        return self.model_dump_json(exclude_none=True)


class ExplanationSet(BaseModel):
    """The answer the model must give; its JSON schema is the structured output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    explanations: list[RuleExplanation]


class Explanation(BaseModel):
    """The valid explanations of the model, with every attempt behind them.

    With no failed rule there is nothing to explain: no call, no ``run_id``.
    """

    model_config = ConfigDict(frozen=True)

    run_id: str | None
    prompt_id: str
    attempts: list[Attempt]
    explanations: list[RuleExplanation]


def to_report_view(
    report: Report, max_text_length: int = MAX_TEXT_LENGTH
) -> LlmReportView:
    """Build the compact view: failed rules only, long text values truncated."""
    violations = []
    for rule_id, result in enumerate(report.results, start=1):
        if result.outcome != Outcome.FAILED:
            continue
        count = result.violating_rows
        violations.append(
            LlmViolation(
                rule_id=rule_id,
                rule=result.rule,
                violating_rows=count,
                violating_pct=(
                    round(100 * count / report.rows, PCT_DECIMALS)
                    if count is not None and report.rows
                    else None
                ),
                examples=[
                    LlmExample(
                        row=e.row,
                        values={
                            k: shorten(v, max_text_length) for k, v in e.values.items()
                        },
                    )
                    for e in result.examples
                ]
                or None,
                message=result.message,
            )
        )
    return LlmReportView(
        dataset=report.dataset,
        rows=report.rows,
        summary=report.summary,
        violations=violations,
    )


def explanation_schema() -> dict[str, Any]:
    """JSON schema of the answer; ``rule_id`` comes first, as in the prompt."""
    return ExplanationSet.model_json_schema()


def check_explanations(content: str, rule_ids: list[int]) -> Checked[RuleExplanation]:
    """Validate each explanation, and check that they cover exactly ``rule_ids``."""
    try:
        items = items_of(content, "explanations")
    except ValueError as error:
        return Checked(value=[], errors=[str(error)])

    explained: dict[int, RuleExplanation] = {}
    errors: list[str] = []
    expected = ", ".join(str(i) for i in rule_ids)
    for index, item in enumerate(items):
        prefix = f"explanations[{index}]"
        try:
            explanation = RuleExplanation.model_validate_json(json.dumps(item))
        except ValidationError as error:
            errors.extend(
                describe_error(e, prefix) for e in error.errors(include_url=False)
            )
            continue
        if explanation.rule_id not in rule_ids:
            errors.append(
                f"{prefix}.rule_id: rule {explanation.rule_id} has no violation; "
                f"explain only the rule_ids {expected}"
            )
        elif explanation.rule_id in explained:
            errors.append(
                f"{prefix}.rule_id: rule {explanation.rule_id} is explained twice"
            )
        else:
            explained[explanation.rule_id] = explanation
    missing = [i for i in rule_ids if i not in explained]
    if missing:
        errors.append(
            "explanations: no explanation for the rule_ids "
            + ", ".join(str(i) for i in missing)
        )
    return Checked(
        value=[explained[i] for i in rule_ids if i in explained], errors=errors
    )


def explain_violations(
    client: OllamaClient,
    prompt: Prompt,
    report: Report,
    max_attempts: int,
    call_log: CallLog,
) -> Explanation:
    """Ask the model to explain every failed rule of the report.

    Raises ``LlmError`` if a call fails before any valid explanation was written;
    the failed call is still logged.
    """
    view = to_report_view(report)
    rule_ids = [v.rule_id for v in view.violations]
    if not rule_ids:
        return Explanation(
            run_id=None, prompt_id=prompt.id, attempts=[], explanations=[]
        )
    result = ask_with_retries(
        client,
        prompt,
        prompt.messages(report=view.to_json()),
        explanation_schema(),
        lambda content: check_explanations(content, rule_ids),
        max_attempts,
        call_log,
    )
    return Explanation(
        run_id=result.run_id,
        prompt_id=prompt.id,
        attempts=result.attempts,
        explanations=result.value,
    )
