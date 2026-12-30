"""Tests for the explanation of violations, with a fake Ollama (no real calls)."""

import json
from datetime import datetime
from pathlib import Path

import ollama
import polars as pl
import pytest

from dq_copilot.llm.call_log import CallLog, read_call_log
from dq_copilot.llm.client import OllamaClient
from dq_copilot.llm.explain import (
    check_explanations,
    explain_violations,
    explanation_schema,
    to_report_view,
)
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.report.report import Report, RuleExplanation, build_report
from dq_copilot.rules.engine import run_rules
from dq_copilot.rules.models import RuleSet
from dq_copilot.settings import Settings

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
LOG_PATH = Path("calls.jsonl")  # relative to the test's temporary folder

DF = pl.DataFrame(
    {
        "invoice": ["536365", "C536379", "536366"],
        "qty": [6, -1, 2],
        "note": ["ok", "x" * 200, "ok"],
        "when": [datetime(2010, 12, 1, 8, 26)] * 3,
    }
)
# 1 passes, 2 and 3 fail on row 1, 4 is an error (no such column), 5 fails
# with a message and no rows.
RULES = RuleSet.model_validate(
    {
        "rules": [
            {"rule": "row_count", "min": 1},
            {"rule": "range", "column": "qty", "min": 1},
            {"rule": "regex", "column": "invoice", "pattern": "[0-9]{6}"},
            {"rule": "not_null", "column": "missing"},
            {"rule": "type", "column": "qty", "expected": "string"},
        ]
    }
)


def explanation(rule_id: int) -> dict:
    return {
        "rule_id": rule_id,
        "explanation": "The quantity is negative.",
        "likely_cause": "The row is probably a cancellation.",
        "suggestion": "Check cancellations with a separate rule.",
    }


def answer(*rule_ids: int) -> str:
    return json.dumps({"explanations": [explanation(i) for i in rule_ids]})


@pytest.fixture(autouse=True)
def in_temporary_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Write the call log of every test in its own folder."""
    monkeypatch.chdir(tmp_path)


class FakeOllama:
    """Stands in for ``ollama.Client``: returns the given answers in order."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.calls: list[dict] = []

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return ollama.ChatResponse(
            model="qwen3.5:9b",
            done=True,
            done_reason="stop",
            prompt_eval_count=1500,
            eval_count=200,
            message=ollama.Message(role="assistant", content=self.answers.pop(0)),
        )


def make_report() -> Report:
    return build_report("orders.csv", DF, run_rules(DF, RULES))


def explain(report: Report, *answers: str, max_attempts: int = 3) -> tuple:
    fake = FakeOllama(*answers)
    client = OllamaClient(Settings(model="qwen3.5:9b"), client=fake)
    prompt = load_prompt(PROMPTS_DIR, "explain_violations", "v1")
    result = explain_violations(client, prompt, report, max_attempts, CallLog(LOG_PATH))
    return result, fake


# The view the LLM reads


def test_view_has_only_failed_rules() -> None:
    view = to_report_view(make_report())

    assert [v.rule_id for v in view.violations] == [2, 3, 5]
    assert view.summary.failed == 3
    range_rule, regex_rule, type_rule = view.violations
    assert (range_rule.violating_rows, range_rule.violating_pct) == (1, 33.33)
    assert range_rule.examples is not None
    assert range_rule.examples[0].row == 1
    assert type_rule.violating_rows is None
    assert type_rule.examples is None
    assert type_rule.message == "column type is integer"


def test_view_truncates_long_text_and_omits_empty_fields() -> None:
    data = json.loads(to_report_view(make_report(), max_text_length=20).to_json())

    note = data["violations"][0]["examples"][0]["values"]["note"]
    assert len(note) == 20 and note.endswith("…")
    assert data["violations"][0]["examples"][0]["values"]["when"] == (
        "2010-12-01T08:26:00"
    )
    assert "message" not in data["violations"][0]
    assert "violating_rows" not in data["violations"][2]


def test_rule_id_comes_first_in_the_schema() -> None:
    # Ollama's grammar keeps the order of the properties (see D22).
    properties = explanation_schema()["$defs"]["RuleExplanation"]["properties"]

    assert list(properties) == [
        "rule_id",
        "explanation",
        "likely_cause",
        "suggestion",
    ]


# Checking one answer


def test_check_accepts_one_explanation_per_failed_rule() -> None:
    checked = check_explanations(answer(3, 2), [2, 3])

    assert checked.errors == []
    assert [e.rule_id for e in checked.value] == [2, 3]  # in report order


def test_check_reports_unknown_duplicate_and_missing_rules() -> None:
    checked = check_explanations(answer(2, 2, 7), [2, 3])

    assert [e.rule_id for e in checked.value] == [2]
    assert checked.errors == [
        "explanations[1].rule_id: rule 2 is explained twice",
        "explanations[2].rule_id: rule 7 has no violation; "
        "explain only the rule_ids 2, 3",
        "explanations: no explanation for the rule_ids 3",
    ]


def test_check_rejects_empty_and_extra_fields() -> None:
    bad = {**explanation(2), "explanation": "   ", "severity": "high"}
    content = json.dumps({"explanations": [bad, explanation(3)]})

    checked = check_explanations(content, [2, 3])

    assert [e.rule_id for e in checked.value] == [3]
    assert checked.errors[0].startswith("explanations[0].explanation: String should")
    assert (
        checked.errors[1] == "explanations[0].severity: Extra inputs are not permitted"
    )
    assert checked.errors[2] == "explanations: no explanation for the rule_ids 2"


@pytest.mark.parametrize("content", ["", "[]", '{"explanations": "none"}'])
def test_check_with_the_wrong_shape(content: str) -> None:
    checked = check_explanations(content, [2])

    assert checked.value == []
    assert checked.errors[0].startswith("the answer is not a JSON object")


# The call


def test_explains_every_failed_rule() -> None:
    result, fake = explain(make_report(), answer(2, 3, 5))

    (call,) = fake.calls
    assert call["format"] == explanation_schema()
    assert to_report_view(make_report()).to_json() in call["messages"][1]["content"]
    assert [e.rule_id for e in result.explanations] == [2, 3, 5]
    assert result.prompt_id == "explain_violations/v1"
    (record,) = read_call_log(LOG_PATH)
    assert record.task == "explain_violations"
    assert record.run_id == result.run_id


def test_missing_explanations_are_asked_again() -> None:
    result, fake = explain(make_report(), answer(2), answer(2, 3, 5))

    assert len(fake.calls) == 2
    retry = fake.calls[1]["messages"][-1]["content"]
    assert "- explanations: no explanation for the rule_ids 3, 5" in retry
    assert [e.rule_id for e in result.explanations] == [2, 3, 5]


def test_nothing_to_explain_means_no_call() -> None:
    passing = RuleSet.model_validate({"rules": [{"rule": "row_count", "min": 1}]})
    report = build_report("orders.csv", DF, run_rules(DF, passing))

    result, fake = explain(report)

    assert fake.calls == []
    assert result.run_id is None
    assert result.explanations == []
    assert not LOG_PATH.exists()


def test_explanations_fit_the_report_model() -> None:
    result, _ = explain(make_report(), answer(2, 3, 5))

    report = make_report().model_copy(update={"explanations": result.explanations})

    # Example values are free-form (dict[str, Any]) and come back as JSON
    # types, so compare the explanations only.
    again = Report.model_validate_json(report.model_dump_json())
    assert again.explanations == result.explanations
    assert isinstance(again.explanations[0], RuleExplanation)
