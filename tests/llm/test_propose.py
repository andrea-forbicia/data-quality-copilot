"""Tests for the rule proposal call and its retries, with a fake Ollama."""

import json
import logging
import re
from pathlib import Path

import ollama
import pytest

from dq_copilot.llm.client import LlmError, OllamaClient
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.llm.propose import (
    Proposal,
    check_answer,
    propose_rules,
    rule_set_schema,
)
from dq_copilot.profiling.llm_view import LlmColumn, LlmProfile
from dq_copilot.rules.models import (
    NAIVE_DATETIME_SCHEMA,
    NotNullRule,
    RangeRule,
    UniqueRule,
)
from dq_copilot.settings import Settings

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
PROFILE = LlmProfile(
    rows=3,
    columns=[
        LlmColumn(name="id", type="integer", null_pct=0, distinct=3),
        LlmColumn(name="age", type="integer", null_pct=0, distinct=3),
    ],
)

VALID = '{"rules": [{"rule": "unique", "column": "id"}]}'
# One valid rule, one with min > max.
PARTLY_VALID = (
    '{"rules": [{"rule": "not_null", "column": "age"},'
    ' {"rule": "range", "column": "age", "min": 120, "max": 0}]}'
)


class FakeOllama:
    """Stands in for ``ollama.Client``: returns the given answers in order."""

    def __init__(self, *answers: str | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[dict] = []

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        # Copy the messages: the caller builds a new list for every attempt.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return ollama.ChatResponse(
            model="qwen3.5:9b",
            done=True,
            done_reason="stop",
            prompt_eval_count=2000,
            eval_count=40,
            message=ollama.Message(role="assistant", content=answer),
        )


def propose(*answers: str | Exception, max_attempts: int = 3) -> tuple:
    fake = FakeOllama(*answers)
    client = OllamaClient(Settings(), client=fake)
    prompt = load_prompt(PROMPTS_DIR, "propose_rules", "v1")
    proposal: Proposal = propose_rules(client, prompt, PROFILE, max_attempts)
    return proposal, fake


# Schema


def test_rule_comes_first_in_every_rule_type() -> None:
    # Ollama's grammar keeps this order; with "column" first the models could
    # only start a rule as row_count, and proposed nothing else.
    definitions = rule_set_schema()["$defs"]

    rule_types = [d for d in definitions.values() if "rule" in d.get("properties", {})]

    assert len(rule_types) == 7
    for definition in rule_types:
        assert next(iter(definition["properties"])) == "rule"


def test_datetime_bounds_have_no_time_zone_in_the_schema() -> None:
    # "format": "date-time" would make Ollama's grammar force a time zone,
    # which the models reject: the model could never write a valid datetime.
    schema = rule_set_schema()["$defs"]["RangeRule"]["properties"]["max"]
    pattern = re.compile(NAIVE_DATETIME_SCHEMA["pattern"])

    assert NAIVE_DATETIME_SCHEMA in schema["anyOf"]
    assert {"type": "string", "format": "date-time"} not in schema["anyOf"]
    assert pattern.match("2011-12-09T12:50:00")
    assert pattern.match("2011-12-09T12:50")
    assert not pattern.match("2011-12-09T12:50:00Z")
    assert not pattern.match("2011-12-09T12:50:00+01:00")


# Checking one answer


def test_check_answer_keeps_valid_rules_and_describes_the_others() -> None:
    content = json.dumps(
        {
            "rules": [
                {"rule": "unique", "column": "id"},
                {"rule": "range", "column": "age", "max": "2011-12-09T23:59:59Z"},
                {"rule": "not_null", "column": "Age"},
                {"rule": "between", "column": "age"},
            ]
        }
    )

    checked = check_answer(content, ["id", "age"])

    assert checked.rules == [UniqueRule(rule="unique", column="id")]
    assert checked.errors[0] == (
        "rules[1].range.max: datetimes with a time zone are not supported; "
        "write YYYY-MM-DDTHH:MM:SS with no offset and no Z"
    )
    assert checked.errors[1] == (
        "rules[2].not_null.column: column 'Age' is not in the dataset; "
        "its columns are 'id', 'age'"
    )
    assert checked.errors[2].startswith("rules[3]: Input tag 'between'")
    assert len(checked.errors) == 3


@pytest.mark.parametrize("content", ["", "[]", "null", '{"rules": 3}', '{"rule": []}'])
def test_check_answer_with_the_wrong_shape(content: str) -> None:
    checked = check_answer(content, ["id"])

    assert checked.rules == []
    assert len(checked.errors) == 1
    assert checked.errors[0].startswith("the answer is not a JSON object")


# Retries


def test_valid_first_answer_needs_one_call() -> None:
    proposal, fake = propose(VALID)

    (call,) = fake.calls
    assert call["format"] == rule_set_schema()
    assert [m["role"] for m in call["messages"]] == ["system", "user"]
    assert PROFILE.to_json() in call["messages"][1]["content"]
    assert proposal.prompt_id == "propose_rules/v1"
    assert len(proposal.attempts) == 1
    assert proposal.rejected == []
    assert proposal.rule_set.rules == [UniqueRule(rule="unique", column="id")]


def test_errors_go_back_to_the_model() -> None:
    fixed = (
        '{"rules": [{"rule": "not_null", "column": "age"},'
        ' {"rule": "range", "column": "age", "min": 0, "max": 120}]}'
    )

    proposal, fake = propose(PARTLY_VALID, fixed)

    first, second = fake.calls
    assert second["messages"][:2] == first["messages"]
    assistant, retry = second["messages"][2:]
    assert assistant == {"role": "assistant", "content": PARTLY_VALID}
    assert retry["role"] == "user"
    assert "- rules[1].range: min must not be greater than max" in retry["content"]
    assert [a.errors for a in proposal.attempts] == [
        ["rules[1].range: min must not be greater than max"],
        [],
    ]
    assert proposal.rule_set.rules == [
        NotNullRule(rule="not_null", column="age"),
        RangeRule(rule="range", column="age", min=0, max=120),
    ]


def test_after_the_last_attempt_valid_rules_are_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR):
        proposal, fake = propose(PARTLY_VALID, PARTLY_VALID, max_attempts=2)

    assert len(fake.calls) == 2
    assert proposal.rule_set.rules == [NotNullRule(rule="not_null", column="age")]
    assert proposal.rejected == ["rules[1].range: min must not be greater than max"]
    assert "after 2 attempts" in caplog.text


def test_one_attempt_means_no_retry() -> None:
    proposal, fake = propose("", max_attempts=1)

    assert len(fake.calls) == 1
    assert proposal.rule_set.rules == []
    assert len(proposal.rejected) == 1


def test_llm_errors_are_not_retried() -> None:
    error = ollama.ResponseError("model 'nope' not found", status_code=404)

    with pytest.raises(LlmError):
        propose(PARTLY_VALID, error, VALID)


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        propose(VALID, max_attempts=0)
