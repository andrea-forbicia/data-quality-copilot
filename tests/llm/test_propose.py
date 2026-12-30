"""Tests for the rule proposal call and its retries, with a fake Ollama."""

import json
import logging
import re
from pathlib import Path

import ollama
import pytest

from dq_copilot.llm.call_log import CallLog, CallOutcome, read_call_log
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

LOG_PATH = Path("calls.jsonl")  # relative to the test's temporary folder
VALID = '{"rules": [{"rule": "unique", "column": "id"}]}'
# One valid rule, one with min > max.
PARTLY_VALID = (
    '{"rules": [{"rule": "not_null", "column": "age"},'
    ' {"rule": "range", "column": "age", "min": 120, "max": 0}]}'
)


class Truncated(str):
    """An answer cut by the token limit."""


@pytest.fixture(autouse=True)
def in_temporary_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Write the call log of every test in its own folder."""
    monkeypatch.chdir(tmp_path)


class FakeOllama:
    """Stands in for ``ollama.Client``: returns the given answers in order."""

    def __init__(self, *answers: str | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[dict] = []

    def list(self) -> ollama.ListResponse:
        return ollama.ListResponse(models=[])

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        # Copy the messages: the caller builds a new list for every attempt.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return ollama.ChatResponse(
            model="qwen3.5:9b",
            done=True,
            done_reason="length" if isinstance(answer, Truncated) else "stop",
            prompt_eval_count=2000,
            eval_count=40,
            message=ollama.Message(role="assistant", content=answer),
        )


def propose(*answers: str | Exception, max_attempts: int = 3) -> tuple:
    fake = FakeOllama(*answers)
    client = OllamaClient(Settings(model="qwen3.5:9b"), client=fake)
    prompt = load_prompt(PROMPTS_DIR, "propose_rules", "v1")
    proposal: Proposal = propose_rules(
        client, prompt, PROFILE, max_attempts, CallLog(LOG_PATH)
    )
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

    assert checked.value == [UniqueRule(rule="unique", column="id")]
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

    assert checked.value == []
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
        propose("not JSON", error, VALID)


@pytest.mark.parametrize(
    "later",
    [
        [Truncated('{"rules": [{"rule": "uni')],  # the retry is cut
        ["{broken", "{broken"],
        # Only the invalid rule again, without the valid one.
        ['{"rules": [{"rule": "range", "column": "age", "min": 9, "max": 0}]}'] * 2,
    ],
)
def test_a_worse_retry_does_not_lose_the_valid_rules(later: list[str]) -> None:
    proposal, _ = propose(PARTLY_VALID, *later)

    assert proposal.rule_set.rules == [NotNullRule(rule="not_null", column="age")]
    # The errors are those of the answer kept, not of the last one.
    assert proposal.rejected == ["rules[1].range: min must not be greater than max"]


def test_an_answer_with_no_errors_wins_even_with_fewer_rules() -> None:
    # The model may drop a rule on purpose: an all-valid answer is final.
    two_valid = PARTLY_VALID.replace(
        '{"rules": [', '{"rules": [{"rule": "unique", "column": "id"}, '
    )

    proposal, _ = propose(two_valid, VALID)

    assert proposal.rule_set.rules == [UniqueRule(rule="unique", column="id")]
    assert proposal.rejected == []


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        propose(VALID, max_attempts=0)


# Call log


def test_every_attempt_is_logged() -> None:
    proposal, fake = propose(PARTLY_VALID, VALID)

    first, second = read_call_log(LOG_PATH)
    assert first.run_id == second.run_id == proposal.run_id
    assert (first.attempt, second.attempt) == (1, 2)
    assert first.max_attempts == 3
    assert (first.outcome, second.outcome) == (CallOutcome.INVALID, CallOutcome.VALID)
    assert first.errors == ["rules[1].range: min must not be greater than max"]
    assert second.errors == []
    # Each record holds the exact messages of its call.
    assert first.messages == fake.calls[0]["messages"]
    assert second.messages == fake.calls[1]["messages"]
    assert first.response == PARTLY_VALID
    assert first.task == "propose_rules"
    assert first.prompt_id == "propose_rules/v1"
    assert first.model == "qwen3.5:9b"
    assert first.options == {
        "temperature": 0.3,
        "seed": 1,
        "num_ctx": 8192,
        "num_predict": 4096,
        "think": False,
    }
    assert (first.prompt_tokens, first.output_tokens) == (2000, 40)
    assert first.latency_s is not None
    assert first.timestamp.tzinfo is not None


def test_a_failed_call_is_logged_before_the_error() -> None:
    error = ollama.ResponseError("model 'nope' not found", status_code=404)

    with pytest.raises(LlmError):
        propose("not JSON", error)

    first, failed = read_call_log(LOG_PATH)
    assert failed.attempt == 2
    assert failed.outcome == CallOutcome.ERROR
    assert failed.response is None
    assert "model not found in Ollama" in failed.errors[0]
    assert failed.run_id == first.run_id


def test_a_truncated_answer_is_logged_with_its_text() -> None:
    with pytest.raises(LlmError, match="answer cut"):
        propose(Truncated('{"rules": [{"rule": "uni'))

    (record,) = read_call_log(LOG_PATH)
    assert record.outcome == CallOutcome.ERROR
    assert record.response == '{"rules": [{"rule": "uni'
    assert record.output_tokens == 40


def test_runs_get_their_own_id_and_the_log_is_appended() -> None:
    first, _ = propose(VALID)
    second, _ = propose(VALID)

    records = read_call_log(LOG_PATH)
    assert [r.run_id for r in records] == [first.run_id, second.run_id]
    assert first.run_id != second.run_id
