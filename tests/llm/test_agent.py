"""Tests for the two-phase agent (explore with tools, then answer), fake Ollama."""

import json
from pathlib import Path

import ollama
import polars as pl
import pytest

from dq_copilot.llm.agent import AgentProposal, propose_rules_with_tools
from dq_copilot.llm.call_log import CallLog, CallOutcome, CallPhase, read_call_log
from dq_copilot.llm.client import LlmError, OllamaClient, ToolCall
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.llm.propose import rule_set_schema
from dq_copilot.llm.tools import tool_definitions
from dq_copilot.rules.models import RangeRule, UniqueRule
from dq_copilot.settings import Settings

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
LOG_PATH = Path("calls.jsonl")  # relative to the test's temporary folder
ORDERS = pl.DataFrame({"id": [1, 2, 3], "qty": [6, -1, 2]})

VALID = (
    '{"rules": [{"rule": "unique", "column": "id"},'
    ' {"rule": "range", "column": "qty", "min": 1}]}'
)
PROFILE_QTY = ToolCall(name="profile_column", arguments={"column": "qty"})
TEST_QTY = ToolCall(
    name="test_rule", arguments={"rule": "range", "column": "qty", "min": 1}
)
BAD_COLUMN = ToolCall(name="profile_column", arguments={"column": "price"})

Answer = str | list[ToolCall] | Exception


@pytest.fixture(autouse=True)
def in_temporary_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Write the call log of every test in its own folder."""
    monkeypatch.chdir(tmp_path)


class FakeOllama:
    """Stands in for ``ollama.Client``: text, tool calls or an error, in order."""

    def __init__(self, *answers: Answer) -> None:
        self.answers = list(answers)
        self.calls: list[dict] = []

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        message = ollama.Message(role="assistant", content="")
        if isinstance(answer, str):
            message.content = answer
        else:
            message.tool_calls = [
                ollama.Message.ToolCall(
                    function=ollama.Message.ToolCall.Function(
                        name=call.name, arguments=call.arguments
                    )
                )
                for call in answer
            ]
        return ollama.ChatResponse(
            model="qwen3.5:9b",
            done=True,
            done_reason="stop",
            prompt_eval_count=2000,
            eval_count=40,
            message=message,
        )


def run(*answers: Answer, max_steps: int = 6) -> tuple[AgentProposal, FakeOllama]:
    fake = FakeOllama(*answers)
    client = OllamaClient(Settings(), client=fake)
    prompt = load_prompt(PROMPTS_DIR, "propose_rules_agent", "v1")
    proposal = propose_rules_with_tools(
        client, prompt, ORDERS, max_steps, 3, CallLog(LOG_PATH)
    )
    return proposal, fake


def test_explores_then_answers_with_structured_output() -> None:
    proposal, fake = run([PROFILE_QTY, TEST_QTY], "I have seen enough.", VALID)

    assert proposal.rule_set.rules == [
        UniqueRule(rule="unique", column="id"),
        RangeRule(rule="range", column="qty", min=1),
    ]
    assert proposal.finished_exploring
    assert proposal.prompt_id == "propose_rules_agent/v1"
    assert [len(step.results) for step in proposal.exploration] == [2, 0]
    # Explore calls get the tools and no format; the answer call the opposite.
    explore_1, explore_2, answer = fake.calls
    assert explore_1["tools"] == tool_definitions()
    assert explore_1["format"] is None
    assert answer["tools"] is None
    assert answer["format"] == rule_set_schema()
    assert "at most 6 turns" in explore_1["messages"][0]["content"]


def test_tool_results_go_back_to_the_model() -> None:
    _, fake = run([PROFILE_QTY, TEST_QTY], "Done.", VALID)

    assistant, profile_result, test_result = fake.calls[1]["messages"][2:]
    assert assistant == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "profile_column", "arguments": {"column": "qty"}}},
            {
                "function": {
                    "name": "test_rule",
                    "arguments": {"rule": "range", "column": "qty", "min": 1},
                }
            },
        ],
    }
    assert profile_result["role"] == "tool"
    assert profile_result["tool_name"] == "profile_column"
    assert json.loads(profile_result["content"])["name"] == "qty"
    assert json.loads(test_result["content"])["violating_rows"] == 1
    # The answer call sees the whole exploration, then the final request.
    final_messages = fake.calls[2]["messages"]
    assert final_messages[-2] == {"role": "assistant", "content": "Done."}
    assert final_messages[-1]["content"].startswith("Stop calling tools.")


def test_invalid_tool_call_is_sent_back_as_an_error() -> None:
    proposal, fake = run([BAD_COLUMN], [PROFILE_QTY], "Done.", VALID)

    (result,) = proposal.exploration[0].results
    assert result.error
    assert result.content.startswith("error: profile_column.column: column 'price'")
    assert fake.calls[1]["messages"][-1]["content"] == result.content
    assert proposal.rule_set.rules  # the run goes on


def test_max_steps_stops_the_exploration() -> None:
    proposal, fake = run([PROFILE_QTY], [PROFILE_QTY], VALID, max_steps=2)

    assert not proposal.finished_exploring
    assert len(proposal.exploration) == 2
    assert len(fake.calls) == 3
    # The last explore results are still in the conversation of the answer.
    assert fake.calls[2]["messages"][-2]["role"] == "tool"


def test_every_call_is_logged_under_one_run_id() -> None:
    invalid = '{"rules": [{"rule": "unique", "column": "price"}]}'
    proposal, _ = run([BAD_COLUMN], "Done.", invalid, VALID)

    records = read_call_log(LOG_PATH)

    assert {r.run_id for r in records} == {proposal.run_id}
    assert [(r.phase, r.attempt, r.outcome) for r in records] == [
        (CallPhase.EXPLORE, 1, CallOutcome.INVALID),
        (CallPhase.EXPLORE, 2, CallOutcome.VALID),
        (CallPhase.ANSWER, 1, CallOutcome.INVALID),
        (CallPhase.ANSWER, 2, CallOutcome.VALID),
    ]
    assert records[0].tool_calls == [BAD_COLUMN]
    assert records[0].errors[0].startswith("profile_column.column: column 'price'")
    assert records[0].max_attempts == 6
    assert all(r.task == "propose_rules_agent" for r in records)


def test_llm_error_while_exploring_is_logged_and_raised() -> None:
    error = ollama.ResponseError("model not found", 404)

    with pytest.raises(LlmError, match="model not found"):
        run([PROFILE_QTY], error)

    records = read_call_log(LOG_PATH)
    assert [(r.phase, r.outcome) for r in records] == [
        (CallPhase.EXPLORE, CallOutcome.VALID),
        (CallPhase.EXPLORE, CallOutcome.ERROR),
    ]


def test_max_steps_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_steps must be at least 1"):
        run(VALID, max_steps=0)
