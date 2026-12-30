"""Tests for the two-phase agent (explore with tools, then answer), fake Ollama."""

import json
from pathlib import Path

import ollama
import polars as pl
import pytest
from pydantic import ValidationError

from dq_copilot.llm.agent import (
    DROPPED_RESULT,
    AgentProposal,
    ExploreEnd,
    ExploreLimits,
    estimate_next_prompt_tokens,
    message_chars,
    propose_rules_with_tools,
)
from dq_copilot.llm.call_log import (
    CallLog,
    CallOutcome,
    CallPhase,
    ToolStatus,
    read_call_log,
)
from dq_copilot.llm.client import LlmError, LlmResponse, OllamaClient, ToolCall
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

    def list(self) -> ollama.ListResponse:
        return ollama.ListResponse(models=[])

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


def run(
    *answers: Answer,
    max_steps: int = 6,
    max_calls_per_step: int = 8,
    max_context_tokens: int = 6000,
    max_answer_prompt_tokens: int = 7000,
    df: pl.DataFrame = ORDERS,
) -> tuple[AgentProposal, FakeOllama]:
    # The fake reports 2000 prompt tokens and 40 output tokens for every call.
    fake = FakeOllama(*answers)
    client = OllamaClient(Settings(model="qwen3.5:9b"), client=fake)
    prompt = load_prompt(PROMPTS_DIR, "propose_rules_agent", "v1")
    limits = ExploreLimits(
        max_steps=max_steps,
        max_calls_per_step=max_calls_per_step,
        max_context_tokens=max_context_tokens,
        max_answer_prompt_tokens=max_answer_prompt_tokens,
    )
    proposal = propose_rules_with_tools(
        client, prompt, df, limits, 3, CallLog(LOG_PATH)
    )
    return proposal, fake


def test_explores_then_answers_with_structured_output() -> None:
    proposal, fake = run([PROFILE_QTY, TEST_QTY], "I have seen enough.", VALID)

    assert proposal.rule_set.rules == [
        UniqueRule(rule="unique", column="id"),
        RangeRule(rule="range", column="qty", min=1),
    ]
    assert proposal.exploration_end is ExploreEnd.FINISHED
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
    assert result.status is ToolStatus.INVALID
    assert result.content.startswith("error: profile_column.column: column 'price'")
    assert fake.calls[1]["messages"][-1]["content"] == result.content
    assert proposal.rule_set.rules  # the run goes on


def test_max_steps_stops_the_exploration() -> None:
    proposal, fake = run([PROFILE_QTY], [PROFILE_QTY], VALID, max_steps=2)

    assert proposal.exploration_end is ExploreEnd.MAX_STEPS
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


def test_extra_tool_calls_in_one_turn_get_an_error() -> None:
    proposal, fake = run(
        [PROFILE_QTY, TEST_QTY, PROFILE_QTY], "Done.", VALID, max_calls_per_step=2
    )

    results = proposal.exploration[0].results
    assert [r.status for r in results] == [
        ToolStatus.OK,
        ToolStatus.OK,
        ToolStatus.SKIPPED,
    ]
    assert results[2].content.startswith(
        "error: limit of 2 tool calls per turn reached"
    )
    # Every call still gets an answer, in order.
    tool_messages = fake.calls[1]["messages"][-3:]
    assert [m["content"] for m in tool_messages] == [r.content for r in results]
    records = read_call_log(LOG_PATH)
    assert records[0].outcome is CallOutcome.INVALID


def test_context_budget_stops_the_exploration() -> None:
    # 2000 + 40 tokens used by the first call: over a budget of 2000.
    proposal, fake = run([PROFILE_QTY], VALID, max_context_tokens=2000)

    assert proposal.exploration_end is ExploreEnd.CONTEXT_BUDGET
    assert len(proposal.exploration) == 1
    assert len(fake.calls) == 2
    # The results of the last step still reach the answer phase.
    assert fake.calls[1]["messages"][-2]["role"] == "tool"


def test_tool_results_are_counted_before_the_next_call() -> None:
    # The first call used 2000 + 40 tokens, under the budget of 2100; with the
    # two tool results the next prompt is estimated at about 2180, over it.
    proposal, fake = run([PROFILE_QTY, TEST_QTY], VALID, max_context_tokens=2100)

    assert proposal.exploration_end is ExploreEnd.CONTEXT_BUDGET
    assert len(fake.calls) == 2  # no second explore call: straight to the answer
    assert fake.calls[1]["format"] == rule_set_schema()


def test_the_longest_results_are_dropped_to_leave_room_for_the_answer() -> None:
    # A wide row: sample_rows returns far more than the profile of one column.
    wide = pl.DataFrame({f"column_{i}": ["some text"] * 20 for i in range(30)})
    sample = ToolCall(name="sample_rows", arguments={"n": 20})
    profile = ToolCall(name="profile_column", arguments={"column": "column_0"})
    answer = '{"rules": [{"rule": "not_null", "column": "column_0"}]}'

    proposal, fake = run(
        [profile, sample],
        answer,
        df=wide,
        max_context_tokens=2000,
        max_answer_prompt_tokens=3000,
    )

    assert proposal.exploration_end is ExploreEnd.CONTEXT_BUDGET
    kept, dropped = proposal.exploration[0].results
    sent = [m["content"] for m in fake.calls[1]["messages"] if m["role"] == "tool"]
    assert sent == [kept.content, DROPPED_RESULT]
    # The log still says what the tool returned, and what the model was sent.
    explore_record, answer_record = read_call_log(LOG_PATH)
    assert explore_record.tool_results[1].content == dropped.content
    assert answer_record.messages == fake.calls[1]["messages"]


def test_results_that_fit_are_not_dropped() -> None:
    _, fake = run([PROFILE_QTY, TEST_QTY], VALID, max_context_tokens=2000)

    assert DROPPED_RESULT not in [m["content"] for m in fake.calls[1]["messages"]]


def response(prompt_tokens: int | None, output_tokens: int = 10) -> LlmResponse:
    return LlmResponse(
        model="m",
        content="",
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        latency_s=1.0,
    )


def test_estimate_scales_the_measured_tokens_per_character() -> None:
    sent = [{"role": "user", "content": "x" * 1000}]
    grown = [*sent, {"role": "tool", "tool_name": "t", "content": "y" * 1000}]
    ratio = message_chars(grown) / message_chars(sent)  # a little over 2

    estimate = estimate_next_prompt_tokens(response(300), sent, grown)

    assert estimate == round(300 * ratio)


def test_estimate_is_never_below_the_measured_tokens() -> None:
    sent = [{"role": "user", "content": "x" * 1000}]

    # Nothing added, but the answer itself took 50 tokens.
    assert estimate_next_prompt_tokens(response(300, 50), sent, sent) == 350


def test_estimate_without_token_counts_is_zero() -> None:
    sent = [{"role": "user", "content": "x"}]

    assert estimate_next_prompt_tokens(response(None), sent, sent) == 0


def test_finishing_wins_over_the_context_budget() -> None:
    proposal, _ = run("Done.", VALID, max_context_tokens=2000)

    assert proposal.exploration_end is ExploreEnd.FINISHED


def test_limits_from_settings() -> None:
    settings = Settings(
        max_tool_steps=4,
        max_tool_calls_per_step=3,
        num_ctx=8192,
        explore_context_pct=60,
    )

    assert ExploreLimits.from_settings(settings) == ExploreLimits(
        max_steps=4,
        max_calls_per_step=3,
        max_context_tokens=4915,
        max_answer_prompt_tokens=7424,
    )


@pytest.mark.parametrize("field", ["max_steps", "max_calls_per_step"])
def test_limits_must_be_positive(field: str) -> None:
    values = dict.fromkeys(ExploreLimits.model_fields, 1)

    with pytest.raises(ValidationError, match=field):
        ExploreLimits(**{**values, field: 0})


def test_tool_results_are_logged_with_the_call_that_asked_for_them() -> None:
    _, fake = run(
        [PROFILE_QTY, BAD_COLUMN, TEST_QTY], "Done.", VALID, max_calls_per_step=2
    )

    explore_1, explore_2, answer = read_call_log(LOG_PATH)

    results = explore_1.tool_results
    assert [r.call for r in results] == [PROFILE_QTY, BAD_COLUMN, TEST_QTY]
    assert [r.status for r in results] == [
        ToolStatus.OK,
        ToolStatus.INVALID,
        ToolStatus.SKIPPED,
    ]
    # Exactly what the model received in the next call, in the same order.
    sent = fake.calls[1]["messages"][-3:]
    assert [r.content for r in results] == [m["content"] for m in sent]
    # Calls that ran are timed; a skipped call never ran.
    assert results[0].latency_s >= 0
    assert results[1].latency_s >= 0
    assert results[2].latency_s is None
    # Calls with no tools have no results.
    assert explore_2.tool_results == []
    assert answer.tool_results == []
