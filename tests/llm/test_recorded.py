"""Replay real LLM answers recorded with ``make record`` (no LLM calls).

Each recording holds the input of a task, the schema and the call log of a real
run. The task runs again with a fake Ollama that returns the recorded answers.
The test checks that:

- the messages, options and schema sent today are identical to the recorded
  ones, so a recorded answer is only used for the input that produced it
  (a change to a prompt version or a view fails here: record again, or create
  a new prompt version);
- validation gives the same outcome and errors as during the recording.

The agent recordings also replay the explore phase: the fake Ollama returns the
recorded tool calls, and ``ReplayTools`` returns what each tool returned during
the recording, so no dataset is needed (D31). The tool definitions sent today
must be the recorded ones, and the model must ask for the same tools with the
same arguments.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import ollama
import pytest

from dq_copilot.llm.agent import TOOL_ERROR_PREFIX, run_agent
from dq_copilot.llm.call_log import (
    CallLog,
    CallPhase,
    LlmCallRecord,
    ToolStatus,
    read_call_log,
)
from dq_copilot.llm.client import LlmError, OllamaClient
from dq_copilot.llm.explain import explain_violations, explanation_schema
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.llm.propose import propose_rules, rule_set_schema
from dq_copilot.llm.recording import TASKS, Recording, file_name, load_recording
from dq_copilot.llm.tools import ToolError, tool_definitions
from dq_copilot.settings import Settings

ROOT = Path(__file__).parents[2]
PROMPTS_DIR = ROOT / "prompts"
RECORDINGS = sorted((ROOT / "tests" / "fixtures" / "llm").glob("*.json"))


class ReplayOllama:
    """Stands in for ``ollama.Client``: returns the recorded answers in order."""

    def __init__(self, records: list[LlmCallRecord]) -> None:
        self.records = list(records)
        self.calls: list[dict] = []

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        record = self.records.pop(0)
        if record.response is None:
            # A call that failed without an answer (never recorded so far).
            raise ollama.ResponseError(record.errors[0])
        cut = record.outcome == "error"  # an error with text: cut by the limit
        message = ollama.Message(
            role="assistant", content=record.response, thinking=record.thinking
        )
        if record.tool_calls:
            message.tool_calls = [
                ollama.Message.ToolCall(
                    function=ollama.Message.ToolCall.Function(
                        name=call.name, arguments=call.arguments
                    )
                )
                for call in record.tool_calls
            ]
        return ollama.ChatResponse(
            model=record.model,
            done=True,
            done_reason="length" if cut else "stop",
            prompt_eval_count=record.prompt_tokens,
            eval_count=record.output_tokens,
            message=message,
        )


class ReplayTools:
    """Stands in for ``DatasetTools``: returns the recorded tool results in order.

    Only the calls that ran or were rejected reach the tools; the ones over the
    per-turn limit are skipped by the loop itself, so they are not replayed. A
    call that differs from the recorded one fails the test: its recorded result
    would belong to another call.
    """

    def __init__(self, records: list[LlmCallRecord]) -> None:
        self.results = [
            result
            for record in records
            for result in record.tool_results
            if result.status is not ToolStatus.SKIPPED
        ]

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        result = self.results.pop(0)
        assert (name, dict(arguments)) == (result.call.name, result.call.arguments)
        if result.status is ToolStatus.INVALID:
            raise ToolError(result.content.removeprefix(TOOL_ERROR_PREFIX))
        return result.content


def settings_of(recording: Recording) -> Settings:
    """The settings of the recorded run, from the options in its first call.

    The retries are those of the answer phase: in an agent run, ``max_attempts``
    of the explore calls is the step limit.
    """
    first = recording.records[0]
    options = first.options
    answers = [r for r in recording.records if r.phase is CallPhase.ANSWER]
    return Settings(
        model=recording.model,
        temperature=options["temperature"],
        seed=options["seed"],
        think=options["think"],
        num_ctx=options["num_ctx"],
        num_predict=options["num_predict"],
        max_attempts=(answers or recording.records)[0].max_attempts,
    )


def comparable(record: LlmCallRecord) -> dict:
    """A record without the fields that change at every run."""
    return record.model_dump(
        exclude={
            "timestamp": True,
            "run_id": True,
            "latency_s": True,
            "tool_results": {"__all__": {"latency_s"}},
        }
    )


def test_file_name_has_no_colon() -> None:
    name = file_name("propose_rules", "penguins", "qwen3.5:9b")

    assert name == "penguins__qwen3.5_9b__propose_rules.json"


def test_recordings_cover_every_task() -> None:
    tasks = {load_recording(path).task for path in RECORDINGS}

    assert tasks == set(TASKS)


def test_recordings_cover_the_tool_path() -> None:
    """At least one agent recording runs tools, or the explore loop is untested."""
    statuses = {
        result.status
        for path in RECORDINGS
        for record in load_recording(path).records
        for result in record.tool_results
    }

    assert ToolStatus.OK in statuses


def test_recordings_cover_json_mode_in_every_task() -> None:
    tasks = {
        recording.task
        for recording in map(load_recording, RECORDINGS)
        if recording.records[-1].options.get("json_mode")
    }

    assert tasks == set(TASKS)


@pytest.mark.parametrize("path", RECORDINGS, ids=[p.stem for p in RECORDINGS])
def test_replay(path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no .env, and the replay log stays here
    recording = load_recording(path)
    settings = settings_of(recording)
    fake = ReplayOllama(recording.records)
    client = OllamaClient(settings, client=fake)
    prompt_name, version = recording.records[0].prompt_id.split("/")
    prompt = load_prompt(PROMPTS_DIR, prompt_name, version)
    log = CallLog(tmp_path / "calls.jsonl")

    try:
        if recording.task == "propose_rules":
            assert recording.profile is not None
            assert rule_set_schema() == recording.schema_sent
            result = propose_rules(
                client, prompt, recording.profile, settings.max_attempts, log
            )
            kept = len(result.rule_set.rules)
        elif recording.task == "propose_rules_agent":
            assert recording.profile is not None
            assert recording.limits is not None
            assert rule_set_schema() == recording.schema_sent
            assert (
                tool_definitions() == recording.tools_sent
            ), "the tools changed: run make record, or add a prompt version"
            tools = ReplayTools(recording.records)
            result = run_agent(
                client,
                prompt,
                recording.profile,
                tools,
                recording.limits,
                settings.max_attempts,
                log,
            )
            kept = len(result.rule_set.rules)
            assert tools.results == [], "recorded tool results were not asked for"
        else:
            assert recording.report is not None
            assert explanation_schema() == recording.schema_sent
            result = explain_violations(
                client, prompt, recording.report, settings.max_attempts, log
            )
            kept = len(result.explanations)
    except LlmError:
        assert recording.records[-1].outcome == "error"
        kept = 0

    # Same requests as the recorded ones: the answers still fit their input.
    assert [call["messages"] for call in fake.calls] == [
        r.messages for r in recording.records
    ], "the prompt or the view changed: run make record, or add a prompt version"
    for call, record in zip(fake.calls, recording.records, strict=True):
        if record.phase is CallPhase.EXPLORE:
            assert call["format"] is None
            assert call["tools"] == recording.tools_sent
        else:
            json_mode = record.options.get("json_mode", False)
            assert call["format"] == ("json" if json_mode else recording.schema_sent)
            assert call["tools"] is None
    # Same validation outcome, attempt by attempt.
    assert [comparable(r) for r in read_call_log(log.path)] == [
        comparable(r) for r in recording.records
    ]
    if recording.records[-1].outcome == "valid":
        assert kept > 0
