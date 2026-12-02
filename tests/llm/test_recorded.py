"""Replay real LLM answers recorded with ``make record`` (no LLM calls).

Each recording holds the input of a task, the schema and the call log of a real
run. The task runs again with a fake Ollama that returns the recorded answers.
The test checks that:

- the messages, options and schema sent today are identical to the recorded
  ones, so a recorded answer is only used for the input that produced it
  (a change to a prompt version or a view fails here: record again, or create
  a new prompt version);
- validation gives the same outcome and errors as during the recording.
"""

from pathlib import Path

import ollama
import pytest

from dq_copilot.llm.call_log import CallLog, LlmCallRecord, read_call_log
from dq_copilot.llm.client import LlmError, OllamaClient
from dq_copilot.llm.explain import explain_violations, explanation_schema
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.llm.propose import propose_rules, rule_set_schema
from dq_copilot.llm.recording import Recording, file_name, load_recording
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
        return ollama.ChatResponse(
            model=record.model,
            done=True,
            done_reason="length" if cut else "stop",
            prompt_eval_count=record.prompt_tokens,
            eval_count=record.output_tokens,
            message=ollama.Message(
                role="assistant", content=record.response, thinking=record.thinking
            ),
        )


def settings_of(recording: Recording) -> Settings:
    """The settings of the recorded run, from the options in its first call."""
    first = recording.records[0]
    options = first.options
    return Settings(
        model=recording.model,
        temperature=options["temperature"],
        think=options["think"],
        num_ctx=options["num_ctx"],
        num_predict=options["num_predict"],
        max_attempts=first.max_attempts,
    )


def comparable(record: LlmCallRecord) -> dict:
    """A record without the fields that change at every run."""
    return record.model_dump(exclude={"timestamp", "run_id", "latency_s"})


def test_file_name_has_no_colon() -> None:
    name = file_name("propose_rules", "penguins", "qwen3.5:9b")

    assert name == "penguins__qwen3.5_9b__propose_rules.json"


def test_recordings_cover_both_tasks() -> None:
    tasks = {load_recording(path).task for path in RECORDINGS}

    assert tasks == {"propose_rules", "explain_violations"}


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
    assert all(call["format"] == recording.schema_sent for call in fake.calls)
    # Same validation outcome, attempt by attempt.
    assert [comparable(r) for r in read_call_log(log.path)] == [
        comparable(r) for r in recording.records
    ]
    if recording.records[-1].outcome == "valid":
        assert kept > 0
