"""JSONL log of every LLM call: one JSON object per line, appended.

Each record is complete on its own: the exact messages sent, the generation
options, the answer, tokens, latency and the outcome of the validation. The
attempts of one task share a ``run_id``, so the chain "answer, errors, new
answer" can be rebuilt. A task that uses tools has two phases: the ``explore``
calls, where the model asks for tools (``tool_calls``), then the ``answer``
calls; ``attempt`` counts the calls within each phase. An explore record also
holds what each tool returned (``tool_results``), so one line has the whole
turn: what the model asked for and what it got back. The file is read back
with ``read_call_log``, or with any JSONL tool (``polars.read_ndjson``, ``jq``).
"""

import threading
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from dq_copilot.llm.client import Message, ToolCall


class CallOutcome(StrEnum):
    """What came of one call."""

    VALID = "valid"  # the answer passed validation
    INVALID = "invalid"  # the model answered, validation found errors
    ERROR = "error"  # no usable answer: LlmError


class CallPhase(StrEnum):
    """Which part of a task a call belongs to."""

    EXPLORE = "explore"  # the model may call tools to look at the data
    ANSWER = "answer"  # the model writes the structured answer


class ToolStatus(StrEnum):
    """What happened to one tool call of the model."""

    OK = "ok"  # it ran and returned a result
    INVALID = "invalid"  # unknown tool or invalid arguments: it did not run
    SKIPPED = "skipped"  # over the limit of tool calls per turn: it did not run


class ToolResult(BaseModel):
    """One tool call of the model and what it got back.

    ``content`` is exactly what the model received: the JSON result, or the
    error message. ``latency_s`` is the time to validate and run the call; it is
    None for a call that was skipped.
    """

    model_config = ConfigDict(frozen=True)

    call: ToolCall
    status: ToolStatus
    content: str
    latency_s: float | None = None

    @property
    def error(self) -> bool:
        """True if the call did not run."""
        return self.status is not ToolStatus.OK


class LlmCallRecord(BaseModel):
    """One line of the call log."""

    model_config = ConfigDict(frozen=True)

    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str
    task: str
    prompt_id: str
    phase: CallPhase = CallPhase.ANSWER
    model: str
    options: dict[str, float | int | bool]
    attempt: int
    max_attempts: int
    messages: list[Message]
    response: str | None = None
    thinking: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    outcome: CallOutcome
    errors: list[str] = Field(default_factory=list)


class CallLog:
    """Append records to a JSONL file, creating its folder if needed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        # One write per record, under a lock: lines from concurrent calls
        # (the API of phase 5) never interleave.
        self._lock = threading.Lock()

    def check_writable(self) -> None:
        """Raise ``OSError`` if the log cannot be written; create it if missing.

        For a server, at start-up: otherwise the first request would wait for the
        LLM and then fail to log its call.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.open("a", encoding="utf-8").close()

    def write(self, record: LlmCallRecord) -> None:
        line = record.model_dump_json() + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line)


def read_call_log(path: Path) -> list[LlmCallRecord]:
    """Read every record of a call log, in the order they were written."""
    with path.open(encoding="utf-8") as file:
        return [
            LlmCallRecord.model_validate_json(line) for line in file if line.strip()
        ]
