"""Tests for the JSONL call log."""

import json
from pathlib import Path

from dq_copilot.llm.call_log import CallLog, CallOutcome, LlmCallRecord, read_call_log


def record(attempt: int, outcome: CallOutcome) -> LlmCallRecord:
    return LlmCallRecord(
        run_id="abc",
        task="propose_rules",
        prompt_id="propose_rules/v1",
        model="qwen3.5:9b",
        options={"temperature": 0, "think": False},
        attempt=attempt,
        max_attempts=3,
        messages=[{"role": "user", "content": 'Profile: {"rows": 3}\nàé'}],
        response='{"rules": []}',
        latency_s=1.5,
        outcome=outcome,
    )


def test_one_line_per_record_in_a_new_folder(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "calls.jsonl"
    log = CallLog(path)

    log.write(record(1, CallOutcome.INVALID))
    log.write(record(2, CallOutcome.VALID))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["outcome"] == "invalid"
    assert json.loads(lines[1])["attempt"] == 2


def test_records_read_back_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    written = [record(1, CallOutcome.INVALID), record(2, CallOutcome.ERROR)]
    for r in written:
        CallLog(path).write(r)

    assert read_call_log(path) == written


def test_newlines_in_messages_stay_on_one_line(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"

    CallLog(path).write(record(1, CallOutcome.VALID))

    (line,) = path.read_text(encoding="utf-8").splitlines()
    assert "\\n" in line  # escaped by JSON, so one record is one line
