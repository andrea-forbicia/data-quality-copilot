"""Tests for the report model, its Markdown view and the report command."""

import json
from datetime import datetime
from pathlib import Path

import ollama
import polars as pl
import pytest

from dq_copilot.llm.call_log import read_call_log
from dq_copilot.llm.client import OllamaClient
from dq_copilot.report import explained as explained_module
from dq_copilot.report.__main__ import main
from dq_copilot.report.report import RuleExplanation, build_report, to_markdown
from dq_copilot.rules.engine import run_rules
from dq_copilot.rules.models import RuleSet

DF = pl.DataFrame(
    {
        "invoice": ["536365", "C536379", "536366"],
        "qty": [6, -1, 2],
        # Row 1 breaks the rules, so its cells appear in the examples.
        "note": ["ok", "a|b\n" + "x" * 100, "ok"],
        "when": [datetime(2010, 12, 1, 8, 26)] * 3,
    }
)

RULES = RuleSet.model_validate(
    {
        "rules": [
            {"rule": "row_count", "min": 1},
            {"rule": "range", "column": "qty", "min": 1},
            {"rule": "regex", "column": "invoice", "pattern": "[0-9]{6}|X"},
            {"rule": "not_null", "column": "missing"},
        ]
    }
)


def make_report():
    return build_report("orders.csv", DF, run_rules(DF, RULES))


def test_summary_counts_outcomes() -> None:
    report = make_report()

    assert report.rows == 3
    assert report.columns == ["invoice", "qty", "note", "when"]
    assert report.summary.model_dump() == {
        "rules": 4,
        "passed": 1,
        "failed": 2,
        "errors": 1,
    }


def test_markdown_summary_and_rule_table() -> None:
    text = to_markdown(make_report())

    assert text.startswith("# Data quality report: orders.csv\n")
    assert "3 rows, 4 columns. 4 rules: 1 passed, 2 failed, 1 errors." in text
    assert "| 2 | range | qty | min=1 | **failed** | 1 (33.33%) | — |" in text
    assert "| 1 | row_count | — | min=1 | passed | — | 3 rows |" in text
    assert "column 'missing' not found" in text


def test_tiny_share_does_not_look_like_zero() -> None:
    df = pl.DataFrame({"qty": [-1] + [1] * 19_999})
    rules = RuleSet.model_validate(
        {"rules": [{"rule": "range", "column": "qty", "min": 0}]}
    )

    text = to_markdown(build_report("big.csv", df, run_rules(df, rules)))

    assert "| 1 (<0.01%) |" in text


def test_list_parameters_are_plain_text() -> None:
    df = pl.DataFrame({"sex": ["male"]})
    rules = RuleSet.model_validate(
        {
            "rules": [
                {
                    "rule": "allowed_values",
                    "column": "sex",
                    "values": ["female", "male"],
                }
            ]
        }
    )

    text = to_markdown(build_report("p.csv", df, run_rules(df, rules)))

    assert "| values=female, male |" in text


def test_markdown_escapes_cells() -> None:
    text = to_markdown(make_report())

    assert "pattern=[0-9]{6}\\|X" in text  # a pipe would split the cell
    # One line, truncated to 60 characters, pipe escaped after truncation.
    assert "| a\\|b " + "x" * 55 + "… |" in text
    assert "2010-12-01 08:26:00" in text


def test_markdown_lists_examples_of_failed_rules_only() -> None:
    text = to_markdown(make_report())

    assert "### 2. range on qty" in text
    assert "### 3. regex on invoice" in text
    assert "### 1." not in text and "### 4." not in text
    assert "| 1 | C536379 | -1 | a\\|b" in text


def test_report_is_json_serializable() -> None:
    data = json.loads(make_report().model_dump_json())

    assert data["results"][1]["examples"][0]["values"]["when"] == "2010-12-01T08:26:00"


def test_command_writes_markdown_and_json(tmp_path: Path) -> None:
    dataset = tmp_path / "penguins.csv"
    dataset.write_text("mass\n3750\nNA\n")
    rules = tmp_path / "rules.json"
    rules.write_text('{"rules": [{"rule": "not_null", "column": "mass"}]}')

    markdown = tmp_path / "report.md"
    main([str(dataset), str(rules), "--null-values", "NA", "--out", str(markdown)])
    assert "1 rules: 0 passed, 1 failed, 0 errors." in markdown.read_text()

    as_json = tmp_path / "report.json"
    main([str(dataset), str(rules), "--format", "json", "--out", str(as_json)])
    # Without --null-values, "NA" is a value and the rule passes.
    assert json.loads(as_json.read_text())["summary"]["passed"] == 1


def explained(rule_id: int, text: str = "Negative quantity.") -> RuleExplanation:
    return RuleExplanation(
        rule_id=rule_id,
        explanation=text,
        likely_cause="Probably a cancellation.",
        suggestion="Check cancellations with a separate rule.",
    )


def test_markdown_explanations_section() -> None:
    report = make_report().model_copy(
        update={"explanations": [explained(2, "Negative\n# quantity.")]}
    )

    text = to_markdown(report)

    assert "## Explanations" in text
    assert "check them before acting" in text
    assert "### 2. range on qty: 1 (33.33%) violating rows" in text
    # LLM text stays on one line: it cannot open a heading of its own.
    assert "- **What:** Negative # quantity." in text
    assert "- **Likely cause:** Probably a cancellation." in text
    assert "- **Suggestion:** Check cancellations with a separate rule." in text


def test_markdown_says_why_explanations_are_missing() -> None:
    report = make_report().model_copy(
        update={"explanations": [], "explanation_error": "Ollama\nis down"}
    )

    text = to_markdown(report)

    assert "## Explanations\n\n_Not available: Ollama is down_" in text


def test_markdown_without_explanations_has_no_section() -> None:
    assert "## Explanations" not in to_markdown(make_report())
    empty = make_report().model_copy(update={"explanations": []})
    assert "## Explanations" not in to_markdown(empty)


class FakeOllama:
    """Stands in for ``ollama.Client`` in the command: one answer or an error."""

    def __init__(self, answer: str | Exception) -> None:
        self.answer = answer

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        if isinstance(self.answer, Exception):
            raise self.answer
        return ollama.ChatResponse(
            model="qwen3.5:9b",
            done=True,
            done_reason="stop",
            message=ollama.Message(role="assistant", content=self.answer),
        )


@pytest.fixture
def explain_setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[list[str], Path]:
    """A failing rule file, settings pointing at the repo prompts and a temp log."""
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setenv("DQ_MODEL", "qwen4:35b-iq2s")
    monkeypatch.setenv("DQ_PROMPTS_DIR", str(Path(__file__).parents[2] / "prompts"))
    log_path = tmp_path / "calls.jsonl"
    monkeypatch.setenv("DQ_LLM_LOG_PATH", str(log_path))
    dataset = tmp_path / "penguins.csv"
    dataset.write_text("mass\n3750\nNA\n")
    rules = tmp_path / "rules.json"
    rules.write_text('{"rules": [{"rule": "not_null", "column": "mass"}]}')
    return [str(dataset), str(rules), "--null-values", "NA", "--explain"], log_path


def use_fake(monkeypatch: pytest.MonkeyPatch, answer: str | Exception) -> None:
    monkeypatch.setattr(
        explained_module,
        "OllamaClient",
        lambda settings: OllamaClient(settings, client=FakeOllama(answer)),
    )


def test_command_explains_failed_rules(
    monkeypatch: pytest.MonkeyPatch, explain_setup: tuple[list[str], Path]
) -> None:
    args, log_path = explain_setup
    reply = {"explanations": [explained(1).model_dump()]}
    use_fake(monkeypatch, json.dumps(reply))
    out = log_path.parent / "report.md"

    main([*args, "--out", str(out)])

    assert "### 1. not_null on mass: 1 (50.00%) violating rows" in out.read_text()
    (record,) = read_call_log(log_path)
    assert record.outcome == "valid"


def test_command_writes_the_report_when_the_llm_fails(
    monkeypatch: pytest.MonkeyPatch, explain_setup: tuple[list[str], Path]
) -> None:
    args, log_path = explain_setup
    use_fake(monkeypatch, ConnectionError("Failed to connect to Ollama"))
    out = log_path.parent / "report.json"

    with pytest.raises(SystemExit) as exit_info:
        main([*args, "--format", "json", "--out", str(out)])

    assert exit_info.value.code == 1
    data = json.loads(out.read_text())
    assert data["summary"]["failed"] == 1
    assert data["explanations"] == []
    assert "Failed to connect to Ollama" in data["explanation_error"]
    (record,) = read_call_log(log_path)
    assert record.outcome == "error"


def test_markdown_keeps_backslashes_and_one_line_titles() -> None:
    df = pl.DataFrame({"line\nbreak": ["x"]})
    rules = {
        "rules": [{"rule": "regex", "column": "line\nbreak", "pattern": r"a\|b\."}]
    }
    results = run_rules(df, RuleSet.model_validate(rules))

    text = to_markdown(build_report("d.csv", df, results))

    assert r"pattern=a\\\|b\\." in text
    assert "### 1. regex on line break\n" in text
