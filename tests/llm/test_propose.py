"""Tests for the rule proposal call, with a fake Ollama (no real calls)."""

from pathlib import Path

import ollama
import pytest
from pydantic import ValidationError

from dq_copilot.llm.client import OllamaClient
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.llm.propose import propose_rules, rule_set_schema
from dq_copilot.rules.models import NotNullRule, RangeRule
from dq_copilot.settings import Settings

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
PROFILE = '{"rows":3,"columns":[{"name":"age","type":"integer","null_pct":0.0}]}'


class FakeOllama:
    """Stands in for ``ollama.Client``: records the request, returns one answer."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict] = []

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        self.calls.append(kwargs)
        return ollama.ChatResponse(
            model="qwen3.5:9b",
            done=True,
            done_reason="stop",
            prompt_eval_count=2000,
            eval_count=40,
            message=ollama.Message(role="assistant", content=self.content),
        )


def propose(content: str) -> tuple:
    fake = FakeOllama(content)
    client = OllamaClient(Settings(), client=fake)
    prompt = load_prompt(PROMPTS_DIR, "propose_rules", "v1")
    return propose_rules(client, prompt, PROFILE), fake


def test_rule_comes_first_in_every_rule_type() -> None:
    # Ollama's grammar keeps this order; with "column" first the models could
    # only start a rule as row_count, and proposed nothing else.
    definitions = rule_set_schema()["$defs"]

    rule_types = [d for d in definitions.values() if "rule" in d.get("properties", {})]

    assert len(rule_types) == 7
    for definition in rule_types:
        assert next(iter(definition["properties"])) == "rule"


def test_propose_rules_sends_prompt_and_schema() -> None:
    proposal, fake = propose(
        '{"rules": [{"rule": "not_null", "column": "age"},'
        ' {"rule": "range", "column": "age", "min": 0, "max": 120}]}'
    )

    (call,) = fake.calls
    assert call["format"] == rule_set_schema()
    assert [m["role"] for m in call["messages"]] == ["system", "user"]
    assert PROFILE in call["messages"][1]["content"]
    assert proposal.prompt_id == "propose_rules/v1"
    assert proposal.response.output_tokens == 40
    assert proposal.rule_set.rules == (
        [
            NotNullRule(rule="not_null", column="age"),
            RangeRule(rule="range", column="age", min=0, max=120),
        ]
    )


@pytest.mark.parametrize(
    "content",
    [
        "",  # empty answer
        '{"rules": [{"rule": "range", "column": "age", "min": 9, "max": 1}]}',
        '{"rules": [{"rule": "regex", "column": "id", "pattern": "(?=x)"}]}',
    ],
)
def test_invalid_answer_raises_validation_error(content: str) -> None:
    # The schema fixes the shape, not the meaning: Pydantic is still the judge.
    with pytest.raises(ValidationError):
        propose(content)
