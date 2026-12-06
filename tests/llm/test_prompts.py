"""Tests for the prompt loader and for the rule proposal prompt in ``prompts/``."""

import re
from pathlib import Path
from typing import get_args

import pytest

from dq_copilot.llm.explain import ExplanationSet
from dq_copilot.llm.prompts import PromptError, load_prompt
from dq_copilot.llm.tools import tool_definitions
from dq_copilot.logical_types import LogicalType
from dq_copilot.profiling.llm_view import LlmColumn, LlmProfile
from dq_copilot.rules.models import Rule, RuleSet

PROMPTS_DIR = Path(__file__).parents[2] / "prompts"
RULE_MODELS = get_args(get_args(Rule)[0])


def write_prompt(root: Path, system: str, user: str) -> Path:
    folder = root / "demo" / "v1"
    folder.mkdir(parents=True)
    (folder / "system.md").write_text(system)
    (folder / "user.md").write_text(user)
    return root


# Loader


def test_messages_fill_placeholders(tmp_path: Path) -> None:
    root = write_prompt(tmp_path, "Costs are in $$.", "Profile: $profile")

    prompt = load_prompt(root, "demo", "v1")

    assert prompt.id == "demo/v1"
    assert prompt.messages(profile='{"rows": 3}') == [
        {"role": "system", "content": "Costs are in $."},
        {"role": "user", "content": 'Profile: {"rows": 3}'},
    ]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({}, r"missing values \['profile'\]"),
        ({"profile": "{}", "extra": "x"}, r"unexpected values \['extra'\]"),
        ({"profil": "{}"}, r"missing values \['profile'\], unexpected .*'profil'"),
    ],
)
def test_messages_reject_missing_or_unexpected_values(
    tmp_path: Path, values: dict[str, str], message: str
) -> None:
    prompt = load_prompt(write_prompt(tmp_path, "Rules.", "$profile"), "demo", "v1")

    with pytest.raises(PromptError, match=message):
        prompt.messages(**values)


def test_lone_dollar_fails_at_load(tmp_path: Path) -> None:
    root = write_prompt(tmp_path, "Do not end a pattern with $.", "$profile")

    with pytest.raises(PromptError, match="invalid placeholder"):
        load_prompt(root, "demo", "v1")


def test_missing_file_fails_at_load(tmp_path: Path) -> None:
    root = write_prompt(tmp_path, "Rules.", "$profile")
    (root / "demo" / "v1" / "user.md").unlink()

    with pytest.raises(PromptError, match="prompt file not found"):
        load_prompt(root, "demo", "v1")

    with pytest.raises(PromptError, match="prompt file not found"):
        load_prompt(root, "demo", "v2")


@pytest.mark.parametrize(
    ("name", "version"),
    [("../demo", "v1"), ("Demo", "v1"), ("demo", "v0"), ("demo", "1"), ("demo", "")],
)
def test_invalid_name_or_version(tmp_path: Path, name: str, version: str) -> None:
    root = write_prompt(tmp_path, "Rules.", "$profile")

    with pytest.raises(PromptError, match="invalid prompt"):
        load_prompt(root, name, version)


# The rule proposal prompt


# Both rule prompts describe the same catalog and answer format, in every version.
RULE_PROMPTS = ["propose_rules", "propose_rules_agent"]
RULE_VERSIONS = ["v1", "v2"]


@pytest.fixture(
    params=[(name, version) for name in RULE_PROMPTS for version in RULE_VERSIONS]
)
def system_text(request: pytest.FixtureRequest) -> str:
    name, version = request.param
    return (PROMPTS_DIR / name / version / "system.md").read_text()


@pytest.mark.parametrize("version", RULE_VERSIONS)
def test_propose_rules_renders_with_a_profile(version: str) -> None:
    profile = LlmProfile(
        rows=2, columns=[LlmColumn(name="id", type="integer", null_pct=0, distinct=2)]
    )
    profile_json = profile.model_dump_json(exclude_none=True)

    prompt = load_prompt(PROMPTS_DIR, "propose_rules", version)
    system, user = prompt.messages(profile=profile_json)

    assert prompt.placeholders == {"profile"}
    assert system["role"] == "system"
    assert user["role"] == "user"
    assert user["content"].rstrip().endswith(profile_json)


def test_catalog_lists_every_rule_type_and_parameter(system_text: str) -> None:
    text = system_text

    for model in RULE_MODELS:
        (rule_type,) = get_args(model.model_fields["rule"].annotation)
        assert f"## {rule_type}\n" in text
        for field in model.model_fields:
            assert f"`{field}`" in text, f"{rule_type}: {field}"
    assert len(RULE_MODELS) == len(re.findall(r"^## ", text, flags=re.MULTILINE))


def test_catalog_lists_every_logical_type(system_text: str) -> None:
    text = system_text

    for logical_type in LogicalType:
        assert f"`{logical_type}`" in text


def test_answer_example_is_a_valid_rule_set(system_text: str) -> None:
    (example,) = re.findall(r"```json\n(.*?)```", system_text, flags=re.DOTALL)

    rule_set = RuleSet.model_validate_json(example)

    # The example shows every rule type once at least.
    assert {rule.rule for rule in rule_set.rules} == {
        get_args(model.model_fields["rule"].annotation)[0] for model in RULE_MODELS
    }


def test_propose_rules_v1_retry_message() -> None:
    prompt = load_prompt(PROMPTS_DIR, "propose_rules", "v1")

    message = prompt.retry_message(errors="- rules[0].range: min must not be ...")

    assert message["role"] == "user"
    assert "- rules[0].range: min must not be ..." in message["content"]
    with pytest.raises(PromptError, match="missing values"):
        prompt.retry_message()


@pytest.mark.parametrize("version", RULE_VERSIONS)
def test_propose_rules_agent_renders_with_tools_and_final_message(
    version: str,
) -> None:
    prompt = load_prompt(PROMPTS_DIR, "propose_rules_agent", version)

    system, user = prompt.messages(profile='{"rows": 2}', max_steps="6")

    assert prompt.placeholders == {"profile", "max_steps"}
    assert "at most 6 turns" in system["content"]
    for definition in tool_definitions():
        assert f"`{definition['function']['name']}`" in system["content"]
    assert user["content"].rstrip().endswith('{"rows": 2}')
    final = prompt.final_message()
    assert final["role"] == "user"
    assert "JSON" in final["content"]


def test_final_message_needs_a_final_file(tmp_path: Path) -> None:
    prompt = load_prompt(write_prompt(tmp_path, "Rules.", "$profile"), "demo", "v1")

    assert prompt.final is None
    with pytest.raises(PromptError, match="no final.md"):
        prompt.final_message()


def test_retry_message_needs_a_retry_file(tmp_path: Path) -> None:
    prompt = load_prompt(write_prompt(tmp_path, "Rules.", "$profile"), "demo", "v1")

    assert prompt.retry is None
    with pytest.raises(PromptError, match="no retry.md"):
        prompt.retry_message(errors="x")


def test_explain_violations_v1_example_and_rule_types() -> None:
    text = (PROMPTS_DIR / "explain_violations" / "v1" / "system.md").read_text()
    (example,) = re.findall(r"```json\n(.*?)```", text, flags=re.DOTALL)

    ExplanationSet.model_validate_json(example)
    for model in RULE_MODELS:
        (rule_type,) = get_args(model.model_fields["rule"].annotation)
        assert f"`{rule_type}`" in text
    prompt = load_prompt(PROMPTS_DIR, "explain_violations", "v1")
    assert prompt.placeholders == {"report"}
    assert prompt.retry is not None
