"""Tests for the choice of prompt by mode; the proposal itself is tested elsewhere."""

from dq_copilot.llm.suggest import prompt_id
from dq_copilot.settings import Settings


def test_each_mode_uses_its_own_prompt_version() -> None:
    settings = Settings(
        rules_prompt_version="v3", agent_prompt_version="v7", _env_file=None
    )

    assert prompt_id(settings, "propose_rules") == "propose_rules/v3"
    assert prompt_id(settings, "propose_rules_agent") == "propose_rules_agent/v7"
