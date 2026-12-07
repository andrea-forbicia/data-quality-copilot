"""Ask the LLM for rules on a dataset, with or without tools.

The two ways of proposing rules (D35): ``propose_rules`` sends the compact
profile only; ``propose_rules_agent`` lets the model explore the data with tools
first, then answer. The evaluation and the API both go through here, so they
use the same prompts and limits from the ``DQ_`` settings.
"""

from typing import Literal

import polars as pl

from dq_copilot.llm.agent import ExploreLimits, propose_rules_with_tools
from dq_copilot.llm.call_log import CallLog
from dq_copilot.llm.client import OllamaClient
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.llm.propose import Proposal, propose_rules
from dq_copilot.profiling.llm_view import to_llm_view
from dq_copilot.profiling.profile import profile_dataframe
from dq_copilot.settings import Settings

Mode = Literal["propose_rules", "propose_rules_agent"]
MODES: list[Mode] = ["propose_rules", "propose_rules_agent"]


def prompt_id(settings: Settings, mode: Mode) -> str:
    """``propose_rules/v2``: the prompt and version a mode uses."""
    version = (
        settings.agent_prompt_version
        if mode == "propose_rules_agent"
        else settings.rules_prompt_version
    )
    return f"{mode}/{version}"


def suggest_rules(
    client: OllamaClient,
    settings: Settings,
    mode: Mode,
    df: pl.DataFrame,
    call_log: CallLog,
) -> Proposal:
    """Propose rules for ``df``; raises ``LlmError`` if no valid answer comes."""
    if mode == "propose_rules_agent":
        prompt = load_prompt(settings.prompts_dir, mode, settings.agent_prompt_version)
        limits = ExploreLimits.from_settings(settings)
        return propose_rules_with_tools(
            client, prompt, df, limits, settings.max_attempts, call_log
        )
    prompt = load_prompt(settings.prompts_dir, mode, settings.rules_prompt_version)
    profile = to_llm_view(profile_dataframe(df))
    return propose_rules(client, prompt, profile, settings.max_attempts, call_log)
