"""Ask the LLM to propose data quality rules for a dataset profile.

The prompt explains the rule catalog; the JSON schema of ``RuleSet`` is sent as
Ollama structured output, so the model can only write JSON of that shape. The
schema cannot express every check (``min <= max``, a regex that compiles), so the
answer is still validated by the Pydantic models.
"""

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict

from dq_copilot.llm.client import LlmResponse, OllamaClient
from dq_copilot.llm.prompts import Prompt
from dq_copilot.rules.models import RuleSet

logger = logging.getLogger(__name__)

PROMPT_NAME = "propose_rules"


class Proposal(BaseModel):
    """The rules proposed by the model, with the answer they come from."""

    model_config = ConfigDict(frozen=True)

    prompt_id: str
    response: LlmResponse
    rule_set: RuleSet


def rule_set_schema() -> dict[str, Any]:
    """JSON schema of a rule file, derived from the Pydantic models.

    Ollama keeps the order of the properties, so ``rule`` comes first in every
    rule type, as in the prompt (see ``BaseRule``).
    """
    return RuleSet.model_json_schema()


def propose_rules(client: OllamaClient, prompt: Prompt, profile_json: str) -> Proposal:
    """Send the profile to the model and parse its answer into rules.

    Raises ``LlmError`` if the call fails and ``pydantic.ValidationError`` if the
    answer is not a valid rule set.
    """
    response = client.chat(prompt.messages(profile=profile_json), rule_set_schema())
    rule_set = RuleSet.model_validate_json(response.content)
    logger.info("%s proposed %d rules", response.model, len(rule_set.rules))
    return Proposal(prompt_id=prompt.id, response=response, rule_set=rule_set)
