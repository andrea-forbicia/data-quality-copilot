"""Ask the LLM to propose data quality rules for a dataset profile.

The prompt explains the rule catalog; the JSON schema of ``RuleSet`` is sent as
Ollama structured output, so the model can only write JSON of that shape. The
schema cannot express every check (``min <= max``, a regex that compiles, a
column that exists), so every rule is also validated by the Pydantic models.

Rules are validated one by one: a bad rule does not discard the good ones. If
some are invalid, their errors go back to the model, which answers again with
the whole corrected list, up to ``max_attempts`` calls (``ask_with_retries``).
After the last attempt the valid rules of the last answer are kept and the
rejected ones are reported. Every call is written to the call log.
"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from dq_copilot.llm.call_log import CallLog
from dq_copilot.llm.client import OllamaClient
from dq_copilot.llm.prompts import Prompt
from dq_copilot.llm.retry import (
    Attempt,
    Checked,
    ask_with_retries,
    describe_error,
    items_of,
)
from dq_copilot.profiling.llm_view import LlmProfile
from dq_copilot.rules.models import COLUMNS_CONTEXT, Rule, RuleSet

PROMPT_NAME = "propose_rules"
RULE_ADAPTER: TypeAdapter[Rule] = TypeAdapter(Rule)


class Proposal(BaseModel):
    """The valid rules proposed by the model, with every attempt behind them."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    prompt_id: str
    attempts: list[Attempt]
    rule_set: RuleSet

    @property
    def rejected(self) -> list[str]:
        """Errors of the rules dropped from the last answer; empty if all valid."""
        return self.attempts[-1].errors


def rule_set_schema() -> dict[str, Any]:
    """JSON schema of a rule file, derived from the Pydantic models.

    Ollama keeps the order of the properties, so ``rule`` comes first in every
    rule type, as in the prompt (see ``BaseRule``).
    """
    return RuleSet.model_json_schema()


def check_answer(content: str, columns: list[str]) -> Checked[list[Rule]]:
    """Validate each rule of an answer on its own, with the dataset's columns."""
    try:
        items = items_of(content, "rules")
    except ValueError as error:
        # Not even the shape is right: there is no rule to keep.
        return Checked(value=[], errors=[str(error)])

    rules: list[Rule] = []
    errors: list[str] = []
    context = {COLUMNS_CONTEXT: columns}
    for index, item in enumerate(items):
        try:
            # Through JSON, as for a rule file: the same strict checks apply.
            rules.append(RULE_ADAPTER.validate_json(json.dumps(item), context=context))
        except ValidationError as error:
            errors.extend(
                describe_error(e, f"rules[{index}]")
                for e in error.errors(include_url=False)
            )
    return Checked(value=rules, errors=errors)


def propose_rules(
    client: OllamaClient,
    prompt: Prompt,
    profile: LlmProfile,
    max_attempts: int,
    call_log: CallLog,
) -> Proposal:
    """Ask the model for rules, sending validation errors back up to the limit.

    Raises ``LlmError`` if a call fails: retrying would not change the outcome.
    The failed call is still written to ``call_log``.
    """
    columns = [column.name for column in profile.columns]
    result = ask_with_retries(
        client,
        prompt,
        prompt.messages(profile=profile.to_json()),
        rule_set_schema(),
        lambda content: check_answer(content, columns),
        max_attempts,
        call_log,
    )
    return Proposal(
        run_id=result.run_id,
        prompt_id=prompt.id,
        attempts=result.attempts,
        rule_set=RuleSet(rules=result.value),
    )
