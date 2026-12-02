"""Ask the LLM to propose data quality rules for a dataset profile.

The prompt explains the rule catalog; the JSON schema of ``RuleSet`` is sent as
Ollama structured output, so the model can only write JSON of that shape. The
schema cannot express every check (``min <= max``, a regex that compiles, a
column that exists), so every rule is also validated by the Pydantic models.

Rules are validated one by one: a bad rule does not discard the good ones. If
some are invalid, their errors go back to the model, which answers again with
the whole corrected list, up to ``max_attempts`` calls. After the last attempt
the valid rules of the last answer are kept and the rejected ones are reported.

Every call, failed ones included, is written to the call log; the attempts of
one proposal share a ``run_id``.
"""

import json
import logging
import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from dq_copilot.llm.call_log import CallLog, CallOutcome, LlmCallRecord
from dq_copilot.llm.client import LlmError, LlmResponse, Message, OllamaClient
from dq_copilot.llm.prompts import Prompt
from dq_copilot.profiling.llm_view import LlmProfile
from dq_copilot.rules.models import COLUMNS_CONTEXT, Rule, RuleSet

logger = logging.getLogger(__name__)

PROMPT_NAME = "propose_rules"
RULE_ADAPTER: TypeAdapter[Rule] = TypeAdapter(Rule)


class Attempt(BaseModel):
    """One call to the model and the validation errors of its answer."""

    model_config = ConfigDict(frozen=True)

    response: LlmResponse
    errors: list[str]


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


class CheckedAnswer(BaseModel):
    """The rules of one answer that are valid, and the errors of the others."""

    model_config = ConfigDict(frozen=True)

    rules: list[Rule]
    errors: list[str]


def rule_set_schema() -> dict[str, Any]:
    """JSON schema of a rule file, derived from the Pydantic models.

    Ollama keeps the order of the properties, so ``rule`` comes first in every
    rule type, as in the prompt (see ``BaseRule``).
    """
    return RuleSet.model_json_schema()


def _describe(error: dict[str, Any], index: int) -> str:
    """One validation error as a line the model can act on.

    ``rules[3].range: min must not be greater than max``
    """
    location = ".".join(str(part) for part in (f"rules[{index}]", *error["loc"]))
    message = error["msg"].removeprefix("Value error, ")
    return f"{location}: {message}"


def check_answer(content: str, columns: list[str]) -> CheckedAnswer:
    """Validate each rule of an answer on its own, with the dataset's columns."""
    try:
        items = json.loads(content)["rules"]
        if not isinstance(items, list):
            raise TypeError("rules is not a list")
    except (ValueError, KeyError, TypeError) as error:
        # Not even the shape is right: there is no rule to keep.
        return CheckedAnswer(
            rules=[],
            errors=[f"the answer is not a JSON object with a rules list ({error})"],
        )

    rules: list[Rule] = []
    errors: list[str] = []
    context = {COLUMNS_CONTEXT: columns}
    for index, item in enumerate(items):
        try:
            # Through JSON, as for a rule file: the same strict checks apply.
            rules.append(RULE_ADAPTER.validate_json(json.dumps(item), context=context))
        except ValidationError as error:
            errors.extend(_describe(e, index) for e in error.errors(include_url=False))
    return CheckedAnswer(rules=rules, errors=errors)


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
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    run_id = uuid.uuid4().hex
    columns = [column.name for column in profile.columns]
    messages: list[Message] = prompt.messages(profile=profile.to_json())
    schema = rule_set_schema()
    attempts: list[Attempt] = []

    def record(
        outcome: CallOutcome,
        response: LlmResponse | None,
        errors: list[str],
        latency_s: float | None,
    ) -> LlmCallRecord:
        return LlmCallRecord(
            run_id=run_id,
            task=PROMPT_NAME,
            prompt_id=prompt.id,
            model=client.model,
            options=client.generation_options,
            attempt=len(attempts) + 1,
            max_attempts=max_attempts,
            messages=messages,
            response=response.content if response else None,
            thinking=response.thinking if response else None,
            prompt_tokens=response.prompt_tokens if response else None,
            output_tokens=response.output_tokens if response else None,
            latency_s=latency_s,
            outcome=outcome,
            errors=errors,
        )

    while True:
        try:
            response = client.chat(messages, schema)
        except LlmError as error:
            call_log.write(
                record(CallOutcome.ERROR, error.response, [str(error)], error.latency_s)
            )
            raise
        checked = check_answer(response.content, columns)
        outcome = CallOutcome.INVALID if checked.errors else CallOutcome.VALID
        call_log.write(record(outcome, response, checked.errors, response.latency_s))
        attempts.append(Attempt(response=response, errors=checked.errors))
        if not checked.errors:
            logger.info(
                "%s proposed %d valid rules (attempt %d)",
                response.model,
                len(checked.rules),
                len(attempts),
            )
            break
        if len(attempts) == max_attempts:
            logger.error(
                "%s: %d validation errors after %d attempts, kept %d valid rules: %s",
                response.model,
                len(checked.errors),
                len(attempts),
                len(checked.rules),
                "; ".join(checked.errors),
            )
            break
        logger.warning(
            "%s: attempt %d has %d errors, asking again",
            response.model,
            len(attempts),
            len(checked.errors),
        )
        # Continue the conversation: the model sees its answer and the errors.
        errors = "\n".join(f"- {error}" for error in checked.errors)
        messages = [
            *messages,
            {"role": "assistant", "content": response.content},
            prompt.retry_message(errors=errors),
        ]

    return Proposal(
        run_id=run_id,
        prompt_id=prompt.id,
        attempts=attempts,
        rule_set=RuleSet(rules=checked.rules),
    )
