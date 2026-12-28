"""Ask the LLM, validate the answer, send the errors back: shared by every task.

A task (proposing rules, explaining violations) supplies the first messages, the
JSON schema of the answer and a ``check`` function. ``check`` turns the text of
an answer into the valid part and a list of errors. While there are errors and
attempts are left, the conversation continues with the model's answer and the
errors (the prompt's ``retry.md``). If no answer is free of errors, the best one
is kept, not the last: a retry can also make things worse (D55). Every call is
written to the call log; the attempts of one task share a ``run_id``.
"""

import json
import logging
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from dq_copilot.llm.call_log import CallLog, CallOutcome, LlmCallRecord
from dq_copilot.llm.client import LlmError, LlmResponse, Message, OllamaClient
from dq_copilot.llm.prompts import Prompt

logger = logging.getLogger(__name__)


class Attempt(BaseModel):
    """One call to the model and the validation errors of its answer."""

    model_config = ConfigDict(frozen=True)

    response: LlmResponse
    errors: list[str]


class Checked[T](BaseModel):
    """The valid items of one answer, and the errors of the others."""

    model_config = ConfigDict(frozen=True)

    value: list[T]
    errors: list[str]


class RetryResult[T](BaseModel):
    """The valid items of the best answer, with every attempt behind it."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    attempts: list[Attempt]
    value: list[T]
    # The errors of the answer that was kept; empty if it was all valid.
    errors: list[str]


def items_of(content: str, key: str) -> list[Any]:
    """The list under ``key`` in a JSON answer.

    Raises ``ValueError`` with a message for the model if the answer does not
    even have that shape.
    """
    try:
        items = json.loads(content)[key]
        if not isinstance(items, list):
            raise TypeError(f"{key} is not a list")
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(
            f"the answer is not a JSON object with a {key} list ({error})"
        ) from None
    return items


def describe_error(error: Mapping[str, Any], prefix: str) -> str:
    """One Pydantic validation error as a line the model can act on.

    ``rules[3].range: min must not be greater than max``
    """
    location = ".".join(str(part) for part in (prefix, *error["loc"]))
    message = error["msg"].removeprefix("Value error, ")
    return f"{location}: {message}"


def new_run_id() -> str:
    """A new identifier for the calls of one task."""
    return uuid.uuid4().hex


def ask_with_retries[T](
    client: OllamaClient,
    prompt: Prompt,
    messages: list[Message],
    schema: dict[str, Any],
    check: Callable[[str], Checked[T]],
    max_attempts: int,
    call_log: CallLog,
    run_id: str | None = None,
) -> RetryResult[T]:
    """Call the model until ``check`` finds no errors or attempts run out.

    ``run_id`` joins these calls to earlier ones of the same task (the explore
    phase); a new one is made if it is not given.

    Without an answer free of errors, the one with the most valid items is kept,
    the latest if several have as many: its items were written together, so they
    are consistent. A call that fails ends the attempts, because retrying would
    not change the outcome; it is still written to ``call_log``. ``LlmError`` is
    raised only if no earlier answer has a valid item to keep.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    run_id = run_id or new_run_id()
    attempts: list[Attempt] = []
    best: Checked[T] | None = None

    def record(
        outcome: CallOutcome,
        response: LlmResponse | None,
        errors: list[str],
        latency_s: float | None,
    ) -> LlmCallRecord:
        return LlmCallRecord(
            run_id=run_id,
            task=prompt.name,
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
            if best is None or not best.value:
                raise
            logger.error(
                "%s %s: attempt %d failed (%s), keeping %d valid items of an "
                "earlier answer",
                client.model,
                prompt.name,
                len(attempts) + 1,
                error,
                len(best.value),
            )
            break
        checked = check(response.content)
        outcome = CallOutcome.INVALID if checked.errors else CallOutcome.VALID
        call_log.write(record(outcome, response, checked.errors, response.latency_s))
        attempts.append(Attempt(response=response, errors=checked.errors))
        if not checked.errors:
            best = checked
            logger.info(
                "%s %s: valid answer at attempt %d",
                response.model,
                prompt.name,
                len(attempts),
            )
            break
        if best is None or len(checked.value) >= len(best.value):
            best = checked
        if len(attempts) == max_attempts:
            logger.error(
                "%s %s: no answer free of errors after %d attempts, keeping the "
                "%d valid items of the best one, which has %d errors: %s",
                response.model,
                prompt.name,
                len(attempts),
                len(best.value),
                len(best.errors),
                "; ".join(best.errors),
            )
            break
        logger.warning(
            "%s %s: attempt %d has %d errors, asking again",
            response.model,
            prompt.name,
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

    return RetryResult(
        run_id=run_id, attempts=attempts, value=best.value, errors=best.errors
    )
