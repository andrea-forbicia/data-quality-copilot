"""Propose rules in two phases: explore the data with tools, then answer.

1. **Explore.** The model gets the dataset profile and the tool definitions
   (``llm/tools.py``), with no structured output. While it answers with tool
   calls, each call is validated and run, and its result goes back as a ``tool``
   message; an invalid call goes back as an error the model can correct. The
   phase ends when the model answers with text only, or when a limit is reached
   (``ExploreLimits``): the number of calls, or the share of the context window
   the conversation uses. Only the first tool calls of one answer run; the extra
   ones get an error the model can act on in its next call. If the results of the
   last turn leave no room for the answer, the longest ones are dropped (D56).
2. **Answer.** The whole conversation, plus the prompt's ``final.md``, goes to
   the same path as ``propose_rules``: Ollama structured output with the
   ``RuleSet`` schema and no tools, rule-by-rule validation and retries.

The two phases are separate calls because a ``format`` grammar constrains the
whole answer and would leave no room for tool calls (see D28). Every call of
both phases goes to the call log under one ``run_id``.
"""

import json
import logging
import time
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Protocol, Self

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from dq_copilot.llm.call_log import (
    CallLog,
    CallOutcome,
    CallPhase,
    LlmCallRecord,
    ToolResult,
    ToolStatus,
)
from dq_copilot.llm.client import (
    LlmError,
    LlmResponse,
    Message,
    OllamaClient,
    ToolCall,
)
from dq_copilot.llm.prompts import Prompt
from dq_copilot.llm.propose import Proposal, check_answer, rule_set_schema
from dq_copilot.llm.retry import ask_with_retries, new_run_id
from dq_copilot.llm.tools import DatasetTools, ToolError, tool_definitions
from dq_copilot.profiling.llm_view import LlmProfile, to_llm_view
from dq_copilot.profiling.profile import profile_dataframe
from dq_copilot.rules.models import RuleSet
from dq_copilot.settings import Settings

logger = logging.getLogger(__name__)

PROMPT_NAME = "propose_rules_agent"
TOOL_ERROR_PREFIX = "error: "
DROPPED_RESULT = (
    f"{TOOL_ERROR_PREFIX}result dropped, it does not fit in the context; "
    "answer from what you have already seen"
)


class ToolRunner(Protocol):
    """Runs the tool calls of the model: ``DatasetTools``, or a replay in tests."""

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        """Return the result for the model; raise ``ToolError`` if invalid."""
        ...


class ExploreLimits(BaseModel):
    """The budget of the explore phase: the model decides, within these limits."""

    model_config = ConfigDict(frozen=True)

    max_steps: int = Field(ge=1)
    max_calls_per_step: int = Field(ge=1)
    # Measured on the prompt and answer tokens Ollama reports after each call.
    max_context_tokens: int = Field(ge=1)
    # Largest prompt of the answer call, so that the answer fits after it. None
    # (no limit) only in the recordings made before D56.
    max_answer_prompt_tokens: int | None = Field(default=None, ge=1)

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            max_steps=settings.max_tool_steps,
            max_calls_per_step=settings.max_tool_calls_per_step,
            max_context_tokens=int(
                settings.num_ctx * settings.explore_context_pct / 100
            ),
            max_answer_prompt_tokens=settings.num_ctx - settings.answer_reserve_tokens,
        )


class ExploreEnd(StrEnum):
    """Why the explore phase ended."""

    FINISHED = "finished"  # the model stopped calling tools
    MAX_STEPS = "max_steps"  # the number of calls ran out
    CONTEXT_BUDGET = "context_budget"  # the conversation grew too long


class ExploreStep(BaseModel):
    """One call of the explore phase and the tools it asked for."""

    model_config = ConfigDict(frozen=True)

    response: LlmResponse
    results: list[ToolResult]


class Exploration(BaseModel):
    """The conversation after the explore phase, and how it ended."""

    model_config = ConfigDict(frozen=True)

    messages: list[Message]
    steps: list[ExploreStep]
    end: ExploreEnd


class AgentProposal(Proposal):
    """A proposal made after exploring the data, with the explore steps."""

    exploration: list[ExploreStep]
    exploration_end: ExploreEnd


def run_tool(tools: ToolRunner, call: ToolCall) -> ToolResult:
    """Run one tool call; invalid calls become an error result for the model."""
    start = time.perf_counter()
    try:
        content = tools.call(call.name, call.arguments)
    except ToolError as error:
        return ToolResult(
            call=call,
            status=ToolStatus.INVALID,
            content=f"{TOOL_ERROR_PREFIX}{error}",
            latency_s=time.perf_counter() - start,
        )
    return ToolResult(
        call=call,
        status=ToolStatus.OK,
        content=content,
        latency_s=time.perf_counter() - start,
    )


def run_tools(
    tools: ToolRunner, calls: list[ToolCall], max_calls: int
) -> list[ToolResult]:
    """Run the first ``max_calls`` calls; the others get an error, not a result.

    Every call still gets one result, as the model expects, and the error says
    it can be asked again in the next call.
    """
    skipped = (
        f"{TOOL_ERROR_PREFIX}limit of {max_calls} tool calls per turn reached; "
        "call this tool again in your next turn if you still need it"
    )
    return [
        (
            run_tool(tools, call)
            if index < max_calls
            else ToolResult(call=call, status=ToolStatus.SKIPPED, content=skipped)
        )
        for index, call in enumerate(calls)
    ]


def _assistant_message(response: LlmResponse) -> Message:
    message: Message = {"role": "assistant", "content": response.content}
    if response.tool_calls:
        message["tool_calls"] = [
            {"function": {"name": call.name, "arguments": call.arguments}}
            for call in response.tool_calls
        ]
    return message


def _tool_message(result: ToolResult) -> Message:
    return {"role": "tool", "tool_name": result.call.name, "content": result.content}


def message_chars(messages: list[Message]) -> int:
    """Size of a conversation in characters, measured the same way every time."""
    return len(json.dumps(messages, ensure_ascii=False))


def estimate_next_prompt_tokens(
    response: LlmResponse, sent: list[Message], messages: list[Message]
) -> int:
    """Estimate the prompt tokens of the next call, before making it.

    ``response`` answered the conversation ``sent``; ``messages`` is that
    conversation plus the answer and the tool results. The tokens per character
    are measured on the last call (its ``prompt_tokens`` over the size of
    ``sent``), so the estimate follows the tokenizer of the model in use. The
    tool definitions and the chat template are counted in ``prompt_tokens`` but
    not in the characters, so the ratio comes out a little high: the estimate
    errs on the safe side. It is never below the tokens already measured.
    Without token counts there is nothing to measure, and the result is 0.
    """
    if response.prompt_tokens is None:
        return 0
    measured = response.prompt_tokens + (response.output_tokens or 0)
    tokens_per_char = response.prompt_tokens / max(message_chars(sent), 1)
    return max(measured, round(message_chars(messages) * tokens_per_char))


def drop_what_does_not_fit(
    response: LlmResponse,
    sent: list[Message],
    results: list[ToolResult],
    max_tokens: int | None,
) -> list[Message]:
    """The conversation after a last turn, with room left for the answer.

    While the estimated prompt is over ``max_tokens``, the longest result of the
    turn is replaced by a short note. Earlier turns are not touched: they fit in
    the context budget, or their turn would have been the last.
    """
    turn = [_tool_message(result) for result in results]
    messages = [*sent, _assistant_message(response), *turn]
    if max_tokens is None:
        return messages
    longest_first = sorted(
        range(len(turn)), key=lambda i: len(turn[i]["content"]), reverse=True
    )
    for index in longest_first:
        if estimate_next_prompt_tokens(response, sent, messages) <= max_tokens:
            break
        if len(turn[index]["content"]) <= len(DROPPED_RESULT):
            break  # the note would not be shorter
        logger.warning(
            "%s: the result of %s does not fit in the context, dropped",
            response.model,
            results[index].call.name,
        )
        turn[index] = {**turn[index], "content": DROPPED_RESULT}
        messages = [*sent, _assistant_message(response), *turn]
    return messages


def explore(
    client: OllamaClient,
    prompt: Prompt,
    messages: list[Message],
    tools: ToolRunner,
    limits: ExploreLimits,
    call_log: CallLog,
    run_id: str,
) -> Exploration:
    """Let the model call tools until it stops or a limit is reached.

    Before each call after the first, the size of the next prompt is estimated
    (``estimate_next_prompt_tokens``), tool results included; if it reaches the
    context budget, the phase ends without making the call. The budget stays
    below ``num_ctx`` to leave room for the final request and answer; one turn
    can still go far over it, so when a limit ends the phase the last results
    that do not fit are dropped (``drop_what_does_not_fit``). The log keeps them:
    the explore record has what the tools returned, the answer record what the
    model was sent. Raises ``LlmError`` if a call fails; the failed call is still
    logged.
    """
    definitions = tool_definitions()
    steps: list[ExploreStep] = []

    def record(
        outcome: CallOutcome,
        response: LlmResponse | None,
        errors: list[str],
        latency_s: float | None,
        results: list[ToolResult] | None = None,
    ) -> LlmCallRecord:
        return LlmCallRecord(
            run_id=run_id,
            task=prompt.name,
            prompt_id=prompt.id,
            phase=CallPhase.EXPLORE,
            model=client.model,
            options=client.generation_options,
            attempt=len(steps) + 1,
            max_attempts=limits.max_steps,
            messages=messages,
            response=response.content if response else None,
            thinking=response.thinking if response else None,
            tool_calls=response.tool_calls if response else [],
            tool_results=results or [],
            prompt_tokens=response.prompt_tokens if response else None,
            output_tokens=response.output_tokens if response else None,
            latency_s=latency_s,
            outcome=outcome,
            errors=errors,
        )

    while len(steps) < limits.max_steps:
        try:
            response = client.chat(messages, tools=definitions)
        except LlmError as error:
            call_log.write(
                record(CallOutcome.ERROR, error.response, [str(error)], error.latency_s)
            )
            raise
        sent = messages
        results = run_tools(tools, response.tool_calls, limits.max_calls_per_step)
        errors = [r.content.removeprefix(TOOL_ERROR_PREFIX) for r in results if r.error]
        outcome = CallOutcome.INVALID if errors else CallOutcome.VALID
        call_log.write(record(outcome, response, errors, response.latency_s, results))
        steps.append(ExploreStep(response=response, results=results))
        messages = [
            *messages,
            _assistant_message(response),
            *(_tool_message(result) for result in results),
        ]
        if not response.tool_calls:
            logger.info(
                "%s %s: explored the data in %d calls",
                client.model,
                prompt.name,
                len(steps),
            )
            return Exploration(messages=messages, steps=steps, end=ExploreEnd.FINISHED)
        estimate = estimate_next_prompt_tokens(response, sent, messages)
        if estimate >= limits.max_context_tokens:
            logger.warning(
                "%s %s: next call would use about %d context tokens, over the "
                "budget of %d: asking for the answer",
                client.model,
                prompt.name,
                estimate,
                limits.max_context_tokens,
            )
            return Exploration(
                messages=drop_what_does_not_fit(
                    response, sent, results, limits.max_answer_prompt_tokens
                ),
                steps=steps,
                end=ExploreEnd.CONTEXT_BUDGET,
            )
        logger.info(
            "%s %s: step %d called %s",
            client.model,
            prompt.name,
            len(steps),
            ", ".join(call.name for call in response.tool_calls),
        )

    logger.warning(
        "%s %s: still calling tools after %d calls, asking for the answer",
        client.model,
        prompt.name,
        limits.max_steps,
    )
    return Exploration(messages=messages, steps=steps, end=ExploreEnd.MAX_STEPS)


def propose_rules_with_tools(
    client: OllamaClient,
    prompt: Prompt,
    df: pl.DataFrame,
    limits: ExploreLimits,
    max_attempts: int,
    call_log: CallLog,
) -> AgentProposal:
    """Explore ``df`` with tools, then ask for the rules as structured output.

    The model starts from the same compact profile as ``propose_rules``; the
    tools only add detail. Building both from ``df`` keeps them describing the
    same data. Raises ``LlmError`` if a call fails.
    """
    profile = to_llm_view(profile_dataframe(df))
    return run_agent(
        client, prompt, profile, DatasetTools(df), limits, max_attempts, call_log
    )


def run_agent(
    client: OllamaClient,
    prompt: Prompt,
    profile: LlmProfile,
    tools: ToolRunner,
    limits: ExploreLimits,
    max_attempts: int,
    call_log: CallLog,
) -> AgentProposal:
    """The two phases, given the profile and the tools of one dataset.

    Callers use ``propose_rules_with_tools``; the replay tests call this with
    the recorded profile and tool results, since CI has no datasets (D31).
    """
    run_id = new_run_id()
    columns = [column.name for column in profile.columns]
    messages = prompt.messages(
        profile=profile.to_json(), max_steps=str(limits.max_steps)
    )
    exploration = explore(client, prompt, messages, tools, limits, call_log, run_id)
    result = ask_with_retries(
        client,
        prompt,
        [*exploration.messages, prompt.final_message()],
        rule_set_schema(),
        lambda content: check_answer(content, columns),
        max_attempts,
        call_log,
        run_id=run_id,
    )
    return AgentProposal(
        run_id=run_id,
        prompt_id=prompt.id,
        attempts=result.attempts,
        rule_set=RuleSet(rules=result.value),
        rejected=result.errors,
        exploration=exploration.steps,
        exploration_end=exploration.end,
    )
