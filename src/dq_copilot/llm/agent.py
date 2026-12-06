"""Propose rules in two phases: explore the data with tools, then answer.

1. **Explore.** The model gets the dataset profile and the tool definitions
   (``llm/tools.py``), with no structured output. While it answers with tool
   calls, each call is validated and run, and its result goes back as a ``tool``
   message; an invalid call goes back as an error the model can correct. The
   phase ends when the model answers with text only, or after ``max_steps``
   calls.
2. **Answer.** The whole conversation, plus the prompt's ``final.md``, goes to
   the same path as ``propose_rules``: Ollama structured output with the
   ``RuleSet`` schema and no tools, rule-by-rule validation and retries.

The two phases are separate calls because a ``format`` grammar constrains the
whole answer and would leave no room for tool calls (see D28). Every call of
both phases goes to the call log under one ``run_id``.
"""

import logging

import polars as pl
from pydantic import BaseModel, ConfigDict

from dq_copilot.llm.call_log import CallLog, CallOutcome, CallPhase, LlmCallRecord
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
from dq_copilot.profiling.llm_view import to_llm_view
from dq_copilot.profiling.profile import profile_dataframe
from dq_copilot.rules.models import RuleSet

logger = logging.getLogger(__name__)

PROMPT_NAME = "propose_rules_agent"
TOOL_ERROR_PREFIX = "error: "


class ToolResult(BaseModel):
    """One tool call of the model and what it got back."""

    model_config = ConfigDict(frozen=True)

    call: ToolCall
    content: str
    error: bool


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
    # True if the model stopped calling tools; False if max_steps stopped it.
    finished: bool


class AgentProposal(Proposal):
    """A proposal made after exploring the data, with the explore steps."""

    exploration: list[ExploreStep]
    finished_exploring: bool


def run_tool(tools: DatasetTools, call: ToolCall) -> ToolResult:
    """Run one tool call; invalid calls become an error result for the model."""
    try:
        content = tools.call(call.name, call.arguments)
    except ToolError as error:
        return ToolResult(call=call, content=f"{TOOL_ERROR_PREFIX}{error}", error=True)
    return ToolResult(call=call, content=content, error=False)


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


def explore(
    client: OllamaClient,
    prompt: Prompt,
    messages: list[Message],
    tools: DatasetTools,
    max_steps: int,
    call_log: CallLog,
    run_id: str,
) -> Exploration:
    """Let the model call tools until it stops or ``max_steps`` calls are made.

    Raises ``LlmError`` if a call fails; the failed call is still logged.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    definitions = tool_definitions()
    steps: list[ExploreStep] = []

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
            phase=CallPhase.EXPLORE,
            model=client.model,
            options=client.generation_options,
            attempt=len(steps) + 1,
            max_attempts=max_steps,
            messages=messages,
            response=response.content if response else None,
            thinking=response.thinking if response else None,
            tool_calls=response.tool_calls if response else [],
            prompt_tokens=response.prompt_tokens if response else None,
            output_tokens=response.output_tokens if response else None,
            latency_s=latency_s,
            outcome=outcome,
            errors=errors,
        )

    while len(steps) < max_steps:
        try:
            response = client.chat(messages, tools=definitions)
        except LlmError as error:
            call_log.write(
                record(CallOutcome.ERROR, error.response, [str(error)], error.latency_s)
            )
            raise
        results = [run_tool(tools, call) for call in response.tool_calls]
        errors = [r.content.removeprefix(TOOL_ERROR_PREFIX) for r in results if r.error]
        outcome = CallOutcome.INVALID if errors else CallOutcome.VALID
        call_log.write(record(outcome, response, errors, response.latency_s))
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
            return Exploration(messages=messages, steps=steps, finished=True)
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
        max_steps,
    )
    return Exploration(messages=messages, steps=steps, finished=False)


def propose_rules_with_tools(
    client: OllamaClient,
    prompt: Prompt,
    df: pl.DataFrame,
    max_steps: int,
    max_attempts: int,
    call_log: CallLog,
) -> AgentProposal:
    """Explore ``df`` with tools, then ask for the rules as structured output.

    The model starts from the same compact profile as ``propose_rules``; the
    tools only add detail. Raises ``LlmError`` if a call fails.
    """
    run_id = new_run_id()
    profile = to_llm_view(profile_dataframe(df))
    messages = prompt.messages(profile=profile.to_json(), max_steps=str(max_steps))
    exploration = explore(
        client, prompt, messages, DatasetTools(df), max_steps, call_log, run_id
    )
    result = ask_with_retries(
        client,
        prompt,
        [*exploration.messages, prompt.final_message()],
        rule_set_schema(),
        lambda content: check_answer(content, df.columns),
        max_attempts,
        call_log,
        run_id=run_id,
    )
    return AgentProposal(
        run_id=run_id,
        prompt_id=prompt.id,
        attempts=result.attempts,
        rule_set=RuleSet(rules=result.value),
        exploration=exploration.steps,
        finished_exploring=exploration.finished,
    )
