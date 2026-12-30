"""Thin wrapper around the official ``ollama`` client.

It reads the model, URL, timeout and generation options from ``Settings``,
measures the latency and returns the fields the rest of the project needs (text,
token counts, latency) in one small model. A JSON schema passed as ``schema``
becomes Ollama structured output: the answer is constrained to that shape. For
the models in ``json_mode_models`` it is constrained only to be JSON (D61). Tool
definitions passed as ``tools`` let the model ask for tool calls, returned in
``LlmResponse.tool_calls``; running them is the caller's job. Every
failure of the call, a truncated answer included, becomes an ``LlmError``, so
the callers handle one exception type.
"""

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import httpx
import ollama
from pydantic import BaseModel, ConfigDict

from dq_copilot.settings import Settings

logger = logging.getLogger(__name__)

# A chat message: role and content, plus ``tool_calls`` for an assistant message
# that asked for tools and ``tool_name`` for a tool result.
Message = dict[str, Any]
JsonSchema = Mapping[str, Any]
ToolDefinition = Mapping[str, Any]


class LlmError(Exception):
    """The LLM could not be reached, refused the request, or cut its answer.

    ``latency_s`` is the time until the failure. ``response`` is set when the
    model did answer but the answer is unusable (cut by the token limit), so
    the call log can keep the partial text.
    """

    def __init__(
        self,
        message: str,
        latency_s: float | None = None,
        response: "LlmResponse | None" = None,
    ) -> None:
        super().__init__(message)
        self.latency_s = latency_s
        self.response = response


class ToolCall(BaseModel):
    """A tool the model asked to run, with its arguments (not yet validated)."""

    model_config = ConfigDict(frozen=True)

    name: str
    arguments: dict[str, Any]


class LlmResponse(BaseModel):
    """One answer of the model, with the numbers needed for logging."""

    model_config = ConfigDict(frozen=True)

    model: str
    content: str
    thinking: str | None = None
    tool_calls: list[ToolCall] = []
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float


class OllamaClient:
    """Send chat requests to one Ollama model."""

    def __init__(self, settings: Settings, client: ollama.Client | None = None) -> None:
        self.model = settings.model
        self.think = settings.think
        self.json_mode = settings.model in settings.json_mode_models
        self.options = {
            "temperature": settings.temperature,
            "seed": settings.seed,
            "num_ctx": settings.num_ctx,
            "num_predict": settings.num_predict,
        }
        # Recorded with every call in the call log.
        self.generation_options: dict[str, float | int | bool] = {
            **self.options,
            "think": self.think,
        }
        # Only when on: a record without it used the schema, as every older one.
        if self.json_mode:
            self.generation_options["json_mode"] = True
        # The client can be replaced in tests, so unit tests never call the LLM.
        self._client = client or ollama.Client(
            host=str(settings.ollama_url), timeout=settings.request_timeout_s
        )

    def _request(self, **kwargs: Any) -> tuple[ollama.ChatResponse, float]:
        """One request to Ollama, with its latency; failures become ``LlmError``."""
        if not self.model:
            raise LlmError(f"no model chosen; {self._how_to_choose()}")
        start = time.perf_counter()
        try:
            response = self._client.chat(model=self.model, **kwargs)
        except ollama.ResponseError as error:
            latency = time.perf_counter() - start
            # 404 means that Ollama does not have the model.
            reason = str(error)
            if error.status_code == 404:
                reason = f"model not found in Ollama; {self._how_to_choose()}"
            raise LlmError(f"{self.model}: {reason}", latency_s=latency) from error
        except (ConnectionError, httpx.HTTPError) as error:
            # Ollama not running, wrong URL, or no answer within the timeout.
            raise LlmError(
                f"{self.model}: {type(error).__name__}: {error}",
                latency_s=time.perf_counter() - start,
            ) from error
        return response, time.perf_counter() - start

    def _how_to_choose(self) -> str:
        """Say how to choose a model, and which ones are installed (D67)."""
        try:
            models = self._client.list().models
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError):
            # The list only helps the reader: without it the error is still clear.
            return "set DQ_MODEL, for example in .env, to an installed model"
        names = sorted(model.model for model in models if model.model)
        if not names:
            return (
                "Ollama has no models: install one with `ollama pull`, then set "
                "DQ_MODEL, for example in .env, to its name"
            )
        return (
            "set DQ_MODEL, for example in .env, to one of the installed models: "
            f"{', '.join(names)}"
        )

    def load(self) -> float:
        """Load the model into memory without generating; return the seconds taken.

        Ollama loads a model on a chat request with no messages. The options are
        the same as for ``chat``: a different context size would load the model
        again on the first real call. The evaluation calls this before timing a
        model, so the latency of its first run does not include the load (D35).
        """
        _, latency = self._request(messages=[], options=self.options)
        return latency

    def chat(
        self,
        messages: Sequence[Message],
        schema: JsonSchema | None = None,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> LlmResponse:
        """Send the conversation and return the model's answer.

        With ``schema``, Ollama only lets the model write JSON of that shape, or
        any JSON for a model in JSON mode: there only the prompt describes the
        shape. The caller always validates the answer. With
        ``tools``, the model may answer with tool calls instead of text.
        """
        answer_format: dict[str, Any] | Literal["json"] | None = None
        if schema is not None:
            answer_format = "json" if self.json_mode else dict(schema)
        response, latency = self._request(
            messages=list(messages),
            format=answer_format,
            tools=[dict(tool) for tool in tools] if tools is not None else None,
            think=self.think,
            options=self.options,
        )
        answer = LlmResponse(
            model=self.model,
            content=response.message.content or "",
            thinking=response.message.thinking,
            tool_calls=[
                ToolCall(
                    name=call.function.name, arguments=dict(call.function.arguments)
                )
                for call in response.message.tool_calls or []
            ],
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            latency_s=latency,
        )
        if response.done_reason == "length":
            # Cut at num_predict tokens or at the end of the context: the text is
            # incomplete (half a JSON object), so it is an error, not an answer.
            raise LlmError(
                f"{self.model}: answer cut after {response.eval_count} tokens; "
                "raise DQ_NUM_PREDICT or DQ_NUM_CTX",
                latency_s=latency,
                response=answer,
            )

        logger.info(
            "%s: answered in %.1fs (%s tokens in, %s out)",
            self.model,
            latency,
            answer.prompt_tokens,
            answer.output_tokens,
        )
        return answer
