"""Thin wrapper around the official ``ollama`` client.

It reads the model, URL, timeout and generation options from ``Settings``,
measures the latency and returns the fields the rest of the project needs (text,
token counts, latency) in one small model. A JSON schema passed as ``schema``
becomes Ollama structured output: the answer is constrained to that shape. Every
failure of the call, a truncated answer included, becomes an ``LlmError``, so
the callers handle one exception type.
"""

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import ollama
from pydantic import BaseModel, ConfigDict

from dq_copilot.settings import Settings

logger = logging.getLogger(__name__)

Message = dict[str, str]
JsonSchema = Mapping[str, Any]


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


class LlmResponse(BaseModel):
    """One answer of the model, with the numbers needed for logging."""

    model_config = ConfigDict(frozen=True)

    model: str
    content: str
    thinking: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float


class OllamaClient:
    """Send chat requests to one Ollama model."""

    def __init__(self, settings: Settings, client: ollama.Client | None = None) -> None:
        self.model = settings.model
        self.think = settings.think
        self.options = {
            "temperature": settings.temperature,
            "num_ctx": settings.num_ctx,
            "num_predict": settings.num_predict,
        }
        # Recorded with every call in the call log.
        self.generation_options: dict[str, float | int | bool] = {
            **self.options,
            "think": self.think,
        }
        # The client can be replaced in tests, so unit tests never call the LLM.
        self._client = client or ollama.Client(
            host=str(settings.ollama_url), timeout=settings.request_timeout_s
        )

    def chat(
        self, messages: Sequence[Message], schema: JsonSchema | None = None
    ) -> LlmResponse:
        """Send the conversation and return the model's answer.

        With ``schema``, Ollama only lets the model write JSON of that shape. The
        shape is not the meaning: the caller still validates the answer.
        """
        start = time.perf_counter()
        try:
            response = self._client.chat(
                model=self.model,
                messages=list(messages),
                format=dict(schema) if schema is not None else None,
                think=self.think,
                options=self.options,
            )
        except ollama.ResponseError as error:
            # For example 404 when the model has not been pulled.
            raise LlmError(
                f"{self.model}: {error}", latency_s=time.perf_counter() - start
            ) from error
        except (ConnectionError, httpx.HTTPError) as error:
            # Ollama not running, wrong URL, or no answer within the timeout.
            raise LlmError(
                f"{self.model}: {type(error).__name__}: {error}",
                latency_s=time.perf_counter() - start,
            ) from error
        latency = time.perf_counter() - start
        answer = LlmResponse(
            model=self.model,
            content=response.message.content or "",
            thinking=response.message.thinking,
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
