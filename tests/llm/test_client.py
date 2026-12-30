"""Tests for the Ollama client and the settings, with a fake Ollama (no real calls)."""

from pathlib import Path

import httpx
import ollama
import pytest
from pydantic import ValidationError

from dq_copilot.llm.client import LlmError, OllamaClient, ToolCall
from dq_copilot.settings import Settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Ignore any DQ_ variable set in the developer's shell or .env."""
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(f"DQ_{name.upper()}", raising=False)


class FakeOllama:
    """Stands in for ``ollama.Client``: records the request, returns or raises."""

    def __init__(
        self,
        result: ollama.ChatResponse | Exception,
        installed: list[str] | Exception | None = None,
    ) -> None:
        self.result = result
        self.installed = installed or []
        self.calls: list[dict] = []

    def list(self) -> ollama.ListResponse:
        if isinstance(self.installed, Exception):
            raise self.installed
        return ollama.ListResponse(
            models=[ollama.ListResponse.Model(model=name) for name in self.installed]
        )

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def answer(
    content: str, thinking: str | None = None, done_reason: str = "stop"
) -> ollama.ChatResponse:
    return ollama.ChatResponse(
        model="qwen3.5:9b",
        done=True,
        done_reason=done_reason,
        prompt_eval_count=12,
        eval_count=3,
        message=ollama.Message(role="assistant", content=content, thinking=thinking),
    )


def test_chat_returns_text_tokens_and_latency() -> None:
    fake = FakeOllama(answer('{"rules": []}', thinking="Let me look"))
    client = OllamaClient(Settings(model="gemma4:12b"), client=fake)

    response = client.chat([{"role": "user", "content": "hi"}])

    assert fake.calls == [
        {
            "model": "gemma4:12b",
            "messages": [{"role": "user", "content": "hi"}],
            "format": None,
            "tools": None,
            "think": False,
            "options": {
                "temperature": 0.3,
                "seed": 1,
                "num_ctx": 8192,
                "num_predict": 4096,
            },
        }
    ]
    assert response.model == "gemma4:12b"
    assert response.content == '{"rules": []}'
    assert response.thinking == "Let me look"
    assert (response.prompt_tokens, response.output_tokens) == (12, 3)
    assert response.latency_s >= 0
    assert response.tool_calls == []


def test_chat_sends_tools_and_returns_tool_calls() -> None:
    tool = {"type": "function", "function": {"name": "sample_rows"}}
    reply = answer("")
    reply.message.tool_calls = [
        ollama.Message.ToolCall(
            function=ollama.Message.ToolCall.Function(
                name="sample_rows", arguments={"n": 3}
            )
        )
    ]
    fake = FakeOllama(reply)

    response = OllamaClient(Settings(model="a:1b"), client=fake).chat([], tools=[tool])

    assert fake.calls[0]["tools"] == [tool]
    assert response.tool_calls == [ToolCall(name="sample_rows", arguments={"n": 3})]


def test_chat_sends_schema_and_generation_settings() -> None:
    fake = FakeOllama(answer('{"rules": []}'))
    settings = Settings(
        model="qwen3.5:9b",  # a model that gets the schema
        temperature=0.5,
        seed=7,
        think=True,
        num_ctx=4096,
        num_predict=100,
    )
    schema = {"type": "object", "properties": {"rules": {"type": "array"}}}

    OllamaClient(settings, client=fake).chat([], schema=schema)

    (call,) = fake.calls
    assert call["format"] == schema
    assert call["think"] is True
    assert call["options"] == {
        "temperature": 0.5,
        "seed": 7,
        "num_ctx": 4096,
        "num_predict": 100,
    }


@pytest.mark.parametrize(
    ("model", "expected"),
    [("qwen4:35b-iq2s", "json"), ("qwen3.5:9b", {"type": "object"})],
)
def test_json_mode_replaces_the_schema_only_for_the_listed_models(
    model: str, expected: object
) -> None:
    fake = FakeOllama(answer('{"rules": []}'))
    client = OllamaClient(Settings(model=model), client=fake)

    client.chat([], schema={"type": "object"})

    assert fake.calls[0]["format"] == expected
    # The call log says which kind of output was asked for.
    assert client.generation_options.get("json_mode", False) is (expected == "json")


def test_json_mode_leaves_a_call_without_schema_free() -> None:
    # The explore phase sends tools and no schema: a JSON answer is not wanted.
    fake = FakeOllama(answer("I have seen enough"))

    OllamaClient(Settings(model="qwen4:35b-iq2s"), client=fake).chat([], tools=[])

    assert fake.calls[0]["format"] is None


def test_truncated_answer_is_an_error() -> None:
    fake = FakeOllama(answer('{"rules": [{"rule": "uni', done_reason="length"))

    with pytest.raises(LlmError, match="answer cut after 3 tokens") as caught:
        OllamaClient(Settings(model="qwen4:35b-iq2s"), client=fake).chat([])

    # The partial answer travels with the error, for the call log.
    assert caught.value.response is not None
    assert caught.value.response.content == '{"rules": [{"rule": "uni'
    assert caught.value.latency_s is not None


@pytest.mark.parametrize(
    "error",
    [
        ollama.ResponseError("model 'nope' not found", status_code=404),
        ConnectionError("Failed to connect to Ollama"),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_failures_become_llm_error(error: Exception) -> None:
    client = OllamaClient(Settings(model="qwen4:35b-iq2s"), client=FakeOllama(error))

    with pytest.raises(LlmError, match="qwen4:35b-iq2s") as caught:
        client.chat([{"role": "user", "content": "hi"}])

    assert caught.value.response is None
    assert caught.value.latency_s is not None


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        (["llama3.1:8b", "gemma4:12b"], "installed models: gemma4:12b, llama3.1:8b"),
        ([], "Ollama has no models: install one with `ollama pull`"),
        (ConnectionError("gone"), "to an installed model"),
    ],
)
def test_a_missing_model_lists_the_installed_ones(
    installed: list[str] | Exception, expected: str
) -> None:
    error = ollama.ResponseError("model 'nope' not found", status_code=404)
    client = OllamaClient(Settings(model="nope"), client=FakeOllama(error, installed))

    with pytest.raises(LlmError) as caught:
        client.chat([])

    assert str(caught.value).startswith("nope: model not found in Ollama")
    assert expected in str(caught.value)


def test_without_a_model_ollama_is_not_called() -> None:
    fake = FakeOllama(answer("{}"), ["llama3.1:8b"])

    with pytest.raises(LlmError, match="no model chosen.*models: llama3.1:8b"):
        OllamaClient(Settings(), client=fake).chat([])

    assert fake.calls == []


def test_other_ollama_errors_keep_their_message() -> None:
    error = ollama.ResponseError("nope does not support tools", status_code=400)
    client = OllamaClient(Settings(model="nope"), client=FakeOllama(error, ["a:1b"]))

    with pytest.raises(LlmError, match="does not support tools") as caught:
        client.chat([])

    assert "installed" not in str(caught.value)


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here

    settings = Settings()

    assert str(settings.ollama_url) == "http://localhost:11434/"
    assert settings.model == ""  # chosen by the user (D69)
    assert settings.request_timeout_s == 300
    assert (settings.temperature, settings.seed, settings.think) == (0.3, 1, False)
    assert (settings.num_ctx, settings.num_predict) == (8192, 4096)
    assert settings.json_mode_models == ["qwen4:35b-iq2s"]
    assert settings.max_attempts == 3
    assert settings.llm_log_path == Path("logs/llm_calls.jsonl")
    assert settings.prompts_dir == Path("prompts")
    assert settings.rules_prompt_version == "v2"
    assert settings.agent_prompt_version == "v2"
    assert settings.explain_prompt_version == "v1"


def test_settings_from_environment_and_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("DQ_MODEL=llama3.1:8b\nDQ_REQUEST_TIMEOUT_S=60\n")
    monkeypatch.setenv("DQ_REQUEST_TIMEOUT_S", "30")  # environment wins over .env

    settings = Settings()

    assert settings.model == "llama3.1:8b"
    assert settings.request_timeout_s == 30


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DQ_OLLAMA_URL", "not a url"),
        ("DQ_REQUEST_TIMEOUT_S", "abc"),
        ("DQ_REQUEST_TIMEOUT_S", "0"),
        ("DQ_TEMPERATURE", "-1"),
        ("DQ_THINK", "maybe"),
        ("DQ_NUM_CTX", "512"),
        ("DQ_NUM_PREDICT", "0"),
        ("DQ_MAX_ATTEMPTS", "0"),
        ("DQ_RULES_PROMPT_VERSION", "1"),
        ("DQ_RULES_PROMPT_VERSION", "../v1"),
    ],
)
def test_invalid_settings_fail_at_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, value: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()


def test_json_mode_models_are_a_json_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DQ_JSON_MODE_MODELS", '["a:1b", "b:2b"]')

    assert Settings().json_mode_models == ["a:1b", "b:2b"]


def test_env_example_lists_every_setting() -> None:
    example = (Path(__file__).parents[2] / ".env.example").read_text()

    for name in Settings.model_fields:
        assert f"DQ_{name.upper()}=" in example


def test_load_sends_no_messages_and_the_same_options() -> None:
    fake = FakeOllama(answer(""))
    client = OllamaClient(Settings(model="qwen4:35b-iq2s"), client=fake)

    assert client.load() >= 0

    (call,) = fake.calls
    assert call["messages"] == []
    assert call["options"] == client.options


def test_load_failure_is_llm_error() -> None:
    error = ollama.ResponseError("model 'nope' not found", status_code=404)
    client = OllamaClient(Settings(model="qwen4:35b-iq2s"), client=FakeOllama(error))

    with pytest.raises(LlmError, match="not found"):
        client.load()


def test_the_answer_reserve_must_fit_in_the_context() -> None:
    with pytest.raises(ValidationError, match="less than num_ctx"):
        Settings(num_ctx=1024, answer_reserve_tokens=1024)
