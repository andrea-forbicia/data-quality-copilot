"""Runtime settings, read from environment variables or a git-ignored ``.env``.

Every variable has the ``DQ_`` prefix, for example ``DQ_NUM_CTX=16384``. The
defaults below are listed in ``.env.example``. Values are validated when the
settings are loaded, so a wrong value fails at start-up, not in the middle of a run.
"""

from pathlib import Path
from typing import Self

from pydantic import AnyHttpUrl, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings of the LLM client and its prompts."""

    model_config = SettingsConfigDict(
        env_prefix="DQ_", env_file=".env", extra="ignore", frozen=True
    )

    ollama_url: AnyHttpUrl = Field(
        default=AnyHttpUrl("http://localhost:11434"),
        description="Base URL of the Ollama server.",
    )
    model: str = Field(
        default="",
        description="Ollama model name. No default: it is empty until the user "
        "chooses one, and only the calls to the LLM need it (D69).",
    )
    request_timeout_s: float = Field(
        default=300,
        gt=0,
        description="Seconds to wait for one response; the first call also loads "
        "the model into GPU memory.",
    )
    temperature: float = Field(
        default=0.3,
        ge=0,
        le=2,
        description="Sampling temperature: 0 always picks the most likely token; "
        "higher values sample more freely (D36).",
    )
    seed: int = Field(
        default=1,
        ge=0,
        description="Seed of the sampling: the same seed, prompt, model and "
        "hardware give the same answer. The evaluation repeats each run with "
        "the seeds that follow it (D36).",
    )
    think: bool = Field(
        default=False,
        description="Let reasoning models think before answering. llama3.1 does "
        "not support it.",
    )
    json_mode_models: list[str] = Field(
        default=["qwen4:35b-iq2s"],
        description="Models asked for plain JSON instead of the JSON schema of the "
        "answer, because Ollama sorts the properties of their schema (D61). "
        "Pydantic validates the answer of every model.",
    )
    num_ctx: int = Field(
        default=8192,
        ge=1024,
        description="Context window in tokens: prompt and answer together.",
    )
    num_predict: int = Field(
        default=4096,
        ge=1,
        description="Most tokens in one answer, thinking included; a longer "
        "answer is cut and reported as an error.",
    )
    max_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Most LLM calls for one task: the first answer plus the "
        "retries after an invalid one.",
    )
    max_tool_steps: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Most LLM calls in the explore phase, where the model may "
        "call tools before writing its rules; each call may ask for several tools.",
    )
    max_tool_calls_per_step: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Most tool calls run for one LLM call of the explore phase; "
        "the extra ones get an error and can be asked again in the next call.",
    )
    explore_context_pct: float = Field(
        default=60,
        gt=0,
        lt=100,
        description="The explore phase ends when the conversation uses this "
        "percentage of DQ_NUM_CTX, leaving room for the final answer.",
    )
    answer_reserve_tokens: int = Field(
        default=768,
        ge=1,
        description="Tokens of DQ_NUM_CTX kept free for the final answer after the "
        "explore phase: the longest results of the last turn are dropped if "
        "they do not leave this room (D56).",
    )
    max_upload_mb: float = Field(
        default=50,
        gt=0,
        description="Largest request body the API accepts, in MB (10^6 bytes): "
        "the uploaded dataset and rule file together (D40).",
    )
    max_cells: int = Field(
        default=50_000_000,
        ge=1,
        description="Most cells (rows times columns) of a Parquet file the API "
        "accepts: compression can hide a huge table in a small file (D58).",
    )
    llm_log_path: Path = Field(
        default=Path("logs/llm_calls.jsonl"),
        description="JSONL file where every LLM call is appended.",
    )
    prompts_dir: Path = Field(
        default=Path("prompts"),
        description="Folder with the versioned prompts, relative to the working "
        "directory unless absolute.",
    )
    rules_prompt_version: str = Field(
        default="v2",
        pattern=r"^v[1-9][0-9]*$",
        description="Version of the prompt that proposes rules, a folder under "
        "prompts/propose_rules/.",
    )
    agent_prompt_version: str = Field(
        default="v2",
        pattern=r"^v[1-9][0-9]*$",
        description="Version of the prompt that proposes rules after exploring "
        "the data with tools, a folder under prompts/propose_rules_agent/.",
    )
    explain_prompt_version: str = Field(
        default="v1",
        pattern=r"^v[1-9][0-9]*$",
        description="Version of the prompt that explains violations, a folder "
        "under prompts/explain_violations/.",
    )

    @model_validator(mode="after")
    def reserve_fits_in_the_context(self) -> Self:
        if self.answer_reserve_tokens >= self.num_ctx:
            raise ValueError("answer_reserve_tokens must be less than num_ctx")
        return self
