"""The HTTP API: profile a dataset, suggest rules, check rules (D39).

Every request carries its own file: the server keeps nothing between two
requests. The endpoints are plain ``def`` functions, because the work under them
(Polars, the ``ollama`` client) is blocking: FastAPI runs them in a thread pool,
so a slow LLM call does not stop the server from answering ``/health``.

Run it with ``make api``, then open ``/docs`` for the generated documentation.
"""

import logging
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

import polars as pl
from fastapi import FastAPI, File, Form, UploadFile
from pydantic import BaseModel, ConfigDict

from dq_copilot.llm.call_log import CallLog
from dq_copilot.llm.client import OllamaClient
from dq_copilot.llm.suggest import Mode, prompt_id, suggest_rules
from dq_copilot.profiling.profile import (
    DatasetProfile,
    profile_dataframe,
    read_dataset,
)
from dq_copilot.report.explained import add_explanations
from dq_copilot.report.report import Report, build_report
from dq_copilot.rules.engine import run_rules
from dq_copilot.rules.models import RuleSet
from dq_copilot.settings import Settings

logger = logging.getLogger(__name__)

# The API names of the two ways of proposing rules (D35).
ApiMode = Literal["profile", "tools"]
MODE_TASKS: dict[ApiMode, Mode] = {
    "profile": "propose_rules",
    "tools": "propose_rules_agent",
}

DatasetFile = Annotated[UploadFile, File(description="A CSV or Parquet file.")]
NullValues = Annotated[
    list[str] | None,
    Form(description="CSV markers that mean missing, for example NA; repeatable."),
]


class Health(BaseModel):
    """The API is up. It says nothing about Ollama."""

    status: Literal["ok"] = "ok"


class Suggestion(BaseModel):
    """The rules the LLM proposed, with how they were obtained."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    mode: ApiMode
    model: str
    prompt_id: str
    rules: RuleSet
    # Errors of the rules dropped from the last answer; empty if all were valid.
    rejected: list[str]


def read_upload(file: UploadFile, null_values: list[str] | None) -> pl.DataFrame:
    """Read an uploaded dataset through a temporary file, deleted at the end.

    ``read_dataset`` picks the reader from the file extension, so the copy keeps
    the extension of the uploaded name. Polars reads eagerly, so the data stays
    in memory after the file is gone.
    """
    suffix = Path(file.filename or "").suffix.lower()
    with tempfile.TemporaryDirectory(prefix="dq-upload-") as folder:
        path = Path(folder) / f"upload{suffix}"
        with path.open("wb") as copy:
            shutil.copyfileobj(file.file, copy)
        return read_dataset(path, null_values)


def create_app(
    settings: Settings | None = None,
    make_client: Callable[[Settings], OllamaClient] = OllamaClient,
) -> FastAPI:
    """Build the app; tests pass their settings and a client with a fake Ollama."""
    settings = settings or Settings()
    app = FastAPI(
        title="Data Quality Copilot",
        summary="Profile a dataset, let a local LLM suggest data quality rules, "
        "run them and explain the violations.",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> Health:
        """The API is running."""
        return Health()

    @app.post("/profile")
    def profile(file: DatasetFile, null_values: NullValues = None) -> DatasetProfile:
        """Profile an uploaded dataset: types, nulls, distinct values, ranges."""
        return profile_dataframe(read_upload(file, null_values))

    @app.post("/suggest-rules")
    def suggest(
        file: DatasetFile,
        null_values: NullValues = None,
        mode: Annotated[
            ApiMode,
            Form(
                description="profile: the compact profile only (the default: as "
                "good and cheaper in the evaluation); tools: the model explores "
                "the data with tools first."
            ),
        ] = "profile",
    ) -> Suggestion:
        """Ask the LLM (``DQ_MODEL``) for rules on an uploaded dataset."""
        df = read_upload(file, null_values)
        task = MODE_TASKS[mode]
        proposal = suggest_rules(
            make_client(settings),
            settings,
            task,
            df,
            CallLog(settings.llm_log_path),
        )
        return Suggestion(
            dataset=file.filename or "",
            mode=mode,
            model=settings.model,
            prompt_id=prompt_id(settings, task),
            rules=proposal.rule_set,
            rejected=proposal.rejected,
        )

    @app.post("/check")
    def check(
        file: DatasetFile,
        rules: Annotated[
            UploadFile, File(description='A JSON rule file: {"rules": [...]}.')
        ],
        null_values: NullValues = None,
        explain: Annotated[
            bool, Form(description="Ask the LLM to explain every failed rule.")
        ] = False,
    ) -> Report:
        """Run a rule file on an uploaded dataset and return the report."""
        # The rules first: a broken rule file fails before the data is read.
        rule_set = RuleSet.model_validate_json(rules.file.read())
        df = read_upload(file, null_values)
        report = build_report(file.filename or "", df, run_rules(df, rule_set))
        if explain:
            report = add_explanations(report, settings, make_client(settings))
        return report

    return app
