"""The HTTP API: profile a dataset, suggest rules, check rules (D39).

Every request carries its own file: the server keeps nothing between two
requests. The endpoints are plain ``def`` functions, because the work under them
(Polars, the ``ollama`` client) is blocking: FastAPI runs them in a thread pool.
``/health`` is ``async`` instead: it needs no thread, so it answers even when slow
LLM calls hold every thread of the pool.

The app does not start if the call log cannot be written (D57).

Errors (D40): a body larger than ``DQ_MAX_UPLOAD_MB`` gets 413 (see ``upload_limit``),
and so does a Parquet file with more than ``DQ_MAX_CELLS`` cells (D58), a file that is
not ``.csv`` or ``.parquet`` 415, a file or rule set that cannot be read 422, and a
failure of Ollama 502, 503 or 504. Every error answer is ``{"detail": ...}``, the format
of FastAPI's own errors. In ``/check``, a failure of the explanations does not lose the
rule results: the report comes back with ``explanations: []`` and the reason in
``explanation_error``.

Run it with ``make api``, then open ``/docs`` for the generated documentation.
"""

import logging
import shutil
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
import polars as pl
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from dq_copilot.api.upload_limit import UploadLimitMiddleware
from dq_copilot.llm.call_log import CallLog
from dq_copilot.llm.client import LlmError, OllamaClient
from dq_copilot.llm.suggest import Mode, prompt_id, suggest_rules
from dq_copilot.logical_types import json_safe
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

DATASET_SUFFIXES = {".csv", ".parquet"}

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


def parquet_cells(path: Path) -> int:
    """Rows times columns of a Parquet file, from its metadata: no data is read."""
    table = pl.scan_parquet(path)
    rows = table.select(pl.len()).collect().item()
    return rows * len(table.collect_schema())


def read_upload(
    file: UploadFile, null_values: list[str] | None, max_cells: int
) -> pl.DataFrame:
    """Read an uploaded dataset through a temporary file, deleted at the end.

    The extension of the uploaded name must be ``.csv`` or ``.parquet`` (415 otherwise):
    ``read_dataset`` picks the reader from it, so the copy keeps it. A file that the
    reader cannot parse, or that has no rows and no columns, gets 422. A Parquet file
    with more than ``max_cells`` gets 413 before its data is read: it can be a few KB on
    disk and gigabytes in memory. A CSV file cannot, since every value takes room in it.
    Polars reads eagerly, so the data stays in memory after the file is gone.
    """
    name = file.filename or ""
    suffix = Path(name).suffix.lower()
    if suffix not in DATASET_SUFFIXES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"{name or 'the file'}: unsupported file type {suffix or '(none)'!r}, "
            "expected .csv or .parquet",
        )
    with tempfile.TemporaryDirectory(prefix="dq-upload-") as folder:
        path = Path(folder) / f"upload{suffix}"
        with path.open("wb") as copy:
            shutil.copyfileobj(file.file, copy)
        try:
            cells = parquet_cells(path) if suffix == ".parquet" else 0
            if cells > max_cells:
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"{name}: the table has {cells:,} cells, the limit is "
                    f"{max_cells:,}",
                )
            df = read_dataset(path, null_values)
        except (
            pl.exceptions.PolarsError,
            # Some corrupted Parquet files make the Rust code of Polars panic: it
            # is a BaseException, which `except Exception` would not catch.
            pl.exceptions.PanicException,
            OSError,
            ValueError,
        ) as error:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"{name}: cannot be read as {suffix[1:].upper()}: {error}",
            ) from error
    if df.width == 0:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"{name}: the file has no columns"
        )
    return df


def read_rules(file: UploadFile) -> RuleSet:
    """Validate an uploaded rule file; its errors answer like FastAPI's own 422.

    A byte order mark is accepted; another encoding, such as the UTF-16 that ``>``
    writes in Windows PowerShell, gets 422.
    """
    try:
        text = file.file.read().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"{file.filename or 'the rule file'}: not UTF-8 text",
        ) from error
    try:
        return RuleSet.model_validate_json(text)
    except ValidationError as error:
        raise RequestValidationError(
            [_located(e) for e in error.errors(include_url=False)]
        ) from error


def _located(error: Any) -> dict[str, Any]:
    """A Pydantic error placed in the ``rules`` part, with a readable context.

    The context of a validator error holds the exception itself, which JSON
    cannot encode (FastAPI would write ``{}``): keep its message instead. The
    input can be NaN or infinity, which JSON cannot encode either.
    """
    located = {
        **error,
        "loc": ("body", "rules", *error["loc"]),
        "input": json_safe(error["input"]),
    }
    if "ctx" in error:
        located["ctx"] = {key: str(value) for key, value in error["ctx"].items()}
    return located


def llm_status(error: LlmError) -> int:
    """503 if Ollama cannot be reached, 504 if it does not answer in time, else 502.

    502 (bad gateway) covers an error answer of Ollama, such as a model that is
    not installed, and an answer cut at the token limit.
    """
    cause = error.__cause__
    if isinstance(cause, httpx.TimeoutException):
        return status.HTTP_504_GATEWAY_TIMEOUT
    if isinstance(cause, ConnectionError | httpx.TransportError):
        return status.HTTP_503_SERVICE_UNAVAILABLE
    return status.HTTP_502_BAD_GATEWAY


def create_app(
    settings: Settings | None = None,
    make_client: Callable[[Settings], OllamaClient] = OllamaClient,
) -> FastAPI:
    """Build the app; tests pass their settings and a client with a fake Ollama."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            CallLog(settings.llm_log_path).check_writable()
        except OSError as error:
            raise RuntimeError(
                f"the LLM call log cannot be written: {error}. Check who owns the "
                "folder of DQ_LLM_LOG_PATH"
            ) from error
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="Data Quality Copilot",
        summary="Profile a dataset, let a local LLM suggest data quality rules, "
        "run them and explain the violations.",
        version="0.1.0",
    )
    app.add_middleware(
        UploadLimitMiddleware, max_bytes=int(settings.max_upload_mb * 1_000_000)
    )

    @app.exception_handler(LlmError)
    def llm_error(request: Request, error: LlmError) -> JSONResponse:
        logger.error("%s %s: %s", request.method, request.url.path, error)
        return JSONResponse(
            {"detail": f"LLM call failed: {error}"}, status_code=llm_status(error)
        )

    @app.get("/health")
    async def health() -> Health:
        """The API is running."""
        return Health()

    @app.post("/profile")
    def profile(file: DatasetFile, null_values: NullValues = None) -> DatasetProfile:
        """Profile an uploaded dataset: types, nulls, distinct values, ranges."""
        return profile_dataframe(read_upload(file, null_values, settings.max_cells))

    @app.post("/suggest-rules")
    def suggest(
        file: DatasetFile,
        null_values: NullValues = None,
        mode: Annotated[
            ApiMode,
            Form(
                description="tools: the model explores the data with tools first "
                "(the default: it finds more errors in the evaluation, D63); "
                "profile: the compact profile only, faster."
            ),
        ] = "tools",
    ) -> Suggestion:
        """Ask the LLM (``DQ_MODEL``) for rules on an uploaded dataset."""
        df = read_upload(file, null_values, settings.max_cells)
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
        rule_set = read_rules(rules)
        df = read_upload(file, null_values, settings.max_cells)
        report = build_report(file.filename or "", df, run_rules(df, rule_set))
        if explain:
            try:
                report = add_explanations(report, settings, make_client(settings))
            except LlmError as error:
                # The rule results do not depend on the LLM: keep them (D40).
                logger.error("no explanations: %s", error)
                report = report.model_copy(
                    update={"explanations": [], "explanation_error": str(error)}
                )
        return report

    return app
