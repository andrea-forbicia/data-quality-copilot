"""Record real LLM answers once, so unit tests can replay them with no LLM.

A recording is one task (proposing rules, proposing rules after exploring the
data with tools, or explaining violations) for one dataset and one model. It
keeps the input of the task (the compact profile, or the report), the JSON
schema sent as structured output, and the call log records of every attempt,
with the exact messages sent and the answers received. For the agent it also
keeps the tool definitions and the limits of the explore phase; what each tool
returned is already in the records (``tool_results``), so the replay needs no
dataset (D31).

The replay tests (``tests/llm/test_recorded.py``) run the task again with a fake
Ollama that returns the recorded answers, and check that the messages built
today are identical to the recorded ones. A change to a prompt version, to the
views or to the schema makes them fail: record again, or create a new prompt
version (D21).

Usage: ``python -m dq_copilot.llm.recording [--out DIR] [--models M ...]
[--tasks T ...]``. It
needs the datasets (``make data``) and Ollama with the models pulled, and makes
real calls with the ``DQ_`` settings.
"""

import argparse
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict

from dq_copilot.llm import explain, propose
from dq_copilot.llm.agent import ExploreLimits, propose_rules_with_tools
from dq_copilot.llm.call_log import CallLog, LlmCallRecord, read_call_log
from dq_copilot.llm.client import LlmError, OllamaClient
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.llm.tools import ToolDefinition, tool_definitions
from dq_copilot.profiling.llm_view import LlmProfile, to_llm_view
from dq_copilot.profiling.profile import profile_dataframe, read_dataset
from dq_copilot.report.report import Report, build_report
from dq_copilot.rules.engine import run_rules
from dq_copilot.rules.models import load_rules
from dq_copilot.settings import Settings

logger = logging.getLogger(__name__)

DEFAULT_OUT = Path("tests/fixtures/llm")
DEFAULT_MODELS = ["qwen3.5:9b", "gemma4:12b", "llama3.1:8b", "qwen4:35b-iq2s"]

Task = Literal["propose_rules", "propose_rules_agent", "explain_violations"]
TASKS: list[Task] = ["propose_rules", "propose_rules_agent", "explain_violations"]


@dataclass(frozen=True)
class RecordedDataset:
    """A public dataset to record on, with the hand-written rules to explain."""

    name: str
    path: Path
    null_values: list[str] | None
    rules: Path


DATASETS = [
    RecordedDataset(
        "penguins",
        Path("data/raw/penguins/penguins.csv"),
        ["NA"],
        Path("examples/rules/penguins.json"),
    ),
    RecordedDataset(
        "online_retail",
        Path("data/raw/online_retail/Online Retail.parquet"),
        None,
        Path("examples/rules/online_retail.json"),
    ),
]


class Recording(BaseModel):
    """One task run on one dataset with one model, ready to be replayed."""

    model_config = ConfigDict(frozen=True)

    task: Task
    dataset: str
    model: str
    # The input of the task: the profile for proposals, the report for
    # explanations.
    profile: LlmProfile | None = None
    report: Report | None = None
    # The schema of the answer; a model in JSON mode did not receive it (D61).
    schema_sent: dict[str, Any]
    # Agent only: the tools offered in the explore phase, and its limits.
    tools_sent: list[ToolDefinition] | None = None
    limits: ExploreLimits | None = None
    records: list[LlmCallRecord]


def file_name(task: Task, dataset: str, model: str) -> str:
    """``penguins__qwen3.5_9b__propose_rules.json``; no ``:`` in file names."""
    return f"{dataset}__{model.replace(':', '_')}__{task}.json"


def load_recording(path: Path) -> Recording:
    """Read one recording file."""
    return Recording.model_validate_json(path.read_text(encoding="utf-8"))


def _record_task(
    task: Task,
    dataset: RecordedDataset,
    settings: Settings,
    df: pl.DataFrame,
    profile: LlmProfile | None,
    report: Report | None,
    out: Path,
) -> None:
    client = OllamaClient(settings)
    agent = task == "propose_rules_agent"
    limits = ExploreLimits.from_settings(settings) if agent else None
    if task == "explain_violations":
        version, schema = settings.explain_prompt_version, explain.explanation_schema()
    elif task == "propose_rules":
        version, schema = settings.rules_prompt_version, propose.rule_set_schema()
    else:
        version, schema = settings.agent_prompt_version, propose.rule_set_schema()
    prompt = load_prompt(settings.prompts_dir, task, version)
    with tempfile.TemporaryDirectory() as folder:
        log_path = Path(folder) / "calls.jsonl"
        call_log = CallLog(log_path)
        try:
            if limits is not None:
                propose_rules_with_tools(
                    client, prompt, df, limits, settings.max_attempts, call_log
                )
            elif profile is not None:
                propose.propose_rules(
                    client, prompt, profile, settings.max_attempts, call_log
                )
            elif report is not None:
                explain.explain_violations(
                    client, prompt, report, settings.max_attempts, call_log
                )
        except LlmError as error:
            # The failed call is in the log: a real answer worth replaying.
            logger.warning("%s %s: %s", settings.model, task, error)
        records = read_call_log(log_path) if log_path.exists() else []
    if not records:
        logger.warning(
            "%s %s %s: no call, nothing recorded", dataset.name, task, settings.model
        )
        return
    recording = Recording(
        task=task,
        dataset=dataset.name,
        model=settings.model,
        profile=profile,
        report=report,
        schema_sent=schema,
        tools_sent=tool_definitions() if limits is not None else None,
        limits=limits,
        records=records,
    )
    path = out / file_name(task, dataset.name, settings.model)
    path.write_text(recording.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info("%s: %d calls recorded", path, len(records))


def record(models: list[str], tasks: list[Task], out: Path) -> None:
    """Record ``tasks`` on every dataset with every model."""
    out.mkdir(parents=True, exist_ok=True)
    base = Settings()
    for dataset in DATASETS:
        df = read_dataset(dataset.path, dataset.null_values)
        profile = to_llm_view(profile_dataframe(df))
        report = build_report(
            dataset.path.name, df, run_rules(df, load_rules(dataset.rules))
        )
        for model in models:
            settings = base.model_copy(update={"model": model})
            for task in tasks:
                _record_task(
                    task,
                    dataset,
                    settings,
                    df,
                    profile if task != "explain_violations" else None,
                    report if task == "explain_violations" else None,
                    out,
                )


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    record(args.models, args.tasks, args.out)


if __name__ == "__main__":
    main()
