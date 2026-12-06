"""First phase of the evaluation: ask every model for rules on every dataset.

The evaluation runs in two phases (D35). This one makes the real LLM calls and
saves what came back; ``score`` computes the metrics from the saved files with
no LLM call, so a metric can be fixed or changed without asking the models
again.

The grid is every dataset with injected errors (``make inject``), every model,
and two modes: ``propose_rules`` (the compact profile only) and
``propose_rules_agent`` (explore the data with tools, then answer). The model
always sees the corrupted dataset, as it would see dirty data in real use.

The runs go model by model. Before the first run of a model, the model is loaded
into memory with no generation, so the latency of that run does not include the
load (D35).

Output, in ``--out`` (a new folder):

- ``manifest.json``: when, the grid, the datasets and the ``DQ_`` settings;
- ``calls/<dataset>__<model>__<mode>.jsonl``: the call log of each run;
- ``runs.jsonl``: one line per run, written as soon as the run ends, with the
  valid rules or the error.

Usage: ``python -m dq_copilot.evaluation.generate --out DIR [--models M ...]
[--modes M ...] [--datasets D ...]``. It needs ``make inject`` and Ollama with
the models pulled.
"""

import argparse
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from dq_copilot.evaluation.inject import (
    DEFAULT_CONFIG,
    DEFAULT_OUT,
    ERRORS_FILE,
    config_sha256,
    load_config,
)
from dq_copilot.llm.agent import ExploreLimits, propose_rules_with_tools
from dq_copilot.llm.call_log import CallLog
from dq_copilot.llm.client import LlmError, OllamaClient
from dq_copilot.llm.prompts import load_prompt
from dq_copilot.llm.propose import Proposal, propose_rules
from dq_copilot.profiling.llm_view import to_llm_view
from dq_copilot.profiling.profile import profile_dataframe
from dq_copilot.rules.models import RuleSet
from dq_copilot.settings import Settings

logger = logging.getLogger(__name__)

DEFAULT_MODELS = ["qwen3.5:9b", "gemma4:12b", "llama3.1:8b"]
MANIFEST_FILE = "manifest.json"
RUNS_FILE = "runs.jsonl"
CALLS_DIR = "calls"

Mode = Literal["propose_rules", "propose_rules_agent"]
MODES: list[Mode] = ["propose_rules", "propose_rules_agent"]


class EvalDataset(BaseModel):
    """A dataset of the evaluation: the corrupted data, its errors, its source."""

    model_config = ConfigDict(frozen=True)

    name: str
    data: Path
    errors: Path
    source: Path
    null_values: list[str] | None = None


def eval_datasets(config_path: Path, data_dir: Path) -> list[EvalDataset]:
    """The datasets of the injection config, where ``make inject`` wrote them."""
    return [
        EvalDataset(
            name=d.name,
            data=data_dir / d.name / f"{d.name}.parquet",
            errors=data_dir / d.name / ERRORS_FILE,
            source=d.source,
            null_values=d.null_values,
        )
        for d in load_config(config_path).datasets
    ]


class Manifest(BaseModel):
    """What was run, with which settings: enough to tell two runs apart."""

    model_config = ConfigDict(frozen=True)

    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    models: list[str]
    modes: list[Mode]
    datasets: list[EvalDataset]
    injection_config_sha256: str | None = None
    # The DQ_ settings; ``model`` is replaced by each model of the grid.
    settings: dict[str, Any]


class GeneratedRun(BaseModel):
    """One dataset, one model, one mode: the rules that came back, or the error."""

    model_config = ConfigDict(frozen=True)

    dataset: str
    model: str
    mode: Mode
    prompt_id: str
    # The call log of the run, relative to the output folder.
    calls: str
    # None when the run failed (``error``): no valid answer to keep.
    rule_set: RuleSet | None = None
    # Errors of the rules dropped from the last answer.
    rejected: list[str] = Field(default_factory=list)
    error: str | None = None


def run_name(dataset: str, model: str, mode: Mode) -> str:
    """``penguins__qwen3.5_9b__propose_rules``; no ``:`` in file names."""
    return f"{dataset}__{model.replace(':', '_')}__{mode}"


def _propose(
    client: OllamaClient,
    settings: Settings,
    mode: Mode,
    df: pl.DataFrame,
    call_log: CallLog,
) -> Proposal:
    if mode == "propose_rules_agent":
        prompt = load_prompt(settings.prompts_dir, mode, settings.agent_prompt_version)
        limits = ExploreLimits.from_settings(settings)
        return propose_rules_with_tools(
            client, prompt, df, limits, settings.max_attempts, call_log
        )
    prompt = load_prompt(settings.prompts_dir, mode, settings.rules_prompt_version)
    profile = to_llm_view(profile_dataframe(df))
    return propose_rules(client, prompt, profile, settings.max_attempts, call_log)


def _prompt_id(settings: Settings, mode: Mode) -> str:
    version = (
        settings.agent_prompt_version
        if mode == "propose_rules_agent"
        else settings.rules_prompt_version
    )
    return f"{mode}/{version}"


def generate(
    datasets: list[EvalDataset],
    models: list[str],
    modes: list[Mode],
    settings: Settings,
    out: Path,
    make_client: Callable[[Settings], OllamaClient] = OllamaClient,
    injection_config_sha256: str | None = None,
) -> list[GeneratedRun]:
    """Run the grid, model by model, and save every run in ``out``.

    ``out`` must not hold runs already, so two evaluations never mix. A run that
    fails (``LlmError``) is saved with its error and the grid goes on; a model
    that cannot be loaded is skipped, with a warning.
    """
    if (out / RUNS_FILE).exists():
        raise FileExistsError(f"{out / RUNS_FILE} exists: choose a new --out")
    (out / CALLS_DIR).mkdir(parents=True, exist_ok=True)
    manifest = Manifest(
        models=models,
        modes=modes,
        datasets=datasets,
        injection_config_sha256=injection_config_sha256,
        settings=settings.model_dump(mode="json"),
    )
    (out / MANIFEST_FILE).write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    frames = {d.name: pl.read_parquet(d.data) for d in datasets}

    runs: list[GeneratedRun] = []
    for model in models:
        model_settings = settings.model_copy(update={"model": model})
        client = make_client(model_settings)
        try:
            logger.info("%s: loaded in %.1fs", model, client.load())
        except LlmError as error:
            logger.warning("%s: cannot be loaded, skipped: %s", model, error)
            continue
        for dataset in datasets:
            for mode in modes:
                calls = f"{CALLS_DIR}/{run_name(dataset.name, model, mode)}.jsonl"
                call_log = CallLog(out / calls)
                prompt_id = _prompt_id(model_settings, mode)
                try:
                    proposal = _propose(
                        client, model_settings, mode, frames[dataset.name], call_log
                    )
                    run = GeneratedRun(
                        dataset=dataset.name,
                        model=model,
                        mode=mode,
                        prompt_id=prompt_id,
                        calls=calls,
                        rule_set=proposal.rule_set,
                        rejected=proposal.rejected,
                    )
                except LlmError as error:
                    logger.warning("%s %s %s: %s", dataset.name, model, mode, error)
                    run = GeneratedRun(
                        dataset=dataset.name,
                        model=model,
                        mode=mode,
                        prompt_id=prompt_id,
                        calls=calls,
                        error=str(error),
                    )
                with (out / RUNS_FILE).open("a", encoding="utf-8") as file:
                    file.write(run.model_dump_json() + "\n")
                logger.info(
                    "%s %s %s: %s",
                    dataset.name,
                    model,
                    mode,
                    f"{len(run.rule_set.rules)} rules" if run.rule_set else "failed",
                )
                runs.append(run)
    return runs


def read_runs(out: Path) -> list[GeneratedRun]:
    """Read the runs saved by ``generate``."""
    with (out / RUNS_FILE).open(encoding="utf-8") as file:
        return [GeneratedRun.model_validate_json(line) for line in file if line.strip()]


def read_manifest(out: Path) -> Manifest:
    """Read the manifest saved by ``generate``."""
    return Manifest.model_validate_json((out / MANIFEST_FILE).read_text("utf-8"))


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--datasets", nargs="+", help="default: all of them")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    datasets = eval_datasets(args.config, args.data)
    if args.datasets:
        unknown = set(args.datasets) - {d.name for d in datasets}
        if unknown:
            parser.error(f"unknown datasets: {', '.join(sorted(unknown))}")
        datasets = [d for d in datasets if d.name in args.datasets]
    runs = generate(
        datasets,
        args.models,
        args.modes,
        Settings(),
        args.out,
        injection_config_sha256=config_sha256(args.config),
    )
    failed = sum(run.error is not None for run in runs)
    logger.info("%d runs saved in %s, %d failed", len(runs), args.out, failed)


if __name__ == "__main__":
    main()
