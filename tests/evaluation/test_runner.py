"""Tests for the two phases of the evaluation, with a fake Ollama and tiny data."""

import json
from pathlib import Path

import httpx
import ollama
import polars as pl
import pytest

from dq_copilot.datasets import sha256_of
from dq_copilot.evaluation.generate import (
    EvalDataset,
    eval_datasets,
    generate,
    read_manifest,
    read_runs,
)
from dq_copilot.evaluation.inject import ERRORS_SCHEMA
from dq_copilot.evaluation.metrics import FalseAlarms, Recall
from dq_copilot.evaluation.score import (
    SCORES_FILE,
    SUMMARY_FILE,
    RunScore,
    models_table,
    repetitions_table,
    score,
    summary_table,
)
from dq_copilot.llm.client import OllamaClient
from dq_copilot.settings import Settings

PROMPTS = Path(__file__).parents[2] / "prompts"
CONFIG = Path(__file__).parents[2] / "eval" / "injection.toml"

RULES = {
    "rules": [
        {"rule": "range", "column": "age", "min": 0, "max": 120},
        {"rule": "not_null", "column": "country"},
    ]
}


class FakeOllama:
    """Loads with no messages, explores without tools, answers with ``RULES``."""

    def __init__(self, fail_load: bool = False, fail_chat: bool = False) -> None:
        self.fail_load = fail_load
        self.fail_chat = fail_chat
        self.calls: list[dict] = []

    def list(self) -> ollama.ListResponse:
        return ollama.ListResponse(models=[])

    def chat(self, **kwargs: object) -> ollama.ChatResponse:
        self.calls.append(kwargs)
        if not kwargs["messages"]:
            if self.fail_load:
                raise ollama.ResponseError("model not found", status_code=404)
            return reply("")
        if self.fail_chat:
            raise httpx.ReadTimeout("timed out")
        # The explore phase sends no schema; ending it takes a text answer.
        return reply(json.dumps(RULES) if kwargs["format"] else "Done exploring.")


def reply(content: str) -> ollama.ChatResponse:
    return ollama.ChatResponse(
        model="fake",
        done=True,
        done_reason="stop",
        prompt_eval_count=100,
        eval_count=10,
        message=ollama.Message(role="assistant", content=content),
    )


@pytest.fixture
def dataset(tmp_path: Path) -> EvalDataset:
    source = tmp_path / "people.csv"
    source.write_text("age,country\n30,Italy\n41,NA\n25,France\n")
    folder = tmp_path / "eval" / "people"
    folder.mkdir(parents=True)
    # Row 0: age 999 injected; row 1 keeps the source's null country.
    pl.DataFrame(
        {"age": [999, 41, 25], "country": ["Italy", None, "France"]}
    ).write_parquet(folder / "people.parquet")
    pl.DataFrame(
        [(0, "age", "out_of_range", "30", "999", None)],
        schema=ERRORS_SCHEMA,
        orient="row",
    ).write_parquet(folder / "errors.parquet")
    return EvalDataset(
        name="people",
        data=folder / "people.parquet",
        errors=folder / "errors.parquet",
        source=source,
        null_values=["NA"],
    )


def settings() -> Settings:
    return Settings(prompts_dir=PROMPTS, _env_file=None)


def run_grid(
    dataset: EvalDataset,
    out: Path,
    fakes: dict[str, FakeOllama],
    repeats: int = 1,
    injection_config_sha256: str | None = None,
) -> list:
    def make_client(s: Settings) -> OllamaClient:
        return OllamaClient(s, client=fakes[s.model])

    return generate(
        [dataset],
        list(fakes),
        ["propose_rules", "propose_rules_agent"],
        settings(),
        out,
        repeats=repeats,
        make_client=make_client,
        injection_config_sha256=injection_config_sha256,
    )


def test_generate_then_score(dataset: EvalDataset, tmp_path: Path) -> None:
    out = tmp_path / "results"
    fakes = {"good": FakeOllama(), "down": FakeOllama(fail_chat=True)}

    runs = run_grid(dataset, out, fakes)

    assert [(r.model, r.mode, r.error is None) for r in runs] == [
        ("good", "propose_rules", True),
        ("good", "propose_rules_agent", True),
        ("down", "propose_rules", False),
        ("down", "propose_rules_agent", False),
    ]
    assert read_runs(out) == runs
    # Each model is loaded once, before its runs.
    assert fakes["good"].calls[0]["messages"] == []
    assert sum(not c["messages"] for c in fakes["good"].calls) == 1

    scores = score(out)

    good, agent, down, _ = scores
    assert good.rules == 2
    assert (good.recall.injected, good.recall.caught) == (1, 1)
    # not_null on "country" fails on the source's own null: a false alarm.
    assert (good.false_alarms.failed, good.false_alarms.ran) == (1, 2)
    assert good.calls is not None and good.calls.valid_first_attempt
    assert good.calls.prompt_tokens == 100
    # The agent run: one explore call, then the answer.
    assert agent.calls is not None and agent.calls.calls == 2
    # A failed run catches nothing, and its failed call is still counted.
    assert down.rules == 0 and down.recall.caught == 0 and down.error
    assert down.calls is not None and not down.calls.valid
    assert len((out / SCORES_FILE).read_text().splitlines()) == 4
    assert summary_table(scores).height == 4


def test_repetitions_use_the_seeds_that_follow_dq_seed(
    dataset: EvalDataset, tmp_path: Path
) -> None:
    out = tmp_path / "results"
    fake = FakeOllama()

    runs = run_grid(dataset, out, {"good": fake}, repeats=3)

    # Model, then repetition, then dataset and mode; the default seed is 1.
    assert [(r.seed, r.mode) for r in runs] == [
        (1, "propose_rules"),
        (1, "propose_rules_agent"),
        (2, "propose_rules"),
        (2, "propose_rules_agent"),
        (3, "propose_rules"),
        (3, "propose_rules_agent"),
    ]
    assert read_manifest(out).seeds == [1, 2, 3]
    # One load for the model, then every call sends the seed of its repetition.
    assert sum(not c["messages"] for c in fake.calls) == 1
    seeds = [c["options"]["seed"] for c in fake.calls if c["messages"]]
    assert seeds == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    # One call log per run, named after its seed.
    assert (
        out / runs[-1].calls
    ).name == "people__good__propose_rules_agent__seed3.jsonl"
    assert len({r.calls for r in runs}) == 6

    table = repetitions_table(score(out))

    assert table.height == 2
    profile = table.row(0, named=True)
    assert (profile["mode"], profile["runs"]) == ("profile", 3)
    # The fake answers the same at every seed: no spread.
    assert (profile["recall_mean"], profile["recall_std"]) == (1.0, 0.0)
    assert profile["valid_1st_share"] == 1.0


def test_repeats_must_be_positive(dataset: EvalDataset, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        run_grid(dataset, tmp_path / "results", {"good": FakeOllama()}, repeats=0)


def test_a_model_that_cannot_load_is_skipped(
    dataset: EvalDataset, tmp_path: Path
) -> None:
    fakes = {"missing": FakeOllama(fail_load=True), "good": FakeOllama()}

    runs = run_grid(dataset, tmp_path / "results", fakes)

    assert {r.model for r in runs} == {"good"}


def test_generate_refuses_a_folder_with_runs(
    dataset: EvalDataset, tmp_path: Path
) -> None:
    out = tmp_path / "results"
    run_grid(dataset, out, {"good": FakeOllama()})

    with pytest.raises(FileExistsError):
        run_grid(dataset, out, {"good": FakeOllama()})


def test_eval_datasets_follow_the_injection_config() -> None:
    datasets = eval_datasets(CONFIG, Path("eval/data"))

    assert [d.name for d in datasets] == ["penguins", "adult", "online_retail"]
    assert datasets[0].data == Path("eval/data/penguins/penguins.parquet")
    assert datasets[0].null_values == ["NA"]


def fake_score(dataset: str, seed: int, injected: int, caught: int) -> RunScore:
    return RunScore(
        dataset=dataset,
        model="good",
        mode="propose_rules",
        seed=seed,
        prompt_id="propose_rules/v1",
        rules=1,
        rejected=0,
        recall=Recall(injected=injected, caught=caught, by_column=[], duplicates=0),
        false_alarms=FalseAlarms(rules=[]),
    )


def test_models_table_weighs_each_dataset_the_same() -> None:
    scores = [
        # A small dataset fully caught at seed 1, missed at seed 2 ...
        fake_score("small", 1, injected=10, caught=10),
        fake_score("small", 2, injected=10, caught=0),
        # ... and a large one with the opposite outcome.
        fake_score("large", 1, injected=1000, caught=0),
        fake_score("large", 2, injected=1000, caught=1000),
    ]

    (row,) = models_table(scores).rows(named=True)

    # Macro: (1 + 0) / 2 at both seeds. A micro average would give 10 / 1010
    # at seed 1 and 1000 / 1010 at seed 2.
    assert (row["seeds"], row["datasets"]) == (2, 2)
    assert (row["recall_mean"], row["recall_std"]) == (0.5, 0.0)


def test_score_writes_a_markdown_summary(dataset: EvalDataset, tmp_path: Path) -> None:
    out = tmp_path / "results"
    run_grid(dataset, out, {"good": FakeOllama()}, repeats=2)

    score(out)

    summary = (out / SUMMARY_FILE).read_text()
    assert summary.startswith("# Evaluation results\n")
    assert "- Temperature: 0.3; seeds: 1, 2\n" in summary
    assert "## By model and mode" in summary
    # Two Markdown tables, each with a header separator row.
    assert summary.count("\n|---") == 2


def test_score_refuses_data_the_runs_were_not_made_on(
    dataset: EvalDataset, tmp_path: Path
) -> None:
    out = tmp_path / "results"
    run_grid(dataset, out, {"good": FakeOllama()}, injection_config_sha256="abc")
    injected = tmp_path / "injected.json"

    def write_summary(config: str) -> None:
        files = {
            "data_sha256": sha256_of(dataset.data),
            "errors_sha256": sha256_of(dataset.errors),
        }
        summary = {"config_sha256": config, "datasets": {"people": files}}
        injected.write_text(json.dumps(summary))

    write_summary("abc")
    assert len(score(out, injected)) == 2

    write_summary("another config")
    with pytest.raises(ValueError, match="not the injection config"):
        score(out, injected)

    write_summary("abc")
    pl.read_parquet(dataset.data).head(2).write_parquet(dataset.data)
    with pytest.raises(ValueError, match="run make inject"):
        score(out, injected)
