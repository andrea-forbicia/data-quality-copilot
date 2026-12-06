"""Tests for the injection of known errors, on small DataFrames."""

from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from dq_copilot.evaluation.inject import (
    DatasetInjections,
    ErrorType,
    Injection,
    InjectionConfig,
    InjectionError,
    inject,
    load_config,
    run,
)

CONFIG = Path(__file__).parents[2] / "eval" / "injection.toml"

# 20 rows; "qty" has a null in row 0, so that cell is never chosen.
DF = pl.DataFrame(
    {
        "id": list(range(20)),
        "qty": [None, *range(1, 20)],
        "country": ["Italy", "France"] * 10,
    }
)
NULL_QTY = Injection(column="qty", error=ErrorType.NULL)
BIG_QTY = Injection(column="qty", error=ErrorType.OUT_OF_RANGE, values=[-1, 1000])
NEW_COUNTRY = Injection(
    column="country", error=ErrorType.UNEXPECTED_CATEGORY, values=["Narnia"]
)
DUPLICATE = Injection(error=ErrorType.DUPLICATE)


def run_inject(
    *injections: Injection, seed: int = 1, fraction: float = 0.1, min_cells: int = 3
) -> tuple[pl.DataFrame, pl.DataFrame]:
    return inject(DF, list(injections), seed, fraction, min_cells)


def changed_cells(before: pl.DataFrame, after: pl.DataFrame) -> set[tuple[int, str]]:
    cells = set()
    for column in before.columns:
        rows = before.with_row_index("r").filter(
            before[column].ne_missing(after[column])
        )
        cells |= {(row, column) for row in rows["r"].to_list()}
    return cells


def test_the_list_holds_exactly_the_changed_cells() -> None:
    corrupted, errors = run_inject(NULL_QTY, BIG_QTY, NEW_COUNTRY)

    listed = set(errors.select("row", "column").iter_rows())
    assert listed == changed_cells(DF, corrupted)
    assert corrupted.schema == DF.schema
    assert corrupted.height == DF.height


def test_each_injection_changes_at_least_min_cells() -> None:
    _, errors = run_inject(NULL_QTY, BIG_QTY, fraction=0.1, min_cells=3)

    # 10% of 20 rows is 2, below the minimum of 3.
    assert errors.group_by("column", "error").len()["len"].to_list() == [3, 3]


def test_the_fraction_wins_over_a_lower_minimum() -> None:
    _, errors = run_inject(NULL_QTY, fraction=0.25, min_cells=1)

    assert errors.height == 5


def test_a_row_gets_at_most_one_error() -> None:
    _, errors = run_inject(NULL_QTY, BIG_QTY, NEW_COUNTRY, fraction=0.3)

    assert errors["row"].n_unique() == errors.height == 18


def test_null_cells_of_the_source_are_never_chosen() -> None:
    _, errors = run_inject(NULL_QTY, BIG_QTY, fraction=0.45)

    # 18 of the 19 non-null qty cells are taken, and never row 0.
    assert 0 not in errors["row"].to_list()
    assert errors["original"].null_count() == 0


def test_the_list_records_original_and_injected_values() -> None:
    corrupted, errors = run_inject(BIG_QTY)

    for row, original, injected in errors.select(
        "row", "original", "injected"
    ).iter_rows():
        assert original == str(DF["qty"][row])
        assert injected == str(corrupted["qty"][row])
    # The values are used in turn.
    assert errors["injected"].to_list() == ["-1", "1000", "-1"]


def test_null_injection_writes_nulls() -> None:
    corrupted, errors = run_inject(NULL_QTY)

    assert errors["injected"].null_count() == 3
    assert corrupted["qty"].null_count() == DF["qty"].null_count() + 3


def test_same_seed_same_rows_other_seed_other_rows() -> None:
    _, first = run_inject(NULL_QTY, BIG_QTY, seed=7)
    _, again = run_inject(NULL_QTY, BIG_QTY, seed=7)
    _, other = run_inject(NULL_QTY, BIG_QTY, seed=8)

    assert first.equals(again)
    assert not first.equals(other)


def test_adding_an_injection_does_not_move_the_earlier_ones() -> None:
    _, one = run_inject(NULL_QTY)
    _, two = run_inject(NULL_QTY, NEW_COUNTRY)

    assert two.filter(pl.col("column") == "qty").equals(one)


@pytest.mark.parametrize(
    ("injection", "message"),
    [
        (
            Injection(column="qty", error=ErrorType.OUT_OF_RANGE, values=[5]),
            "within",
        ),
        (
            Injection(
                column="country",
                error=ErrorType.UNEXPECTED_CATEGORY,
                values=["Italy"],
            ),
            "already in the column",
        ),
        (
            Injection(column="country", error=ErrorType.OUT_OF_RANGE, values=["x"]),
            "not numeric",
        ),
        (
            Injection(column="qty", error=ErrorType.WRONG_FORMAT, values=["x"]),
            "do not fit",
        ),
        (
            Injection(column="qty", error=ErrorType.WRONG_FORMAT, values=[1000]),
            "not text",
        ),
        (Injection(column="price", error=ErrorType.NULL), "no such column"),
    ],
)
def test_values_that_are_not_errors_are_rejected(
    injection: Injection, message: str
) -> None:
    with pytest.raises(InjectionError, match=message):
        run_inject(injection)


def test_not_enough_free_cells_is_an_error() -> None:
    with pytest.raises(InjectionError, match="rows needed"):
        run_inject(NULL_QTY, BIG_QTY, fraction=0.5)


@pytest.mark.parametrize(
    "fields",
    [
        {"column": "qty", "error": "null", "values": [1]},
        {"column": "qty", "error": "out_of_range"},
        {"column": "qty", "error": "typo", "values": ["x"]},
        {"error": "null"},
        {"column": "qty", "error": "duplicate"},
        {"error": "duplicate", "values": [1]},
    ],
)
def test_invalid_injections_are_rejected(fields: dict) -> None:
    with pytest.raises(ValidationError):
        Injection.model_validate(fields)


def test_the_repository_config_is_valid() -> None:
    config = load_config(CONFIG)

    assert {d.name for d in config.datasets} == {"penguins", "adult", "online_retail"}


def test_run_writes_the_dataset_the_list_and_a_summary(tmp_path: Path) -> None:
    source = tmp_path / "orders.csv"
    DF.write_csv(source)
    config = InjectionConfig(
        seed=1,
        fraction=0.1,
        min_cells=3,
        datasets=[
            DatasetInjections(
                name="orders", source=source, injections=[NULL_QTY, NEW_COUNTRY]
            )
        ],
    )

    summary = run(config, tmp_path / "out")

    folder = tmp_path / "out" / "orders"
    errors = pl.read_parquet(folder / "errors.parquet")
    assert pl.read_parquet(folder / "orders.parquet").height == 20
    assert summary["orders"]["injected"] == errors.height == 6
    assert summary["orders"]["by_column"] == {
        "country/unexpected_category": 3,
        "qty/null": 3,
    }
    assert len(str(summary["orders"]["data_sha256"])) == 64


def test_duplicates_are_copies_appended_at_the_end() -> None:
    corrupted, errors = run_inject(NULL_QTY, DUPLICATE)

    copies = errors.filter(pl.col("error") == "duplicate")
    assert corrupted.height == DF.height + 3
    assert copies["row"].to_list() == [20, 21, 22]
    assert copies["column"].null_count() == 3
    for row, source in copies.select("row", "source_row").iter_rows():
        assert corrupted.row(row) == DF.row(source)


def test_duplicates_keep_the_cell_errors_in_place() -> None:
    corrupted, errors = run_inject(NULL_QTY, DUPLICATE, NEW_COUNTRY)

    cells = errors.filter(pl.col("error") != "duplicate")
    listed = set(cells.select("row", "column").iter_rows())
    assert listed == changed_cells(DF, corrupted.head(DF.height))


def test_copied_rows_have_no_injected_error() -> None:
    _, errors = run_inject(NULL_QTY, DUPLICATE, NEW_COUNTRY, fraction=0.3)

    sources = set(errors["source_row"].drop_nulls().to_list())
    changed = set(errors.filter(pl.col("column").is_not_null())["row"].to_list())
    assert sources
    assert not sources & changed


def test_summary_counts_duplicates_as_rows(tmp_path: Path) -> None:
    source = tmp_path / "orders.csv"
    DF.write_csv(source)
    config = InjectionConfig(
        seed=1,
        fraction=0.1,
        min_cells=3,
        datasets=[
            DatasetInjections(
                name="orders", source=source, injections=[NULL_QTY, DUPLICATE]
            )
        ],
    )

    summary = run(config, tmp_path / "out")

    assert summary["orders"]["rows"] == 23
    assert summary["orders"]["by_column"] == {"qty/null": 3, "rows/duplicate": 3}
