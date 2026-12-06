"""Inject known errors into the public datasets, and list every injected cell.

The evaluation (phase 4) needs datasets whose errors are known: the recall of the
proposed rules is the share of injected errors that fall in the rows they flag.
The datasets are not clean to begin with (Online Retail has null customers and
negative quantities), so the list of injected errors is kept cell by cell:
row, column, error type, original value and injected value.

What to inject is configured by hand in ``eval/injection.toml`` (D33): for each
dataset, a list of injections, each one an error type on one column. The rows
are drawn with a fixed seed, so the same configuration on the same data gives
the same files. Every injected value is checked against the source: an
``out_of_range`` value must be outside its min and max, a ``wrong_format`` or
``unexpected_category`` value must not occur in the column. A configuration that
would inject a value that is not an error is rejected.

Usage: ``python -m dq_copilot.evaluation.inject [--config PATH] [--out DIR]
[--summary PATH]``. It needs the datasets (``make data``).
"""

import argparse
import hashlib
import json
import logging
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Self

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dq_copilot.datasets import sha256_of, write_parquet_atomically
from dq_copilot.logical_types import LogicalType, logical_type
from dq_copilot.profiling.profile import read_dataset

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("eval/injection.toml")
DEFAULT_OUT = Path("eval/data")
DEFAULT_SUMMARY = Path("eval/injected.json")
ERRORS_FILE = "errors.parquet"
ROW = "row"

ConfigValue = int | float | str


class ErrorType(StrEnum):
    """The kinds of error injected, each one caught by a rule of the catalog."""

    NULL = "null"  # not_null
    OUT_OF_RANGE = "out_of_range"  # range
    WRONG_FORMAT = "wrong_format"  # regex
    UNEXPECTED_CATEGORY = "unexpected_category"  # allowed_values


class InjectionError(Exception):
    """A configuration that cannot be applied to its dataset."""


class Injection(BaseModel):
    """One error type injected into one column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str
    error: ErrorType
    # The injected values, used in turn; none for ``null``.
    values: list[ConfigValue] = Field(default_factory=list)

    @model_validator(mode="after")
    def values_match_the_error(self) -> Self:
        if self.error is ErrorType.NULL and self.values:
            raise ValueError(f"{self.column}: a null injection takes no values")
        if self.error is not ErrorType.NULL and not self.values:
            raise ValueError(f"{self.column}: {self.error} needs values")
        return self


class DatasetInjections(BaseModel):
    """The injections of one dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    source: Path
    null_values: list[str] | None = None
    injections: list[Injection] = Field(min_length=1)


class InjectionConfig(BaseModel):
    """The whole ``eval/injection.toml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    fraction: float = Field(gt=0, lt=1)
    min_cells: int = Field(ge=1)
    datasets: list[DatasetInjections] = Field(min_length=1)


def load_config(path: Path) -> InjectionConfig:
    """Read and validate the injection configuration."""
    with path.open("rb") as file:
        return InjectionConfig.model_validate(tomllib.load(file))


def _injected_series(source: pl.Series, injection: Injection, count: int) -> pl.Series:
    """The ``count`` values to write, checked to be errors for ``source``."""
    if injection.error is ErrorType.NULL:
        return pl.Series([None] * count, dtype=source.dtype)
    kind = logical_type(source.dtype)
    name = f"{injection.column} ({injection.error})"
    try:
        values = pl.Series(injection.values, dtype=source.dtype, strict=True)
    except (TypeError, pl.exceptions.PolarsError) as error:
        raise InjectionError(f"{name}: values do not fit {source.dtype}") from error
    if injection.error is ErrorType.OUT_OF_RANGE:
        if kind not in (LogicalType.INTEGER, LogicalType.FLOAT):
            raise InjectionError(f"{name}: the column is not numeric")
        low, high = source.min(), source.max()
        inside = values.filter((values >= low) & (values <= high)).to_list()
        if inside:
            raise InjectionError(f"{name}: {inside} within [{low}, {high}]")
    else:
        if kind is not LogicalType.STRING:
            raise InjectionError(f"{name}: the column is not text")
        existing = set(source.drop_nulls().unique().to_list())
        present = [value for value in values.to_list() if value in existing]
        if present:
            raise InjectionError(f"{name}: {present} already in the column")
    return pl.Series(
        [values[i % len(values)] for i in range(count)], dtype=source.dtype
    )


def inject(
    df: pl.DataFrame,
    injections: list[Injection],
    seed: int,
    fraction: float,
    min_cells: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return ``df`` with the errors injected, and the list of injected cells.

    Each injection changes ``fraction`` of the rows, at least ``min_cells``, in
    its column. Only cells that are not null in ``df`` are chosen, and no row gets
    two errors, so an error found in a row is attributable to one cell. Rows keep
    their position, so ``row`` in the list is the position in both tables. Rows
    are drawn with ``seed`` plus the position of the injection, so adding an
    injection at the end does not move the others.
    """
    count = max(min_cells, round(fraction * df.height))
    taken = pl.Series(ROW, [], dtype=pl.UInt32)
    corrupted = df
    errors = []
    for index, injection in enumerate(injections):
        if injection.column not in df.columns:
            raise InjectionError(f"{injection.column}: no such column")
        source = df[injection.column]
        injected = _injected_series(source, injection, count)
        candidates = (
            df.select(injection.column)
            .with_row_index(ROW)
            .filter(
                pl.col(injection.column).is_not_null(),
                ~pl.col(ROW).is_in(taken.implode()),
            )
        )
        if candidates.height < count:
            raise InjectionError(
                f"{injection.column}: {count} cells needed, {candidates.height} free"
            )
        rows = candidates.sample(count, seed=seed + index)[ROW].sort()
        taken = pl.concat([taken, rows])
        corrupted = corrupted.with_columns(
            corrupted[injection.column].scatter(rows, injected)
        )
        errors.append(
            pl.DataFrame(
                {
                    ROW: rows,
                    "column": [injection.column] * count,
                    "error": [str(injection.error)] * count,
                    "original": source.gather(rows).cast(pl.String),
                    "injected": injected.cast(pl.String),
                }
            )
        )
    return corrupted, pl.concat(errors).sort(ROW)


def run(config: InjectionConfig, out: Path) -> dict[str, dict[str, object]]:
    """Inject every dataset of ``config`` into ``out/<name>/``.

    Returns a summary per dataset: rows, injected cells per column and error,
    and the SHA-256 of the two files written, so that a run can be compared
    with another (the summary is committed, the files are not).
    """
    summary: dict[str, dict[str, object]] = {}
    for dataset in config.datasets:
        df = read_dataset(dataset.source, dataset.null_values)
        corrupted, errors = inject(
            df, dataset.injections, config.seed, config.fraction, config.min_cells
        )
        folder = out / dataset.name
        folder.mkdir(parents=True, exist_ok=True)
        data_path = folder / f"{dataset.name}.parquet"
        errors_path = folder / ERRORS_FILE
        write_parquet_atomically(corrupted, data_path)
        write_parquet_atomically(errors, errors_path)
        counts = errors.group_by("column", "error").len().sort("column", "error")
        summary[dataset.name] = {
            "rows": corrupted.height,
            "injected": errors.height,
            "by_column": {
                f"{row['column']}/{row['error']}": row["len"]
                for row in counts.iter_rows(named=True)
            },
            "data_sha256": sha256_of(data_path),
            "errors_sha256": sha256_of(errors_path),
        }
        logger.info(
            "%s: %d errors injected into %s", dataset.name, errors.height, data_path
        )
    return summary


def config_sha256(path: Path) -> str:
    """The SHA-256 of the configuration, so the summary says what produced it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    summary = {
        "config_sha256": config_sha256(args.config),
        "datasets": run(config, args.out),
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("summary written to %s", args.summary)


if __name__ == "__main__":
    main()
