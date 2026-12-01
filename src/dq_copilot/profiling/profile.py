"""Per-column profile of a dataset, computed with Polars.

The profile is a summary the LLM can read instead of the raw data: for each column
it records the type, the share of nulls, the number of distinct values, the range,
the most frequent values and a few examples.
"""

from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from dq_copilot.logical_types import LogicalType, logical_type

DEFAULT_TOP_K = 5
DEFAULT_EXAMPLES = 3

# Python types that Polars returns for the scalar columns we profile.
Value = bool | int | float | Decimal | str | date | datetime | time | timedelta


class ValueCount(BaseModel):
    """A value and how many rows contain it."""

    model_config = ConfigDict(frozen=True)

    value: Value
    count: int


class ColumnProfile(BaseModel):
    """Summary statistics of one column."""

    model_config = ConfigDict(frozen=True)

    name: str
    dtype: str
    logical_type: LogicalType | None
    null_count: int
    null_pct: float
    distinct_count: int
    min: Value | None = None
    max: Value | None = None
    top_values: list[ValueCount] = []
    examples: list[Value] = []


class DatasetProfile(BaseModel):
    """Summary of a whole dataset: its size and one profile per column."""

    model_config = ConfigDict(frozen=True)

    row_count: int
    column_count: int
    columns: list[ColumnProfile]


def read_dataset(path: Path, null_values: list[str] | None = None) -> pl.DataFrame:
    """Read a CSV or Parquet file into a DataFrame.

    CSV column types are inferred from every row, so a late value of another type
    makes the column wider (for example text) instead of failing or being lost.
    ``null_values`` lists the CSV markers that mean "missing", such as ``"NA"``.
    There is no default list: ``"NA"`` is also a valid value (Namibia's country
    code), so it is treated as null only when the caller says so.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(path, infer_schema_length=None, null_values=null_values)
    if suffix == ".parquet":
        return pl.read_parquet(path)
    raise ValueError(f"unsupported file type {suffix!r}: expected .csv or .parquet")


def _has_scalar_values(dtype: pl.DataType) -> bool:
    """True if the column holds single values we can count, compare and show."""
    return not (dtype.is_nested() or dtype in (pl.Binary, pl.Object, pl.Null))


def profile_column(
    series: pl.Series,
    top_k: int = DEFAULT_TOP_K,
    n_examples: int = DEFAULT_EXAMPLES,
) -> ColumnProfile:
    """Compute the profile of one column.

    Nulls are counted once, in ``null_count``; every other statistic ignores them.
    ``min`` and ``max`` are filled only for numeric and temporal columns, because
    the alphabetical minimum of a text column says little about its content.
    """
    rows = series.len()
    null_count = series.null_count()
    values = series.drop_nulls()
    dtype = series.dtype

    min_value = max_value = None
    if dtype.is_numeric() or dtype.is_temporal():
        min_value, max_value = values.min(), values.max()

    top_values: list[ValueCount] = []
    examples: list[Value] = []
    if _has_scalar_values(dtype):
        counts = (
            values.rename("value")
            .value_counts(name="count")
            # Break ties by value so the result does not change between runs.
            .sort(["count", "value"], descending=[True, False])
            .head(top_k)
        )
        top_values = [ValueCount(**row) for row in counts.iter_rows(named=True)]
        examples = values.unique(maintain_order=True).head(n_examples).to_list()

    return ColumnProfile(
        name=series.name,
        dtype=str(dtype),
        logical_type=logical_type(dtype),
        null_count=null_count,
        null_pct=100 * null_count / rows if rows else 0.0,
        distinct_count=values.n_unique(),
        min=min_value,
        max=max_value,
        top_values=top_values,
        examples=examples,
    )


def profile_dataframe(
    df: pl.DataFrame,
    top_k: int = DEFAULT_TOP_K,
    n_examples: int = DEFAULT_EXAMPLES,
) -> DatasetProfile:
    """Compute the profile of every column of a DataFrame."""
    return DatasetProfile(
        row_count=df.height,
        column_count=df.width,
        columns=[profile_column(s, top_k, n_examples) for s in df.iter_columns()],
    )
