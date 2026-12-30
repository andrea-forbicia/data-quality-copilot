"""Per-column profile of a dataset, computed with Polars.

The profile is a summary the LLM can read instead of the raw data: for each column
it records the type, the share of nulls, the number of distinct values, the range,
the most frequent values and a few examples.
"""

import re
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from dq_copilot.logical_types import LogicalType, Value, logical_type

DEFAULT_TOP_K = 5
DEFAULT_EXAMPLES = 3

# How a whole number with a leading zero is written: a code, not a quantity (D59).
LEADING_ZERO = r"^[+-]?0[0-9]"
# A number with a decimal comma (or a whole one, in the same column) (D65).
DECIMAL_COMMA = r"^[+-]?[0-9]+(,[0-9]+)?$"
QUOTED = re.compile(r'"[^"]*"')
DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
TIME = r"[0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]+)?)?"
ISO_DATE = f"^{DATE}$"
ISO_DATETIME = f"^{DATE}[T ]{TIME}$"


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


def _separator(path: Path) -> str:
    """The separator of a CSV file, from its header line (D65).

    A semicolon only if the header has semicolons and no comma, outside the
    quotes; a comma in every other case.
    """
    with path.open(encoding="utf-8", errors="replace") as file:
        header = QUOTED.sub("", file.readline())
    return ";" if ";" in header and "," not in header else ","


def _read_csv(path: Path, null_values: list[str] | None) -> pl.DataFrame:
    """Read a CSV file with the types a person would give its columns (D59).

    On top of the inference of Polars, a numeric column with a leading zero stays
    text (``00123`` is a code), and a text column where every value is an ISO date
    or datetime becomes one. In a file separated by semicolons, a text column
    where every value is a number with a decimal comma becomes numeric (D65).
    """
    separator = _separator(path)
    df = pl.read_csv(
        path,
        separator=separator,
        infer_schema_length=None,
        null_values=null_values,
    )
    numeric = [i for i, dtype in enumerate(df.dtypes) if dtype.is_numeric()]
    if numeric:
        # The zeros are gone from the numbers: read those columns again as text.
        text = pl.read_csv(
            path,
            separator=separator,
            columns=numeric,
            infer_schema=False,
            null_values=null_values,
        )
        df = df.with_columns(
            column.alias(df.columns[index])
            for index, column in zip(numeric, text.iter_columns(), strict=True)
            if column.str.contains(LEADING_ZERO).any()
        )
    if separator == ";":
        df = df.with_columns(
            _parse_decimal_commas(column)
            for column in df.iter_columns()
            if column.dtype == pl.String
        )
    return df.with_columns(
        _parse_iso_dates(column)
        for column in df.iter_columns()
        if column.dtype == pl.String
    )


def _parse_decimal_commas(column: pl.Series) -> pl.Series:
    """The column as numbers if every value is one with a decimal comma.

    Column by column, and not with the ``decimal_comma`` option of Polars: that
    one turns the numbers with a point of the same file into text. A code such as
    ``0012`` keeps the column as text, as in D59.
    """
    values = column.drop_nulls()
    if (
        not values.str.contains(",", literal=True).any()
        or not values.str.contains(DECIMAL_COMMA).all()
        or values.str.contains(LEADING_ZERO).any()
    ):
        return column
    return column.str.replace(",", ".", literal=True).cast(pl.Float64)


def _parse_iso_dates(column: pl.Series) -> pl.Series:
    """The column as dates or datetimes if every value is one, else unchanged.

    Only ISO formats, which cannot be misread: 03/04/2024 is a day in April or in
    March, depending on the country.
    """
    values = column.drop_nulls()
    if values.is_empty():
        return column
    if values.str.contains(ISO_DATE).all():
        parsed = column.str.to_date("%Y-%m-%d", strict=False)
    elif values.str.contains(ISO_DATETIME).all():
        parsed = column.str.replace("T", " ", literal=True).str.to_datetime(
            time_unit="us", strict=False
        )
    else:
        return column
    # An impossible date (30 February) does not parse: keep the text, so that it
    # does not turn into a missing value.
    return parsed if parsed.null_count() == column.null_count() else column


def read_dataset(path: Path, null_values: list[str] | None = None) -> pl.DataFrame:
    """Read a CSV or Parquet file into a DataFrame.

    CSV column types are inferred from every row, so a late value of another type
    makes the column wider (for example text) instead of failing or being lost.
    Codes with leading zeros stay text and ISO dates are recognized (D59). The
    separator is a comma or a semicolon, found from the header (D65).
    ``null_values`` lists the CSV markers that mean "missing", such as ``"NA"``.
    There is no default list: ``"NA"`` is also a valid value (Namibia's country
    code), so it is treated as null only when the caller says so.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _read_csv(path, null_values)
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
