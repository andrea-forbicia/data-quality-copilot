"""Logical data types: the small, stable vocabulary shared by profile, LLM and rules.

Polars has many physical types (Int8 ... UInt64, Float32, Float64, ...). The LLM
and the ``type`` rule only need to know what kind of value a column holds, so
every Polars type maps to one logical type. Int32 and Int64 are both ``integer``.
"""

from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import StrEnum

import polars as pl

# Python types that Polars returns for the values of scalar columns.
Value = bool | int | float | Decimal | str | date | datetime | time | timedelta


class LogicalType(StrEnum):
    """Kinds of values a column can hold."""

    INTEGER = "integer"
    FLOAT = "float"
    DECIMAL = "decimal"
    STRING = "string"
    BOOLEAN = "boolean"
    DATE = "date"
    DATETIME = "datetime"
    TIME = "time"
    DURATION = "duration"


def logical_type(dtype: pl.DataType) -> LogicalType | None:
    """Return the logical type of a Polars type, or None if it has none.

    Categorical and Enum columns hold text, so they are ``string``. Nested,
    binary and object columns have no logical type.
    """
    if dtype.is_integer():
        return LogicalType.INTEGER
    if dtype.is_float():
        return LogicalType.FLOAT
    if dtype.is_decimal():
        return LogicalType.DECIMAL
    if dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
        return LogicalType.STRING
    if dtype == pl.Boolean:
        return LogicalType.BOOLEAN
    if dtype == pl.Date:
        return LogicalType.DATE
    if isinstance(dtype, pl.Datetime):
        return LogicalType.DATETIME
    if dtype == pl.Time:
        return LogicalType.TIME
    if isinstance(dtype, pl.Duration):
        return LogicalType.DURATION
    return None
