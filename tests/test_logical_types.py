"""Tests for the mapping from Polars types to logical types."""

import polars as pl
import pytest

from dq_copilot.logical_types import LogicalType, logical_type


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (pl.Int8, LogicalType.INTEGER),
        (pl.UInt64, LogicalType.INTEGER),
        (pl.Float32, LogicalType.FLOAT),
        (pl.Decimal(10, 2), LogicalType.DECIMAL),
        (pl.String, LogicalType.STRING),
        (pl.Categorical(), LogicalType.STRING),
        (pl.Enum(["a"]), LogicalType.STRING),
        (pl.Boolean, LogicalType.BOOLEAN),
        (pl.Date, LogicalType.DATE),
        (pl.Datetime("ms"), LogicalType.DATETIME),
        (pl.Datetime("us", "UTC"), LogicalType.DATETIME),
        (pl.Time, LogicalType.TIME),
        (pl.Duration("ns"), LogicalType.DURATION),
        (pl.List(pl.Int64), None),
        (pl.Binary, None),
        (pl.Null, None),
    ],
)
def test_logical_type(dtype: pl.DataType, expected: LogicalType | None) -> None:
    assert logical_type(dtype) == expected
