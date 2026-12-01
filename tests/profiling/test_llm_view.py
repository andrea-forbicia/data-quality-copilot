"""Tests for the compact LLM view of a profile."""

import json
from datetime import datetime
from pathlib import Path

import polars as pl

from dq_copilot.profiling.__main__ import main
from dq_copilot.profiling.llm_view import ELLIPSIS, to_llm_json, to_llm_view
from dq_copilot.profiling.profile import profile_dataframe


def view_of(df: pl.DataFrame, **kwargs: int) -> dict:
    return json.loads(to_llm_json(profile_dataframe(df), **kwargs))


def test_percentage_is_rounded_and_type_simplified() -> None:
    df = pl.DataFrame(
        {"t": [datetime(2010, 12, 1, 8, 26), None, datetime(2011, 1, 1)]}
    ).with_columns(pl.col("t").dt.cast_time_unit("ms"))

    (column,) = view_of(df)["columns"]

    assert column["null_pct"] == 33.33
    assert column["type"] == "datetime"
    assert column["min"] == "2010-12-01T08:26:00"


def test_long_text_is_truncated() -> None:
    df = pl.DataFrame({"text": ["x" * 100, "short", "x" * 100]})

    (column,) = view_of(df, max_text_length=10)["columns"]

    assert column["top_values"][0] == {"value": "x" * 9 + ELLIPSIS, "count": 2}
    assert column["examples"] == ["x" * 9 + ELLIPSIS, "short"]


def test_top_values_dropped_when_no_value_repeats() -> None:
    (column,) = view_of(pl.DataFrame({"id": [1, 2, 3]}))["columns"]

    assert "top_values" not in column
    assert column["examples"] == [1, 2, 3]


def test_empty_fields_are_omitted() -> None:
    (column,) = view_of(pl.DataFrame({"c": pl.Series([None], dtype=pl.String)}))[
        "columns"
    ]

    assert column == {"name": "c", "type": "string", "null_pct": 100.0, "distinct": 0}


def test_full_profile_keeps_exact_values() -> None:
    profile = profile_dataframe(pl.DataFrame({"a": [1, None, 2]}))

    to_llm_view(profile)

    assert profile.columns[0].null_pct == 100 / 3


def test_command_writes_json(tmp_path: Path) -> None:
    source = tmp_path / "data.csv"
    source.write_text("mass\n3750\nNA\n")
    out = tmp_path / "profile.json"

    main([str(source), "--null-values", "NA", "--out", str(out)])

    profile = json.loads(out.read_text())
    assert profile["rows"] == 2
    assert profile["columns"][0]["null_pct"] == 50.0
