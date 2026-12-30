"""Tests for the column profile, on small purpose-built DataFrames."""

from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from dq_copilot.logical_types import LogicalType
from dq_copilot.profiling.profile import (
    ValueCount,
    _separator,
    profile_column,
    profile_dataframe,
    read_dataset,
)


def test_numeric_column() -> None:
    profile = profile_column(pl.Series("qty", [3, 1, None, 3, 2, None]))

    assert profile.dtype == "Int64"
    assert profile.logical_type == LogicalType.INTEGER
    assert profile.null_count == 2
    assert profile.null_pct == pytest.approx(100 * 2 / 6)
    assert profile.distinct_count == 3  # nulls are not a distinct value
    assert (profile.min, profile.max) == (1, 3)
    assert profile.top_values[0] == ValueCount(value=3, count=2)
    assert profile.examples == [3, 1, 2]  # first distinct values, in order


def test_top_values_are_sorted_and_ties_broken_by_value() -> None:
    profile = profile_column(pl.Series("c", ["b", "a", "c", "a", "b"]), top_k=2)

    assert profile.top_values == [
        ValueCount(value="a", count=2),
        ValueCount(value="b", count=2),
    ]


def test_text_column_has_no_min_max() -> None:
    profile = profile_column(pl.Series("country", ["UK", "France"]))

    assert profile.min is None and profile.max is None
    assert profile.distinct_count == 2


def test_date_column_has_range() -> None:
    profile = profile_column(pl.Series("d", [date(2011, 1, 2), date(2010, 12, 1)]))

    assert (profile.min, profile.max) == (date(2010, 12, 1), date(2011, 1, 2))


def test_all_null_column() -> None:
    profile = profile_column(pl.Series("empty", [None, None], dtype=pl.Float64))

    assert profile.null_pct == 100.0
    assert profile.distinct_count == 0
    assert (profile.min, profile.max) == (None, None)
    assert profile.top_values == [] and profile.examples == []


def test_nested_column_skips_value_statistics() -> None:
    profile = profile_column(pl.Series("tags", [["a"], ["b", "c"]]))

    assert profile.distinct_count == 2
    assert profile.top_values == [] and profile.examples == []
    assert profile.logical_type is None


def test_empty_dataframe() -> None:
    profile = profile_dataframe(pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)}))

    assert profile.row_count == 0
    assert profile.columns[0].null_pct == 0.0


def test_profile_dataframe_covers_every_column() -> None:
    df = pl.DataFrame({"id": [1, 2], "name": ["x", None]})

    profile = profile_dataframe(df)

    assert (profile.row_count, profile.column_count) == (2, 2)
    assert [c.name for c in profile.columns] == ["id", "name"]


def test_read_dataset_infers_csv_types_from_all_rows(tmp_path: Path) -> None:
    # 200 numeric rows, then a text value: sampling only the first rows would fail.
    path = tmp_path / "invoices.csv"
    path.write_text("invoice\n" + "536365\n" * 200 + "C536379\n")

    df = read_dataset(path)

    assert df.schema["invoice"] == pl.String
    assert df["invoice"][-1] == "C536379"


def test_read_dataset_rejects_unknown_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported"):
        read_dataset(tmp_path / "data.xlsx")


def test_read_dataset_null_markers(tmp_path: Path) -> None:
    path = tmp_path / "penguins.csv"
    path.write_text("mass\n3750\nNA\n")

    assert read_dataset(path).schema["mass"] == pl.String
    df = read_dataset(path, null_values=["NA"])
    assert df.schema["mass"] == pl.Int64
    assert df["mass"].null_count() == 1


def read_csv(tmp_path: Path, text: str, **kwargs: list[str]) -> pl.DataFrame:
    path = tmp_path / "data.csv"
    path.write_text(text)
    return read_dataset(path, **kwargs)


def test_codes_with_leading_zeros_stay_text(tmp_path: Path) -> None:
    df = read_csv(tmp_path, "zip,qty,price\n20832,0,0.5\n00123,10,1.5\n,2,\n")

    assert df["zip"].to_list() == ["20832", "00123", None]
    # A plain 0 and 0.5 are numbers, not codes.
    assert df.schema["qty"] == pl.Int64
    assert df.schema["price"] == pl.Float64


def test_iso_dates_are_recognized(tmp_path: Path) -> None:
    df = read_csv(
        tmp_path,
        "day,space,t\n2024-01-05,2024-01-05 10:30:00,2024-01-05T10:30\n,,\n"
        "2024-02-29,2024-02-29 00:00:00.5,2024-02-29T23:59\n",
    )

    assert df.schema["day"] == pl.Date
    assert df["day"].to_list() == [date(2024, 1, 5), None, date(2024, 2, 29)]
    for name in ("space", "t"):
        assert df[name][0] == datetime(2024, 1, 5, 10, 30)
        assert df[name].null_count() == 1


@pytest.mark.parametrize(
    "values",
    [
        ["2024-01-05", "2024-02-30"],  # an impossible date
        ["2024-01-05", "unknown"],
        ["03/04/2024", "13/05/2024"],  # day or month first: ambiguous
        ["2024-01-05T10:30:00Z", "2024-01-06T10:30:00Z"],  # a time zone
        ["2024-01-05", "2024-01-06 10:30:00"],  # mixed
    ],
)
def test_other_dates_stay_text(tmp_path: Path, values: list[str]) -> None:
    df = read_csv(tmp_path, "day\n" + "\n".join(values) + "\n")

    assert df["day"].to_list() == values


def test_null_markers_do_not_hide_dates_and_codes(tmp_path: Path) -> None:
    df = read_csv(tmp_path, "day,zip\n2024-01-05,00123\nNA,NA\n", null_values=["NA"])

    assert df.rows() == [(date(2024, 1, 5), "00123"), (None, None)]


def test_a_semicolon_file_is_read_like_its_comma_version(tmp_path: Path) -> None:
    comma = (
        "id,name,price,day,zip\n1,Anna,1.5,2024-01-05,00123\n2,,20,2024-01-06,20100\n"
    )
    semicolon = comma.replace(",", ";").replace("1.5", "1,5")

    assert_frame_equal(read_csv(tmp_path, semicolon), read_csv(tmp_path, comma))


def test_a_semicolon_file_may_have_decimal_points(tmp_path: Path) -> None:
    df = read_csv(tmp_path, "a;b\n1.5;1,5\n2;-2\n")

    assert df.to_dict(as_series=False) == {"a": [1.5, 2.0], "b": [1.5, -2.0]}


@pytest.mark.parametrize(
    "header",
    ['"price; net",name', "a;b,c", "name", '"a;b"'],
    ids=["quoted semicolon", "both", "one column", "one quoted column"],
)
def test_other_headers_mean_a_comma_file(tmp_path: Path, header: str) -> None:
    path = tmp_path / "data.csv"
    path.write_text(header + "\n", encoding="utf-8")

    assert _separator(path) == ","


def test_a_quoted_comma_does_not_hide_the_semicolons(tmp_path: Path) -> None:
    df = read_csv(tmp_path, '"price, net";name\n1,5;"Rossi; Anna"\n')

    assert df.to_dict(as_series=False) == {
        "price, net": [1.5],
        "name": ["Rossi; Anna"],
    }


def test_the_byte_order_mark_of_excel_is_not_in_the_first_name(tmp_path: Path) -> None:
    assert read_csv(tmp_path, "\ufeffid;price\n1;2,5\n").columns == ["id", "price"]


@pytest.mark.parametrize(
    "values",
    [["1,5", "free"], ["1.234,50", "2,5"], ["0012,5", "1,5"], ["1,2,3", "4,5"]],
    ids=["text", "thousands", "leading zero", "list"],
)
def test_other_values_with_commas_stay_text(tmp_path: Path, values: list[str]) -> None:
    df = read_csv(tmp_path, "id;v\n" + "".join(f"1;{v}\n" for v in values))

    assert df["v"].to_list() == values


def test_decimal_commas_are_left_alone_in_a_comma_file(tmp_path: Path) -> None:
    df = read_csv(tmp_path, 'id,v\n1,"1,5"\n')

    assert df["v"].to_list() == ["1,5"]


def test_null_markers_in_a_semicolon_file(tmp_path: Path) -> None:
    df = read_csv(tmp_path, "id;v\n1;1,5\n2;NA\n", null_values=["NA"])

    assert df["v"].to_list() == [1.5, None]
