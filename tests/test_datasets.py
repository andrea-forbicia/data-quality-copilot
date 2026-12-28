"""Tests for the dataset downloader, using local file:// URLs (no network)."""

import hashlib
import zipfile
from pathlib import Path

import polars as pl
import pytest

from dq_copilot import datasets
from dq_copilot.datasets import (
    ChecksumError,
    CsvConversion,
    Source,
    convert_csv,
    convert_excel,
    fetch,
    load_manifest,
)

MANIFEST = Path(__file__).parents[1] / "data" / "sources.toml"


def make_source(path: Path, sha256: str | None = None) -> Source:
    digest = sha256 or hashlib.sha256(path.read_bytes()).hexdigest()
    return Source(
        name="sample",
        url=path.as_uri(),
        filename=path.name,
        sha256=digest,
        license="CC0",
        homepage="https://example.org",
    )


def test_fetch_downloads_and_verifies(tmp_path: Path) -> None:
    origin = tmp_path / "origin.csv"
    origin.write_text("a,b\n1,2\n")

    target = fetch(make_source(origin), tmp_path / "raw")

    assert target == tmp_path / "raw" / "sample" / "origin.csv"
    assert target.read_text() == "a,b\n1,2\n"


def test_fetch_rejects_wrong_checksum(tmp_path: Path) -> None:
    origin = tmp_path / "origin.csv"
    origin.write_text("a,b\n1,2\n")

    with pytest.raises(ChecksumError):
        fetch(make_source(origin, sha256="0" * 64), tmp_path / "raw")

    # Neither the final file nor the temporary .part file is left behind.
    assert list((tmp_path / "raw" / "sample").iterdir()) == []


def test_fetch_skips_verified_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = tmp_path / "origin.csv"
    origin.write_text("a,b\n1,2\n")
    source = make_source(origin)
    fetch(source, tmp_path / "raw")

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("should not download again")

    monkeypatch.setattr(datasets.urllib.request, "urlopen", fail)
    fetch(source, tmp_path / "raw")


def test_fetch_extracts_zip(tmp_path: Path) -> None:
    origin = tmp_path / "origin.zip"
    with zipfile.ZipFile(origin, "w") as archive:
        archive.writestr("inner.csv", "x\n1\n")

    fetch(make_source(origin), tmp_path / "raw")

    assert (tmp_path / "raw" / "sample" / "inner.csv").read_text() == "x\n1\n"


def test_manifest_entries_are_complete() -> None:
    sources = load_manifest(MANIFEST)

    assert {s.name for s in sources} == {"online_retail", "adult", "penguins"}
    for s in sources:
        assert s.url.startswith("https://")
        assert len(s.sha256) == 64


def test_manifest_describes_the_adult_csv() -> None:
    adult = next(s for s in load_manifest(MANIFEST) if s.name == "adult")

    assert adult.csv is not None
    assert adult.csv.file == "adult.data"
    assert len(adult.csv.columns) == 15
    assert adult.csv.columns[-1] == "income"
    assert adult.csv.null_values == ["?"]


# Three lines in the format of adult.data, with its trailing blank line.
ADULT_LIKE = (
    "39, State-gov, 77516, >50K\n50, ?, 83311, <=50K\n38, Private, ?, <=50K\n\n"
)
CONVERSION = CsvConversion(
    file="sample.data",
    columns=["age", "workclass", "fnlwgt", "income"],
    null_values=["?"],
)


def test_convert_csv_strips_values_and_infers_types(tmp_path: Path) -> None:
    (tmp_path / "sample.data").write_text(ADULT_LIKE)

    parquet = convert_csv(tmp_path, CONVERSION)

    df = pl.read_parquet(parquet)
    assert parquet == tmp_path / "sample.parquet"
    assert df.columns == ["age", "workclass", "fnlwgt", "income"]
    assert df.schema["age"] == pl.Int64
    assert df.schema["fnlwgt"] == pl.Int64  # " 77516" is a number once stripped
    assert df["workclass"].to_list() == ["State-gov", None, "Private"]
    assert df["fnlwgt"].to_list() == [77516, 83311, None]
    assert df["income"].to_list() == [">50K", "<=50K", "<=50K"]  # no blank row


def test_convert_csv_keeps_an_existing_parquet(tmp_path: Path) -> None:
    (tmp_path / "sample.data").write_text(ADULT_LIKE)
    parquet = convert_csv(tmp_path, CONVERSION)
    written = parquet.stat().st_mtime_ns
    (tmp_path / "sample.data").write_text("not read again\n")

    assert convert_csv(tmp_path, CONVERSION) == parquet
    assert parquet.stat().st_mtime_ns == written


def test_convert_excel_writes_parquet_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sheet.xlsx").write_bytes(b"not read: pl.read_excel is faked")
    calls = []

    def fake_read_excel(path: Path, **kwargs: object) -> pl.DataFrame:
        calls.append(kwargs)
        return pl.DataFrame({"invoice": ["536365", "C536379"]})

    monkeypatch.setattr(datasets.pl, "read_excel", fake_read_excel)

    assert convert_excel(tmp_path) == [tmp_path / "sheet.parquet"]
    assert pl.read_parquet(tmp_path / "sheet.parquet")["invoice"].to_list() == [
        "536365",
        "C536379",
    ]
    # Types must be inferred from every row, not just the first ones.
    assert calls == [{"infer_schema_length": None}]

    convert_excel(tmp_path)
    assert len(calls) == 1


def test_an_interrupted_extraction_starts_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("data.csv", "a\n1\n")
    source = Source(
        "demo", archive.as_uri(), "demo.zip", datasets.sha256_of(archive), "", ""
    )

    def interrupt(*args: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "extractall", interrupt)
        with pytest.raises(KeyboardInterrupt):
            fetch(source, tmp_path / "raw")
    fetch(source, tmp_path / "raw")

    assert (tmp_path / "raw" / "demo" / "data.csv").exists()
