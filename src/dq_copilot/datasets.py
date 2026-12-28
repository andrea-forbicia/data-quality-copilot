"""Download the public datasets listed in a TOML manifest and verify their checksums.

Excel files are also converted to Parquet, and so are the CSV files the manifest
describes in a ``[<name>.csv]`` table (no header row, spaces around the values,
a marker for missing values), so the rest of the project reads only plain CSV
and Parquet.

Usage: ``python -m dq_copilot.datasets [--manifest PATH] [--dest DIR]``
"""

import argparse
import hashlib
import io
import logging
import tomllib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)

DEFAULT_MANIFEST = Path("data/sources.toml")
DEFAULT_DEST = Path("data/raw")
CHUNK_SIZE = 1024 * 1024
# Seconds without receiving anything before a download fails.
DOWNLOAD_TIMEOUT_S = 60


class ChecksumError(Exception):
    """Raised when a downloaded file does not match its expected SHA-256."""


@dataclass(frozen=True)
class CsvConversion:
    """How to read a CSV file with no header row, to convert it to Parquet."""

    file: str
    columns: list[str]
    null_values: list[str]


@dataclass(frozen=True)
class Source:
    """One dataset entry of the manifest."""

    name: str
    url: str
    filename: str
    sha256: str
    license: str
    homepage: str
    csv: CsvConversion | None = None


def load_manifest(path: Path) -> list[Source]:
    """Read the TOML manifest and return one Source per table."""
    with path.open("rb") as f:
        data = tomllib.load(f)
    sources = []
    for name, fields in data.items():
        csv = fields.pop("csv", None)
        conversion = CsvConversion(**csv) if csv is not None else None
        sources.append(Source(name=name, csv=conversion, **fields))
    return sources


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file, reading it in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(source: Source, dest: Path) -> Path:
    """Download a source into ``dest/<name>/`` unless a verified copy exists.

    The file is first written to a ``.part`` file and renamed only after the
    checksum matches, so a failed or tampered download never looks valid.
    Zip archives are extracted next to the downloaded file, before the rename:
    if the extraction is interrupted, the next run starts again.
    """
    folder = dest / source.name
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.filename

    if target.exists() and sha256_of(target) == source.sha256:
        logger.info("%s: already downloaded, checksum ok", source.name)
        return target

    partial = target.with_name(target.name + ".part")
    logger.info("%s: downloading %s", source.name, source.url)
    try:
        with (
            urllib.request.urlopen(source.url, timeout=DOWNLOAD_TIMEOUT_S) as response,
            partial.open("wb") as f,
        ):
            while chunk := response.read(CHUNK_SIZE):
                f.write(chunk)
        actual = sha256_of(partial)
        if actual != source.sha256:
            raise ChecksumError(
                f"{source.name}: expected sha256 {source.sha256}, got {actual}"
            )
        if zipfile.is_zipfile(partial):
            with zipfile.ZipFile(partial) as archive:
                archive.extractall(folder)
            logger.info("%s: extracted into %s", source.name, folder)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def convert_excel(folder: Path) -> list[Path]:
    """Convert every ``.xlsx`` in ``folder`` to a Parquet file next to it.

    Column types are inferred from all rows, not only the first ones: otherwise a
    column whose first rows look numeric (such as invoice numbers) would turn
    later text values like ``C536379`` into nulls without any error.
    Existing Parquet files are kept, so a second run does no work.
    """
    converted = []
    for excel in sorted(folder.glob("*.xlsx")):
        parquet = excel.with_suffix(".parquet")
        if not parquet.exists():
            logger.info("%s: converting to Parquet", excel.name)
            write_parquet_atomically(
                pl.read_excel(excel, infer_schema_length=None), parquet
            )
        converted.append(parquet)
    return converted


def write_parquet_atomically(df: pl.DataFrame, parquet: Path) -> None:
    """Write through a ``.part`` file, so a failed write never looks complete."""
    partial = parquet.with_name(parquet.name + ".part")
    try:
        df.write_parquet(partial)
        partial.replace(parquet)
    finally:
        partial.unlink(missing_ok=True)


def read_headerless_csv(path: Path, conversion: CsvConversion) -> pl.DataFrame:
    """Read a CSV with no header row and spaces around its values.

    Every value is first read as text and stripped: read directly, " 77516"
    would not be a number. The stripped table is then read again, so the column
    types are inferred from every row, as for Excel, with ``null_values`` as
    null. Blank lines (a trailing one in adult.data) become rows of nulls and
    are dropped.
    """
    raw = pl.read_csv(
        path, has_header=False, new_columns=conversion.columns, infer_schema=False
    )
    stripped = raw.with_columns(pl.all().str.strip_chars()).filter(
        pl.any_horizontal(pl.all().is_not_null())
    )
    buffer = io.BytesIO()
    stripped.write_csv(buffer)
    buffer.seek(0)
    return pl.read_csv(
        buffer, null_values=conversion.null_values, infer_schema_length=None
    )


def convert_csv(folder: Path, conversion: CsvConversion) -> Path:
    """Convert the CSV described by ``conversion`` to a Parquet file next to it.

    An existing Parquet file is kept, so a second run does no work.
    """
    csv = folder / conversion.file
    parquet = csv.with_suffix(".parquet")
    if not parquet.exists():
        logger.info("%s: converting to Parquet", csv.name)
        write_parquet_atomically(read_headerless_csv(csv, conversion), parquet)
    return parquet


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: download every source in the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for source in load_manifest(args.manifest):
        fetch(source, args.dest)
        convert_excel(args.dest / source.name)
        if source.csv is not None:
            convert_csv(args.dest / source.name, source.csv)


if __name__ == "__main__":
    main()
