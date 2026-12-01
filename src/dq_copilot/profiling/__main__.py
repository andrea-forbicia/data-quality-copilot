"""Profile a dataset and write the compact JSON that the LLM will read.

Usage: ``python -m dq_copilot.profiling FILE [--null-values NA ...] [--out PATH]``
"""

import argparse
import logging
import sys
from pathlib import Path

from dq_copilot.profiling.llm_view import to_llm_json
from dq_copilot.profiling.profile import profile_dataframe, read_dataset

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path, help="CSV or Parquet file")
    parser.add_argument(
        "--null-values",
        nargs="+",
        metavar="MARKER",
        help="CSV markers that mean missing, for example NA",
    )
    parser.add_argument(
        "--out", type=Path, help="write the JSON here instead of standard output"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    profile = profile_dataframe(read_dataset(args.file, args.null_values))
    text = to_llm_json(profile)
    if args.out:
        args.out.write_text(text + "\n")
        logger.info("%s: profile written to %s", args.file, args.out)
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
