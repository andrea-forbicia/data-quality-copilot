"""Run a JSON rule file on a dataset and write the violations report.

Usage: ``python -m dq_copilot.report DATASET RULES [--null-values NA ...]
[--format markdown|json] [--out PATH] [--explain]``

With ``--explain`` the LLM set in the ``DQ_`` settings explains every failed
rule, and every call is written to the call log. If the LLM cannot be reached,
the report is still written, with the reason in ``explanation_error`` instead of
the explanations, and the exit status is 1.
"""

import argparse
import logging
import sys
from pathlib import Path

from dq_copilot.llm.client import LlmError
from dq_copilot.profiling.profile import read_dataset
from dq_copilot.report.explained import add_explanations
from dq_copilot.report.report import build_report, to_markdown
from dq_copilot.rules.engine import run_rules
from dq_copilot.rules.models import load_rules
from dq_copilot.settings import Settings

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="CSV or Parquet file")
    parser.add_argument("rules", type=Path, help="JSON rule file")
    parser.add_argument(
        "--null-values",
        nargs="+",
        metavar="MARKER",
        help="CSV markers that mean missing, for example NA",
    )
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument(
        "--out", type=Path, help="write the report here instead of standard output"
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="ask the LLM (DQ_ settings) to explain every failed rule",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Validate the rules first: a broken rule file should fail before the data
    # is read.
    rule_set = load_rules(args.rules)
    df = read_dataset(args.dataset, args.null_values)
    report = build_report(args.dataset.name, df, run_rules(df, rule_set))
    status = 0
    if args.explain:
        settings = Settings()
        try:
            report = add_explanations(report, settings)
        except LlmError as error:
            # The rule results are still worth writing; the exit status says
            # that the explanations are missing.
            logger.error("no explanations: %s", error)
            report = report.model_copy(
                update={"explanations": [], "explanation_error": str(error)}
            )
            status = 1
    if args.format == "json":
        text = report.model_dump_json(indent=2) + "\n"
    else:
        text = to_markdown(report)

    if args.out:
        args.out.write_text(text)
        logger.info("%s: report written to %s", args.dataset, args.out)
    else:
        sys.stdout.write(text)
    if status:
        sys.exit(status)


if __name__ == "__main__":
    main()
