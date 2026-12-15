"""Verify the self-hosted split run against FR-04's acceptance criterion.

Two checks, both read-only:

1. every document variant in the split is either a prediction or a recorded
   failure (``schema_validity.json``), and nothing outside the split appears;
2. when ``--frontier-run`` is given, the local run uses the same split,
   variants, prompt version and correction cap as the frontier run.

The JSON report goes to stdout; diagnostics go to stderr. Exit code ``0`` means
both checks passed, ``1`` means the run is incomplete or not comparable, and
``2`` means the inputs could not be read.

Usage:
    uv run python scripts/verify_local_run.py \
        --split-dir data/splits/dev \
        --run-dir data/runs/llm-dev-qwen2.5-7b-instruct-awq \
        --frontier-run data/runs/llm-dev-deepseek-flash-v1 \
        --out data/runs/llm-dev-qwen2.5-7b-instruct-awq/coverage.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cdi.eval.local_run import (
    LocalRunError,
    check_run_coverage,
    compare_run_contract,
)

logger = logging.getLogger("cdi.eval.local_run")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Check that a local prediction run accounts for every document "
            "variant and matches the frontier run's prompt contract."
        ),
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split the run was extracted from (default data/splits/dev).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Prediction run written by `eval extract`.",
    )
    parser.add_argument(
        "--frontier-run",
        type=Path,
        default=None,
        help="Frontier run whose split, prompt and retry settings must match.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Also write the JSON report to this path.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    return parser


def run(args: argparse.Namespace) -> tuple[dict[str, object], bool]:
    """Run the checks and return the payload plus its pass/fail state."""
    coverage = check_run_coverage(args.split_dir, args.run_dir)
    payload: dict[str, object] = {"coverage": coverage.as_payload()}
    passed = coverage.complete
    if args.frontier_run is not None:
        contract = compare_run_contract(args.run_dir, args.frontier_run)
        payload["contract"] = contract.as_payload()
        passed = passed and contract.matches
    return payload, passed


def main(argv: list[str] | None = None) -> int:
    """Check the run and print the JSON report.

    Returns:
        ``0`` when complete and comparable, ``1`` when it is not, ``2`` when
        an input cannot be read.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(message)s")
    try:
        payload, passed = run(args)
    except (LocalRunError, OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    coverage = payload["coverage"]
    assert isinstance(coverage, dict)
    logger.info(
        "coverage: %s/%s accounted (%s predicted, %s failed, %s missing)",
        coverage["predicted"] + coverage["failed"],
        coverage["expected"],
        coverage["predicted"],
        coverage["failed"],
        len(coverage["missing"]),
    )
    contract = payload.get("contract")
    if isinstance(contract, dict):
        logger.info(
            "contract: %s (%d mismatch(es))",
            "matches" if contract["matches"] else "differs",
            len(contract["mismatches"]),
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
