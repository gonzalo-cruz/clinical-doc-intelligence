"""Query the CIE-10-ES retrieval index from the command line.

Usage:
    uv run python -m cdi.code --query "hipertensión arterial esencial" --k 5
    uv run python -m cdi.code --query "EPOC" --json

The index is built by ``scripts/build_coding_index.py --download``; this entry
point is the smoke test for the retrieval stage and prints each code with its
official description and score.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from cdi.code.retrieval import DEFAULT_TOP_K, CodeIndex
from cdi.code.terminology import (
    DEFAULT_INDEX_PATH,
    TerminologyError,
    load_artifact,
)

PROG = "cdi.code"

logger = logging.getLogger("cdi.code")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        A parser accepting one query and the index parameters.
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Retrieve CIE-10-ES diagnosis codes for a condition mention. "
            "Every returned code exists in the official table."
        ),
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Condition mention, e.g. 'hipertensión arterial esencial'.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Maximum candidates (default {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Index artifact (default {DEFAULT_INDEX_PATH}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print candidates as JSON instead of a table.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one retrieval query.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status: 0 on success, 2 on a missing or invalid index.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.k <= 0:
        parser.error("--k must be positive")
    try:
        index = CodeIndex(load_artifact(args.index))
    except TerminologyError as error:
        logger.error("%s", error)
        return 2
    candidates = index.retrieve(args.query, k=args.k)
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "code": candidate.code,
                        "description": candidate.description,
                        "score": round(candidate.score, 4),
                    }
                    for candidate in candidates
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if not candidates:
        print(f"no candidates for {args.query!r}")
        return 0
    for rank, candidate in enumerate(candidates, start=1):
        print(
            f"{rank}. {candidate.code:<8} {candidate.description} "
            f"(score {candidate.score:.2f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
