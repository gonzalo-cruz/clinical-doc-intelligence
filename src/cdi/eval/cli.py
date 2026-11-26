"""Command-line entry point behind ``uv run eval``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from cdi import __version__

PROG = "eval"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``uv run eval``.

    Returns:
        A parser with the options the harness supports so far. Subcommands for
        the individual scoring steps arrive with the evaluation harness itself.
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Score predictions against ground truth and report field metrics, "
            "critical-field miss, coverage and review volume."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``eval`` command.

    Args:
        argv: Arguments to parse. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    if not args:
        parser.print_help()
        return 0
    parser.parse_args(args)
    return 0
