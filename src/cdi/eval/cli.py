"""Command-line entry point behind ``uv run eval``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cdi import __version__
from cdi.eval.harness import HarnessError, evaluate
from cdi.eval.predictions import PredictionError
from cdi.eval.report import write_report
from cdi.eval.splits import (
    DEFAULT_LANGUAGES,
    DEFAULT_SPLIT_SIZES,
    SPLIT_ORDER,
    SplitError,
    SplitName,
    build_split_corpus,
    read_corpus_manifest,
)
from cdi.extract import ClinicalRecord, Language
from cdi.ingest import record_from_bundle

PROG = "eval"

logger = logging.getLogger("cdi.eval")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``uv run eval``.

    Returns:
        A parser with the ``splits`` and ``score`` subcommands.
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Score predictions against ground truth and report field metrics, "
            "critical-field miss and integrity counts."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command")

    splits = subparsers.add_parser(
        "splits",
        help="Build the dev/calibration/golden/pool splits and their manifests.",
        description=(
            "Partition the corpus by patient, then render and degrade every "
            "document variant under one shared degradation config."
        ),
    )
    splits.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/synthetic"),
        help="Corpus directory with fhir/ and manifest.json (default data/synthetic).",
    )
    splits.add_argument(
        "--out",
        type=Path,
        default=Path("data/splits"),
        help="Destination for the split trees (default data/splits).",
    )
    splits.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Corpus seed; defaults to the seed in the corpus manifest.",
    )
    splits.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Seed for the patient ordering; defaults to the corpus seed.",
    )
    splits.add_argument(
        "--render-seed",
        type=int,
        default=None,
        help="Seed for template variation; defaults to the corpus seed.",
    )
    splits.add_argument(
        "--languages",
        nargs="+",
        choices=tuple(language.value for language in Language),
        default=[language.value for language in DEFAULT_LANGUAGES],
        help="Document languages to build (default es en).",
    )
    splits.add_argument(
        "--size",
        action="append",
        default=[],
        metavar="SPLIT=N",
        help=(
            "Override a fixed split size, e.g. --size dev=2 --size calibration=2 "
            "--size golden=1. Repeatable."
        ),
    )
    splits.add_argument(
        "--force",
        action="store_true",
        help="Replace existing split manifests.",
    )
    splits.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    score = subparsers.add_parser(
        "score",
        help="Score a prediction run and write report.json + report.md.",
        description=(
            "Pair a prediction run with a split's cached ground truth and "
            "report field metrics. Reads local files only; never calls a model."
        ),
    )
    score.add_argument(
        "--split-dir",
        type=Path,
        required=True,
        help="One split directory, e.g. data/splits/dev.",
    )
    score.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Prediction run directory with manifest.json and clean/degraded/.",
    )
    score.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report directory (default data/reports/<run-id>).",
    )
    score.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    return parser


def _parse_sizes(values: Sequence[str]) -> dict[SplitName, int] | None:
    """Parse repeated ``SPLIT=N`` overrides into a size mapping.

    Raises:
        SplitError: On a malformed override, an unknown split or the pool.
    """
    if not values:
        return None
    sizes = dict(DEFAULT_SPLIT_SIZES)
    for value in values:
        name, separator, count = value.partition("=")
        if not separator or not name or not count:
            raise SplitError(f"expected SPLIT=N, got {value!r}")
        try:
            split = SplitName(name)
        except ValueError as exc:
            allowed = ", ".join(item.value for item in SplitName)
            raise SplitError(f"unknown split {name!r}; choose from {allowed}") from exc
        if split is SplitName.POOL:
            raise SplitError("the pool takes the remainder and has no size")
        try:
            number = int(count)
        except ValueError as exc:
            raise SplitError(f"split size must be an integer, got {count!r}") from exc
        sizes[split] = number
    return sizes


def _load_records(
    corpus_dir: Path,
) -> tuple[dict[str, Any], dict[str, ClinicalRecord]]:
    """Load and validate every episode in a generated corpus.

    Args:
        corpus_dir: Directory written by ``scripts/generate_data.py``.

    Returns:
        The corpus manifest and records keyed by patient id.

    Raises:
        SplitError: If the corpus is missing, empty or inconsistent.
    """
    manifest = read_corpus_manifest(corpus_dir)
    fhir_dir = corpus_dir / "fhir"
    paths = sorted(fhir_dir.glob("*.json"))
    if not paths:
        raise SplitError(f"no FHIR bundles under {fhir_dir}")
    if len(paths) != manifest["patients"]:
        raise SplitError(
            f"{len(paths)} bundles under {fhir_dir} but the manifest says "
            f"{manifest['patients']}"
        )

    records = {}
    for path in paths:
        try:
            bundle = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SplitError(f"{path} is not valid JSON: {exc}") from exc
        records[path.stem] = record_from_bundle(bundle)
    return manifest, records


def _run_splits(args: argparse.Namespace) -> int:
    """Build and write the splits for one corpus."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    try:
        manifest, records = _load_records(args.corpus)
        seed = (
            args.seed if args.seed is not None else int(manifest["parameters"]["seed"])
        )
        corpus = build_split_corpus(
            records,
            seed=seed,
            generator=manifest["generator"],
            generator_version=manifest["version"],
            split_seed=args.split_seed,
            render_seed=args.render_seed,
            languages=tuple(Language(value) for value in args.languages),
            sizes=_parse_sizes(args.size),
            corpus_sha256=manifest["corpus_sha256"],
        )
        corpus.write(args.out, force=args.force)
    except SplitError as exc:
        logger.error("%s", exc)
        return 1

    for split in SPLIT_ORDER:
        item = corpus.manifests[split]
        logger.info(
            "%-11s %3d patients  %3d documents",
            split.value,
            item.patient_count,
            item.document_count,
        )
    return 0


def _run_score(args: argparse.Namespace) -> int:
    """Score one prediction run and write its two report artifacts."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    try:
        report = evaluate(args.split_dir, args.predictions)
    except (HarnessError, PredictionError) as exc:
        logger.error("%s", exc)
        return 1

    out_dir = args.out if args.out is not None else Path("data/reports") / report.run_id
    try:
        json_path, markdown_path = write_report(report, out_dir)
    except OSError as exc:
        logger.error("could not write the report: %s", exc)
        return 1

    for variant in report.variants:
        logger.info(
            "%-8s %3d/%3d documents  macro F1 %6s  critical miss %6s  missing %d",
            variant.variant.value,
            variant.documents_scored,
            variant.documents_expected,
            _format_rate(variant.macro.f1),
            _format_rate(variant.summary.critical_miss),
            len(variant.documents_missing),
        )
    logger.info("wrote %s and %s", json_path, markdown_path)
    return 0


def _format_rate(value: float | None) -> str:
    """Render a 0–1 rate for the CLI summary."""
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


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
    parsed = parser.parse_args(args)
    if parsed.command == "splits":
        return _run_splits(parsed)
    if parsed.command == "score":
        return _run_score(parsed)
    parser.print_help()
    return 0
