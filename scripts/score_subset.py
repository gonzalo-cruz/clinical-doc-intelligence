"""Score the documents a partial prediction run attempted (analysis aid).

``uv run eval score`` scores a run against the whole split, so a run made with
``--limit`` is reported with the unattempted documents as missing. That is right
for the run's own validity report and misleading for reading its F1: the
population stays at every document variant in the split while only a prefix was
attempted. This script narrows the population to the manifest entries the run
attempted, using the harness's own per-document scoring, and prints summary and
macro F1 per variant.

It is a measurement aid, not an eval artifact: the headline numbers remain the
full-split reports. It answers one question — did the loop change F1 on the
documents both runs tried — and a partial run should never be quoted without
that limit.

Usage:
    uv run python scripts/score_subset.py \
        --split-dir data/splits/dev --run-dir data/runs/b1-dev50 --limit 50
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from cdi.eval.harness import load_split_ground_truth, variant_tallies
from cdi.eval.predictions import (
    Variant,
    document_path,
    load_extraction,
    load_prediction_run,
)
from cdi.eval.scoring import Tally, macro_metrics, summarise
from cdi.eval.splits import SplitDocument
from cdi.extract import DocumentExtraction, FieldKey, WeightScheme

logger = logging.getLogger("cdi.eval.score_subset")


@dataclass(frozen=True, slots=True)
class VariantMetrics:
    """One variant's headline metrics over the attempted documents."""

    variant: str
    documents: int
    scored: int
    failures: int
    macro_f1: float | None
    micro_f1: float | None
    precision: float | None
    recall: float | None
    presence_accuracy: float | None
    critical_miss: float | None
    weighted_miss_clinical: float | None
    fabricated: int


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Score a prediction run on the manifest prefix it attempted "
            "(the same prefix --limit selects for extraction)."
        )
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        required=True,
        help="Split directory, e.g. data/splits/dev.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Prediction run directory written by eval extract.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        required=True,
        help="Documents per variant the run attempted (eval extract --limit).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print one JSON object instead of the table.",
    )
    return parser


def collect_predictions(
    run_dir: Path, variant: Variant, entries: Sequence[SplitDocument]
) -> dict[str, DocumentExtraction]:
    """Return the extractions the run holds for the given manifest entries."""
    predictions = {}
    for entry in entries:
        path = document_path(run_dir, variant, entry.document_id)
        if path.exists():
            predictions[entry.document_id] = load_extraction(
                path, document_id=entry.document_id, variant=variant
            )
    return predictions


def measure(split_dir: Path, run_dir: Path, limit: int) -> list[VariantMetrics]:
    """Score each run variant on the attempted prefix and return its metrics.

    Raises:
        ValueError: If ``limit`` is not a positive integer.
        PredictionError: If the run cannot be read or names another split.
    """
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    ground_truth = load_split_ground_truth(split_dir)
    run = load_prediction_run(run_dir)
    if run.split is not ground_truth.manifest.split:
        raise ValueError(
            f"run {run.run_id!r} targets {run.split.value!r}, "
            f"but {split_dir} is the {ground_truth.manifest.split.value!r} split"
        )
    entries = ground_truth.manifest.documents[:limit]
    rows: list[VariantMetrics] = []
    for variant in (item for item in Variant if item in run.variants):
        predictions = collect_predictions(run_dir, variant, entries)
        tallies = variant_tallies(ground_truth, predictions, variant, documents=entries)
        by_field: dict[FieldKey, Tally] = {}
        for (_language, key), tally in tallies.items():
            by_field.setdefault(key, Tally()).merge(tally)
        summary = summarise(by_field)
        macro = macro_metrics(
            summarise({key: value}) for key, value in by_field.items()
        )
        weighted = summary.weighted_miss.get(WeightScheme.CLINICAL)
        rows.append(
            VariantMetrics(
                variant=variant.value,
                documents=len(entries),
                scored=len(predictions),
                failures=len(entries) - len(predictions),
                macro_f1=macro.f1,
                micro_f1=summary.f1,
                precision=summary.precision,
                recall=summary.recall,
                presence_accuracy=summary.presence_accuracy,
                critical_miss=summary.critical_miss,
                weighted_miss_clinical=weighted,
                fabricated=summary.fabricated,
            )
        )
    return rows


def _percent(value: float | None) -> str:
    """Format a rate as a percentage, or a dash when it is undefined."""
    return "—" if value is None else f"{value * 100:.1f}%"


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, measure and print the subset metrics."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        rows = measure(args.split_dir, args.run_dir, args.limit)
    except (ValueError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    if args.json:
        print(json.dumps([asdict(row) for row in rows], indent=2, sort_keys=True))
        return 0
    print(
        f"{'variant':9s} {'docs':>4s} {'scored':>6s} {'failed':>6s} "
        f"{'macroF1':>8s} {'microF1':>8s} {'P':>6s} {'R':>6s} "
        f"{'presence':>8s} {'critMiss':>8s} {'wmiss':>6s}"
    )
    for row in rows:
        print(
            f"{row.variant:9s} {row.documents:4d} {row.scored:6d} "
            f"{row.failures:6d} {_percent(row.macro_f1):>8s} "
            f"{_percent(row.micro_f1):>8s} {_percent(row.precision):>6s} "
            f"{_percent(row.recall):>6s} {_percent(row.presence_accuracy):>8s} "
            f"{_percent(row.critical_miss):>8s} "
            f"{_percent(row.weighted_miss_clinical):>6s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
