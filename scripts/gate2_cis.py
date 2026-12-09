"""Gate 2 metric table with paired document-bootstrap confidence intervals.

The eval report gives point estimates. Gate 2 needs intervals, and the
evaluation design fixes the resampling unit: documents, not fields, because
fields inside one note are correlated (``docs/08-evaluation-design.md`` §6).
This script recomputes the headline metrics from the split's own scoring code
and resamples documents with replacement, using the same document draw for the
clean and degraded variants so every delta is paired.

It is a measurement aid, not a new eval artifact: the point estimates must
match ``report.json``, and the run it reads is a normal prediction run.

Usage:
    uv run python scripts/gate2_cis.py \
        --split-dir data/splits/dev \
        --run-dir data/runs/llm-dev-deepseek-flash-v1-replay \
        --out data/reports/llm-dev-deepseek-flash-v1/gate2_cis.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cdi.eval.harness import SplitGroundTruth, load_split_ground_truth, variant_tallies
from cdi.eval.predictions import (
    Variant,
    document_path,
    load_extraction,
    load_prediction_run,
)
from cdi.eval.scoring import Tally, macro_metrics, summarise
from cdi.extract import DocumentExtraction, FieldKey

CONFIDENCE = 0.95
RESAMPLES = 1000
SEED = 20260101

# (name, higher-is-better). The names match report.json where it has a value.
METRICS: tuple[tuple[str, bool], ...] = (
    ("macro_f1", True),
    ("micro_f1", True),
    ("presence_accuracy", True),
    ("critical_miss", False),
    ("weighted_miss_clinical", False),
    ("grounded_fraction", True),
    ("unsupported_claim_rate", False),
    ("negation_accuracy", True),
)


def _load_predictions(
    run_dir: Path,
    ground_truth: SplitGroundTruth,
    variant: Variant,
) -> dict[str, DocumentExtraction]:
    """Load the predictions a run wrote for one variant, skipping failures."""
    predictions: dict[str, DocumentExtraction] = {}
    for entry in ground_truth.manifest.documents:
        path = document_path(run_dir, variant, entry.document_id)
        if path.exists():
            predictions[entry.document_id] = load_extraction(
                path, document_id=entry.document_id, variant=variant
            )
    return predictions


def _per_document_tallies(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
) -> dict[str, dict[FieldKey, Tally]]:
    """Score each document variant on its own, keeping field counters."""
    by_document: dict[str, dict[FieldKey, Tally]] = {}
    for entry in ground_truth.manifest.documents:
        tallies = variant_tallies(ground_truth, predictions, variant, documents=[entry])
        by_field: dict[FieldKey, Tally] = {}
        for (_language, key), tally in tallies.items():
            by_field.setdefault(key, Tally()).merge(tally)
        by_document[entry.document_id] = by_field
    return by_document


def _metrics(by_document: Mapping[str, Mapping[FieldKey, Tally]], ids: Sequence[str]):
    """Pool the sampled documents and return every headline metric."""
    pooled: dict[FieldKey, Tally] = {}
    for document_id in ids:
        for key, tally in by_document[document_id].items():
            pooled.setdefault(key, Tally()).merge(tally)
    summary = summarise(pooled)
    macro = macro_metrics(summarise({key: tally}) for key, tally in pooled.items())
    values = {
        "macro_f1": macro.f1,
        "micro_f1": summary.f1,
        "presence_accuracy": summary.presence_accuracy,
        "critical_miss": summary.critical_miss,
        "weighted_miss_clinical": summary.weighted_miss.get("clinical"),
        "grounded_fraction": summary.grounded_fraction,
        "unsupported_claim_rate": summary.unsupported_claim_rate,
        "negation_accuracy": summary.negated_accuracy,
    }
    return values


def _quantile(values: Sequence[float], probability: float) -> float:
    """Return a linearly interpolated quantile (the type-7 definition)."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _interval(values: Sequence[float]) -> tuple[float, float]:
    """Return the two-sided percentile interval of one metric's resamples."""
    tail = (1.0 - CONFIDENCE) / 2.0
    return (
        _quantile(values, tail) * 100,
        _quantile(values, 1.0 - tail) * 100,
    )


def build_table(
    ground_truth: SplitGroundTruth,
    run_dir: Path,
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Bootstrap every metric on the run's documents and return the table."""
    run = load_prediction_run(run_dir)
    ids = [entry.document_id for entry in ground_truth.manifest.documents]
    per_variant = {}
    point = {}
    for variant in (Variant.CLEAN, Variant.DEGRADED):
        if variant not in run.variants:
            raise SystemExit(f"run {run.run_id!r} has no {variant.value} predictions")
        predictions = _load_predictions(run_dir, ground_truth, variant)
        per_variant[variant] = _per_document_tallies(ground_truth, predictions, variant)
        point[variant] = _metrics(per_variant[variant], ids)

    sampled: dict[str, dict[str, list[float]]] = {
        name: {"clean": [], "degraded": [], "delta": []} for name, _ in METRICS
    }
    rng = random.Random(seed)
    size = len(ids)
    for _ in range(resamples):
        sample = [ids[rng.randrange(size)] for _ in range(size)]
        clean = _metrics(per_variant[Variant.CLEAN], sample)
        degraded = _metrics(per_variant[Variant.DEGRADED], sample)
        for name, _ in METRICS:
            if clean[name] is not None:
                sampled[name]["clean"].append(clean[name])
            if degraded[name] is not None:
                sampled[name]["degraded"].append(degraded[name])
            if clean[name] is not None and degraded[name] is not None:
                sampled[name]["delta"].append(degraded[name] - clean[name])

    rows = []
    for name, higher_is_better in METRICS:
        row: dict[str, Any] = {
            "metric": name,
            "higher_is_better": higher_is_better,
            "clean": None,
            "degraded": None,
            "delta": None,
        }
        for variant, values in (
            ("clean", sampled[name]["clean"]),
            ("degraded", sampled[name]["degraded"]),
        ):
            if not values:
                continue
            low, high = _interval(values)
            row[variant] = {
                "estimate": point[Variant(variant)][name] * 100,
                "ci_low": low,
                "ci_high": high,
            }
        if sampled[name]["delta"]:
            low, high = _interval(sampled[name]["delta"])
            estimate = point[Variant.DEGRADED][name] - point[Variant.CLEAN][name]
            row["delta"] = {
                "estimate": estimate * 100,
                "ci_low": low,
                "ci_high": high,
            }
        rows.append(row)
    return {
        "run_id": run.run_id,
        "split": run.split.value,
        "confidence": CONFIDENCE,
        "resamples": resamples,
        "seed": seed,
        "documents": size,
        "metrics": rows,
    }


def render_markdown(table: Mapping[str, Any]) -> str:
    """Render the table as the Markdown block the docs quote."""
    lines = [
        "| Metric | Clean (95% CI) | Degraded (95% CI) | Δ degraded − clean (95% CI) |",
        "|---|---|---|---|",
    ]

    def cell(value: Mapping[str, float] | None) -> str:
        if value is None:
            return "—"
        return (
            f"{value['estimate']:.1f}% ({value['ci_low']:.1f}–{value['ci_high']:.1f})"
        )

    for row in table["metrics"]:
        name = row["metric"]
        direction = "higher is better" if row["higher_is_better"] else "lower is better"
        delta = row["delta"]
        delta_cell = (
            "—"
            if delta is None
            else (
                f"{delta['estimate']:+.1f} pp "
                f"({delta['ci_low']:+.1f} to {delta['ci_high']:+.1f})"
            )
        )
        lines.append(
            f"| {name} ({direction}) | {cell(row['clean'])} | "
            f"{cell(row['degraded'])} | {delta_cell} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Build the table and print it; optionally write the JSON artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits/dev"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    ground_truth = load_split_ground_truth(args.split_dir)
    table = build_table(
        ground_truth,
        args.run_dir,
        resamples=args.resamples,
        seed=args.seed,
    )
    print(render_markdown(table))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
