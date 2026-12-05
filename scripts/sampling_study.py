"""Estimate provider noise across uncached extraction runs (FE-10).

The replay cache makes every reported number reproducible by construction, but
it hides the provider's run-to-run variance. This script measures that variance
from N uncached runs over the same split prefix (``docs/08-evaluation-design.md``
§6): it scores each run on the documents it attempted, then reports the spread
of the headline metrics and how often the runs agree document by document and
field by field.

It is a measurement aid, not an eval artifact. The stored reports remain the
record for the replay regime; this JSON is the record for the noise estimate and
must never be quoted as a headline result.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cdi.eval.harness import load_split_ground_truth
from cdi.eval.predictions import (
    Variant,
    document_path,
    load_extraction,
    load_prediction_run,
)
from cdi.eval.scoring import normalise_value
from cdi.extract import ExtractedField, Presence

logger = logging.getLogger("cdi.eval.sampling_study")

NOISE_METRICS = (
    "macro_f1",
    "micro_f1",
    "precision",
    "recall",
    "presence_accuracy",
    "critical_miss",
    "weighted_miss_clinical",
    "valid_rate",
)


@dataclass(frozen=True, slots=True)
class NoiseStats:
    """Spread of one metric across the sampling runs.

    Attributes:
        values: The metric per run, in run order.
        mean: Arithmetic mean across runs.
        sd: Sample standard deviation (``n - 1``); ``None`` for a single run.
        minimum: Smallest observed value.
        maximum: Largest observed value.
        spread: ``maximum - minimum``, in the metric's own units.
    """

    values: tuple[float, ...]
    mean: float
    sd: float | None
    minimum: float
    maximum: float
    spread: float


@dataclass(slots=True)
class DocumentAgreement:
    """Document-level agreement across the runs.

    Attributes:
        documents: Manifest entries in the scored prefix.
        valid_in_all: Runs produced a prediction for the document in every run.
        validity_flips: Documents valid in some runs but not all.
        invalid_in_all: Documents no run produced a prediction for.
        identical_in_all: Among ``valid_in_all``, files byte-identical in
            every run.
    """

    documents: int
    valid_in_all: int
    validity_flips: int
    invalid_in_all: int
    identical_in_all: int


@dataclass(slots=True)
class FieldAgreement:
    """Field-level agreement over documents every run extracted.

    Attributes:
        documents: Documents compared (valid in all runs).
        instances: Field instances claimed by at least one run, counted per
            document.
        stable: Claimed by every run with an identical signature.
        claim_disagreements: Claimed by some runs but not all.
        value_disagreements: Claimed by every run but with a different
            presence or value.
        presence_disagreements: Subset of the value disagreements where the
            reported presence differs (e.g. present in one run, absent in
            another).
        evidence_disagreements: Subset of the stable instances whose cited
            evidence span still differs across runs. The extracted value agrees;
            the grounding does not, so "stable" is about what was extracted, not
            how it was justified.
    """

    documents: int
    instances: int
    stable: int
    claim_disagreements: int
    value_disagreements: int
    presence_disagreements: int
    evidence_disagreements: int


def _ratio(numerator: int, denominator: int) -> float:
    """Return ``numerator / denominator``, or zero when the denominator is 0."""
    return numerator / denominator if denominator else 0.0


def describe(values: Sequence[float]) -> NoiseStats:
    """Summarise a metric's values across runs.

    Args:
        values: One value per run. At least one value is required.

    Returns:
        The mean, sample standard deviation, range and extrema.

    Raises:
        ValueError: If ``values`` is empty.
    """
    if not values:
        raise ValueError("describe needs at least one value")
    ordered = tuple(values)
    return NoiseStats(
        values=ordered,
        mean=statistics.fmean(ordered),
        sd=statistics.stdev(ordered) if len(ordered) > 1 else None,
        minimum=min(ordered),
        maximum=max(ordered),
        spread=max(ordered) - min(ordered),
    )


def field_signature(field: ExtractedField) -> tuple[Presence, str | None]:
    """Return the comparable identity of one extracted field.

    Values are normalised with the harness's own comparison form so that a
    whitespace-only difference does not count as provider noise, while an accent
    difference still does (``normalise_value`` is deliberately accent-sensitive).

    Args:
        field: The extracted field to fingerprint.

    Returns:
        The presence and the normalised value, if any.
    """
    value = field.value
    return field.presence, None if value is None else normalise_value(value)


def _predictions_for_run(
    run_dir: Path, variant: Variant, document_ids: Sequence[str]
) -> dict[str, Any]:
    """Load the extractions a run holds for the given document ids."""
    predictions = {}
    for document_id in document_ids:
        path = document_path(run_dir, variant, document_id)
        if path.exists():
            predictions[document_id] = load_extraction(
                path, document_id=document_id, variant=variant
            )
    return predictions


def compare_documents(
    run_dirs: Sequence[Path],
    variant: Variant,
    document_ids: Sequence[str],
) -> tuple[DocumentAgreement, FieldAgreement]:
    """Compare one variant's predictions across the runs.

    Only the documents every run extracted are compared field by field: a
    document one run failed is a validity flip, and folding its fields into the
    field population would mix two different questions.

    Args:
        run_dirs: Prediction-run directories, in run order.
        variant: Variant to compare.
        document_ids: Scored manifest prefix.

    Returns:
        The document- and field-level agreement counts.
    """
    extractions = [
        _predictions_for_run(run_dir, variant, document_ids) for run_dir in run_dirs
    ]
    valid_in_all = [
        document_id
        for document_id in document_ids
        if all(document_id in predictions for predictions in extractions)
    ]
    byte_identical = 0
    for document_id in valid_in_all:
        blobs = {
            document_path(run_dir, variant, document_id).read_bytes()
            for run_dir in run_dirs
        }
        byte_identical += len(blobs) == 1

    documents = DocumentAgreement(
        documents=len(document_ids),
        valid_in_all=len(valid_in_all),
        validity_flips=sum(
            1
            for document_id in document_ids
            if 0 < sum(document_id in p for p in extractions) < len(extractions)
        ),
        invalid_in_all=sum(
            1
            for document_id in document_ids
            if not any(document_id in p for p in extractions)
        ),
        identical_in_all=byte_identical,
    )

    stable = 0
    claim_disagreements = 0
    value_disagreements = 0
    presence_disagreements = 0
    evidence_disagreements = 0
    instances = 0
    for document_id in valid_in_all:
        per_run = [predictions[document_id].fields for predictions in extractions]
        keys = {
            (field.resource_type, field.field_path, field.occurrence_index)
            for fields in per_run
            for field in fields
        }
        instances += len(keys)
        for resource_type, field_path, occurrence in keys:
            matches = [
                field
                for fields in per_run
                for field in fields
                if (field.resource_type, field.field_path, field.occurrence_index)
                == (resource_type, field_path, occurrence)
            ]
            signatures = [field_signature(field) for field in matches]
            if len(signatures) < len(per_run):
                claim_disagreements += 1
            elif len(set(signatures)) > 1:
                value_disagreements += 1
                if len({presence for presence, _ in signatures}) > 1:
                    presence_disagreements += 1
            else:
                stable += 1
                spans = {
                    None
                    if field.evidence is None
                    else (field.evidence.start, field.evidence.end)
                    for field in matches
                }
                if len(spans) > 1:
                    evidence_disagreements += 1

    fields = FieldAgreement(
        documents=len(valid_in_all),
        instances=instances,
        stable=stable,
        claim_disagreements=claim_disagreements,
        value_disagreements=value_disagreements,
        presence_disagreements=presence_disagreements,
        evidence_disagreements=evidence_disagreements,
    )
    return documents, fields


def _variant_metrics(run_dir: Path, split_dir: Path, limit: int) -> dict[str, Any]:
    """Score every variant of one run on the attempted prefix.

    ``score_subset.measure`` is imported lazily: it lives in ``scripts/`` and is
    only importable when the repository root is on ``sys.path`` (the documented
    ``uv run python scripts/...`` invocation satisfies that).

    Args:
        run_dir: Prediction-run directory.
        split_dir: Split the run targets.
        limit: Documents per variant the run attempted.

    Returns:
        Metrics keyed by variant name.
    """
    from score_subset import measure

    return {
        row.variant: {
            **asdict(row),
            "valid_rate": _ratio(row.scored, row.documents),
        }
        for row in measure(split_dir, run_dir, limit)
    }


def collect(run_dirs: Sequence[Path], split_dir: Path, limit: int) -> dict[str, Any]:
    """Build the provider-noise report for the given runs.

    Args:
        run_dirs: Prediction-run directories, in run order.
        split_dir: Split the runs target.
        limit: Documents per variant every run attempted.

    Returns:
        A JSON-ready report.

    Raises:
        ValueError: If fewer than two runs are given, a run targets another
            split, or the runs disagree on variants.
    """
    if len(run_dirs) < 2:
        raise ValueError("a noise estimate needs at least two runs")
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    ground_truth = load_split_ground_truth(split_dir)
    runs = [load_prediction_run(run_dir) for run_dir in run_dirs]
    for run in runs:
        if run.split is not ground_truth.manifest.split:
            raise ValueError(
                f"run {run.run_id!r} targets {run.split.value!r}, but "
                f"{split_dir} is the {ground_truth.manifest.split.value!r} split"
            )
    variants = runs[0].variants
    if any(run.variants != variants for run in runs):
        raise ValueError("the runs do not cover the same variants")

    document_ids = [
        entry.document_id for entry in ground_truth.manifest.documents[:limit]
    ]
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": ground_truth.manifest.split.value,
        "limit": limit,
        "runs": [
            {
                "run_id": run.run_id,
                "run_dir": str(run_dir),
                "predictor": run.predictor,
                "regime": run.regime.value,
                "variant_metrics": _variant_metrics(run_dir, split_dir, limit),
            }
            for run, run_dir in zip(runs, run_dirs, strict=True)
        ],
        "noise": {},
        "documents": {},
        "fields": {},
    }
    for variant in variants:
        name = variant.value
        metrics = [run["variant_metrics"][name] for run in report["runs"]]
        report["noise"][name] = {
            metric: asdict(describe([row[metric] for row in metrics]))
            for metric in NOISE_METRICS
            if all(row.get(metric) is not None for row in metrics)
        }
        documents, fields = compare_documents(run_dirs, variant, document_ids)
        report["documents"][name] = asdict(documents)
        report["fields"][name] = asdict(fields)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    """Render the report as a Markdown summary table.

    Args:
        report: The output of :func:`collect`.

    Returns:
        A Markdown document with the per-run metrics and their spread.
    """
    lines = [
        f"# Provider noise — {report['split']} prefix, "
        f"{report['limit']} documents per variant",
        "",
        f"Generated {report['generated_at']} from {len(report['runs'])} runs.",
        "",
    ]
    for variant, metrics in report["noise"].items():
        lines += [
            f"## {variant}",
            "",
            "| metric | runs | mean | sd | min | max | spread |",
            "|---|---|---|---|---|---|---|",
        ]
        for metric, stats in metrics.items():
            values = ", ".join(f"{value:.4f}" for value in stats["values"])
            sd = "—" if stats["sd"] is None else f"{stats['sd']:.4f}"
            lines.append(
                f"| {metric} | {values} | {stats['mean']:.4f} | {sd} | "
                f"{stats['minimum']:.4f} | {stats['maximum']:.4f} | "
                f"{stats['spread']:.4f} |"
            )
        documents = report["documents"][variant]
        fields = report["fields"][variant]
        lines += [
            "",
            f"Documents: {documents['documents']}, valid in every run "
            f"{documents['valid_in_all']}, validity flips "
            f"{documents['validity_flips']}, invalid in every run "
            f"{documents['invalid_in_all']}, byte-identical across runs "
            f"{documents['identical_in_all']}.",
            "",
            f"Fields over the {fields['documents']} documents every run "
            f"extracted: {fields['instances']} instances, "
            f"{fields['stable']} stable, {fields['claim_disagreements']} claimed "
            f"by some runs only, {fields['value_disagreements']} with a different "
            f"value ({fields['presence_disagreements']} of them a presence flip), "
            f"{fields['evidence_disagreements']} stable values with a different "
            f"evidence span.",
            "",
        ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Estimate provider noise from N uncached extraction runs over the "
            "same split prefix."
        )
    )
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        required=True,
        help="Prediction-run directory; repeat once per run, in run order.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Write the report JSON here (default: print it).",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        help="Write the Markdown summary here.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, collect the report and write or print it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        report = collect(args.run, args.split_dir, args.limit)
    except (ValueError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(render_markdown(report) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
