"""Baselines B1–B3 on one split, with paired document-bootstrap intervals (F3-06).

The evaluation design defines four baseline rows
(``docs/08-evaluation-design.md`` §5). The module measures the three learned
ones on the **same documents**:

- **B1** — one zero-shot extraction call per note, no validation or
  self-correction (``eval extract --max-retries 0``).
- **B2** — the same call plus FHIR validation and the capped self-correction
  loop.
- **B3** — B2's extraction behind the fitted Mondrian review policy. The policy
  does not change extraction, so its macro F1 is B2's; what it adds is field
  coverage after review, the critical miss that survives review and the review
  volume it costs.

Every row is scored on every document in the manifest. A note the run failed to
extract is a failure, not a missing row: the harness contract (D43) and the
conformal population both count it as wrong, so the rows stay paired even when
their schema-valid rates differ.

The bootstrap resamples **documents**, not fields, and uses one draw for every
row and variant, so each delta is paired. Fields inside one note are correlated
(``docs/08-evaluation-design.md`` §6).

The table can be built from a calibration run or, for a frozen benchmark
release, from the fitted :class:`~cdi.conformal.MondrianCalibration` artifact.
Scoring never changes with the source, so a release can ship the thresholds and
skip the 600-document calibration split.

Usage (command line entry point):
    uv run python scripts/baseline_table.py \
        --b1-run data/runs/b1-dev-deepseek-flash-v1 \
        --b2-run data/runs/llm-dev-deepseek-flash-v1-replay \
        --calibration-run data/runs/llm-calibration-deepseek-flash-v1 \
        --out data/reports/baselines-dev
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cdi.conformal import (
    MondrianCalibration,
    collect_outcomes,
    decision_for,
    fit_calibration,
    load_run,
)
from cdi.conformal.calibration import Decision
from cdi.eval.harness import (
    SplitGroundTruth,
    expected_fields,
    load_split_ground_truth,
)
from cdi.eval.predictions import Variant
from cdi.eval.scoring import FieldInstance, score_document
from cdi.extract import (
    CriticalityStratum,
    DocumentExtraction,
    FieldKey,
    Language,
    Presence,
)

CONFIDENCE = 0.95
RESAMPLES = 1000
SEED = 20260101
ALPHA = 0.1
VARIANTS = (Variant.CLEAN, Variant.DEGRADED)


@dataclass(frozen=True, slots=True)
class DocumentStats:
    """One note variant's counts for one baseline row."""

    fields: int = 0
    covered: int = 0
    accepted: int = 0
    critical_stated: int = 0
    critical_wrong: int = 0
    critical_resolved: int = 0

    def __add__(self, other: DocumentStats) -> DocumentStats:
        """Merge two documents' counts."""
        return DocumentStats(
            fields=self.fields + other.fields,
            covered=self.covered + other.covered,
            accepted=self.accepted + other.accepted,
            critical_stated=self.critical_stated + other.critical_stated,
            critical_wrong=self.critical_wrong + other.critical_wrong,
            critical_resolved=self.critical_resolved + other.critical_resolved,
        )


@dataclass(frozen=True, slots=True)
class FieldCounts:
    """The three counters a field path's F1 needs inside one document."""

    stated: int = 0
    predicted: int = 0
    correct: int = 0


_EMPTY_COUNTS = FieldCounts()


@dataclass(frozen=True, slots=True)
class RowInput:
    """Everything one baseline contributes to the paired table."""

    name: str
    adds: str
    run_id: str
    predictor: str
    review_policy: bool
    macro: Mapping[Variant, Mapping[str, dict[FieldKey, FieldCounts]]]
    stats: Mapping[Variant, Mapping[str, DocumentStats]]
    missing: Mapping[Variant, int]


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with a percentile bootstrap interval."""

    estimate: float
    low: float
    high: float


@dataclass
class RowResult:
    """One baseline row after point estimates and intervals."""

    name: str
    adds: str
    run_id: str
    predictor: str
    review_policy: bool
    missing: dict[str, int] = field(default_factory=dict)
    variants: dict[str, dict[str, Any]] = field(default_factory=dict)


def _field_columns(
    per_document: Mapping[str, Mapping[FieldKey, FieldCounts]],
    ids: Sequence[str],
    fields: Sequence[FieldKey],
) -> dict[FieldKey, tuple[FieldCounts, ...]]:
    """Lay per-document counters out as one column vector per field path."""
    return {
        key: tuple(
            per_document[document_id].get(key, _EMPTY_COUNTS) for document_id in ids
        )
        for key in fields
    }


def _f1(stated: int, predicted: int, correct: int) -> float | None:
    """Return one field path's F1, matching ``cdi.eval.scoring``."""
    if stated <= 0:
        return None
    recall = correct / stated
    precision = correct / predicted if predicted else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _macro_f1(
    fields: Sequence[FieldKey],
    columns: Mapping[FieldKey, Sequence[FieldCounts]],
    weights: Sequence[int],
) -> float | None:
    """Return macro F1 for one resample, or ``None`` if no field is stated."""
    scores: list[float] = []
    for key in fields:
        stated = predicted = correct = 0
        for weight, counts in zip(weights, columns[key], strict=True):
            if weight:
                stated += weight * counts.stated
                predicted += weight * counts.predicted
                correct += weight * counts.correct
        score = _f1(stated, predicted, correct)
        if score is not None:
            scores.append(score)
    if not scores:
        return None
    return sum(scores) / len(scores)


def _weighted_sum(values: Sequence[int], weights: Sequence[int]) -> int:
    """Sum one per-document counter under a resample's document weights."""
    return sum(weight * value for weight, value in zip(weights, values, strict=True))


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


def _interval(values: Sequence[float | None], estimate: float) -> Interval:
    """Return the two-sided percentile interval of one metric's resamples."""
    usable = [value for value in values if value is not None]
    if not usable:
        raise ValueError("an interval needs at least one defined resample")
    tail = (1.0 - CONFIDENCE) / 2.0
    return Interval(
        estimate=estimate,
        low=_quantile(usable, tail),
        high=_quantile(usable, 1.0 - tail),
    )


def _macro_counts(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
) -> dict[str, dict[FieldKey, FieldCounts]]:
    """Score each document's field paths into compact per-field counters."""
    counts: dict[str, dict[FieldKey, FieldCounts]] = {}
    for entry in ground_truth.manifest.documents:
        document_id = entry.document_id
        tallies: dict[tuple[Language, FieldKey], Any] = {}
        score_document(
            expected_fields(
                ground_truth.documents[document_id],
                ground_truth.labels[document_id][variant],
                language=entry.language,
            ),
            predictions.get(document_id),
            entry.language,
            ground_truth.texts[document_id][variant],
            tallies,
        )
        by_field: dict[FieldKey, FieldCounts] = {}
        for (_, key), tally in tallies.items():
            row = by_field.get(key, FieldCounts())
            by_field[key] = FieldCounts(
                stated=row.stated + tally.gt_stated,
                predicted=row.predicted + tally.predicted_present,
                correct=row.correct + tally.correct,
            )
        counts[document_id] = by_field
    return counts


def _outcome_stats(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
    calibration: MondrianCalibration,
    *,
    review_policy: bool,
) -> dict[str, DocumentStats]:
    """Score one variant into per-document coverage and critical counts.

    The population is the conformal one: every evaluable label (an absent label
    included) plus every fabricated claim. It is the same population B3's
    coverage uses, so B1 and B2 are not measured on a friendlier denominator.
    A critical miss counts only a **stated** critical label, matching the
    harness's ``critical_stated``: an absent critical field is not a miss.
    """
    labels_by_document: dict[str, dict[FieldInstance, Any]] = {}
    for entry in ground_truth.manifest.documents:
        labels = expected_fields(
            ground_truth.documents[entry.document_id],
            ground_truth.labels[entry.document_id][variant],
            language=entry.language,
        )
        labels_by_document[entry.document_id] = {
            label.instance: label for label in labels if not label.unreadable
        }

    stats = {
        entry.document_id: DocumentStats() for entry in ground_truth.manifest.documents
    }
    for outcome in collect_outcomes(ground_truth, predictions, variant, calibration):
        row = stats[outcome.document_id]
        resolved = review_policy and (
            decision_for(calibration, outcome.stratum, outcome.score) is Decision.REVIEW
        )
        accepted = not resolved
        stats[outcome.document_id] = DocumentStats(
            fields=row.fields + 1,
            covered=row.covered + (1 if resolved or outcome.correct else 0),
            accepted=row.accepted + (1 if accepted else 0),
            critical_stated=row.critical_stated,
            critical_wrong=row.critical_wrong,
            critical_resolved=row.critical_resolved,
        )
        label = labels_by_document[outcome.document_id].get(outcome.instance)
        if (
            label is None
            or label.presence is Presence.ABSENT
            or outcome.stratum.criticality is not CriticalityStratum.CRITICAL
        ):
            continue
        stats[outcome.document_id] = DocumentStats(
            fields=stats[outcome.document_id].fields,
            covered=stats[outcome.document_id].covered,
            accepted=stats[outcome.document_id].accepted,
            critical_stated=row.critical_stated + 1,
            critical_wrong=row.critical_wrong + (0 if outcome.correct else 1),
            critical_resolved=row.critical_resolved
            + (1 if resolved and not outcome.correct else 0),
        )
    return stats


def _load_row(
    name: str,
    adds: str,
    split_dir: Path,
    run_dir: Path,
    ground_truth: SplitGroundTruth,
    calibration: MondrianCalibration,
    *,
    review_policy: bool,
) -> RowInput:
    """Load one run and score it with or without the review policy."""
    run_ground_truth, run, predictions = load_run(split_dir, run_dir)
    if run_ground_truth.manifest.split is not ground_truth.manifest.split:
        raise ValueError(f"{run_dir} targets another split")
    macro = {
        variant: _macro_counts(ground_truth, predictions[variant], variant)
        for variant in VARIANTS
        if variant in predictions
    }
    stats = {
        variant: _outcome_stats(
            ground_truth,
            predictions[variant],
            variant,
            calibration,
            review_policy=review_policy,
        )
        for variant in VARIANTS
        if variant in predictions
    }
    missing = {
        variant.value: sum(
            1
            for entry in ground_truth.manifest.documents
            if entry.document_id not in predictions[variant]
        )
        for variant in VARIANTS
        if variant in predictions
    }
    return RowInput(
        name=name,
        adds=adds,
        run_id=run.run_id,
        predictor=run.predictor,
        review_policy=review_policy,
        macro=macro,
        stats=stats,
        missing=missing,
    )


def _metrics(
    row: RowInput,
    variant: Variant,
    ids: Sequence[str],
    weights: Sequence[int],
    fields: Sequence[FieldKey],
    columns: Mapping[FieldKey, Sequence[FieldCounts]],
) -> dict[str, float | None]:
    """Return one row and variant's metrics under a document resample."""
    stats = [row.stats[variant][document_id] for document_id in ids]
    covered = _weighted_sum([item.covered for item in stats], weights)
    field_count = _weighted_sum([item.fields for item in stats], weights)
    stated = _weighted_sum([item.critical_stated for item in stats], weights)
    wrong = _weighted_sum([item.critical_wrong for item in stats], weights)
    resolved = _weighted_sum([item.critical_resolved for item in stats], weights)
    accepted = _weighted_sum([item.accepted for item in stats], weights)
    return {
        "coverage": covered / field_count if field_count else None,
        "critical_miss": (wrong - resolved) / stated if stated else None,
        "review_volume": (field_count - accepted) / field_count
        if field_count
        else None,
        "macro_f1": (
            None if row.review_policy else _macro_f1(fields, columns, weights)
        ),
    }


def _calibration_artifact(
    ground_truth: SplitGroundTruth,
    calibration_split_dir: Path | None,
    calibration_run: Path | None,
    *,
    artifact: MondrianCalibration | None,
    alpha: float,
) -> MondrianCalibration:
    """Return the fitted calibration from a run or from a frozen artifact."""
    if artifact is not None:
        if calibration_split_dir is not None or calibration_run is not None:
            raise ValueError(
                "pass a calibration run or a calibration artifact, not both"
            )
        if artifact.alpha != alpha:
            raise ValueError(
                f"artifact alpha {artifact.alpha} does not match alpha {alpha}"
            )
        return artifact
    if calibration_split_dir is None or calibration_run is None:
        raise ValueError("pass a calibration split and run, or a calibration artifact")
    calibration_ground_truth, calibration_manifest, calibration_predictions = load_run(
        calibration_split_dir, calibration_run
    )
    if calibration_ground_truth.manifest.split is ground_truth.manifest.split:
        raise ValueError(
            "calibration and evaluation must use different splits; reusing one "
            "invalidates the coverage guarantee"
        )
    return fit_calibration(
        calibration_ground_truth,
        calibration_manifest,
        calibration_predictions,
        alpha=alpha,
    )


def build_table(
    split_dir: Path,
    b1_run: Path,
    b2_run: Path,
    calibration_split_dir: Path | None = None,
    calibration_run: Path | None = None,
    *,
    calibration_artifact: MondrianCalibration | None = None,
    alpha: float = ALPHA,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Measure B1–B3 on one split and return the paired table.

    Exactly one calibration source is required: a run (``calibration_split_dir``
    plus ``calibration_run``) or a fitted artifact (``calibration_artifact``).
    The artifact path is what a frozen benchmark release ships, so the evaluator
    does not need the 600-document calibration split.

    Args:
        split_dir: The evaluated split directory.
        b1_run: B1 prediction run.
        b2_run: B2 prediction run (B3 reuses it behind the review policy).
        calibration_split_dir: Calibration split directory, when fitting.
        calibration_run: Calibration prediction run, when fitting.
        calibration_artifact: Already fitted artifact, instead of a run.
        alpha: Accepted-error budget; must match the artifact when one is given.
        resamples: Bootstrap resamples over documents.
        seed: Bootstrap seed.

    Returns:
        The table as a JSON-serialisable mapping.

    Raises:
        ValueError: If the calibration source is missing, ambiguous, or does
            not match ``alpha``; or if calibration and evaluation share a split.
    """
    ground_truth = load_split_ground_truth(split_dir)
    calibration = _calibration_artifact(
        ground_truth,
        calibration_split_dir,
        calibration_run,
        artifact=calibration_artifact,
        alpha=alpha,
    )

    rows = [
        _load_row(
            "B1",
            "zero-shot LLM, one call",
            split_dir,
            b1_run,
            ground_truth,
            calibration,
            review_policy=False,
        ),
        _load_row(
            "B2",
            "+ validation and self-correction",
            split_dir,
            b2_run,
            ground_truth,
            calibration,
            review_policy=False,
        ),
        _load_row(
            "B3",
            "+ Mondrian review policy",
            split_dir,
            b2_run,
            ground_truth,
            calibration,
            review_policy=True,
        ),
    ]

    ids = [entry.document_id for entry in ground_truth.manifest.documents]
    field_universe = sorted(
        {
            key
            for row in rows[:2]
            for variant in VARIANTS
            for document in row.macro[variant].values()
            for key in document
        },
        key=lambda key: (key.resource_type.value, key.field_path),
    )
    columns: dict[tuple[str, Variant], dict[FieldKey, tuple[FieldCounts, ...]]] = {}
    for row in rows[:2]:
        for variant in VARIANTS:
            columns[(row.name, variant)] = _field_columns(
                row.macro[variant], ids, field_universe
            )

    sampled: dict[tuple[str, Variant], dict[str, list[float | None]]] = {
        (row.name, variant): {
            "coverage": [],
            "critical_miss": [],
            "review_volume": [],
            "macro_f1": [],
        }
        for row in rows
        for variant in VARIANTS
    }
    rng = random.Random(seed)
    size = len(ids)
    for _ in range(resamples):
        weights = [0] * size
        for _ in range(size):
            weights[rng.randrange(size)] += 1
        for row in rows:
            for variant in VARIANTS:
                metrics = _metrics(
                    row,
                    variant,
                    ids,
                    weights,
                    field_universe,
                    columns.get((row.name, variant), {}),
                )
                for metric, value in metrics.items():
                    sampled[(row.name, variant)][metric].append(value)

    results: list[RowResult] = []
    for row in rows:
        result = RowResult(
            name=row.name,
            adds=row.adds,
            run_id=row.run_id,
            predictor=row.predictor,
            review_policy=row.review_policy,
            missing=dict(row.missing),
        )
        for variant in VARIANTS:
            point = _metrics(
                row,
                variant,
                ids,
                [1] * size,
                field_universe,
                columns.get((row.name, variant), {}),
            )
            variant_row: dict[str, Any] = {}
            for metric, estimate in point.items():
                if estimate is None:
                    variant_row[metric] = None
                    continue
                values = sampled[(row.name, variant)][metric]
                interval = _interval(values, estimate)
                variant_row[metric] = {
                    "estimate": interval.estimate,
                    "ci_low": interval.low,
                    "ci_high": interval.high,
                }
            result.variants[variant.value] = variant_row
        results.append(result)

    deltas = _deltas(rows, sampled, ids, field_universe, columns)
    return {
        "split": ground_truth.manifest.split.value,
        "alpha": calibration.alpha,
        "calibration_run": calibration.calibration_run,
        "calibration_split": calibration.calibration_split,
        "calibration_artifact": calibration.model_dump(mode="json"),
        "confidence": CONFIDENCE,
        "resamples": resamples,
        "seed": seed,
        "documents": size,
        "rows": [
            {
                "name": result.name,
                "adds": result.adds,
                "run_id": result.run_id,
                "predictor": result.predictor,
                "review_policy": result.review_policy,
                "missing": result.missing,
                "variants": result.variants,
            }
            for result in results
        ],
        "deltas": deltas,
    }


def score_prediction_run(
    split_dir: Path,
    run_dir: Path,
    *,
    calibration_artifact: MondrianCalibration,
    alpha: float = ALPHA,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    name: str = "submission",
    adds: str = "submitted system",
) -> dict[str, Any]:
    """Score one prediction run against the frozen review policy.

    Macro F1 is measured on the raw extraction, because the review policy
    never changes extraction. Field coverage, critical miss and review volume
    are measured *after* the policy, using ``calibration_artifact`` exactly as
    B3 does. The result has the same row shape as one entry in the baseline
    table, with macro F1 carried from the submitted predictions.

    Args:
        split_dir: Evaluated split directory (the release's slice).
        run_dir: Prediction run or submission directory.
        calibration_artifact: Frozen Mondrian calibration to apply.
        alpha: Accepted-error budget; must match the artifact.
        resamples: Bootstrap resamples over documents.
        seed: Fixed bootstrap seed.
        name: Display name for the row.
        adds: One-line description for the row.

    Returns:
        A JSON-serialisable row with ``variants``, ``missing`` and provenance.

    Raises:
        ValueError: If ``alpha`` does not match the artifact or the run holds no
            scoreable variant.
    """
    if calibration_artifact.alpha != alpha:
        raise ValueError(
            f"artifact alpha {calibration_artifact.alpha} does not match alpha {alpha}"
        )
    ground_truth = load_split_ground_truth(split_dir)
    raw = _load_row(
        name,
        adds,
        split_dir,
        run_dir,
        ground_truth,
        calibration_artifact,
        review_policy=False,
    )
    policy = _load_row(
        name,
        adds,
        split_dir,
        run_dir,
        ground_truth,
        calibration_artifact,
        review_policy=True,
    )
    ids = [entry.document_id for entry in ground_truth.manifest.documents]
    variants = tuple(
        variant
        for variant in VARIANTS
        if variant in raw.macro and variant in policy.stats
    )
    if not variants:
        raise ValueError("prediction run holds no scoreable variant")
    field_universe = sorted(
        {
            key
            for variant in variants
            for document in raw.macro[variant].values()
            for key in document
        },
        key=lambda key: (key.resource_type.value, key.field_path),
    )
    columns = {
        variant: _field_columns(raw.macro[variant], ids, field_universe)
        for variant in variants
    }
    metric_names = ("coverage", "critical_miss", "review_volume", "macro_f1")
    sampled: dict[Variant, dict[str, list[float | None]]] = {
        variant: {metric: [] for metric in metric_names} for variant in variants
    }
    rng = random.Random(seed)
    size = len(ids)
    for _ in range(resamples):
        weights = [0] * size
        for _ in range(size):
            weights[rng.randrange(size)] += 1
        for variant in variants:
            raw_metrics = _metrics(
                raw, variant, ids, weights, field_universe, columns[variant]
            )
            policy_metrics = _metrics(
                policy, variant, ids, weights, field_universe, columns[variant]
            )
            for metric in metric_names:
                value = (
                    raw_metrics[metric]
                    if metric == "macro_f1"
                    else policy_metrics[metric]
                )
                sampled[variant][metric].append(value)

    result_variants: dict[str, Any] = {}
    point_weights = [1] * size
    for variant in variants:
        point_raw = _metrics(
            raw, variant, ids, point_weights, field_universe, columns[variant]
        )
        point_policy = _metrics(
            policy, variant, ids, point_weights, field_universe, columns[variant]
        )
        variant_row: dict[str, Any] = {}
        for metric in metric_names:
            estimate = (
                point_raw[metric] if metric == "macro_f1" else point_policy[metric]
            )
            if estimate is None:
                variant_row[metric] = None
                continue
            interval = _interval(sampled[variant][metric], estimate)
            variant_row[metric] = {
                "estimate": interval.estimate,
                "ci_low": interval.low,
                "ci_high": interval.high,
            }
        result_variants[variant.value] = variant_row

    return {
        "name": name,
        "adds": adds,
        "run_id": raw.run_id,
        "predictor": raw.predictor,
        "review_policy": True,
        "missing": dict(raw.missing),
        "variants": result_variants,
    }


def _deltas(
    rows: Sequence[RowInput],
    sampled: Mapping[tuple[str, Variant], Mapping[str, Sequence[float | None]]],
    ids: Sequence[str],
    fields: Sequence[FieldKey],
    columns: Mapping[tuple[str, Variant], Mapping[FieldKey, Sequence[FieldCounts]]],
) -> list[dict[str, Any]]:
    """Return the paired row-to-row deltas the table reports."""
    pairs = (("B1", "B2"), ("B2", "B3"))
    metrics = ("macro_f1", "coverage", "critical_miss")
    deltas: list[dict[str, Any]] = []
    for source, target in pairs:
        source_row = next((row for row in rows if row.name == source), None)
        target_row = next((row for row in rows if row.name == target), None)
        if source_row is None or target_row is None:
            continue
        for metric in metrics:
            if metric == "macro_f1" and (
                source_row.review_policy or target_row.review_policy
            ):
                continue
            for variant in VARIANTS:
                source_point = _metrics(
                    source_row,
                    variant,
                    ids,
                    [1] * len(ids),
                    fields,
                    columns.get((source, variant), {}),
                )[metric]
                target_point = _metrics(
                    target_row,
                    variant,
                    ids,
                    [1] * len(ids),
                    fields,
                    columns.get((target, variant), {}),
                )[metric]
                if source_point is None or target_point is None:
                    continue
                source_values = list(sampled[(source, variant)][metric])
                target_values = list(sampled[(target, variant)][metric])
                differences = [
                    later - earlier
                    for earlier, later in zip(source_values, target_values, strict=True)
                    if earlier is not None and later is not None
                ]
                if not differences:
                    continue
                interval = _interval(differences, target_point - source_point)
                deltas.append(
                    {
                        "from": source,
                        "to": target,
                        "metric": metric,
                        "variant": variant.value,
                        "estimate_pp": interval.estimate * 100,
                        "ci_low_pp": interval.low * 100,
                        "ci_high_pp": interval.high * 100,
                    }
                )
    return deltas


def _cell(value: Mapping[str, float] | None, *, percent: bool = True) -> str:
    """Render one estimate and its interval as a markdown cell."""
    if value is None:
        return "—"
    scale = 100 if percent else 1
    return (
        f"{value['estimate'] * scale:.1f}% "
        f"({value['ci_low'] * scale:.1f}–{value['ci_high'] * scale:.1f})"
    )


def render_markdown(table: Mapping[str, Any]) -> str:
    """Render the table as the Markdown block the docs quote."""
    lines = [
        f"# Baselines B1–B3 — {table['split']}",
        "",
        f"- Documents: {table['documents']} (clean and degraded twins of each)",
        f"- Calibration: `{table['calibration_run']}` on `{table['calibration_split']}`"
        f", alpha {table['alpha']:.2f}",
        f"- Intervals: {table['confidence'] * 100:.0f}% paired document bootstrap,"
        f" {table['resamples']} resamples, seed {table['seed']}",
        "- A failed extraction is a failure, not a missing row; B3 does not"
        " change extraction, so its macro F1 is B2's.",
        "",
    ]
    for variant in ("clean", "degraded"):
        lines.extend(
            [
                f"## {variant.capitalize()}",
                "",
                "| Baseline | Adds | Macro F1 (95% CI) | Field coverage (95% CI) |"
                " Critical miss (95% CI) | Review volume | Missing |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for row in table["rows"]:
            metrics = row["variants"][variant]
            macro = "= B2" if row["review_policy"] else _cell(metrics["macro_f1"])
            lines.append(
                f"| {row['name']} | {row['adds']} | {macro} | "
                f"{_cell(metrics['coverage'])} | "
                f"{_cell(metrics['critical_miss'])} | "
                f"{_cell(metrics['review_volume'])} | "
                f"{row['missing'].get(variant, 0)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Paired deltas",
            "",
            "Positive is an improvement after the metric's direction is applied:"
            " macro F1 and coverage higher is better, critical miss lower is"
            " better. Intervals resample documents, never fields.",
            "",
            "| Change | Metric | Clean Δ (95% CI) | Degraded Δ (95% CI) |",
            "|---|---|---|---|",
        ]
    )
    by_change: dict[tuple[str, str, str], dict[str, Mapping[str, float]]] = {}
    for delta in table["deltas"]:
        key = (delta["from"], delta["to"], delta["metric"])
        by_change.setdefault(key, {})[delta["variant"]] = delta
    for (source, target, metric), variants in by_change.items():
        cells = []
        for variant in ("clean", "degraded"):
            value = variants.get(variant)
            if value is None:
                cells.append("—")
                continue
            cells.append(
                f"{value['estimate_pp']:+.1f} pp "
                f"({value['ci_low_pp']:+.1f} to {value['ci_high_pp']:+.1f})"
            )
        lines.append(f"| {source} → {target} | {metric} | {cells[0]} | {cells[1]} |")

    lines.extend(
        [
            "",
            "## Method notes",
            "",
            "- Field coverage is the share of evaluable fields correct after the"
            " row's policy: raw correctness for B1/B2, accepted-and-correct plus"
            " every escalated field for B3 (review is modelled as perfect).",
            "- The population is the conformal one: every evaluable label, an"
            " absent label included, plus any fabricated claim as a wrong field.",
            "- Critical miss counts stated critical labels only; an absent field"
            " is not a miss. For B3 an escalated wrong critical field is resolved"
            " by review, so the row is the miss that survives the policy.",
            "- Review volume is escalated fields over evaluable fields.",
        ]
    )
    return "\n".join(lines) + "\n"
