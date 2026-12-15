"""Gate 1: does the degradation bite the baseline? (FC-11, GT-01).

``docs/08-evaluation-design.md`` fixes the gate: B0 must show a
``ΔF1 ≥ 10 pp`` clean → degraded, and a paired bootstrap 95% CI on that drop
whose lower bound is above zero. The drop is measured on **macro F1** — the
harness headline and the per-field metric ``docs/08-evaluation-design.md`` §4
makes primary — and it is positive when degradation hurts, i.e.
``macro_f1(clean) − macro_f1(degraded)``.

The bootstrap is paired and resamples **documents**, not fields: the clean and
degraded twin of one document enter every resample together, and fields inside
one document are correlated (``docs/08-evaluation-design.md`` §6). The seed is
fixed, so the interval is part of the deterministic report and two runs of the
same split produce the same bytes.

This module only measures. The gate itself is a human decision (GT-01): a
failure means the renderer or the degradation engine must change before any
extraction work, not that the baseline should be weakened.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from cdi.eval.predictions import Variant
from cdi.eval.scoring import Tally, score_document
from cdi.extract import FieldKey, Language

if TYPE_CHECKING:  # pragma: no cover - typing only
    from cdi.eval.harness import SplitGroundTruth
    from cdi.extract import DocumentExtraction

GATE_NAME = "1"
GATE_METRIC = "macro_f1"
GATE_THRESHOLD_PP = 10.0
GATE_CONFIDENCE = 0.95
GATE_RESAMPLES = 1000
GATE_SEED = 20260101
# The bar is exact; the tolerance only absorbs float representation noise, so a
# drop that is 10 pp up to 1e-9 does not fail on the last binary digit.
_PP_EPSILON = 1e-9


class FieldCounts(NamedTuple):
    """The three counters a field's F1 needs, inside one document variant."""

    stated: int
    predicted: int
    correct: int


_EMPTY = FieldCounts(0, 0, 0)


class GateCheck(BaseModel):
    """The Gate 1 verdict and the numbers it rests on.

    ``delta_pp`` is the clean → degraded macro-F1 drop in percentage points,
    positive when degradation hurts. The interval is the percentile paired
    bootstrap CI over documents.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    gate: str = Field(default=GATE_NAME, min_length=1)
    metric: str = Field(default=GATE_METRIC, min_length=1)
    threshold_pp: float = Field(gt=0.0)
    delta_pp: float
    ci_low_pp: float
    ci_high_pp: float
    confidence: float = Field(gt=0.0, lt=1.0)
    resamples: int = Field(gt=0)
    seed: int
    documents: int = Field(gt=0)
    delta_passed: bool
    ci_passed: bool
    passed: bool


def check_gate1(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
    *,
    resamples: int = GATE_RESAMPLES,
    seed: int = GATE_SEED,
) -> GateCheck:
    """Measure Gate 1 on exactly what the run predicted.

    Args:
        ground_truth: The split's manifests, texts, labels and languages.
        predictions: The predictor's extraction per variant and document id.
        resamples: Bootstrap resamples over documents.
        seed: Bootstrap seed, recorded so the interval replays.

    Returns:
        The observed drop, its paired bootstrap CI and the two gate
        conditions.

    Raises:
        ValueError: If the run does not hold both variants, or a variant has
            no eligible field to average.
    """
    document_ids = sorted(ground_truth.documents)
    if not document_ids:
        raise ValueError("the split holds no documents")

    per_document: dict[Variant, dict[str, dict[FieldKey, FieldCounts]]] = {}
    for variant in (Variant.CLEAN, Variant.DEGRADED):
        if variant not in predictions:
            raise ValueError(f"the run has no {variant.value} predictions")
        per_document[variant] = {
            document_id: _document_counts(
                ground_truth,
                predictions[variant].get(document_id),
                variant,
                document_id,
            )
            for document_id in document_ids
        }

    observed = _macro_f1(per_document[Variant.CLEAN], document_ids) - _macro_f1(
        per_document[Variant.DEGRADED], document_ids
    )
    sampled = _bootstrap_deltas(
        per_document[Variant.CLEAN],
        per_document[Variant.DEGRADED],
        document_ids,
        resamples=resamples,
        seed=seed,
    )
    return build_gate_check(
        observed,
        sampled,
        resamples=resamples,
        seed=seed,
        documents=len(document_ids),
    )


def build_gate_check(
    observed: float,
    sampled: Sequence[float],
    *,
    resamples: int,
    seed: int,
    documents: int,
    threshold_pp: float = GATE_THRESHOLD_PP,
    confidence: float = GATE_CONFIDENCE,
) -> GateCheck:
    """Turn the observed drop and its bootstrap sample into a verdict.

    Args:
        observed: The clean → degraded macro-F1 drop on the whole split.
        sampled: One drop per bootstrap resample.
        resamples: Resamples drawn (recorded, not recounted).
        seed: Bootstrap seed.
        documents: Documents the split holds.
        threshold_pp: Minimum drop, in percentage points.
        confidence: Interval confidence.

    Returns:
        The gate check; it passes only when both conditions hold.

    Raises:
        ValueError: If ``sampled`` is empty.
    """
    if not sampled:
        raise ValueError("a bootstrap CI needs at least one resample")
    tail = (1.0 - confidence) / 2.0
    low = _quantile(sampled, tail) * 100
    high = _quantile(sampled, 1.0 - tail) * 100
    delta_pp = observed * 100
    delta_passed = delta_pp >= threshold_pp - _PP_EPSILON
    ci_passed = low > 0.0
    return GateCheck(
        threshold_pp=threshold_pp,
        delta_pp=delta_pp,
        ci_low_pp=low,
        ci_high_pp=high,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
        documents=documents,
        delta_passed=delta_passed,
        ci_passed=ci_passed,
        passed=delta_passed and ci_passed,
    )


def _document_counts(
    ground_truth: SplitGroundTruth,
    prediction: DocumentExtraction | None,
    variant: Variant,
    document_id: str,
) -> dict[FieldKey, FieldCounts]:
    """Score one document variant into compact per-field counters."""
    # Imported here: ``harness`` imports ``report``, which imports this module,
    # so a module-level import would close the cycle.
    from cdi.eval.harness import expected_fields

    language = ground_truth.language_of(document_id)
    tallies: dict[tuple[Language, FieldKey], Tally] = {}
    score_document(
        expected_fields(
            ground_truth.documents[document_id],
            ground_truth.labels[document_id][variant],
            language=language,
        ),
        prediction,
        language,
        ground_truth.texts[document_id][variant],
        tallies,
    )
    by_field: dict[FieldKey, list[int]] = {}
    for (_, key), tally in tallies.items():
        counts = by_field.setdefault(key, [0, 0, 0])
        counts[0] += tally.gt_stated
        counts[1] += tally.predicted_present
        counts[2] += tally.correct
    return {
        key: FieldCounts(stated, predicted, correct)
        for key, (stated, predicted, correct) in by_field.items()
    }


def _macro_f1(
    per_document: Mapping[str, Mapping[FieldKey, FieldCounts]],
    document_ids: Sequence[str],
) -> float:
    """Return the macro F1 over the fields these documents state."""
    totals: dict[FieldKey, list[int]] = {}
    for document_id in document_ids:
        for key, counts in per_document[document_id].items():
            row = totals.setdefault(key, [0, 0, 0])
            row[0] += counts.stated
            row[1] += counts.predicted
            row[2] += counts.correct
    scores = [
        _f1(FieldCounts(stated, predicted, correct))
        for stated, predicted, correct in totals.values()
    ]
    defined = [score for score in scores if score is not None]
    if not defined:
        raise ValueError("no field is stated by these documents")
    return sum(defined) / len(defined)


def _f1(counts: FieldCounts) -> float | None:
    """Return one field's F1, matching ``cdi.eval.scoring`` exactly."""
    if counts.stated <= 0:
        return None
    recall = counts.correct / counts.stated
    precision = counts.correct / counts.predicted if counts.predicted else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _bootstrap_deltas(
    clean: Mapping[str, Mapping[FieldKey, FieldCounts]],
    degraded: Mapping[str, Mapping[FieldKey, FieldCounts]],
    document_ids: Sequence[str],
    *,
    resamples: int,
    seed: int,
) -> list[float]:
    """Resample documents with replacement and return one paired drop each."""
    ids = list(document_ids)
    size = len(ids)
    fields = sorted(
        {key for row in clean.values() for key in row}
        | {key for row in degraded.values() for key in row}
    )
    clean_columns = _columns(clean, ids, fields)
    degraded_columns = _columns(degraded, ids, fields)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        weights = [0] * size
        for _ in range(size):
            weights[rng.randrange(size)] += 1
        clean_f1 = _macro_f1_columns(fields, clean_columns, weights)
        degraded_f1 = _macro_f1_columns(fields, degraded_columns, weights)
        deltas.append(clean_f1 - degraded_f1)
    return deltas


def _columns(
    per_document: Mapping[str, Mapping[FieldKey, FieldCounts]],
    ids: Sequence[str],
    fields: Sequence[FieldKey],
) -> dict[FieldKey, tuple[tuple[int, int, int], ...]]:
    """Lay the per-document counters out as one column vector per field."""
    return {
        field: tuple(
            per_document[document_id].get(field, _EMPTY) for document_id in ids
        )
        for field in fields
    }


def _macro_f1_columns(
    fields: Sequence[FieldKey],
    columns: Mapping[FieldKey, Sequence[FieldCounts]],
    weights: Sequence[int],
) -> float:
    """Return the macro F1 of one resample, given its document weights."""
    scores = []
    for field in fields:
        stated = predicted = correct = 0
        for weight, counts in zip(weights, columns[field], strict=True):
            if weight:
                stated += weight * counts.stated
                predicted += weight * counts.predicted
                correct += weight * counts.correct
        score = _f1(FieldCounts(stated, predicted, correct))
        if score is not None:
            scores.append(score)
    if not scores:
        raise ValueError("a resample stated no field")
    return sum(scores) / len(scores)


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


__all__ = [
    "GATE_CONFIDENCE",
    "GATE_METRIC",
    "GATE_NAME",
    "GATE_RESAMPLES",
    "GATE_SEED",
    "GATE_THRESHOLD_PP",
    "FieldCounts",
    "GateCheck",
    "build_gate_check",
    "check_gate1",
]
