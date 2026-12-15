"""Build a review queue from one document, one extraction and a calibration.

This is the offline entry point F3-03 asks for: a note that never belonged to a
split, its extraction and an existing conformal artifact are enough. The
quality proxy and the nonconformity score are the ones F3-01 calibrated, so a
field is escalated by the exact policy the coverage numbers describe; the queue
does not invent a second threshold.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from cdi.conformal.calibration import (
    Decision,
    MondrianCalibration,
    decision_for,
    threshold_for,
)
from cdi.conformal.quality import (
    QUALITY_PROXY_VERSION,
    QualityBucket,
    QualitySignals,
    quality_bucket,
    quality_signals,
)
from cdi.conformal.scores import (
    SCORE_VERSION,
    nonconformity_score,
    stratum_for_field,
)
from cdi.eval.scoring import index_prediction
from cdi.extract import DocumentExtraction, ExtractedField, tier_for
from cdi.review.models import ReviewError, ReviewItem, ReviewQueue

FieldScorer = Callable[[ExtractedField, str, QualitySignals, QualityBucket], float]


def load_document(path: Path) -> str:
    """Read one UTF-8 note.

    Args:
        path: Path to the document text.

    Returns:
        The text, verbatim.

    Raises:
        ReviewError: If the file is missing, not UTF-8 or empty.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ReviewError(f"document not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ReviewError(f"{path} is not UTF-8 text: {exc}") from exc
    except OSError as exc:
        raise ReviewError(f"could not read {path}: {exc}") from exc
    if not text.strip():
        raise ReviewError(f"{path} is empty")
    return text


def load_extraction(path: Path) -> DocumentExtraction:
    """Read and validate one extraction file.

    Args:
        path: Path to a ``DocumentExtraction`` JSON object.

    Returns:
        The validated extraction.

    Raises:
        ReviewError: If the file is missing, not JSON or not an extraction.
    """
    payload = _read_json(path)
    try:
        return DocumentExtraction.model_validate(payload)
    except ValidationError as exc:
        raise ReviewError(f"{path} is not a valid extraction: {exc}") from exc


def load_calibration(path: Path) -> MondrianCalibration:
    """Read a calibration artifact.

    Both the standalone artifact and the ``calibration`` member of a
    ``conformal.json`` report are accepted, so a reviewer can point at the
    report the pipeline already wrote.

    Args:
        path: Path to the calibration or conformal report JSON.

    Returns:
        The validated calibration.

    Raises:
        ReviewError: If the file is missing, not JSON or carries no valid
            calibration.
    """
    payload = _read_json(path)
    raw = payload.get("calibration", payload) if isinstance(payload, dict) else payload
    try:
        return MondrianCalibration.model_validate(raw)
    except ValidationError as exc:
        raise ReviewError(f"{path} carries no valid calibration: {exc}") from exc


def build_queue(
    text: str,
    extraction: DocumentExtraction,
    calibration: MondrianCalibration,
) -> ReviewQueue:
    """Score one document's claims and split them into escalated and accepted.

    Args:
        text: The note the extraction was produced from.
        extraction: The extracted fields, including their evidence spans.
        calibration: The fitted Mondrian artifact.

    Returns:
        The queue, with escalated fields ordered critical-first and then by
        descending nonconformity score.

    Raises:
        ReviewError: If an evidence span does not sit at its offsets in
            ``text``, or the calibration was fitted with another quality proxy
            or score version.
    """
    queue, _ = build_queue_with_signals(text, extraction, calibration)
    return queue


def build_queue_with_signals(
    text: str,
    extraction: DocumentExtraction,
    calibration: MondrianCalibration,
    *,
    scorer: FieldScorer | None = None,
    score_version: str | None = None,
    ocr_confidence: float | None = None,
) -> tuple[ReviewQueue, QualitySignals]:
    """Build the queue and return the quality signals it was scored from.

    The serving layer records the structural components in the drift window.
    Returning them here keeps one segmentation per request: re-measuring the
    score outside the queue would segment the note twice.

    Args:
        text: The note the extraction was produced from.
        extraction: The extracted fields, including their evidence spans.
        calibration: The fitted Mondrian artifact.
        scorer: Optional inference-time scorer matching ``calibration.score_version``;
            defaults to ``heuristic-v1``.
        score_version: Expected ``score_version`` when ``scorer`` is provided.
        ocr_confidence: Optional mean OCR confidence from the ingestion stage;
            fed into the template-free quality proxy.

    Returns:
        The queue and the measured :class:`QualitySignals`.

    Raises:
        ReviewError: If an evidence span does not sit at its offsets in
            ``text``, or the calibration was fitted with another quality proxy
            or score version.
    """
    expected_version = (
        SCORE_VERSION if scorer is None else (score_version or SCORE_VERSION)
    )
    _check_calibration_versions(calibration, expected_score_version=expected_version)
    try:
        index_prediction(extraction, text)
    except ValueError as exc:
        raise ReviewError(
            f"{extraction.document_id}: extraction evidence does not match the "
            f"document text: {exc}"
        ) from exc

    if ocr_confidence is None:
        signals = quality_signals(text, extraction.language)
    else:
        signals = quality_signals(
            text, extraction.language, ocr_confidence=ocr_confidence
        )
    quality = signals.score
    bucket = quality_bucket(quality, calibration.quality_threshold)
    escalated: list[ReviewItem] = []
    accepted: list[ReviewItem] = []
    for field in extraction.fields:
        stratum = stratum_for_field(field.resource_type, field.field_path, bucket)
        score = (
            nonconformity_score(field, quality=quality)
            if scorer is None
            else scorer(field, text, signals, bucket)
        )
        threshold = threshold_for(calibration, stratum)
        item = ReviewItem(
            claim=field,
            tier=tier_for(field.resource_type, field.field_path),
            criticality=stratum.criticality,
            quality=bucket,
            score=score,
            threshold=threshold,
            escalated=decision_for(calibration, stratum, score) is Decision.REVIEW,
        )
        (escalated if item.escalated else accepted).append(item)

    queue = ReviewQueue(
        document_id=extraction.document_id,
        language=extraction.language,
        document_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        document_characters=len(text),
        quality_score=quality,
        quality_bucket=bucket,
        calibration=calibration,
        escalated=tuple(sorted(escalated, key=_item_order)),
        auto_accepted=tuple(accepted),
    )
    return queue, signals


def _item_order(item: ReviewItem) -> tuple[float, float, str, str, int]:
    """Sort critical fields first, then by descending suspicion."""
    critical = 0 if item.criticality.value == "critical" else 1
    return (
        critical,
        -item.score,
        item.claim.resource_type.value,
        item.claim.field_path,
        item.claim.occurrence_index,
    )


def _check_calibration_versions(
    calibration: MondrianCalibration,
    *,
    expected_score_version: str = SCORE_VERSION,
) -> None:
    """Refuse thresholds fitted against another score or quality proxy.

    The calibration's thresholds are only meaningful for the implementation
    that produced its scores. Reusing an old artifact after a version bump would
    route fields with a silently different rule, exactly what D55 forbids.
    """
    if calibration.quality_proxy != QUALITY_PROXY_VERSION:
        raise ReviewError(
            f"calibration quality proxy {calibration.quality_proxy!r} does not "
            f"match the current {QUALITY_PROXY_VERSION!r}; refit the calibration"
        )
    if calibration.score_version != expected_score_version:
        raise ReviewError(
            f"calibration score version {calibration.score_version!r} does not "
            f"match the current {expected_score_version!r}; refit the calibration"
        )


def _read_json(path: Path) -> object:
    """Read one JSON file and turn every I/O or parse failure into a ReviewError."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ReviewError(f"file not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ReviewError(f"{path} is not UTF-8 text: {exc}") from exc
    except OSError as exc:
        raise ReviewError(f"could not read {path}: {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReviewError(f"{path} is not valid JSON: {exc}") from exc


__all__ = [
    "build_queue",
    "build_queue_with_signals",
    "load_calibration",
    "load_document",
    "load_extraction",
]
