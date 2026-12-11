"""Observable quality proxy: a note's parse/structure confidence.

Production never learns whether a note was degraded (D19). The quality bucket
must therefore come from the text itself. This module uses the cheapest signal
the pipeline already computes: whether the note still segments into the
discharge-summary scaffolding (title, patient header, three clinical sections),
plus a damage rate for mojibake and control characters. Segmentation is part of
extraction (F2), so the proxy costs no extra model call.

The score is deliberately simple and hand-tuned, like the harm weights. It is
fixed before calibration so the risk-controlled thresholds stay valid; F3-08
compares it with a calibrated alternative. A bucket is a threshold on the score,
chosen on the calibration split and stored with the thresholds.

This proxy is *not* the degradation class. Lexical, negation and redundancy
damage can leave the structure intact, so those notes land in the high bucket
and the diagnostic (F3-02) is what exposes the residual coverage break.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from cdi.extract import Language
from cdi.ingest.segment import (
    CLINICAL_SECTION_KINDS,
    SectionKind,
    SegmentationError,
    segment_document,
)

QUALITY_PROXY_VERSION = "structure-damage-v1"

# How much each observable component moves the score. Structural loss is the
# dominant signal: a note that no longer segments is one the extractor cannot
# read section by section. Damage is a tie-breaker, not a proxy of its own.
_STRUCTURAL_WEIGHT = 0.8
_CLEANLINESS_WEIGHT = 0.2
_DUPLICATE_SECTION_PENALTY = 0.05
# A damaged character per fifty is enough to call the text fully damaged. The
# captured notes sit around 0.1 % (roughly one marker per thousand characters).
_DAMAGE_SCALE = 50.0

_EXPECTED_KINDS = frozenset(
    {
        SectionKind.TITLE,
        SectionKind.PATIENT,
        SectionKind.CONDITIONS,
        SectionKind.ALLERGIES,
        SectionKind.MEDICATIONS,
    }
)


@dataclass(frozen=True, slots=True)
class QualityProxyConfig:
    """The frozen parameters the quality score is computed from.

    A pipeline bundle records these values so a served policy can say which
    proxy produced its Mondrian buckets. The values live beside the formula;
    reading them here instead of restating them in the bundle keeps the two
    from drifting.

    Attributes:
        version: Stable proxy name, e.g. ``structure-damage-v1``.
        structural_weight: Weight of the segmentation score.
        cleanliness_weight: Weight of the damage-free share.
        duplicate_section_penalty: Penalty per repeated clinical section.
        damage_scale: Damage rate that counts as fully damaged.
    """

    version: str
    structural_weight: float
    cleanliness_weight: float
    duplicate_section_penalty: float
    damage_scale: float


def quality_proxy_config() -> QualityProxyConfig:
    """Return the version and weights behind :func:`quality_score`."""
    return QualityProxyConfig(
        version=QUALITY_PROXY_VERSION,
        structural_weight=_STRUCTURAL_WEIGHT,
        cleanliness_weight=_CLEANLINESS_WEIGHT,
        duplicate_section_penalty=_DUPLICATE_SECTION_PENALTY,
        damage_scale=_DAMAGE_SCALE,
    )


# Mojibake prefixes and the replacement/control characters degradation leaves
# behind. Accented Spanish letters are legitimate and deliberately absent.
# U+FFFD is counted by ``_C1_CONTROLS``' companion check, not by this pattern,
# so one replacement character is one damaged character.
_DAMAGE_MARKERS = re.compile("[\u00c3\u00c2\u00e2]")
_C1_CONTROLS = frozenset(chr(code) for code in range(0x80, 0xA0))


class QualityBucket(StrEnum):
    """The two observable quality strata of the Mondrian design."""

    HIGH = "high"
    LOW = "low"


@dataclass(frozen=True, slots=True)
class QualitySignals:
    """The observable components behind a quality score.

    Attributes:
        segmentation_ok: The note segmented into the discharge-summary schema.
        structural: Share of the five expected section kinds the segmentation
            found, in ``[0, 1]``. Zero when segmentation failed.
        cleanliness: ``1`` minus the scaled damage rate, in ``[0, 1]``.
        duplicate_sections: Clinical sections that appeared more than once.
        score: The weighted score in ``[0, 1]``; higher means cleaner.
        section_drop: Expected section kinds the note no longer contains, in
            ``[0, 5]``. The drift monitor watches it directly instead of
            re-deriving it from the rounded structural share.
    """

    segmentation_ok: bool
    structural: float
    cleanliness: float
    duplicate_sections: int
    score: float
    section_drop: int


def _damage_rate(text: str) -> float:
    """Return the share of characters that look like encoding/OCR damage."""
    if not text:
        return 0.0
    damaged = len(_DAMAGE_MARKERS.findall(text)) + sum(
        1 for char in text if char in _C1_CONTROLS or char == "\ufffd"
    )
    return damaged / len(text)


def quality_signals(text: str, language: Language) -> QualitySignals:
    """Measure the observable quality components of one note.

    Args:
        text: The note as extracted, clean or degraded.
        language: Declared language; the segmenter needs it to read headings.

    Returns:
        The components and their weighted score.
    """
    duplicate_sections = 0
    try:
        segmented = segment_document(text, language)
    except SegmentationError:
        structural = 0.0
        missing = len(_EXPECTED_KINDS)
    else:
        kinds = frozenset(section.kind for section in segmented.sections)
        found = kinds & _EXPECTED_KINDS
        structural = len(found) / len(_EXPECTED_KINDS)
        missing = len(_EXPECTED_KINDS) - len(found)
        duplicate_sections = sum(
            1 for kind in CLINICAL_SECTION_KINDS if len(segmented.all(kind)) > 1
        )

    cleanliness = 1.0 - min(_damage_rate(text) * _DAMAGE_SCALE, 1.0)
    score = (
        _STRUCTURAL_WEIGHT * structural
        + _CLEANLINESS_WEIGHT * cleanliness
        - _DUPLICATE_SECTION_PENALTY * min(duplicate_sections, 2)
    )
    return QualitySignals(
        segmentation_ok=structural > 0.0,
        structural=structural,
        cleanliness=cleanliness,
        duplicate_sections=duplicate_sections,
        score=max(0.0, min(1.0, score)),
        section_drop=missing,
    )


def quality_score(text: str, language: Language) -> float:
    """Return the quality proxy of one note, in ``[0, 1]`` (higher is better)."""
    return quality_signals(text, language).score


def quality_bucket(score: float, threshold: float) -> QualityBucket:
    """Bucket a quality score at a calibrated threshold.

    The boundary is inclusive on the high side: a score exactly at the
    threshold is treated as clean, matching the conformal convention that a
    score at the threshold is accepted.

    Args:
        score: The note's quality score.
        threshold: Calibrated cutoff from the calibration split.

    Returns:
        ``HIGH`` when the score meets the threshold, ``LOW`` otherwise.
    """
    if score >= threshold:
        return QualityBucket.HIGH
    return QualityBucket.LOW
