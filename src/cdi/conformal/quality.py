"""Template-free observable quality proxy: OCR, character noise and perplexity.

Production never learns whether a note was degraded (D19). The quality bucket
must therefore come from the text itself and must not depend on a synthetic
document template: real clinical prose has no Synthea section headers. This
module combines three cheap textual signals that are measurable on any note:

- **OCR noise** — share of tokens mixing letters and digits (``Atria1``,
  ``mi9rana``), which is what a character-confusion OCR pass leaves behind,
  raised to at least ``1 - ocr_confidence`` when the ingestion stage reports
  per-document OCR confidence;
- **character noise** — share of mojibake, replacement and C1 control
  characters, scaled to a severity in ``[0, 1]``;
- **perplexity** — a byte-level compression perplexity: a less predictable
  stream compresses into more bits per character. Very short notes are left
  neutral because the deflate estimate is unstable below
  :data:`PERPLEXITY_MIN_CHARS`.

Repeated long lines are still counted (template-free) as ``duplicate_sections``
so the calibrated score keeps its duplicate feature. The score is a fixed,
hand-set weighting of the three noise quantities, in ``[0, 1]`` where higher is
cleaner. A bucket is a threshold on the score, chosen on the calibration split
and stored with the thresholds.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

from cdi.extract import Language

QUALITY_PROXY_VERSION = "ocr-noise-perplexity-v2"

# Weights of the noise severities in [0, 1]; each component is a penalty, so
# the score starts at 1.0 and subtracts them. OCR and encoding damage are the
# primary signals; compression perplexity is a broad regularity tie-breaker.
_OCR_WEIGHT = 0.35
_CHARACTER_WEIGHT = 0.35
_PERPLEXITY_WEIGHT = 0.30
_DUPLICATE_SECTION_PENALTY = 0.05

# A mixed-token share of ~6.7 % counts as fully OCR-damaged; the captured
# corpus sits around 4 % on degraded notes and under 1 % on clean prose.
_OCR_SCALE = 15.0
# A damaged character per fifty is enough to call the text fully damaged. The
# captured notes sit around 0.1 % (roughly one marker per hundred characters).
_CHARACTER_SCALE = 50.0
# Raw-deflate bits per character: ~3.5 is highly predictable text, +3 bits is
# treated as maximally unpredictable. Notes shorter than the minimum are too
# short for a stable compression estimate and receive no perplexity penalty.
_PERPLEXITY_BASE_BITS = 3.5
_PERPLEXITY_SPAN_BITS = 3.0
PERPLEXITY_MIN_CHARS = 400

# Mojibake prefixes and the replacement/control characters degradation leaves
# behind. Accented Spanish letters are legitimate and deliberately absent.
# U+FFFD is counted by ``_C1_CONTROLS``' companion check, not by this pattern,
# so one replacement character is one damaged character.
_DAMAGE_MARKERS = re.compile("[\u00c3\u00c2\u00e2]")
_C1_CONTROLS = frozenset(chr(code) for code in range(0x80, 0xA0))
_MIXED_TOKEN = re.compile(r"(?<!\w)(?=\w*[^\W\d_])(?=\w*\d)\w+(?!\w)", re.UNICODE)
# Clinical code tokens such as I10, E11 or E11.9 are legitimately letter+digit
# and must not read as OCR damage. The pattern requires the letters first and
# no mixed case; OCR damage like "l10" or "25O" still counts.
_CODE_TOKEN = re.compile(r"^[A-Z]{1,3}\d+(?:[.,]\d+)?$")
_DUPLICATE_MIN_CHARS = 12


@dataclass(frozen=True, slots=True)
class QualityProxyConfig:
    """The frozen parameters the quality score is computed from.

    A pipeline bundle records these values so a served policy can say which
    proxy produced its Mondrian buckets. The values live beside the formula;
    reading them here instead of restating them in the bundle keeps the two
    from drifting.

    Attributes:
        version: Stable proxy name, e.g. ``ocr-noise-perplexity-v2``.
        ocr_weight: Weight of the OCR mixed-token noise severity.
        character_weight: Weight of the encoding/control noise severity.
        perplexity_weight: Weight of the compression-perplexity penalty.
        duplicate_section_penalty: Penalty per repeated long line, capped at 2.
        ocr_scale: Mixed-token share that counts as fully OCR-damaged.
        character_scale: Damaged-character share that counts as fully damaged.
        perplexity_base_bits: Bits per character with zero perplexity penalty.
        perplexity_span_bits: Extra bits per character for a full penalty.
        perplexity_min_chars: Minimum note length for the perplexity signal.
    """

    version: str
    ocr_weight: float
    character_weight: float
    perplexity_weight: float
    duplicate_section_penalty: float
    ocr_scale: float
    character_scale: float
    perplexity_base_bits: float
    perplexity_span_bits: float
    perplexity_min_chars: int


def quality_proxy_config() -> QualityProxyConfig:
    """Return the version and weights behind :func:`quality_score`."""
    return QualityProxyConfig(
        version=QUALITY_PROXY_VERSION,
        ocr_weight=_OCR_WEIGHT,
        character_weight=_CHARACTER_WEIGHT,
        perplexity_weight=_PERPLEXITY_WEIGHT,
        duplicate_section_penalty=_DUPLICATE_SECTION_PENALTY,
        ocr_scale=_OCR_SCALE,
        character_scale=_CHARACTER_SCALE,
        perplexity_base_bits=_PERPLEXITY_BASE_BITS,
        perplexity_span_bits=_PERPLEXITY_SPAN_BITS,
        perplexity_min_chars=PERPLEXITY_MIN_CHARS,
    )


class QualityBucket(StrEnum):
    """The two observable quality strata of the Mondrian design."""

    HIGH = "high"
    LOW = "low"


@dataclass(frozen=True, slots=True)
class QualitySignals:
    """The observable components behind a quality score.

    Attributes:
        ocr_noise: OCR mixed-token severity in ``[0, 1]``; higher is noisier.
            When OCR confidence is supplied, this is the maximum of the
            text-only mixed-token severity and ``1 - ocr_confidence``.
        character_noise: Encoding/control damage severity in ``[0, 1]``.
        perplexity: Compression-perplexity penalty in ``[0, 1]``.
        duplicate_sections: Repeated long lines beyond their first occurrence.
        score: The weighted quality score in ``[0, 1]``; higher means cleaner.
        ocr_confidence: Mean OCR confidence from the ingestion stage in
            ``[0, 1]``, or ``None`` for native text.
    """

    ocr_noise: float
    character_noise: float
    perplexity: float
    duplicate_sections: int
    score: float
    ocr_confidence: float | None = None


def _damage_rate(text: str) -> float:
    """Return the share of characters that look like encoding/OCR damage."""
    if not text:
        return 0.0
    damaged = len(_DAMAGE_MARKERS.findall(text)) + sum(
        1 for char in text if char in _C1_CONTROLS or char == "\ufffd"
    )
    return damaged / len(text)


def _ocr_mixed_token_rate(text: str) -> float:
    """Return the share of whitespace tokens mixing letters and digits."""
    tokens = text.split()
    if not tokens:
        return 0.0
    mixed = [
        token
        for token in _MIXED_TOKEN.findall(text)
        if not _CODE_TOKEN.fullmatch(token)
    ]
    return len(mixed) / len(tokens)


def _compressed_bits_per_char(text: str) -> float:
    """Return raw-deflate bits per UTF-8 byte as a compression perplexity."""
    encoded = text.encode("utf-8")
    if not encoded:
        return 0.0
    compressor = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15)
    compressed = compressor.compress(encoded) + compressor.flush()
    return 8.0 * len(compressed) / len(encoded)


def _duplicate_lines(text: str) -> int:
    """Return repeated long lines, a template-free duplicate-section signal."""
    lines = (" ".join(line.split()).casefold() for line in text.splitlines())
    counts = Counter(line for line in lines if len(line) >= _DUPLICATE_MIN_CHARS)
    return sum(count - 1 for count in counts.values() if count > 1)


def quality_signals(
    text: str,
    language: Language,
    *,
    ocr_confidence: float | None = None,
) -> QualitySignals:
    """Measure the observable quality components of one note.

    Args:
        text: The note as extracted, clean or degraded.
        language: Declared language; kept for API stability across proxies.
        ocr_confidence: Optional mean OCR confidence in ``[0, 1]`` reported by
            the ingestion front-end. Low confidence raises the OCR-noise
            severity to at least ``1 - ocr_confidence``; omitted for native
            text so the existing calibrated scores are unchanged.

    Returns:
        The components and their weighted score.
    """
    del language
    confidence = (
        None if ocr_confidence is None else max(0.0, min(1.0, float(ocr_confidence)))
    )
    mixed_token_noise = min(_ocr_mixed_token_rate(text) * _OCR_SCALE, 1.0)
    ocr_noise = mixed_token_noise
    if confidence is not None:
        ocr_noise = max(ocr_noise, 1.0 - confidence)
    character_noise = min(_damage_rate(text) * _CHARACTER_SCALE, 1.0)
    if len(text) < PERPLEXITY_MIN_CHARS:
        perplexity = 0.0
    else:
        bits = _compressed_bits_per_char(text)
        perplexity = min(
            max((bits - _PERPLEXITY_BASE_BITS) / _PERPLEXITY_SPAN_BITS, 0.0),
            1.0,
        )
    duplicate_sections = _duplicate_lines(text)
    score = (
        1.0
        - _OCR_WEIGHT * ocr_noise
        - _CHARACTER_WEIGHT * character_noise
        - _PERPLEXITY_WEIGHT * perplexity
        - _DUPLICATE_SECTION_PENALTY * min(duplicate_sections, 2)
    )
    return QualitySignals(
        ocr_noise=ocr_noise,
        character_noise=character_noise,
        perplexity=perplexity,
        duplicate_sections=duplicate_sections,
        score=max(0.0, min(1.0, score)),
        ocr_confidence=confidence,
    )


def quality_score(
    text: str,
    language: Language,
    *,
    ocr_confidence: float | None = None,
) -> float:
    """Return the quality proxy of one note, in ``[0, 1]`` (higher is better)."""
    return quality_signals(text, language, ocr_confidence=ocr_confidence).score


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
