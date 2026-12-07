"""Label-free nonconformity scores and the Mondrian stratum key.

The score ranks suspicion; it is not a probability of correctness. Conformal
risk control turns it into a threshold whose expected accepted-error loss is
bounded by ``alpha``. Whether accepted fields are right is measured separately
as ``coverage`` after review, never assumed from the score.

A risk-controlled threshold needs a score computable at inference, before the
label is known. The extraction schema has no model-reported confidence, and
adding one would mean trusting free text. The score here is built from signals
the pipeline already has:

- the presence state the extractor returned — abstaining (``absent``) and
  negating (``negated``) are riskier than asserting a value, because structural
  loss and negation are where degraded notes fail;
- whether the field's value is the printed surface (a condition's display
  term, a medication name, an allergy substance). Those require selecting the
  right mention, which is the harder half of extraction;
- the note's observable quality proxy, from :mod:`cdi.conformal.quality`;
- whether the evidence span itself carries mojibake or a replacement character.

``SCORE_VERSION`` names the hand-set formula so a calibration artifact can
never be read against a different score. The weights are a judgment, fixed
before calibration; F3-08 compares this heuristic with a calibrated score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from cdi.conformal.quality import QualityBucket
from cdi.extract import (
    CriticalityStratum,
    ExtractedField,
    Presence,
    ValueForm,
    stratum_for,
    tier_for,
    value_form_for,
)

SCORE_VERSION = "heuristic-v1"

# Hand-set penalties. A present value starts at zero suspicion; abstaining is
# the single strongest signal, because a missed field in a damaged note looks
# exactly like a correctly absent one.
_PRESENCE_PENALTY: dict[Presence, float] = {
    Presence.PRESENT: 0.0,
    Presence.NEGATED: 0.35,
    Presence.ABSENT: 0.25,
}
_PRINTED_PENALTY = 0.10
_QUALITY_WEIGHT = 0.25
_DAMAGED_SPAN_PENALTY = 0.15

_SPAN_DAMAGE = re.compile("[\u00c3\u00c2\u00e2\ufffd]")


@dataclass(frozen=True, slots=True)
class MondrianStratum:
    """One of the four observable strata: quality bucket x criticality."""

    quality: QualityBucket
    criticality: CriticalityStratum

    @property
    def label(self) -> str:
        """Return the stable ``quality/criticality`` name used in artifacts."""
        return f"{self.quality.value}/{self.criticality.value}"


def stratum_for_field(
    resource_type: str,
    field_path: str,
    quality: QualityBucket,
) -> MondrianStratum:
    """Return the Mondrian stratum of one field in one note.

    Args:
        resource_type: One of the four in-scope resources.
        field_path: FHIR element name from the catalogue.
        quality: The note's observable quality bucket.

    Returns:
        The field's ``quality x criticality`` stratum.

    Raises:
        KeyError: If the field is not in the catalogue.
    """
    criticality = stratum_for(tier_for(resource_type, field_path))
    return MondrianStratum(quality=quality, criticality=criticality)


def _claim_presence(field: ExtractedField | None) -> Presence:
    """Return the presence a missing claim stands for (an absent answer)."""
    return Presence.ABSENT if field is None else field.presence


def _printed(field: ExtractedField | None) -> bool:
    """Return whether the claim carries a printed-surface value."""
    if field is None:
        return False
    return value_form_for(field.resource_type, field.field_path) is ValueForm.PRINTED


def _damaged_span(field: ExtractedField | None) -> bool:
    """Return whether the evidence quote itself shows encoding damage."""
    if field is None or field.evidence is None:
        return False
    return bool(_SPAN_DAMAGE.search(field.evidence.text))


def nonconformity_score(field: ExtractedField | None, *, quality: float) -> float:
    """Score one field prediction without looking at its label.

    A higher score is less conforming, so the calibration accepts the
    low-score tail and escalates the rest. ``field`` is ``None`` when the
    extractor produced no claim for the instance, which is scored as an
    ``absent`` answer rather than a missing value.

    Args:
        field: The predicted field, or ``None`` for an absent answer.
        quality: The note's quality proxy in ``[0, 1]``.

    Returns:
        The score in ``[0, 1]``.
    """
    if not 0.0 <= quality <= 1.0:
        raise ValueError("quality must be within [0, 1]")

    score = (
        _PRESENCE_PENALTY[_claim_presence(field)]
        + (_PRINTED_PENALTY if _printed(field) else 0.0)
        + _QUALITY_WEIGHT * (1.0 - quality)
        + (_DAMAGED_SPAN_PENALTY if _damaged_span(field) else 0.0)
    )
    return max(0.0, min(1.0, score))
