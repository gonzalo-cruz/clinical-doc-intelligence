"""Split-level review policy at the error budget (F3-04).

The F3-01 calibration fixes what the policy does with one field; this module
measures what that policy costs on a held-out split. It reports the two
workload numbers ``docs/08-evaluation-design.md`` asks for, because a field
percentage alone is gameable by inflating the field count:

- **field review volume**: escalated fields over evaluable fields;
- **document review volume**: note variants with at least one escalated field
  over the note variants that were scored. The clean and degraded variants of
  one source document are different notes shown to a reviewer, so the workload
  keys on ``(variant, document_id)`` rather than silently unioning them.

The accepted-error loss is the held-out counterpart of the calibrated budget:
``accepted-and-wrong fields / fields``. It is a measured rate, not the
certified bound; the bound lives in the calibration rows as
``(errors + 1) / (n + 1) <= alpha``.

**Minimality is conditional.** Per stratum, risk control takes the largest
certified threshold, so within the family of observed-score thresholds this
policy needs the least review volume that stays within the budget on the
calibration split. It says nothing about the label-aware minimum (an oracle
that knows which fields are wrong can review fewer; F3-08 measures that gap)
and it is not a held-out guarantee.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.conformal.calibration import Decision, MondrianCalibration, decision_for
from cdi.conformal.evaluation import FieldOutcome, summarize_policy


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return the ratio, or ``None`` for an empty denominator."""
    if denominator == 0:
        return None
    return numerator / denominator


class ReviewPolicySummary(BaseModel):
    """Review workload and accepted-error loss of the calibrated policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(gt=0.0, lt=1.0)
    target_coverage: float = Field(gt=0.0, lt=1.0)
    fields: int = Field(ge=0)
    reviewed_fields: int = Field(ge=0)
    field_review_volume: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Escalated fields over evaluable fields.",
    )
    document_variants: int = Field(
        ge=0,
        description=(
            "Scored note variants. A clean and a degraded note of the same "
            "source document count separately, because each is one note a "
            "reviewer sees."
        ),
    )
    reviewed_document_variants: int = Field(
        ge=0,
        description="Note variants with at least one escalated field.",
    )
    document_review_volume: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Reviewed note variants over scored note variants.",
    )
    accepted_errors: int = Field(
        ge=0,
        description=(
            "Auto-accepted fields that were wrong. Descriptive on the "
            "held-out split; the certified bound is the calibration's."
        ),
    )
    accepted_error_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Accepted errors over evaluable fields.",
    )
    pooled_within_budget: bool | None = Field(
        default=None,
        description=(
            "The pooled held-out accepted-error rate is at most alpha. "
            "Descriptive and pooled across strata: the certified guarantee is "
            "per stratum, not this sample rate. ``None`` when no field was "
            "evaluated."
        ),
    )

    @model_validator(mode="after")
    def _check_counts(self) -> ReviewPolicySummary:
        """Require reviewed counts not to exceed their denominators."""
        if not self.reviewed_fields <= self.fields:
            raise ValueError("reviewed fields cannot exceed fields")
        if not self.reviewed_document_variants <= self.document_variants:
            raise ValueError("reviewed documents cannot exceed documents")
        if not self.accepted_errors <= self.fields:
            raise ValueError("accepted errors cannot exceed fields")
        return self


def summarize_review_policy(
    outcomes: Iterable[FieldOutcome],
    calibration: MondrianCalibration,
) -> ReviewPolicySummary:
    """Measure the policy's review workload and accepted-error loss.

    Args:
        outcomes: The evaluated split's scored fields. Clean and degraded
            outcomes may be combined; their ``variant`` keeps the document
            workload separate.
        calibration: The fitted artifact, which fixes the accept/review
            decision and the error budget.

    Returns:
        The split-level review policy summary.
    """
    rows = list(outcomes)
    counts = summarize_policy(rows, calibration)
    reviewed = set()
    for row in rows:
        if decision_for(calibration, row.stratum, row.score) is Decision.REVIEW:
            reviewed.add((row.variant, row.document_id))
    documents = {(row.variant, row.document_id) for row in rows}
    accepted_errors = counts.accepted - counts.accepted_correct
    observed_loss = _ratio(accepted_errors, counts.fields)
    return ReviewPolicySummary(
        alpha=calibration.alpha,
        target_coverage=calibration.target_coverage,
        fields=counts.fields,
        reviewed_fields=counts.reviewed,
        field_review_volume=_ratio(counts.reviewed, counts.fields),
        document_variants=len(documents),
        reviewed_document_variants=len(reviewed),
        document_review_volume=_ratio(len(reviewed), len(documents)),
        accepted_errors=accepted_errors,
        accepted_error_rate=observed_loss,
        pooled_within_budget=None
        if observed_loss is None
        else observed_loss <= calibration.alpha,
    )


__all__ = ["ReviewPolicySummary", "summarize_review_policy"]
