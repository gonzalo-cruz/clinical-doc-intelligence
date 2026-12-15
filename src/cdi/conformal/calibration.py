"""Per-stratum Mondrian conformal risk control and the accept/review decision.

The calibration split gives, for each of the four strata, the scores and the
ground-truth correctness of the fields whose labels are known. The policy does
not pick a score quantile: a quantile over scores alone pins only the share of
fields it accepts near ``1 - alpha``, with no statement about whether those
fields are correct. Instead it uses conformal risk control (Angelopoulos et
al., 2024). The loss of a threshold ``lambda`` is the accepted-error indicator
``L_i(lambda) = 1[s_i <= lambda and wrong_i]``, and per stratum the policy takes
the largest ``lambda`` whose finite-sample bound meets ``alpha``:

    (sum_i L_i(lambda) + 1) / (n + 1) <= alpha

Because the loss lies in ``[0, 1]``, this bounds the expected accepted-error
rate by ``alpha``, which is the coverage the Gate 3 claim uses: coverage after
review is ``1 - accepted errors / fields``.

Degenerate cases are explicit rather than accidental (D54's calendar caveat):

- an empty stratum, or one with too few fields for even an empty acceptance set
  to meet the bound (``1 / (n + 1) > alpha``), has no threshold. The policy
  escalates every field rather than inventing one;
- a stratum where every calibration field was correct has zero loss at every
  threshold. When the bound allows it, the policy accepts everything
  (``threshold = 1.0``);
- an acceptance set that must stay empty but is still certified gets a
  threshold just below the smallest calibration score: no calibration field is
  accepted, and any better-scoring field would be;
- ``risk`` is ``None`` when nothing was accepted, never ``NaN``.

``alpha`` is converted through its decimal string, so ``0.1`` is exactly one
tenth when the error budget is computed. Binary floating point would otherwise
turn ``floor(0.1 * 11 - 1)`` into an off-by-one on some inputs. A value just
below a decimal boundary (``nextafter(0.1, 0)``) stays just below it.

Critical and non-critical fields need not share one budget. ``calibrate``
accepts an optional ``non_critical_alpha``; the two critical strata stay on
``alpha`` and the two non-critical strata use the looser budget. With ``None``
(the default) every stratum uses ``alpha``, so existing artifacts and calls are
unchanged.

A reviewer is not universally perfect. If an escalated field is resolved with
an empirical error rate ``e_r``, post-review coverage is
``1 - accepted_errors / n - e_r * review_volume``. ``calibrate`` accepts an
optional ``reviewer_error_rate`` and counts the expected reviewer errors on
escalated calibration fields in the same finite-sample loss:

    (wrong_accepted + e_r * escalated + 1) / (n + 1) <= alpha

With ``e_r = 0`` (the default) this is exactly the existing binary rule; a
nonzero rate tightens the thresholds — or refuses to certify a stratum whose
review-all loss ``e_r + 1 / (n + 1)`` already exceeds ``alpha``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from cdi.conformal.quality import QualityBucket
from cdi.conformal.scores import MondrianStratum
from cdi.extract import CriticalityStratum


class Decision(StrEnum):
    """What the review policy does with one field."""

    ACCEPT = "accept"
    REVIEW = "review"


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    """One labelled calibration field: its score and whether it was right.

    Attributes:
        score: The label-free nonconformity score, in ``[0, 1]``.
        correct: Whether the prediction agrees with the calibration label. A
            fabricated claim and a failed document are wrong.
    """

    score: float
    correct: bool


class StratumCalibration(BaseModel):
    """The fitted risk-controlled threshold of one Mondrian stratum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: QualityBucket
    criticality: CriticalityStratum
    fields: int = Field(ge=0)
    allowed_errors: int = Field(
        ge=-1,
        description=(
            "Largest accepted-error count whose finite-sample bound "
            "``(errors + 1) / (n + 1)`` still meets alpha. Negative means no "
            "threshold can be certified and every field escalates."
        ),
    )
    accepted: int = Field(
        ge=0,
        description="Calibration fields the chosen threshold auto-accepts.",
    )
    errors: int = Field(
        ge=0,
        description="Accepted calibration fields that are wrong.",
    )
    threshold: float | None = Field(
        default=None,
        description=(
            "Largest certified threshold in ``[0, 1]``. ``None`` means the "
            "stratum could not be calibrated and every field escalates."
        ),
    )

    @model_validator(mode="after")
    def _check_counts(self) -> StratumCalibration:
        """Require internally consistent calibration counts."""
        if not self.errors <= self.accepted <= self.fields:
            raise ValueError(
                "calibration counts must satisfy errors <= accepted <= fields"
            )
        if self.threshold is None and self.accepted != 0:
            raise ValueError("an uncalibrated stratum accepts no field")
        if self.threshold is not None and self.errors > self.allowed_errors:
            raise ValueError("accepted errors exceed the finite-sample budget")
        return self

    @property
    def label(self) -> str:
        """Return the stable ``quality/criticality`` name."""
        return f"{self.quality.value}/{self.criticality.value}"

    @property
    def calibrated(self) -> bool:
        """Return whether a finite threshold exists."""
        return self.threshold is not None


class MondrianCalibration(BaseModel):
    """A complete calibration artifact: four strata and how it was fitted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(
        gt=0.0,
        lt=1.0,
        description=(
            "Critical-field (or uniform, when non_critical_alpha is None) "
            "accepted-error budget."
        ),
    )
    non_critical_alpha: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "Optional non-critical accepted-error budget. ``None`` keeps every "
            "stratum on ``alpha``, which is the uniform default."
        ),
    )
    quality_threshold: float = Field(ge=0.0, le=1.0)
    quality_proxy: str = Field(min_length=1)
    score_version: str = Field(min_length=1)
    calibration_split: str = Field(min_length=1)
    calibration_run: str = Field(min_length=1)
    calibration_documents: int = Field(ge=0)
    calibration_fields: int = Field(ge=0)
    reviewer_error_rate: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description=(
            "Empirical reviewer error rate counted against escalated fields "
            "in the finite-sample coverage bound; zero is a perfect reviewer."
        ),
    )
    strata: tuple[StratumCalibration, ...] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def _check_strata(self) -> MondrianCalibration:
        """Require each of the four strata exactly once."""
        expected = {
            f"{quality.value}/{criticality.value}"
            for quality in QualityBucket
            for criticality in CriticalityStratum
        }
        if {row.label for row in self.strata} != expected:
            raise ValueError("calibration must carry each Mondrian stratum once")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        """Keep historical artifacts byte-identical when e_r is the default."""
        payload = handler(self)
        if self.reviewer_error_rate == 0.0 and isinstance(payload, Mapping):
            payload.pop("reviewer_error_rate", None)
        return payload

    def row(self, stratum: MondrianStratum) -> StratumCalibration:
        """Return the fitted row of one stratum.

        Raises:
            KeyError: If the stratum is not in the artifact.
        """
        for row in self.strata:
            if row.label == stratum.label:
                return row
        raise KeyError(f"stratum {stratum.label!r} is not calibrated")

    @property
    def target_coverage(self) -> float:
        """Return ``1 - alpha``, the coverage the critical strata target."""
        return 1.0 - self.alpha

    def alpha_for(self, criticality: CriticalityStratum) -> float:
        """Return the accepted-error budget of one criticality stratum.

        Args:
            criticality: Critical or non-critical stratum.

        Returns:
            ``non_critical_alpha`` for non-critical fields when it is set;
            otherwise the uniform ``alpha``.
        """
        if (
            criticality is CriticalityStratum.NON_CRITICAL
            and self.non_critical_alpha is not None
        ):
            return self.non_critical_alpha
        return self.alpha

    def target_coverage_for(self, criticality: CriticalityStratum) -> float:
        """Return the coverage the given criticality stratum targets."""
        return 1.0 - self.alpha_for(criticality)


def error_budget(fields: int, alpha: float) -> int:
    """Return the largest accepted-error count the finite-sample bound allows.

    A threshold is certified when ``(errors + 1) / (fields + 1) <= alpha``.
    Solving for the count gives ``floor(alpha * (fields + 1) - 1)``. The result
    is ``-1`` when no acceptance set can be certified, including an empty
    stratum.

    Args:
        fields: Number of labelled calibration fields in the stratum.
        alpha: Accepted-error budget in ``(0, 1)``.

    Returns:
        The maximum tolerated accepted-error count, possibly ``-1``.

    Raises:
        ValueError: If ``fields`` is negative or ``alpha`` is outside ``(0, 1)``.
    """
    if fields < 0:
        raise ValueError("fields must be non-negative")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    # ``0.1`` is not exact in binary; read the decimal string the caller wrote,
    # so an exact boundary does not shift and a value just below it stays below.
    alpha_fraction = Fraction(str(alpha))
    return math.floor(alpha_fraction * (fields + 1) - 1)


def _certified_loss_bound(
    *,
    wrong: int,
    escalated: int,
    fields: int,
    reviewer_error_rate: float,
) -> bool:
    """Return whether the finite-sample loss bound with reviewer error meets alpha.

    The caller checks the bound against the stratum's budget by using
    :func:`_within_loss_bound`; this helper validates the shared domain.
    """
    return (
        0 <= wrong <= fields
        and 0 <= escalated <= fields
        and wrong + escalated <= fields
        and reviewer_error_rate >= 0.0
    )


def _within_loss_bound(
    *,
    wrong: int,
    escalated: int,
    fields: int,
    alpha: float,
    reviewer_error_rate: float,
) -> bool:
    """Check ``(wrong + e_r * escalated + 1) / (n + 1) <= alpha`` exactly."""
    if not _certified_loss_bound(
        wrong=wrong,
        escalated=escalated,
        fields=fields,
        reviewer_error_rate=reviewer_error_rate,
    ):
        return False
    loss = (
        Fraction(wrong)
        + Fraction(str(reviewer_error_rate)) * Fraction(escalated)
        + Fraction(1)
    )
    return loss / Fraction(fields + 1) <= Fraction(str(alpha))


def risk_controlled_threshold(
    samples: Sequence[CalibrationSample],
    *,
    alpha: float,
    reviewer_error_rate: float = 0.0,
) -> float | None:
    """Return the broadest threshold whose accepted-error bound meets alpha.

    Thresholds are the observed calibration scores, so no cutoff is invented
    between observed values. Accepting every field is represented by ``1.0``.
    A nonzero ``reviewer_error_rate`` adds ``e_r * escalated`` expected
    reviewer errors to the finite-sample loss, so the threshold must leave room
    for both accepted errors and mistakes on the reviewed tail.

    Args:
        samples: Labelled calibration fields of one stratum.
        alpha: Accepted-error budget in ``(0, 1)``.
        reviewer_error_rate: Empirical reviewer error rate in ``[0, 1)``.

    Returns:
        The largest certified threshold, or ``None`` when no acceptance set can
        be certified. A threshold just below the smallest score is returned
        when the empty acceptance set is certified but accepting the best field
        is not; if that threshold would fall below the score domain, no field
        can be accepted and ``None`` is returned instead.

    Raises:
        ValueError: If ``alpha`` is outside ``(0, 1)``, a score is outside
            ``[0, 1]`` or ``reviewer_error_rate`` is outside ``[0, 1)``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    if not 0.0 <= reviewer_error_rate < 1.0:
        raise ValueError("reviewer_error_rate must be within [0, 1)")
    ordered = sorted(samples, key=lambda sample: sample.score)
    for sample in ordered:
        if not 0.0 <= sample.score <= 1.0:
            raise ValueError("calibration scores must be within [0, 1]")

    fields = len(ordered)
    # With a perfect reviewer this is the existing integer error budget. The
    # explicit bound check below handles the fractional reviewer term too.
    if reviewer_error_rate == 0.0 and error_budget(fields, alpha) < 0:
        return None
    if not _within_loss_bound(
        wrong=0,
        escalated=fields,
        fields=fields,
        alpha=alpha,
        reviewer_error_rate=reviewer_error_rate,
    ):
        return None

    wrong = 0
    accepted = 0
    best: float | None = None
    index = 0
    while index < fields:
        score = ordered[index].score
        group = 0
        while index < fields and ordered[index].score == score:
            wrong += 0 if ordered[index].correct else 1
            group += 1
            index += 1
        candidate_accepted = accepted + group
        if not _within_loss_bound(
            wrong=wrong,
            escalated=fields - candidate_accepted,
            fields=fields,
            alpha=alpha,
            reviewer_error_rate=reviewer_error_rate,
        ):
            break
        accepted = candidate_accepted
        best = score

    if accepted == fields and _within_loss_bound(
        wrong=wrong,
        escalated=0,
        fields=fields,
        alpha=alpha,
        reviewer_error_rate=reviewer_error_rate,
    ):
        # Every calibration field fits the budget: accept everything, including
        # scores above the largest one the calibration observed.
        return 1.0
    if best is None:
        # The certified acceptance set is empty. A threshold just below the
        # smallest score accepts no calibration field but still admits a
        # better-scoring field at inference. If that lands below the score
        # domain, no field in [0, 1] can be accepted: escalate all.
        candidate = math.nextafter(ordered[0].score, -math.inf)
        return candidate if candidate >= 0.0 else None
    return best


def _accepted_counts(
    samples: Sequence[CalibrationSample],
    threshold: float | None,
) -> tuple[int, int]:
    """Return ``(accepted, errors)`` at one threshold."""
    if threshold is None:
        return 0, 0
    accepted = sum(1 for sample in samples if sample.score <= threshold)
    errors = sum(
        1 for sample in samples if sample.score <= threshold and not sample.correct
    )
    return accepted, errors


def calibrate(
    samples: Mapping[MondrianStratum, Sequence[CalibrationSample]],
    *,
    alpha: float,
    non_critical_alpha: float | None = None,
    reviewer_error_rate: float = 0.0,
    quality_threshold: float,
    calibration_split: str,
    calibration_run: str,
    calibration_documents: int,
    quality_proxy: str,
    score_version: str,
) -> MondrianCalibration:
    """Fit one risk-controlled threshold per Mondrian stratum.

    Args:
        samples: Labelled calibration fields keyed by stratum. A missing
            stratum is fitted as uncalibrated (``fields = 0``).
        alpha: Accepted-error budget in ``(0, 1)`` for critical strata. When
            ``non_critical_alpha`` is ``None`` it applies to every stratum.
        non_critical_alpha: Optional accepted-error budget in ``(0, 1)`` for
            the two non-critical strata. ``None`` keeps the uniform default.
        reviewer_error_rate: Empirical reviewer error rate in ``[0, 1)``
            folded into the coverage bound. Zero keeps the perfect-reviewer
            rule unchanged.
        quality_threshold: Score cutoff that produced the quality buckets.
        calibration_split: Split name the calibration run read.
        calibration_run: Run id of the calibration predictions.
        calibration_documents: Documents in the calibration split.
        quality_proxy: Version of the quality proxy.
        score_version: Version of the nonconformity score.

    Returns:
        The complete calibration artifact.

    Raises:
        ValueError: If ``alpha``, ``non_critical_alpha`` or
            ``reviewer_error_rate`` is outside its domain, the quality
            threshold is outside ``[0, 1]`` or a score is outside ``[0, 1]``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    if non_critical_alpha is not None and not 0.0 < non_critical_alpha < 1.0:
        raise ValueError("non_critical_alpha must be within (0, 1)")
    if not 0.0 <= reviewer_error_rate < 1.0:
        raise ValueError("reviewer_error_rate must be within [0, 1)")
    if not 0.0 <= quality_threshold <= 1.0:
        raise ValueError("quality_threshold must be within [0, 1]")

    rows: list[StratumCalibration] = []
    for quality in QualityBucket:
        for criticality in CriticalityStratum:
            stratum = MondrianStratum(quality=quality, criticality=criticality)
            values = list(samples.get(stratum, ()))
            stratum_alpha = (
                non_critical_alpha
                if criticality is CriticalityStratum.NON_CRITICAL
                and non_critical_alpha is not None
                else alpha
            )
            threshold = risk_controlled_threshold(
                values,
                alpha=stratum_alpha,
                reviewer_error_rate=reviewer_error_rate,
            )
            accepted, errors = _accepted_counts(values, threshold)
            rows.append(
                StratumCalibration(
                    quality=quality,
                    criticality=criticality,
                    fields=len(values),
                    allowed_errors=error_budget(len(values), stratum_alpha),
                    accepted=accepted,
                    errors=errors,
                    threshold=threshold,
                )
            )

    return MondrianCalibration(
        alpha=alpha,
        non_critical_alpha=non_critical_alpha,
        reviewer_error_rate=reviewer_error_rate,
        quality_threshold=quality_threshold,
        quality_proxy=quality_proxy,
        score_version=score_version,
        calibration_split=calibration_split,
        calibration_run=calibration_run,
        calibration_documents=calibration_documents,
        calibration_fields=sum(row.fields for row in rows),
        strata=tuple(rows),
    )


def threshold_for(
    calibration: MondrianCalibration,
    stratum: MondrianStratum,
) -> float | None:
    """Return a stratum's calibrated threshold, or ``None`` if uncalibrated."""
    return calibration.row(stratum).threshold


def decision_for(
    calibration: MondrianCalibration,
    stratum: MondrianStratum,
    score: float,
) -> Decision:
    """Return whether a field is auto-accepted or escalated to review.

    The comparison is inclusive: a score at the threshold is accepted, which
    is how the risk-controlled calibration counted it. It does not promise
    that an accepted field is correct; that is the ``risk`` rate. An
    uncalibrated stratum escalates every field.

    Args:
        calibration: The fitted artifact.
        stratum: The field's Mondrian stratum.
        score: The field's nonconformity score.

    Returns:
        ``ACCEPT`` or ``REVIEW``.
    """
    threshold = threshold_for(calibration, stratum)
    if threshold is None:
        return Decision.REVIEW
    return Decision.ACCEPT if score <= threshold else Decision.REVIEW
