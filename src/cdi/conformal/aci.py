"""Adaptive conformal inference fed by review-queue labels (F3-05).

The Mondrian calibration of F3-01 fixes one ``alpha`` at fit time. A deployed
policy sees a stream of notes whose difficulty can change, so a fixed budget
can drift below its target coverage without any label at calibration time
telling us. ACI (Gibbs & Candès, 2021) closes the loop with the labels the
review queue already produces:

    alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - loss_t), min, max)

When the observed accepted-error loss exceeds the target, ``alpha`` falls, the
per-stratum risk-controlled thresholds are refit at that tighter budget, and
more fields escalate to review. When loss is below target, ``alpha`` rises and
the policy spends the budget it has.

Each stratum now carries its **own** ``alpha_{t,g}`` and its own refit
threshold. The update is

    alpha_{t+1,g} = clip(alpha_{t,g} + gamma * (alpha_target - loss_{t,g}))

so a stratum that starts slipping tightens only its own threshold; healthy
strata keep their budget and are not over-reviewed. A stratum enters the signal
only with at least ``MIN_STRATUM_AUDITS`` audited fields, because one unlucky
label must not move the budget; with no signal its ``alpha_{t,g}`` holds.

``loss_{t,g}`` is the audit-reweighted accepted-error loss plus the expected
reviewer error on escalated fields, ``e_r * escalated / fields``. An empirical
reviewer error rate ``e_r`` is therefore folded into both the coverage bound
and the controller: post-review coverage is
``1 - accepted_errors / fields - e_r * review_volume``.

**What the loop can observe.** An escalated field is resolved by the reviewer,
so it is covered after review and its verdict does not count as loss. An
auto-accepted field carries no label unless it is audited, and escalation is
score-based, so the reviewed set is not a random sample of the accepted tail
(D57). The loop therefore needs a **sampled audit** of auto-accepted fields:
``audit_rate`` is the probability that such a field's latent label enters the
window. The loss estimate over a window is

    loss = accepted * (audited_wrong / audited) / fields

which is the accepted-error rate over all fields, reweighted by the audited
share. With no audited field the window carries no signal and ``alpha`` does
not move; a silent update would be an invented label.

**What the report measures.** The controller never sees the true labels of
unaudited fields. The report also tracks the harness's latent coverage — a
field is covered when it is escalated, or accepted and correct — so the
long-run guarantee can be checked without being used as an input. Coverage is
reported over the whole stream and over its second half, the post-warm-up
"long-run" window the acceptance criterion reads. Only the second half decides
``meets_target``; the first half is adaptation.

The stream runner is a simulation over a labelled split, not a live reviewer:
by default the reviewer resolves every escalated field perfectly; a nonzero
``reviewer_error_rate`` charges the expected reviewer mistake on the escalated
share. The audit draws from latent labels. That is the "estimate its update on
a labelled split" branch D57 allows. It reads local predictions only and never
calls a model.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.conformal.calibration import CalibrationSample, risk_controlled_threshold
from cdi.conformal.evaluation import DEFAULT_ALPHA, DEFAULT_SEED
from cdi.conformal.quality import QualityBucket
from cdi.conformal.scores import MondrianStratum
from cdi.extract import CriticalityStratum

# ACI is a slow controller: gamma is the share of the gap it closes per window.
# 0.02 moves alpha by at most 2 pp per window, which is enough for the ~100
# windows of a long replay without letting one noisy audit flip the policy.
DEFAULT_GAMMA = 0.02
# A tenth of auto-accepted fields audited. Lower is cheaper but a window then
# carries too few labels to estimate the accepted-error rate.
DEFAULT_AUDIT_RATE = 0.1
# One window is one batch of notes a reviewer processes; 20 keeps each window
# large enough for a stable loss estimate on the dev split.
DEFAULT_WINDOW_DOCUMENTS = 20
# A stratum enters the window signal only with enough audits to estimate its
# loss; below this the worst-stratum rule would chase one unlucky label.
MIN_STRATUM_AUDITS = 5
# Alpha stays strictly inside (0, 1): a zero budget has no certified
# threshold, and a budget at one accepts everything without a guarantee.
MIN_ALPHA = 1e-3
MAX_ALPHA = 0.999

ACI_JSON = "aci.json"
ACI_MARKDOWN = "aci.md"


@dataclass(frozen=True, slots=True)
class StreamField:
    """One field of the review stream, with its latent label.

    Attributes:
        stratum: The observable ``quality x criticality`` stratum.
        score: The label-free nonconformity score in ``[0, 1]``.
        correct: The latent label in the review queue's vocabulary: ``accept``
            means the original claim was correct, ``edit`` and ``reject`` mean
            it was wrong. The controller reads it only when the field is
            auto-accepted and drawn by the audit.
    """

    stratum: MondrianStratum
    score: float
    correct: bool


@dataclass(frozen=True, slots=True)
class StreamDocument:
    """One note in the review stream: its id and its scored fields."""

    document_id: str
    fields: tuple[StreamField, ...]


@dataclass(frozen=True, slots=True)
class _StratumTotals:
    """Latent and observed counts for one stratum in one block."""

    fields: int = 0
    accepted: int = 0
    escalated: int = 0
    audited: int = 0
    audited_wrong: int = 0
    accepted_errors: int = 0


@dataclass(slots=True)
class _Window:
    """Accumulators for the window currently being scored."""

    documents: int = 0
    fields: int = 0
    accepted: int = 0
    escalated: int = 0
    audited: int = 0
    audited_wrong: int = 0
    covered: int = 0
    strata: dict[MondrianStratum, _StratumTotals] = field(default_factory=dict)


def _increment(
    counts: _StratumTotals,
    *,
    accepted: bool,
    audited: bool,
    correct: bool,
) -> _StratumTotals:
    """Return one stratum's counts after one more field."""
    return _StratumTotals(
        fields=counts.fields + 1,
        accepted=counts.accepted + int(accepted),
        escalated=counts.escalated + int(not accepted),
        audited=counts.audited + int(audited),
        audited_wrong=counts.audited_wrong + int(audited and not correct),
        accepted_errors=counts.accepted_errors + int(accepted and not correct),
    )


def _loss(
    counts: _StratumTotals,
    *,
    reviewer_error_rate: float = 0.0,
) -> float | None:
    """Return accepted-error loss plus expected reviewer errors on escalations."""
    if counts.fields == 0:
        return None
    reviewer_loss = reviewer_error_rate * counts.escalated / counts.fields
    if counts.audited == 0:
        if counts.accepted == 0 and reviewer_error_rate > 0.0:
            return reviewer_loss
        return None
    accepted_wrong = counts.accepted * counts.audited_wrong / counts.audited
    return accepted_wrong / counts.fields + reviewer_loss


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return the ratio, or ``None`` for an empty denominator."""
    if denominator == 0:
        return None
    return numerator / denominator


def aci_update(
    alpha: float,
    observed_loss: float,
    *,
    target_alpha: float,
    gamma: float,
    min_alpha: float = MIN_ALPHA,
    max_alpha: float = MAX_ALPHA,
) -> float:
    """Return the next budget after one observed window.

    The update is the ACI rule ``alpha + gamma * (target - loss)``, clipped to
    ``[min_alpha, max_alpha]`` so the next calibration always has a budget.
    A loss above target lowers alpha, which tightens the risk-controlled
    thresholds and escalates more fields.

    Args:
        alpha: Current accepted-error budget in ``(0, 1)``.
        observed_loss: Estimated accepted-error loss of the window, in
            ``[0, 1]``.
        target_alpha: The budget the loop holds, in ``(0, 1)``.
        gamma: Step size, positive.
        min_alpha: Lower clip, in ``(0, target_alpha)``.
        max_alpha: Upper clip, in ``(target_alpha, 1)``.

    Returns:
        The next budget, strictly inside ``(0, 1)``.

    Raises:
        ValueError: If a rate or the step size is outside its domain, or the
            clip bounds do not straddle the target.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    if not 0.0 < target_alpha < 1.0:
        raise ValueError("target_alpha must be within (0, 1)")
    if not 0.0 <= observed_loss <= 1.0:
        raise ValueError("observed_loss must be within [0, 1]")
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")
    if not 0.0 < min_alpha < target_alpha:
        raise ValueError("min_alpha must be in (0, target_alpha)")
    if not target_alpha < max_alpha < 1.0:
        raise ValueError("max_alpha must be in (target_alpha, 1)")
    next_alpha = alpha + gamma * (target_alpha - observed_loss)
    return min(max_alpha, max(min_alpha, next_alpha))


def thresholds_for(
    samples: Mapping[MondrianStratum, Sequence[CalibrationSample]],
    *,
    alpha: float,
    reviewer_error_rate: float = 0.0,
) -> dict[MondrianStratum, float | None]:
    """Refit every stratum's risk-controlled threshold at one budget.

    The calibration samples are the F3-01 artefact: the loop changes the
    budget, not the labels or the score. A missing stratum is uncalibrated, so
    every field in it escalates.

    Args:
        samples: Labelled calibration fields keyed by stratum.
        alpha: Accepted-error budget in ``(0, 1)``.
        reviewer_error_rate: Empirical reviewer error rate in ``[0, 1)``.

    Returns:
        A threshold per supplied stratum; ``None`` means uncalibrated.

    Raises:
        ValueError: If ``alpha`` is outside ``(0, 1)`` or the reviewer error
            rate is outside ``[0, 1)``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    if not 0.0 <= reviewer_error_rate < 1.0:
        raise ValueError("reviewer_error_rate must be within [0, 1)")
    return {
        stratum: risk_controlled_threshold(
            values,
            alpha=alpha,
            reviewer_error_rate=reviewer_error_rate,
        )
        for stratum, values in samples.items()
    }


def thresholds_for_alphas(
    samples: Mapping[MondrianStratum, Sequence[CalibrationSample]],
    alphas: Mapping[MondrianStratum, float],
    *,
    reviewer_error_rate: float = 0.0,
) -> dict[MondrianStratum, float | None]:
    """Refit each stratum's threshold at its own budget ``alpha_{t,g}``.

    Args:
        samples: Labelled calibration fields keyed by stratum.
        alphas: Per-stratum accepted-error budgets in ``(0, 1)``.
        reviewer_error_rate: Empirical reviewer error rate in ``[0, 1)``.

    Returns:
        A threshold per supplied stratum; ``None`` means uncalibrated.

    Raises:
        ValueError: If any stratum budget is outside ``(0, 1)`` or the
            reviewer error rate is outside ``[0, 1)``.
    """
    if not 0.0 <= reviewer_error_rate < 1.0:
        raise ValueError("reviewer_error_rate must be within [0, 1)")
    for alpha in alphas.values():
        _validated_alpha(alpha)
    return {
        stratum: risk_controlled_threshold(
            values,
            alpha=alphas[stratum],
            reviewer_error_rate=reviewer_error_rate,
        )
        for stratum, values in samples.items()
        if stratum in alphas
    }


def _validated_alpha(alpha: float) -> float:
    """Return ``alpha`` after checking it is a valid error budget."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    return alpha


class ACIStep(BaseModel):
    """One window of the stream: what it observed and how alpha moved."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: int = Field(ge=1)
    documents: int = Field(gt=0)
    fields: int = Field(ge=0)
    accepted: int = Field(ge=0)
    escalated: int = Field(ge=0)
    audited: int = Field(ge=0)
    audited_wrong: int = Field(ge=0)
    observed_loss: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Audit-reweighted accepted-error loss of the window. ``None`` "
            "when no auto-accepted field was audited, so alpha did not move."
        ),
    )
    observed_stratum: str | None = Field(
        default=None,
        description=(
            "Stratum whose loss drove the update, or ``pooled`` when no "
            "stratum carried enough audits. ``None`` when there is no "
            "observed loss."
        ),
    )
    window_coverage: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Latent post-review coverage of the window; not an input.",
    )
    cumulative_coverage: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Latent post-review coverage over every field so far.",
    )
    alpha_before: float = Field(gt=0.0, lt=1.0)
    alpha_after: float = Field(gt=0.0, lt=1.0)
    stratum_losses: dict[str, float] = Field(
        default_factory=dict,
        description="Observed loss per stratum that carried an audit signal.",
    )
    stratum_alpha_before: dict[str, float] = Field(
        default_factory=dict,
        description="Per-stratum budget before this window's independent update.",
    )
    stratum_alpha_after: dict[str, float] = Field(
        default_factory=dict,
        description="Per-stratum budget after this window's independent update.",
    )

    @model_validator(mode="after")
    def _check_counts(self) -> ACIStep:
        """Require the window counts to stay internally consistent."""
        if not self.accepted + self.escalated == self.fields:
            raise ValueError("accepted plus escalated must equal fields")
        if not self.audited <= self.accepted:
            raise ValueError("audited fields cannot exceed accepted fields")
        if not self.audited_wrong <= self.audited:
            raise ValueError("audited wrong fields cannot exceed audited fields")
        if (self.observed_loss is None) != (self.observed_stratum is None):
            raise ValueError("observed loss and stratum must be set together")
        return self


class ACIStratumRow(BaseModel):
    """Long-run coverage and cumulative counts of one Mondrian stratum.

    The counts cover the whole stream, while ``coverage`` is the long-run
    (second-half) rate the pooled verdict reads. ``cumulative_coverage`` keeps
    the adaptation cost visible instead of hiding it in the summary row.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: str = Field(min_length=1)
    criticality: str = Field(min_length=1)
    fields: int = Field(ge=0)
    accepted: int = Field(ge=0)
    escalated: int = Field(ge=0)
    audited: int = Field(ge=0)
    audited_wrong: int = Field(ge=0)
    accepted_errors: int = Field(
        ge=0,
        description=(
            "Latent accepted errors over the whole stream. The report measures "
            "them; the controller never sees the unaudited ones."
        ),
    )
    reviewer_errors: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Expected reviewer errors over the escalated fields at the "
            "empirical reviewer error rate."
        ),
    )
    final_alpha: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="This stratum's own budget alphas_t,g at the end of the loop.",
    )
    coverage: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Latent post-review coverage over the long-run (second-half) "
            "window, the same window the pooled verdict reads."
        ),
    )
    cumulative_coverage: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Latent post-review coverage over the whole stream.",
    )
    meets_target: bool | None = Field(
        default=None,
        description=(
            "Long-run stratum coverage is at least the target under this "
            "stratum's own budget."
        ),
    )

    @property
    def label(self) -> str:
        """Return the stable ``quality/criticality`` name."""
        return f"{self.quality}/{self.criticality}"


class ACIReport(BaseModel):
    """The ACI trace, its long-run coverage and the per-stratum readout."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_alpha: float = Field(gt=0.0, lt=1.0)
    target_coverage: float = Field(gt=0.0, lt=1.0)
    gamma: float = Field(gt=0.0)
    audit_rate: float = Field(ge=0.0, le=1.0)
    reviewer_error_rate: float = Field(default=0.0, ge=0.0, lt=1.0)
    seed: int
    window_documents: int = Field(ge=1)
    epochs: int = Field(ge=1)
    variant: str = Field(min_length=1)
    calibration_split: str = Field(min_length=1)
    calibration_run: str = Field(min_length=1)
    evaluation_split: str = Field(min_length=1)
    evaluation_run: str = Field(min_length=1)
    quality_threshold: float = Field(ge=0.0, le=1.0)
    quality_proxy: str = Field(min_length=1)
    score_version: str = Field(min_length=1)
    documents: int = Field(ge=0, description="Stream documents in one epoch.")
    fields: int = Field(ge=0, description="Scored fields over every epoch.")
    steps: tuple[ACIStep, ...] = ()
    final_alpha: float = Field(gt=0.0, lt=1.0)
    final_alphas: dict[str, float] = Field(
        default_factory=dict,
        description="Final independent budget alpha_{t,g} per stratum label.",
    )
    cumulative_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    long_run_coverage: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Latent post-review coverage over the second half of the steps, "
            "the post-warm-up window the acceptance criterion reads."
        ),
    )
    minimum_window_coverage: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Lowest latent window coverage in the long-run half.",
    )
    meets_target: bool | None = Field(
        default=None,
        description=(
            "Long-run coverage is at least the target and every populated "
            "stratum is too. ``None`` when the stream scored no field."
        ),
    )
    strata_meet_target: bool | None = Field(
        default=None,
        description=(
            "Every populated stratum's latent coverage is at least the target "
            "under its own independent budget."
        ),
    )
    strata: tuple[ACIStratumRow, ...] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def _check_strata(self) -> ACIReport:
        """Require each of the four Mondrian strata exactly once."""
        expected = {
            f"{quality.value}/{criticality.value}"
            for quality in QualityBucket
            for criticality in CriticalityStratum
        }
        if {row.label for row in self.strata} != expected:
            raise ValueError("an ACI report carries each of the four strata once")
        return self


def _score_document(
    document: StreamDocument,
    thresholds: Mapping[MondrianStratum, float | None],
    window: _Window,
    totals: dict[MondrianStratum, _StratumTotals],
    rng: random.Random,
    audit_rate: float,
    reviewer_error_rate: float = 0.0,
) -> None:
    """Score one note into the window, the audit and the stratum totals."""
    for item in document.fields:
        if not 0.0 <= item.score <= 1.0:
            raise ValueError(
                f"{document.document_id} carries a score outside [0, 1]: {item.score}"
            )
        threshold = thresholds.get(item.stratum)
        accepted = threshold is not None and item.score <= threshold
        window.fields += 1
        if accepted:
            window.covered += int(item.correct)
        else:
            window.covered += 1.0 - reviewer_error_rate
        if accepted:
            window.accepted += 1
        else:
            window.escalated += 1

        audited = accepted and rng.random() < audit_rate
        if audited:
            window.audited += 1
            window.audited_wrong += int(not item.correct)

        totals[item.stratum] = _increment(
            totals.get(item.stratum, _StratumTotals()),
            accepted=accepted,
            audited=audited,
            correct=item.correct,
        )
        window.strata[item.stratum] = _increment(
            window.strata.get(item.stratum, _StratumTotals()),
            accepted=accepted,
            audited=audited,
            correct=item.correct,
        )


def _combine(first: _StratumTotals, second: _StratumTotals) -> _StratumTotals:
    """Return the sum of two count blocks."""
    return _StratumTotals(
        fields=first.fields + second.fields,
        accepted=first.accepted + second.accepted,
        escalated=first.escalated + second.escalated,
        audited=first.audited + second.audited,
        audited_wrong=first.audited_wrong + second.audited_wrong,
        accepted_errors=first.accepted_errors + second.accepted_errors,
    )


def _coverage(
    counts: _StratumTotals,
    *,
    reviewer_error_rate: float = 0.0,
) -> float | None:
    """Return latent post-review coverage, including reviewer mistakes."""
    covered = (
        counts.escalated * (1.0 - reviewer_error_rate)
        + counts.accepted
        - counts.accepted_errors
    )
    return _ratio(covered, counts.fields)


def _stratum_rows(
    totals: Mapping[MondrianStratum, _StratumTotals],
    long_run_totals: Mapping[MondrianStratum, _StratumTotals],
    *,
    target_coverage: float,
    reviewer_error_rate: float = 0.0,
    final_alphas: Mapping[MondrianStratum, float] | None = None,
) -> tuple[ACIStratumRow, ...]:
    """Build the four stratum rows in the report's stable order.

    Counts are cumulative over the stream; ``coverage`` is the long-run
    (second-half) rate, so a stratum row and the pooled verdict read the same
    window. ``cumulative_coverage`` keeps the adaptation cost visible.
    """
    rows: list[ACIStratumRow] = []
    for quality in QualityBucket:
        for criticality in CriticalityStratum:
            stratum = MondrianStratum(quality=quality, criticality=criticality)
            counts = totals.get(stratum, _StratumTotals())
            long_run = _coverage(
                long_run_totals.get(stratum, _StratumTotals()),
                reviewer_error_rate=reviewer_error_rate,
            )
            rows.append(
                ACIStratumRow(
                    quality=quality.value,
                    criticality=criticality.value,
                    fields=counts.fields,
                    accepted=counts.accepted,
                    escalated=counts.escalated,
                    audited=counts.audited,
                    audited_wrong=counts.audited_wrong,
                    accepted_errors=counts.accepted_errors,
                    reviewer_errors=counts.escalated * reviewer_error_rate,
                    final_alpha=(
                        None if final_alphas is None else final_alphas.get(stratum)
                    ),
                    coverage=long_run,
                    cumulative_coverage=_coverage(
                        counts, reviewer_error_rate=reviewer_error_rate
                    ),
                    meets_target=None
                    if long_run is None
                    else long_run >= target_coverage,
                )
            )
    return tuple(rows)


def run_aci(
    documents: Sequence[StreamDocument],
    samples: Mapping[MondrianStratum, Sequence[CalibrationSample]],
    *,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
    audit_rate: float = DEFAULT_AUDIT_RATE,
    reviewer_error_rate: float = 0.0,
    window_documents: int = DEFAULT_WINDOW_DOCUMENTS,
    epochs: int = 1,
    seed: int = DEFAULT_SEED,
    variant: str = "stream",
    calibration_split: str = "n/a",
    calibration_run: str = "n/a",
    evaluation_split: str = "n/a",
    evaluation_run: str = "n/a",
    quality_threshold: float = 0.0,
    quality_proxy: str = "n/a",
    score_version: str = "n/a",
    min_alpha: float = MIN_ALPHA,
    max_alpha: float = MAX_ALPHA,
    per_stratum: bool = True,
) -> ACIReport:
    """Replay a labelled stream through the online ACI loop.

    The stream is scored with the thresholds refit at each stratum's current
    ``alpha_{t,g}``. After each window of ``window_documents`` notes each
    stratum with at least :data:`MIN_STRATUM_AUDITS` audited auto-accepted
    fields updates its own budget; the next window refits that stratum's
    threshold. A drifting stratum therefore tightens alone instead of
    over-reviewing healthy strata. With ``per_stratum=False`` the historical
    one-budget worst-stratum update is used.

    Args:
        documents: Stream documents in processing order.
        samples: Labelled calibration fields the thresholds are refit from.
        alpha: Initial per-stratum accepted-error budget and the target.
        gamma: ACI step size.
        audit_rate: Probability that an auto-accepted field's latent label is
            observed. ``0`` makes the loop blind and leaves budgets unchanged.
        reviewer_error_rate: Empirical reviewer error rate in ``[0, 1)`` folded
            into the coverage accounting and the window loss.
        window_documents: Notes per update.
        epochs: Passes over the stream.
        seed: Fixed audit seed, so a trace replays byte for byte.
        variant: Provenance label for the stream (clean, degraded or both).
        calibration_split: Split the thresholds were fitted on.
        calibration_run: Calibration prediction run.
        evaluation_split: Split the stream was scored from.
        evaluation_run: Evaluation prediction run.
        quality_threshold: Cutoff the notes were bucketed with.
        quality_proxy: Version of the quality proxy.
        score_version: Version of the nonconformity score.
        min_alpha: Lower clip for the budget.
        max_alpha: Upper clip for the budget.
        per_stratum: Update each stratum's own alpha_{t,g} (default). Set
            ``False`` for the historical single-budget loop.

    Returns:
        The typed ACI report.

    Raises:
        ValueError: If an argument is outside its domain or a stream score
            falls outside ``[0, 1]``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")
    if not 0.0 <= audit_rate <= 1.0:
        raise ValueError("audit_rate must be within [0, 1]")
    if not 0.0 <= reviewer_error_rate < 1.0:
        raise ValueError("reviewer_error_rate must be within [0, 1)")
    if window_documents < 1:
        raise ValueError("window_documents must be positive")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if not 0.0 <= quality_threshold <= 1.0:
        raise ValueError("quality_threshold must be within [0, 1]")
    if not 0.0 < min_alpha < alpha:
        raise ValueError("min_alpha must be inside (0, alpha)")
    if not alpha < max_alpha < 1.0:
        raise ValueError("max_alpha must be inside (alpha, 1)")

    all_strata = [
        MondrianStratum(quality=quality, criticality=criticality)
        for quality in QualityBucket
        for criticality in CriticalityStratum
    ]
    strata_set = tuple(all_strata)
    rng = random.Random(seed)
    current = dict.fromkeys(strata_set, alpha)
    single_alpha = alpha
    thresholds = thresholds_for_alphas(
        samples,
        current,
        reviewer_error_rate=reviewer_error_rate,
    )
    totals: dict[MondrianStratum, _StratumTotals] = defaultdict(_StratumTotals)
    steps: list[ACIStep] = []
    step_fields: list[int] = []
    step_covered: list[float] = []
    step_strata: list[dict[MondrianStratum, _StratumTotals]] = []
    covered_total = 0.0
    window = _Window()

    def mean_alpha(values: Mapping[MondrianStratum, float]) -> float:
        """Return the mean tracked budget as the scalar summary."""
        return sum(values.get(stratum, alpha) for stratum in strata_set) / max(
            len(strata_set), 1
        )

    def flush() -> None:
        """Close the current window, update budgets and record the step."""
        nonlocal single_alpha, thresholds, covered_total, window
        before_map = {stratum: current.get(stratum, alpha) for stratum in strata_set}
        losses: dict[MondrianStratum, float] = {}
        signals = {
            stratum: value
            for stratum, counts in window.strata.items()
            if counts.audited >= MIN_STRATUM_AUDITS
            if (value := _loss(counts, reviewer_error_rate=reviewer_error_rate))
            is not None
        }
        if per_stratum:
            for stratum, value in signals.items():
                losses[stratum] = value
                current[stratum] = aci_update(
                    before_map[stratum],
                    value,
                    target_alpha=alpha,
                    gamma=gamma,
                    min_alpha=min_alpha,
                    max_alpha=max_alpha,
                )
        else:
            pooled_totals = _StratumTotals(
                fields=window.fields,
                accepted=window.accepted,
                escalated=window.escalated,
                audited=window.audited,
                audited_wrong=window.audited_wrong,
            )
            pooled = _loss(pooled_totals, reviewer_error_rate=reviewer_error_rate)
            if signals:
                _worst, loss_signal = max(
                    signals.items(), key=lambda item: (item[1], item[0].label)
                )
            elif pooled is not None:
                loss_signal = pooled
            else:
                loss_signal = None
            if loss_signal is not None:
                single_alpha = aci_update(
                    single_alpha,
                    loss_signal,
                    target_alpha=alpha,
                    gamma=gamma,
                    min_alpha=min_alpha,
                    max_alpha=max_alpha,
                )
                for stratum in strata_set:
                    current[stratum] = single_alpha

        if losses:
            worst, loss = max(losses.items(), key=lambda item: (item[1], item[0].label))
            observed_stratum: str | None = worst.label
        elif signals and not per_stratum:
            worst, loss = max(
                signals.items(), key=lambda item: (item[1], item[0].label)
            )
            observed_stratum = worst.label
        elif (
            not per_stratum
            and (
                pooled_value := _loss(
                    _StratumTotals(
                        fields=window.fields,
                        accepted=window.accepted,
                        escalated=window.escalated,
                        audited=window.audited,
                        audited_wrong=window.audited_wrong,
                    ),
                    reviewer_error_rate=reviewer_error_rate,
                )
            )
            is not None
        ):
            loss = pooled_value
            observed_stratum = "pooled"
        else:
            loss = None
            observed_stratum = None

        before = mean_alpha(before_map)
        after_map = {stratum: current.get(stratum, alpha) for stratum in strata_set}
        after = mean_alpha(after_map)
        covered_total += window.covered
        step_fields.append(window.fields)
        step_covered.append(window.covered)
        step_strata.append(dict(window.strata))
        steps.append(
            ACIStep(
                step=len(steps) + 1,
                documents=window.documents,
                fields=window.fields,
                accepted=window.accepted,
                escalated=window.escalated,
                audited=window.audited,
                audited_wrong=window.audited_wrong,
                observed_loss=loss,
                observed_stratum=observed_stratum,
                window_coverage=_ratio(window.covered, window.fields),
                cumulative_coverage=_ratio(covered_total, sum(step_fields)),
                alpha_before=before,
                alpha_after=after,
                stratum_losses={
                    stratum.label: value for stratum, value in losses.items()
                },
                stratum_alpha_before={
                    stratum.label: before_map[stratum] for stratum in strata_set
                },
                stratum_alpha_after={
                    stratum.label: after_map[stratum] for stratum in strata_set
                },
            )
        )
        if any(after_map[stratum] != before_map[stratum] for stratum in strata_set):
            thresholds = thresholds_for_alphas(
                samples,
                current,
                reviewer_error_rate=reviewer_error_rate,
            )
        window = _Window()

    for _ in range(epochs):
        for document in documents:
            _score_document(
                document,
                thresholds,
                window,
                totals,
                rng,
                audit_rate,
                reviewer_error_rate,
            )
            window.documents += 1
            if window.documents == window_documents:
                flush()
    if window.documents:
        flush()

    fields = sum(step_fields)
    half = len(step_fields) // 2
    long_run_fields = sum(step_fields[half:])
    long_run_covered = sum(step_covered[half:])
    long_run = _ratio(long_run_covered, long_run_fields)
    window_coverages = [
        step.window_coverage
        for step in steps[half:]
        if step.window_coverage is not None
    ]
    target_coverage = 1.0 - alpha
    long_run_totals: dict[MondrianStratum, _StratumTotals] = {}
    for block in step_strata[half:]:
        for stratum, counts in block.items():
            long_run_totals[stratum] = _combine(
                long_run_totals.get(stratum, _StratumTotals()), counts
            )
    strata = _stratum_rows(
        totals,
        long_run_totals,
        target_coverage=target_coverage,
        reviewer_error_rate=reviewer_error_rate,
        final_alphas=current,
    )
    populated = [row for row in strata if row.coverage is not None]
    strata_meet = (
        None if not populated else all(row.meets_target is True for row in populated)
    )
    meets = (
        None
        if long_run is None or strata_meet is None
        else (long_run >= target_coverage and strata_meet)
    )
    final_alpha = mean_alpha(current)
    return ACIReport(
        target_alpha=alpha,
        target_coverage=target_coverage,
        gamma=gamma,
        audit_rate=audit_rate,
        reviewer_error_rate=reviewer_error_rate,
        seed=seed,
        window_documents=window_documents,
        epochs=epochs,
        variant=variant,
        calibration_split=calibration_split,
        calibration_run=calibration_run,
        evaluation_split=evaluation_split,
        evaluation_run=evaluation_run,
        quality_threshold=quality_threshold,
        quality_proxy=quality_proxy,
        score_version=score_version,
        documents=len(documents),
        fields=fields,
        steps=tuple(steps),
        final_alpha=final_alpha,
        final_alphas={
            stratum.label: current.get(stratum, alpha) for stratum in all_strata
        },
        cumulative_coverage=_ratio(sum(step_covered), fields),
        long_run_coverage=long_run,
        minimum_window_coverage=min(window_coverages, default=None),
        meets_target=meets,
        strata_meet_target=strata_meet,
        strata=strata,
    )


def _format_ratio(value: float | None) -> str:
    """Render a 0–1 rate for the markdown tables."""
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def render_markdown(report: ACIReport) -> str:
    """Render the ACI trace as markdown."""
    verdict = (
        "not evaluable"
        if report.meets_target is None
        else ("pass" if report.meets_target else "FAIL")
    )
    lines = [
        "# Adaptive conformal inference from review labels",
        "",
        (
            f"Stream **{report.evaluation_split}** ({report.evaluation_run}, "
            f"variant `{report.variant}`) with thresholds fitted on "
            f"**{report.calibration_split}** ({report.calibration_run}). "
            f"Target coverage **{report.target_coverage * 100:.0f}%** "
            f"(alpha = {report.target_alpha:g})."
        ),
        "",
        "## Long-run coverage",
        "",
        (
            "| Stream | Fields | Final alpha | Cumulative | Long-run "
            "(second half) | Min window (diag.) | Target |"
        ),
        "|---|---:|---:|---:|---:|---:|---|",
        (
            f"| `{report.variant}` | {report.fields:,} | "
            f"{report.final_alpha:.3f} | "
            f"{_format_ratio(report.cumulative_coverage)} | "
            f"{_format_ratio(report.long_run_coverage)} | "
            f"{_format_ratio(report.minimum_window_coverage)} | {verdict} |"
        ),
        "",
        (
            f"- **{verdict}** at target {report.target_coverage * 100:.0f}%: "
            "the second half is the post-warm-up window; the first half is "
            "adaptation, so the cumulative column can sit below the target "
            "while the loop recovers."
        ),
        (
            "- Per-stratum verdict: "
            + (
                "not evaluable"
                if report.strata_meet_target is None
                else ("pass" if report.strata_meet_target else "FAIL")
            )
            + ". The pooled verdict requires both the long-run window and "
            "every populated stratum to hold, because the deployed guarantee "
            "is per stratum."
        ),
        (
            "- `Min window (diag.)` is the lowest single-window coverage in "
            "the second half. It is a volatility read, not a gate: the verdict "
            "is the long-run and per-stratum rates, so one window may dip and "
            "recover."
        ),
        (
            f"- `{report.documents}` documents per epoch, `{report.epochs}` "
            "epoch(s), one update per "
            f"{report.window_documents} documents; gamma = {report.gamma:g}, "
            f"audit rate = {report.audit_rate * 100:.0f}%, reviewer error "
            f"rate = {report.reviewer_error_rate * 100:.1f}%, seed = "
            f"{report.seed}."
        ),
        (
            "- The controller sees only the audit labels and the review "
            "verdicts. `cumulative` and `long-run` are latent coverage measured "
            "on the labelled split, not an input to the update."
        ),
        "",
        "## Coverage by stratum (latent, independent budgets)",
        "",
        (
            "Counts are cumulative over the stream; coverage is the same "
            "second-half window as the pooled verdict. Each stratum keeps its "
            "own `alpha_{t,g}`."
        ),
        "",
        "| Stratum | Fields | Accepted | Escalated | Audited | Accepted errors | Reviewer errors | Final alpha | Long-run | Cumulative | Target |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in report.strata:
        status = (
            "—"
            if row.meets_target is None
            else ("pass" if row.meets_target else "FAIL")
        )
        alpha_text = "—" if row.final_alpha is None else f"{row.final_alpha:.4f}"
        lines.append(
            f"| {row.label} | {row.fields} | {row.accepted} | {row.escalated} | "
            f"{row.audited} | {row.accepted_errors} | "
            f"{row.reviewer_errors:.2f} | {alpha_text} | "
            f"{_format_ratio(row.coverage)} | "
            f"{_format_ratio(row.cumulative_coverage)} | {status} |"
        )
    lines += [
        "",
        (
            "- Each stratum updates its own `alpha_{t,g}` from its own audited "
            "loss, so a drifting stratum tightens alone and does not "
            "over-review healthy strata."
        ),
        "",
        "## Trace",
        "",
        "| Step | Docs | Fields | Accepted | Escalated | Audited | Loss | Signal | Window cov. | Cumulative | Alpha before | Alpha after |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for step in report.steps:
        lines.append(
            f"| {step.step} | {step.documents} | {step.fields} | "
            f"{step.accepted} | {step.escalated} | {step.audited} | "
            f"{_format_ratio(step.observed_loss)} | "
            f"{step.observed_stratum or '—'} | "
            f"{_format_ratio(step.window_coverage)} | "
            f"{_format_ratio(step.cumulative_coverage)} | "
            f"{step.alpha_before:.4f} | {step.alpha_after:.4f} |"
        )
    lines += [
        "",
        "## Method notes",
        "",
        (
            "- Each stratum applies `alpha_{t+1,g} = clip(alpha_{t,g} + gamma * "
            "(alpha_target - loss_{t,g}), min, max)`. Loss above target "
            "tightens that stratum's budget; below target spends it. The next "
            "window refits that stratum's risk-controlled threshold on the "
            "same calibration labels."
        ),
        (
            "- A stratum enters the signal with at least 5 audited fields; "
            "below that its budget holds rather than chasing one noisy label."
        ),
        (
            "- An escalated field contributes expected reviewer error "
            "`e_r` when the reviewer is imperfect. An auto-accepted field "
            "contributes accepted-error loss only when the audit drew it, "
            "reweighted by the accepted share: `accepted * wrong / audited / "
            "fields`."
        ),
        (
            "- A window with no audited field records `None` and leaves the "
            "budget unchanged rather than inventing a zero loss."
        ),
        (
            "- The reviewer is simulated as perfect when the reviewer error "
            "rate is zero (the default), and the audit reads latent labels "
            "from the labelled split (the branch D57 allows). This is not a "
            "live review stream; a nonzero reviewer error rate charges its "
            "expected loss on escalated fields."
        ),
        "",
    ]
    return "\n".join(lines)


def write_aci_report(report: ACIReport, out_dir: Path) -> tuple[Path, Path]:
    """Write ``aci.json`` and ``aci.md`` into one directory.

    Args:
        report: The typed report.
        out_dir: Destination directory, created when missing.

    Returns:
        The JSON and markdown paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / ACI_JSON
    markdown_path = out_dir / ACI_MARKDOWN
    payload = report.model_dump(mode="json")
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


__all__ = [
    "ACI_JSON",
    "ACI_MARKDOWN",
    "DEFAULT_AUDIT_RATE",
    "DEFAULT_GAMMA",
    "DEFAULT_WINDOW_DOCUMENTS",
    "MAX_ALPHA",
    "MIN_ALPHA",
    "ACIReport",
    "ACIStratumRow",
    "ACIStep",
    "StreamDocument",
    "StreamField",
    "aci_update",
    "render_markdown",
    "run_aci",
    "thresholds_for",
    "thresholds_for_alphas",
    "write_aci_report",
]
