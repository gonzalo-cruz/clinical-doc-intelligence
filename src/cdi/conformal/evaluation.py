"""Per-stratum coverage, acceptance, risk and the cluster bootstrap CI.

Three rates answer different questions and are never conflated:

- **coverage** is the conformal one: the share of fields whose final value is
  correct after the policy. An auto-accepted field is covered when it was
  right; an escalated field is covered because the reviewer resolves it. This
  is the Gate 3 metric and the one ACI feeds from review-queue labels.
- **auto_acceptance** is the share of fields the threshold did not escalate.
  Under risk control this is chosen endogenously to spend the accepted-error
  budget, so it is not pinned near ``1 - alpha`` and can fall far below it in
  a hard stratum.
- **risk** is the accepted-error rate among auto-accepted fields, a descriptive
  conditional rate. Risk control bounds the *marginal* accepted error
  ``accepted_wrong / fields``, so expected coverage is at least ``1 - alpha``
  under exchangeability; it does not bound this conditional ratio.

The bootstrap resamples **documents**, not fields. Fields inside one document
are correlated, and in the clustered case resampling fields would shrink the
interval and overstate the guarantee's precision (§1a and §6).

The population is every evaluable labelled instance in the split — including
instances the variant states as absent, because answering absence is a
prediction — plus any claim at an instance the label log does not state. The
latter is a fabricated field, and it enters as a wrong outcome in its own
stratum; otherwise a predictor could inflate coverage by inventing claims. An
OCR-unreadable instance is excluded, as the integrity rule requires.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from cdi.conformal.calibration import (
    CalibrationSample,
    Decision,
    MondrianCalibration,
    decision_for,
)
from cdi.conformal.errors import ConformalError
from cdi.conformal.quality import (
    QualityBucket,
    QualitySignals,
    quality_bucket,
    quality_signals,
)
from cdi.conformal.scores import (
    MondrianStratum,
    nonconformity_score,
    stratum_for_field,
)
from cdi.eval.harness import SplitGroundTruth, expected_fields
from cdi.eval.predictions import Variant
from cdi.eval.scoring import (
    ExpectedField,
    FieldInstance,
    index_prediction,
    value_matches,
)
from cdi.extract import (
    CriticalityStratum,
    DocumentExtraction,
    ExtractedField,
    Language,
    Presence,
)

DEFAULT_ALPHA = 0.1
DEFAULT_RESAMPLES = 1000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_SEED = 20260101
# The Gate 3 tolerance from docs/07-build-plan.md: coverage may fall 5 pp below
# 1 - alpha in a stratum and still pass; below that, the gate fails.
GATE_TOLERANCE = 0.05


@dataclass(frozen=True, slots=True)
class FieldOutcome:
    """One scored field: its stratum, its score and whether it was right.

    Attributes:
        document_id: The document the field belongs to; the bootstrap cluster.
        stratum: The observable ``quality x criticality`` stratum.
        score: The label-free nonconformity score used by the policy.
        correct: Whether the prediction agrees with the variant's label. A
            fabricated claim and a document the run failed to produce are
            always ``False``.
        instance: The field identity, used to attribute a field to the
            degradation class that edited it. ``None`` only on hand-built
            outcomes that do not need the attribution.
        variant: The clean or degraded variant the field was scored on. A
            clean and a degraded note share a ``document_id``, so the review
            workload keys on the pair. ``None`` only on hand-built outcomes.
    """

    document_id: str
    stratum: MondrianStratum
    score: float
    correct: bool
    instance: FieldInstance | None = None
    variant: str | None = None


class BootstrapInterval(BaseModel):
    """A percentile cluster-bootstrap interval around one rate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    low: float
    high: float
    confidence: float = Field(gt=0.0, lt=1.0)
    resamples: int = Field(gt=0)
    seed: int
    documents: int = Field(gt=0)


class StratumReport(BaseModel):
    """Coverage and risk of one Mondrian stratum on the evaluated split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: str = Field(min_length=1)
    criticality: str = Field(min_length=1)
    documents: int = Field(ge=0)
    fields: int = Field(ge=0)
    accepted: int = Field(ge=0)
    reviewed: int = Field(ge=0)
    accepted_correct: int = Field(ge=0)
    accepted_wrong: int = Field(ge=0)
    correct: int = Field(ge=0)
    coverage: float | None = Field(
        default=None,
        description=(
            "Correct after the policy, over all fields: accepted-and-correct "
            "plus reviewed. This is the Gate 3 metric."
        ),
    )
    coverage_interval: BootstrapInterval | None = None
    auto_acceptance: float | None = Field(
        default=None,
        description=(
            "Auto-accepted fields over all fields. Risk control chooses it "
            "endogenously to spend the accepted-error budget; review volume "
            "is its complement."
        ),
    )
    target_coverage: float = Field(gt=0.0, lt=1.0)
    threshold_margin: float = Field(
        ge=0.0,
        lt=1.0,
        description=(
            "``target_coverage - 0.05``. Zero or below means the tolerance "
            "swallows the target and the threshold check is vacuous."
        ),
    )
    meets_threshold: bool | None = None
    target_in_interval: bool | None = Field(
        default=None,
        description=(
            "Whether the target coverage sits inside the stratum's bootstrap "
            "CI. This is a descriptive check, not the human Gate 3."
        ),
    )
    risk: float | None = Field(
        default=None,
        description=(
            "Accepted errors over accepted fields. Descriptive: risk control "
            "bounds the marginal accepted error over all fields, not this "
            "conditional ratio. ``None`` when nothing was accepted, which is "
            "not a division by zero."
        ),
    )
    accuracy: float | None = None
    threshold: float | None = None

    @property
    def label(self) -> str:
        """Return the stable ``quality/criticality`` name."""
        return f"{self.quality}/{self.criticality}"


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return the ratio, or ``None`` for an empty denominator."""
    if denominator == 0:
        return None
    return numerator / denominator


@dataclass(frozen=True, slots=True)
class PolicyCounts:
    """Counts behind one coverage row after the accept/review policy.

    Attributes:
        fields: Evaluable outcomes in the row.
        accepted: Fields the threshold auto-accepted.
        accepted_correct: Auto-accepted fields that were right.
        correct: Fields that were right before the policy.
    """

    fields: int
    accepted: int
    accepted_correct: int
    correct: int

    @property
    def reviewed(self) -> int:
        """Return the escalated field count."""
        return self.fields - self.accepted

    @property
    def coverage(self) -> float | None:
        """Return correct after review, over all fields."""
        return _ratio(self.accepted_correct + self.reviewed, self.fields)

    @property
    def auto_acceptance(self) -> float | None:
        """Return the share the threshold did not escalate."""
        return _ratio(self.accepted, self.fields)

    @property
    def risk(self) -> float | None:
        """Return the accepted-error rate among auto-accepted fields."""
        return _ratio(self.accepted - self.accepted_correct, self.accepted)


def summarize_policy(
    outcomes: Iterable[FieldOutcome], calibration: MondrianCalibration
) -> PolicyCounts:
    """Count one outcome group under the calibrated accept/review policy.

    The same arithmetic backs the Mondrian rows and the degradation-class
    diagnostic, so a class row and a stratum row can never disagree about what
    coverage means.

    Args:
        outcomes: The group's scored fields.
        calibration: The fitted artifact.

    Returns:
        The group's policy counts.
    """
    rows = list(outcomes)
    accepted = sum(
        1
        for row in rows
        if decision_for(calibration, row.stratum, row.score) is Decision.ACCEPT
    )
    accepted_correct = sum(
        1
        for row in rows
        if row.correct
        and decision_for(calibration, row.stratum, row.score) is Decision.ACCEPT
    )
    return PolicyCounts(
        fields=len(rows),
        accepted=accepted,
        accepted_correct=accepted_correct,
        correct=sum(1 for row in rows if row.correct),
    )


def _quantile(values: Sequence[float], probability: float) -> float:
    """Return a linearly interpolated quantile (the type-7 definition)."""
    if not values:
        raise ValueError("a quantile needs at least one value")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def bootstrap_coverage(
    outcomes: Iterable[FieldOutcome],
    calibration: MondrianCalibration,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> BootstrapInterval | None:
    """Bootstrap the correctness coverage of one stratum over documents.

    Args:
        outcomes: Outcomes of one stratum only.
        calibration: The fitted artifact, used for the accept decision.
        resamples: Number of document resamples.
        confidence: Interval confidence in ``(0, 1)``.
        seed: Fixed seed, so a report replays byte for byte.

    Returns:
        The percentile interval, or ``None`` when the stratum has no outcomes.
    """
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be within (0, 1)")

    rows = list(outcomes)
    by_document: dict[str, list[FieldOutcome]] = defaultdict(list)
    for outcome in rows:
        by_document[outcome.document_id].append(outcome)
    documents = sorted(by_document)
    if not documents:
        return None

    counts: dict[str, tuple[int, int]] = {}
    for document_id, document_rows in by_document.items():
        accepted_wrong = sum(
            1
            for row in document_rows
            if not row.correct
            and decision_for(calibration, row.stratum, row.score) is Decision.ACCEPT
        )
        counts[document_id] = (accepted_wrong, len(document_rows))

    rng = random.Random(seed)
    sampled: list[float] = []
    for _ in range(resamples):
        accepted_wrong = 0
        fields = 0
        for _ in documents:
            document = documents[rng.randrange(len(documents))]
            document_wrong, document_fields = counts[document]
            accepted_wrong += document_wrong
            fields += document_fields
        sampled.append(1.0 - accepted_wrong / fields)

    tail = (1.0 - confidence) / 2.0
    return BootstrapInterval(
        low=_quantile(sampled, tail),
        high=_quantile(sampled, 1.0 - tail),
        confidence=confidence,
        resamples=resamples,
        seed=seed,
        documents=len(documents),
    )


@dataclass(frozen=True, slots=True)
class ScoredField:
    """One evaluable field prediction with the context a score may observe.

    The population is the one coverage is measured on: every labelled instance
    the variant states (including ``absent`` answers), plus every fabricated
    claim, with OCR-unreadable instances excluded. Both the heuristic score and
    the calibrated score are computed from these rows, so the two ablations
    cannot disagree about which fields exist.

    Attributes:
        document_id: The owning document; the bootstrap cluster.
        document_language: The note's declared language.
        variant: Clean or degraded.
        stratum: The observable ``quality x criticality`` stratum.
        signals: The note's observable quality components.
        text: The variant text the evidence span must sit in.
        score: The label-free ``heuristic-v1`` nonconformity score.
        label: The variant's label, or ``None`` for a fabricated claim.
        claim: The predicted field, or ``None`` for an absent answer.
        failed: The run produced no extraction for the document.
    """

    document_id: str
    patient_id: str
    document_language: Language
    variant: Variant
    stratum: MondrianStratum
    signals: QualitySignals
    text: str
    score: float
    label: ExpectedField | None
    claim: ExtractedField | None
    failed: bool

    @property
    def correct(self) -> bool:
        """Return whether the claim agrees with its label."""
        return _is_correct(self.label, self.claim, self.failed)


def scored_fields(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
    quality_threshold: float,
) -> Iterable[ScoredField]:
    """Yield every evaluable field of one variant with its scoring context.

    This is the single population iterator behind coverage, calibration and the
    calibrated score ablation (F3-08). A failed document contributes its
    labelled fields as failures rather than disappearing, and earns no credit
    for absent labels.
    """
    for entry in ground_truth.manifest.documents:
        document_id = entry.document_id
        # Real manifests always carry the patient id; a hand-built test entry
        # may not, and the document id is a safe one-patient grouping key.
        patient_id = getattr(entry, "patient_id", document_id)
        text = ground_truth.texts[document_id][variant]
        signals = quality_signals(text, entry.language)
        bucket = quality_bucket(signals.score, quality_threshold)
        labels = expected_fields(
            ground_truth.documents[document_id],
            ground_truth.labels[document_id][variant],
            language=entry.language,
        )
        prediction = predictions.get(document_id)
        try:
            claims = {} if prediction is None else index_prediction(prediction, text)
        except ValueError as exc:
            raise ConformalError(
                f"{document_id} {variant.value} prediction is malformed: {exc}"
            ) from exc
        failed = prediction is None

        for label in labels:
            if label.unreadable:
                continue
            claim = claims.get(label.instance)
            yield ScoredField(
                document_id=document_id,
                patient_id=patient_id,
                document_language=entry.language,
                variant=variant,
                stratum=stratum_for_field(
                    label.instance.resource_type,
                    label.instance.field_path,
                    bucket,
                ),
                signals=signals,
                text=text,
                score=nonconformity_score(claim, quality=signals.score),
                label=label,
                claim=claim,
                failed=failed,
            )

        known = {label.instance for label in labels}
        for instance, claim in claims.items():
            if instance in known or claim.presence is Presence.ABSENT:
                continue
            yield ScoredField(
                document_id=document_id,
                patient_id=patient_id,
                document_language=entry.language,
                variant=variant,
                stratum=stratum_for_field(
                    instance.resource_type, instance.field_path, bucket
                ),
                signals=signals,
                text=text,
                score=nonconformity_score(claim, quality=signals.score),
                label=None,
                claim=claim,
                failed=failed,
            )


def _is_correct(
    label: ExpectedField | None,
    claim: ExtractedField | None,
    failed: bool,
) -> bool:
    """Return whether a claim agrees with its label.

    A failed document and a fabricated claim (``label is None``) are wrong, so
    calibration and coverage share one predicate and cannot drift.
    """
    return not failed and label is not None and value_matches(label, claim)


def collect_outcomes(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
    calibration: MondrianCalibration,
) -> list[FieldOutcome]:
    """Score one variant of a split into per-field conformal outcomes.

    Args:
        ground_truth: The split's documents, texts and label logs.
        predictions: Extractions keyed by document id. A document with no entry
            contributes its labelled fields as failures rather than
            disappearing, and earns no credit for absent labels.
        variant: Clean or degraded labels and text.
        calibration: Fitted artifact; its quality threshold buckets the notes.

    Returns:
        One outcome per evaluable labelled instance and per fabricated claim.
    """
    return [
        FieldOutcome(
            document_id=row.document_id,
            stratum=row.stratum,
            score=row.score,
            correct=_is_correct(row.label, row.claim, row.failed),
            instance=_instance_of(row.label, row.claim),
            variant=row.variant.value,
        )
        for row in scored_fields(
            ground_truth, predictions, variant, calibration.quality_threshold
        )
    ]


def _instance_of(
    label: ExpectedField | None, claim: ExtractedField | None
) -> FieldInstance | None:
    """Return the field identity of a labelled or fabricated outcome."""
    if label is not None:
        return label.instance
    if claim is None:
        return None
    return FieldInstance(
        resource_type=claim.resource_type,
        field_path=claim.field_path,
        occurrence_index=claim.occurrence_index,
    )


def collect_calibration_samples(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
    quality_threshold: float,
) -> dict[MondrianStratum, list[CalibrationSample]]:
    """Collect labelled calibration samples per stratum for one variant.

    The correctness rule is the one coverage is measured with, so calibration
    and evaluation can never disagree about what counts as a wrong field.

    Args:
        ground_truth: The calibration split's documents, texts and labels.
        predictions: Calibration-run extractions keyed by document id.
        variant: Clean or degraded labels and text.
        quality_threshold: Cutoff that buckets the notes into quality strata.

    Returns:
        Labelled samples keyed by stratum, one per evaluable labelled instance
        and per fabricated claim, exactly the population coverage is measured
        on.
    """
    samples: dict[MondrianStratum, list[CalibrationSample]] = defaultdict(list)
    for row in scored_fields(ground_truth, predictions, variant, quality_threshold):
        samples[row.stratum].append(
            CalibrationSample(
                score=row.score, correct=_is_correct(row.label, row.claim, row.failed)
            )
        )
    return dict(samples)


def evaluate_strata(
    outcomes: Iterable[FieldOutcome],
    calibration: MondrianCalibration,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> tuple[StratumReport, ...]:
    """Build one coverage/risk row per Mondrian stratum.

    Args:
        outcomes: Every outcome of the evaluated split.
        calibration: The fitted artifact.
        resamples: Bootstrap resamples per stratum.
        confidence: Interval confidence.
        seed: Fixed bootstrap seed.

    Returns:
        Four rows in a stable order: high/critical, high/non-critical,
        low/critical, low/non-critical.
    """
    by_stratum: dict[MondrianStratum, list[FieldOutcome]] = defaultdict(list)
    for outcome in outcomes:
        by_stratum[outcome.stratum].append(outcome)

    rows: list[StratumReport] = []
    for quality in QualityBucket:
        for criticality in CriticalityStratum:
            stratum = MondrianStratum(quality=quality, criticality=criticality)
            rows.append(
                _stratum_report(
                    stratum,
                    by_stratum.get(stratum, []),
                    calibration,
                    resamples=resamples,
                    confidence=confidence,
                    seed=seed,
                )
            )
    return tuple(rows)


def _stratum_report(
    stratum: MondrianStratum,
    rows: Sequence[FieldOutcome],
    calibration: MondrianCalibration,
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> StratumReport:
    """Aggregate one stratum's outcomes into a report row."""
    counts = summarize_policy(rows, calibration)
    field_count = counts.fields
    reviewed = counts.reviewed
    target = calibration.target_coverage_for(stratum.criticality)
    # At alpha >= 0.95 the Gate 3 tolerance swallows the target; the check is
    # vacuously true rather than a negative threshold.
    threshold_margin = max(0.0, target - GATE_TOLERANCE)
    coverage = counts.coverage
    interval = bootstrap_coverage(
        rows,
        calibration,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    return StratumReport(
        quality=stratum.quality.value,
        criticality=stratum.criticality.value,
        documents=len({row.document_id for row in rows}),
        fields=field_count,
        accepted=counts.accepted,
        reviewed=reviewed,
        accepted_correct=counts.accepted_correct,
        accepted_wrong=counts.accepted - counts.accepted_correct,
        correct=counts.correct,
        coverage=coverage,
        coverage_interval=interval,
        auto_acceptance=counts.auto_acceptance,
        target_coverage=target,
        threshold_margin=threshold_margin,
        meets_threshold=None if coverage is None else coverage >= threshold_margin,
        target_in_interval=(
            None if interval is None else interval.low <= target <= interval.high
        ),
        risk=counts.risk,
        accuracy=_ratio(counts.correct, field_count),
        threshold=calibration.row(stratum).threshold,
    )
