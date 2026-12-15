"""Trigger-driven CodiEsp-train recalibration loop (V2-04).

The synthetic coder scorer and its Mondrian thresholds collapse on real Spanish
prose: the zero-shot CodiEsp OOD AUC is ~0.70 and a frozen synthetic threshold
either accepts almost everything (fail-open) or certifies no stratum and
reviews every mention (fail-safe). This module closes the recovery loop:

1. A trigger decides whether the deployed coder policy needs an OOD refit. The
   default fail-safe trigger fires when the review volume is above the target
   (for example 100 % when no CodiEsp-calibrated threshold exists) or when a
   supplied OOD AUC falls below the contract floor.
2. When it fires, 100-200 labelled CodiEsp ``train`` notes are sampled with a
   fixed seed and checked to be disjoint from ``dev`` and ``test``. The
   domain-agnostic coder scorer is refitted on their lexical mention rows with
   patient-grouped folds; the out-of-fold probabilities calibrate the four
   Mondrian CRC thresholds, optionally tightening them for an empirical
   reviewer error rate ``e_r``.
3. The package (pure-JSON fold weights + calibration + provenance) is registered
   and promoted in the local MLflow Model Registry, and the ``dev`` split is
   measured offline: per-stratum coverage under the reviewer-error bound and a
   review-volume / critical-miss Pareto curve.
4. Every threshold sweep refits from CodiEsp train only. ``dev`` and ``test``
   labels never enter a weight or a threshold; dev is read once for the report.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.code.dense import DenseIndex
from cdi.code.rerank import CodeReranker
from cdi.code.retrieval import CodeIndex
from cdi.conformal.calibrated import _auc, _brier, _log_loss
from cdi.conformal.calibration import (
    CalibrationSample,
    Decision,
    MondrianCalibration,
    calibrate,
    decision_for,
)
from cdi.conformal.coder import (
    DEFAULT_FOLD_SEED,
    DEFAULT_FOLDS,
    OOD_RECALIBRATED_CODER_VERSION,
    CoderScoreArtifact,
    CoderScoreRow,
    CoderScoreWeights,
    coder_features,
    export_coder_weights,
    fit_coder_score,
)
from cdi.conformal.evaluation import DEFAULT_ALPHA
from cdi.conformal.quality import (
    QUALITY_PROXY_VERSION,
    QualityBucket,
    quality_bucket,
    quality_signals,
)
from cdi.conformal.scores import MondrianStratum
from cdi.eval.coder_scorer import DEFAULT_POOL_SIZE, mention_signals
from cdi.eval.codesp_coding import IDF_FLOOR, find_mention, note_tokens
from cdi.eval.codiesp import (
    CodiEspCase,
    CodiEspCorpus,
    CodiEspSplit,
)
from cdi.eval.tracking import TrackingTarget, resolve_target
from cdi.extract import CriticalityStratum, Language
from cdi.observe.registry import ALIASES, CANDIDATE_ALIAS, PRODUCTION_ALIAS

if TYPE_CHECKING:
    from mlflow import MlflowClient

T = TypeVar("T")

JSON_REPORT: Final = "codiesp-recalibrate.json"
MARKDOWN_REPORT: Final = "codiesp-recalibrate.md"
DEFAULT_TRAIN_NOTES: Final = 150
MIN_TRAIN_NOTES: Final = 100
MAX_TRAIN_NOTES: Final = 200
DEFAULT_TRAIN_SEED: Final = 20260101
DEFAULT_TRIGGER_MIN_AUC: Final = 0.80
DEFAULT_TRIGGER_MAX_REVIEW_VOLUME: Final = 0.50
DEFAULT_TARGET_CRITICAL_MISS: Final = 0.02
MODEL_NAME: Final = "cdi-coder-scorer"
EXPERIMENT_NAME: Final = "cdi-coder-recalibration"
PACKAGE_FORMAT: Final = "cdi-coder-recalibration-v1"
PACKAGE_FILE: Final = "package.json"
PACKAGE_ARTIFACT_PATH: Final = "coder"
RECALIBRATION_SPLIT: Final = "codiesp-train"

_ALPHA_GRID: Final = (
    0.0001,
    0.001,
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.0125,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.075,
    0.1,
    0.125,
    0.15,
    0.2,
    0.3,
    0.4,
    0.5,
)

ALL_STRATA: Final = tuple(
    MondrianStratum(quality=quality, criticality=criticality)
    for quality in QualityBucket
    for criticality in CriticalityStratum
)


class RecalibrationTriggerConfig(BaseModel):
    """Thresholds that decide whether an OOD refit is warranted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_ood_auc: float = Field(default=DEFAULT_TRIGGER_MIN_AUC, ge=0.0, le=1.0)
    max_review_volume: float = Field(
        default=DEFAULT_TRIGGER_MAX_REVIEW_VOLUME, ge=0.0, le=1.0
    )
    max_drift_alerts: int = Field(default=0, ge=0)


class RecalibrationTriggerMetrics(BaseModel):
    """Observed signals the trigger reads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ood_auc: float | None = Field(default=None, ge=0.0, le=1.0)
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    drift_alerts: int = Field(default=0, ge=0)


class RecalibrationTriggerDecision(BaseModel):
    """Whether the trigger fired and which contract readings caused it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    triggered: bool
    reasons: tuple[str, ...] = ()
    config: RecalibrationTriggerConfig = Field(
        default_factory=RecalibrationTriggerConfig
    )
    metrics: RecalibrationTriggerMetrics


def evaluate_trigger(
    metrics: RecalibrationTriggerMetrics,
    config: RecalibrationTriggerConfig | None = None,
) -> RecalibrationTriggerDecision:
    """Return the trigger decision for one set of contract readings.

    A refit is requested when the OOD scorer is below ``min_ood_auc``, when the
    review volume is above ``max_review_volume`` (the fail-safe case reviews
    every mention), or when drift alerts exceed ``max_drift_alerts``. Missing
    readings do not fire a trigger.
    """
    settings = config or RecalibrationTriggerConfig()
    reasons: list[str] = []
    if metrics.ood_auc is not None and metrics.ood_auc < settings.min_ood_auc:
        reasons.append(f"ood_auc {metrics.ood_auc:.3f} < {settings.min_ood_auc:.3f}")
    if (
        metrics.review_volume is not None
        and metrics.review_volume > settings.max_review_volume
    ):
        reasons.append(
            f"review_volume {metrics.review_volume:.3f} > "
            f"{settings.max_review_volume:.3f}"
        )
    if metrics.drift_alerts > settings.max_drift_alerts:
        reasons.append(
            f"drift_alerts {metrics.drift_alerts} > {settings.max_drift_alerts}"
        )
    return RecalibrationTriggerDecision(
        triggered=bool(reasons),
        reasons=tuple(reasons),
        config=settings,
        metrics=metrics,
    )


class TrainSelection(BaseModel):
    """The labelled CodiEsp train notes that seeded one refit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str = Field(min_length=1)
    notes: int = Field(ge=MIN_TRAIN_NOTES, le=MAX_TRAIN_NOTES)
    article_ids: tuple[str, ...] = Field(min_length=MIN_TRAIN_NOTES)
    ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed: int
    disjoint_from: tuple[str, ...] = ("dev", "test")

    @model_validator(mode="after")
    def _check_ids(self) -> TrainSelection:
        """Require unique ids and a count matching the listing."""
        if len(set(self.article_ids)) != len(self.article_ids):
            raise ValueError("train selection repeats an article id")
        if len(self.article_ids) != self.notes:
            raise ValueError("train notes count must match article_ids length")
        return self


@dataclass(frozen=True, slots=True)
class StratifiedCoderRow:
    """One labelled coder mention with its observable stratum."""

    row: CoderScoreRow
    stratum: MondrianStratum
    quality_score: float

    @property
    def correct(self) -> bool:
        """Return whether the coder selected a gold code."""
        return self.row.correct


class ScorerMetrics(BaseModel):
    """Probability-quality summary for one scored mention population."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: int = Field(ge=0)
    wrong_rate: float = Field(ge=0.0, le=1.0)
    auc: float = Field(ge=0.0, le=1.0)
    brier: float = Field(ge=0.0, le=1.0)
    log_loss: float = Field(ge=0.0)
    score_min: float | None = None
    score_median: float | None = None
    score_mean: float | None = None
    score_max: float | None = None


def _metric_summary(scores: Sequence[float], correct: Sequence[bool]) -> ScorerMetrics:
    """Summarise AUC/Brier/log loss and score distribution of one population."""
    if not scores:
        return ScorerMetrics(
            rows=0,
            wrong_rate=0.0,
            auc=0.5,
            brier=1.0,
            log_loss=0.0,
        )
    ordered = sorted(scores)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2.0
    )
    return ScorerMetrics(
        rows=len(scores),
        wrong_rate=sum(1 for value in correct if not value) / len(correct),
        auc=_auc(scores, correct),
        brier=_brier(scores, correct),
        log_loss=_log_loss(scores, correct),
        score_min=min(scores),
        score_median=median,
        score_mean=sum(scores) / len(scores),
        score_max=max(scores),
    )


class RecalibrationStratumRow(BaseModel):
    """Dev coverage and workload of one observable stratum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: str = Field(min_length=1)
    criticality: str = Field(min_length=1)
    fields: int = Field(ge=0)
    accepted: int = Field(ge=0)
    escalated: int = Field(ge=0)
    accepted_correct: int = Field(ge=0)
    accepted_errors: int = Field(ge=0)
    reviewer_errors: float = Field(ge=0.0)
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage_perfect_reviewer: float | None = Field(default=None, ge=0.0, le=1.0)
    alpha: float = Field(gt=0.0, lt=1.0)
    target_coverage: float = Field(gt=0.0, lt=1.0)
    threshold: float | None = None
    meets_target: bool | None = None

    @property
    def label(self) -> str:
        """Return the stable ``quality/criticality`` name."""
        return f"{self.quality}/{self.criticality}"


class CodiEspCoverageSummary(BaseModel):
    """Pooled and per-stratum dev coverage under the reviewer-error bound."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(gt=0.0, lt=1.0)
    target_coverage: float = Field(gt=0.0, lt=1.0)
    reviewer_error_rate: float = Field(ge=0.0, lt=1.0)
    fields: int = Field(ge=0)
    accepted: int = Field(ge=0)
    escalated: int = Field(ge=0)
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    accepted_errors: int = Field(ge=0)
    reviewer_errors: float = Field(ge=0.0)
    coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage_perfect_reviewer: float | None = Field(default=None, ge=0.0, le=1.0)
    meets_target: bool | None = None
    strata_meet_target: bool | None = None
    strata: tuple[RecalibrationStratumRow, ...] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def _check_strata(self) -> CodiEspCoverageSummary:
        """Require each of the four Mondrian strata exactly once."""
        if {row.label for row in self.strata} != {row.label for row in ALL_STRATA}:
            raise ValueError("a coverage summary carries each stratum once")
        return self


class CodiEspCurvePoint(BaseModel):
    """One alpha point on the CodiEsp dev review-cost / miss curve."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(gt=0.0, lt=1.0)
    fields: int = Field(ge=0)
    reviewed_fields: int = Field(ge=0)
    review_volume: float = Field(ge=0.0, le=1.0)
    accepted_errors: int = Field(ge=0)
    reviewer_errors: float = Field(ge=0.0)
    critical_miss: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)
    thresholds: dict[str, float | None] = Field(default_factory=dict)
    frontier: bool = False


class CodiEspParetoCurve(BaseModel):
    """Review-volume / critical-miss sweep on CodiEsp dev."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: str = Field(min_length=1)
    parameter: str = "alpha"
    points: tuple[CodiEspCurvePoint, ...] = Field(min_length=1)
    operating: CodiEspCurvePoint | None = None
    at_target: CodiEspCurvePoint | None = None
    target_critical_miss: float = Field(default=DEFAULT_TARGET_CRITICAL_MISS)
    reviewer_error_rate: float = Field(default=0.0, ge=0.0, lt=1.0)


class RegistryInfo(BaseModel):
    """Registry identity of the promoted recalibration package."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    alias: str = Field(min_length=1)
    package_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_id: str | None = None
    source: str = ""


class CoderRecalibrationPackage(BaseModel):
    """Immutable registry payload: weights + CodiEsp thresholds + provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: str = PACKAGE_FORMAT
    model_id: str = Field(min_length=1)
    coder: CoderScoreWeights
    calibration: MondrianCalibration
    train: TrainSelection
    trigger: RecalibrationTriggerDecision
    scorer: ScorerMetrics


class SealedCoderPackage(BaseModel):
    """A package with the SHA-256 sealing its canonical JSON."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    package: CoderRecalibrationPackage
    package_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class LoadedCoderPackage:
    """A package resolved through an MLflow registry alias."""

    sealed: SealedCoderPackage
    version: str
    alias: str
    source: str
    run_id: str | None = None

    @property
    def package(self) -> CoderRecalibrationPackage:
        """Return the validated package payload."""
        return self.sealed.package

    @property
    def package_sha256(self) -> str:
        """Return the digest sealed into the artifact."""
        return self.sealed.package_sha256


class RecalibrationReport(BaseModel):
    """The full offline V2-04 readout: trigger, fit, dev Pareto and coverage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str = Field(min_length=1)
    version: str = Field(min_length=1)
    trigger: RecalibrationTriggerDecision
    train: TrainSelection | None = None
    scorer_train: ScorerMetrics | None = None
    scorer_dev: ScorerMetrics | None = None
    calibration: MondrianCalibration | None = None
    dev_documents: int = Field(ge=0)
    dev_mentions: int = Field(ge=0)
    coverage: CodiEspCoverageSummary | None = None
    pareto: CodiEspParetoCurve | None = None
    package_sha256: str | None = None
    registry: RegistryInfo | None = None


def select_train_cases(
    corpus: CodiEspCorpus,
    *,
    count: int = DEFAULT_TRAIN_NOTES,
    seed: int = DEFAULT_TRAIN_SEED,
) -> tuple[CodiEspCase, ...]:
    """Select a deterministic labelled CodiEsp train subset disjoint from dev/test.

    Args:
        corpus: Loaded CodiEsp corpus, preferably all three splits so the
            disjointness check can see ``dev`` and ``test`` ids.
        count: Number of train notes, in ``[100, 200]``.
        seed: Fixed sampling seed.

    Returns:
        The selected train cases in article-id order.

    Raises:
        ValueError: If the count is outside 100-200, the corpus has too few
            train notes, or an id overlaps dev/test.
    """
    if not MIN_TRAIN_NOTES <= count <= MAX_TRAIN_NOTES:
        raise ValueError(
            f"train_notes must be between {MIN_TRAIN_NOTES} and {MAX_TRAIN_NOTES}"
        )
    train = tuple(corpus.for_split(CodiEspSplit.TRAIN))
    heldout = {
        case.article_id for case in corpus.cases if case.split is not CodiEspSplit.TRAIN
    }
    overlap = heldout & {case.article_id for case in train}
    if overlap:
        raise ValueError(f"CodiEsp train overlaps held-out ids: {sorted(overlap)[:3]}")
    if len(train) < count:
        raise ValueError(f"CodiEsp train has {len(train)} notes; cannot sample {count}")
    ordered = sorted(train, key=lambda case: case.article_id)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(ordered)), count))
    return tuple(ordered[index] for index in indices)


def _quality_for_case(
    case: CodiEspCase, *, quality_threshold: float, cache: dict[str, float]
) -> float:
    """Return and cache the template-free quality score of one case."""
    if case.article_id not in cache:
        cache[case.article_id] = quality_signals(case.text, Language.ES).score
    return cache[case.article_id]


def _prepare_dense_queries(dense: DenseIndex | None, mentions: Sequence[str]) -> None:
    """Batch-embed all unique mentions once when a dense index is available."""
    if dense is None or not mentions:
        return
    unique = list(dict.fromkeys(mentions))
    if hasattr(dense, "prepare_queries"):
        with suppress(Exception):
            dense.prepare_queries(unique)


def collect_oracle_rows(
    cases: Sequence[CodiEspCase],
    *,
    index: CodeIndex,
    retriever: Any,
    reranker: CodeReranker,
    dense: DenseIndex | None = None,
    pool_size: int = DEFAULT_POOL_SIZE,
    quality_threshold: float,
    idf_floor: float = IDF_FLOOR,
) -> list[StratifiedCoderRow]:
    """Build labelled coder rows from CodiEsp gold codes via lexical mentions.

    The FR-02 lexical localiser selects a real-prose span for each gold code in
    the CIE-10-ES table. The mention is then coded offline by the same
    retrieval/rerank stack the scorer was built for, and its correctness is
    whether the selected code is one of the case's gold codes. This keeps the
    train refit and dev evaluation fully offline and label-driven without an
    LLM extraction run.
    """
    if not 0.0 <= quality_threshold <= 1.0:
        raise ValueError("quality_threshold must be within [0, 1]")
    raw: list[tuple[CodiEspCase, str, str, int]] = []
    mentions: list[str] = []
    for case in sorted(cases, key=lambda item: item.article_id):
        tokens = note_tokens(case.text)
        occurrence = 0
        for code in sorted(set(case.codes)):
            if code not in index.terminology:
                continue
            found = find_mention(index, case.text, tokens, code, idf_floor=idf_floor)
            if found is None:
                continue
            raw.append((case, code, found.mention, occurrence))
            mentions.append(found.mention)
            occurrence += 1
    _prepare_dense_queries(dense, mentions)
    cache: dict[str, Any] = {}
    quality_cache: dict[str, float] = {}
    rows: list[StratifiedCoderRow] = []
    for case, _code, mention, occurrence in raw:
        if mention not in cache:
            cache[mention] = mention_signals(
                mention,
                retriever=retriever,
                reranker=reranker,
                dense=dense,
                pool_size=pool_size,
            )
        signals = cache[mention]
        if signals.offline_selected is None:
            continue
        quality = _quality_for_case(
            case, quality_threshold=quality_threshold, cache=quality_cache
        )
        bucket = quality_bucket(quality, quality_threshold)
        rows.append(
            StratifiedCoderRow(
                row=CoderScoreRow(
                    patient_id=case.article_id,
                    document_id=case.article_id,
                    mention_id=f"{case.article_id}:{occurrence}",
                    variant="codiesp",
                    correct=signals.offline_selected in set(case.codes),
                    features=coder_features(signals.offline_signals),
                ),
                stratum=MondrianStratum(
                    quality=bucket,
                    criticality=CriticalityStratum.CRITICAL,
                ),
                quality_score=quality,
            )
        )
    return rows


def samples_from_scored_rows(
    rows: Sequence[StratifiedCoderRow],
    scores: Sequence[float],
) -> dict[MondrianStratum, list[CalibrationSample]]:
    """Group out-of-fold scored rows into per-stratum calibration samples."""
    if len(rows) != len(scores):
        raise ValueError("every row needs exactly one score")
    samples: dict[MondrianStratum, list[CalibrationSample]] = defaultdict(list)
    for row, score in zip(rows, scores, strict=True):
        samples[row.stratum].append(
            CalibrationSample(score=float(score), correct=row.correct)
        )
    return dict(samples)


def fit_recalibrated_coder(
    rows: Sequence[StratifiedCoderRow],
    *,
    quality_threshold: float,
    alpha: float = DEFAULT_ALPHA,
    reviewer_error_rate: float = 0.0,
    folds: int = DEFAULT_FOLDS,
    fold_seed: int = DEFAULT_FOLD_SEED,
    calibration_run: str = "codiesp-train",
) -> tuple[
    CoderScoreWeights,
    MondrianCalibration,
    ScorerMetrics,
    CoderScoreArtifact,
    dict[MondrianStratum, list[CalibrationSample]],
    tuple[float, ...],
]:
    """Fit the scorer on CodiEsp rows and calibrate its Mondrian thresholds.

    Thresholds are fitted from the out-of-fold probabilities, so no train
    mention calibrates itself. Returns the portable weights, calibration,
    out-of-fold metrics, artifact, per-stratum samples and raw OOF scores.
    """
    if not rows:
        raise ValueError("recalibration needs at least one labelled CodiEsp row")
    score_model, oof_scores = fit_coder_score(
        [row.row for row in rows],
        folds=folds,
        seed=fold_seed,
        version=OOD_RECALIBRATED_CODER_VERSION,
    )
    samples = samples_from_scored_rows(rows, oof_scores)
    calibration = calibrate(
        samples,
        alpha=alpha,
        reviewer_error_rate=reviewer_error_rate,
        quality_threshold=quality_threshold,
        calibration_split=RECALIBRATION_SPLIT,
        calibration_run=calibration_run,
        calibration_documents=len({row.row.document_id for row in rows}),
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=OOD_RECALIBRATED_CODER_VERSION,
    )
    metrics = _metric_summary(oof_scores, [row.correct for row in rows])
    weights = export_coder_weights(score_model)
    return weights, calibration, metrics, score_model.artifact, samples, oof_scores


def _coverage_row(
    rows: Sequence[StratifiedCoderRow],
    scores: Sequence[float],
    calibration: MondrianCalibration,
    stratum: MondrianStratum,
    *,
    reviewer_error_rate: float,
) -> RecalibrationStratumRow:
    """Build one stratum's dev coverage row."""
    alpha = calibration.alpha_for(stratum.criticality)
    target = 1.0 - alpha
    threshold = calibration.row(stratum).threshold
    fields = accepted = accepted_correct = accepted_errors = escalated = 0
    for row, score in zip(rows, scores, strict=True):
        if row.stratum != stratum:
            continue
        fields += 1
        decision = decision_for(calibration, stratum, score)
        if decision is Decision.ACCEPT:
            accepted += 1
            if row.correct:
                accepted_correct += 1
            else:
                accepted_errors += 1
        else:
            escalated += 1
    reviewer_errors = escalated * reviewer_error_rate
    if fields == 0:
        return RecalibrationStratumRow(
            quality=stratum.quality.value,
            criticality=stratum.criticality.value,
            fields=0,
            accepted=0,
            escalated=0,
            accepted_correct=0,
            accepted_errors=0,
            reviewer_errors=0.0,
            review_volume=None,
            coverage=None,
            coverage_perfect_reviewer=None,
            alpha=alpha,
            target_coverage=target,
            threshold=threshold,
            meets_target=None,
        )
    coverage = 1.0 - (accepted_errors + reviewer_errors) / fields
    coverage_perfect = 1.0 - accepted_errors / fields
    return RecalibrationStratumRow(
        quality=stratum.quality.value,
        criticality=stratum.criticality.value,
        fields=fields,
        accepted=accepted,
        escalated=escalated,
        accepted_correct=accepted_correct,
        accepted_errors=accepted_errors,
        reviewer_errors=reviewer_errors,
        review_volume=escalated / fields,
        coverage=coverage,
        coverage_perfect_reviewer=coverage_perfect,
        alpha=alpha,
        target_coverage=target,
        threshold=threshold,
        meets_target=coverage >= target,
    )


def coverage_summary(
    rows: Sequence[StratifiedCoderRow],
    scores: Sequence[float],
    calibration: MondrianCalibration,
    *,
    reviewer_error_rate: float | None = None,
) -> CodiEspCoverageSummary:
    """Measure dev coverage and workload per stratum and pooled."""
    if len(rows) != len(scores):
        raise ValueError("every row needs exactly one score")
    effective_rate = (
        calibration.reviewer_error_rate
        if reviewer_error_rate is None
        else reviewer_error_rate
    )
    if effective_rate != calibration.reviewer_error_rate:
        raise ValueError("reviewer_error_rate must match the calibration artifact")
    strata = tuple(
        _coverage_row(
            rows,
            scores,
            calibration,
            stratum,
            reviewer_error_rate=effective_rate,
        )
        for stratum in ALL_STRATA
    )
    fields = sum(row.fields for row in strata)
    accepted = sum(row.accepted for row in strata)
    escalated = sum(row.escalated for row in strata)
    accepted_errors = sum(row.accepted_errors for row in strata)
    reviewer_errors = sum(row.reviewer_errors for row in strata)
    coverage = (
        None if fields == 0 else 1.0 - (accepted_errors + reviewer_errors) / fields
    )
    coverage_perfect = None if fields == 0 else 1.0 - accepted_errors / fields
    populated = [row for row in strata if row.coverage is not None]
    strata_meet = (
        None if not populated else all(row.meets_target is True for row in populated)
    )
    target = 1.0 - calibration.alpha
    meets = (
        None
        if coverage is None or strata_meet is None
        else (coverage >= target and strata_meet)
    )
    return CodiEspCoverageSummary(
        alpha=calibration.alpha,
        target_coverage=target,
        reviewer_error_rate=effective_rate,
        fields=fields,
        accepted=accepted,
        escalated=escalated,
        review_volume=None if fields == 0 else escalated / fields,
        accepted_errors=accepted_errors,
        reviewer_errors=reviewer_errors,
        coverage=coverage,
        coverage_perfect_reviewer=coverage_perfect,
        meets_target=meets,
        strata_meet_target=strata_meet,
        strata=strata,
    )


def _mark_frontier(
    points: Sequence[CodiEspCurvePoint],
) -> tuple[CodiEspCurvePoint, ...]:
    """Mark non-dominated review-cost / miss points."""
    order = sorted(
        range(len(points)),
        key=lambda index: (points[index].review_volume, points[index].critical_miss),
    )
    best_miss = float("inf")
    frontier: set[int] = set()
    for index in order:
        if points[index].critical_miss < best_miss:
            best_miss = points[index].critical_miss
            frontier.add(index)
    return tuple(
        point.model_copy(update={"frontier": index in frontier})
        for index, point in enumerate(points)
    )


def _dedupe_curve(
    points: Sequence[CodiEspCurvePoint],
) -> tuple[CodiEspCurvePoint, ...]:
    """Drop consecutive alpha points with identical review and miss counts."""
    kept: list[CodiEspCurvePoint] = []
    for point in points:
        if kept and (
            point.reviewed_fields == kept[-1].reviewed_fields
            and point.accepted_errors == kept[-1].accepted_errors
            and point.reviewer_errors == kept[-1].reviewer_errors
        ):
            continue
        kept.append(point)
    return tuple(kept)


def build_codiesp_pareto(
    dev_rows: Sequence[StratifiedCoderRow],
    dev_scores: Sequence[float],
    samples: Mapping[MondrianStratum, Sequence[CalibrationSample]],
    *,
    quality_threshold: float,
    calibration_run: str,
    calibration_documents: int,
    alphas: Sequence[float] = _ALPHA_GRID,
    operating_alpha: float = DEFAULT_ALPHA,
    reviewer_error_rate: float = 0.0,
    target_critical_miss: float = DEFAULT_TARGET_CRITICAL_MISS,
) -> CodiEspParetoCurve:
    """Refit CodiEsp Mondrian thresholds at each alpha and sweep dev outcomes."""
    if len(dev_rows) != len(dev_scores):
        raise ValueError("every dev row needs exactly one score")
    grid = sorted({float(alpha) for alpha in alphas} | {operating_alpha})
    if any(not 0.0 < alpha < 1.0 for alpha in grid):
        raise ValueError("every alpha must be within (0, 1)")
    if not 0.0 <= target_critical_miss <= 1.0:
        raise ValueError("target_critical_miss must be within [0, 1]")
    raw_points: list[CodiEspCurvePoint] = []
    for alpha in grid:
        calibration = calibrate(
            samples,
            alpha=alpha,
            reviewer_error_rate=reviewer_error_rate,
            quality_threshold=quality_threshold,
            calibration_split=RECALIBRATION_SPLIT,
            calibration_run=calibration_run,
            calibration_documents=calibration_documents,
            quality_proxy=QUALITY_PROXY_VERSION,
            score_version=OOD_RECALIBRATED_CODER_VERSION,
        )
        reviewed = accepted_errors = fields = 0
        for row, score in zip(dev_rows, dev_scores, strict=True):
            fields += 1
            if decision_for(calibration, row.stratum, score) is Decision.REVIEW:
                reviewed += 1
            elif not row.correct:
                accepted_errors += 1
        reviewer_errors = reviewed * reviewer_error_rate
        miss = (accepted_errors + reviewer_errors) / fields if fields else 0.0
        raw_points.append(
            CodiEspCurvePoint(
                alpha=alpha,
                fields=fields,
                reviewed_fields=reviewed,
                review_volume=reviewed / fields if fields else 0.0,
                accepted_errors=accepted_errors,
                reviewer_errors=reviewer_errors,
                critical_miss=miss,
                coverage=1.0 - miss,
                thresholds={
                    stratum.label: calibration.row(stratum).threshold
                    for stratum in ALL_STRATA
                },
            )
        )
    operating = next(
        (point for point in raw_points if point.alpha == operating_alpha), None
    )
    eligible = [
        point for point in raw_points if point.critical_miss <= target_critical_miss
    ]
    at_target = (
        min(
            eligible,
            key=lambda point: (
                point.review_volume,
                point.critical_miss,
                point.alpha,
            ),
        )
        if eligible
        else None
    )
    marked = _mark_frontier(_dedupe_curve(raw_points))
    return CodiEspParetoCurve(
        policy="recalibrated-coder-mondrian-crc",
        points=marked,
        operating=operating,
        at_target=at_target,
        target_critical_miss=target_critical_miss,
        reviewer_error_rate=reviewer_error_rate,
    )


def package_digest(package: CoderRecalibrationPackage) -> str:
    """Return the SHA-256 over a package's canonical JSON."""
    canonical = json.dumps(
        package.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def encode_package(package: CoderRecalibrationPackage) -> dict[str, Any]:
    """Return the on-disk/registry wrapper for a package."""
    return {
        "format": PACKAGE_FORMAT,
        "package_sha256": package_digest(package),
        "package": package.model_dump(mode="json"),
    }


def seal_package(package: CoderRecalibrationPackage) -> SealedCoderPackage:
    """Return a validated sealed package with its digest."""
    return SealedCoderPackage(
        package=package,
        package_sha256=package_digest(package),
    )


def write_package(package: CoderRecalibrationPackage, path: Path) -> Path:
    """Write a sealed package payload deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = encode_package(package)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def read_package(path: Path) -> SealedCoderPackage:
    """Read a sealed package and verify its SHA-256."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CoderRegistryError(f"could not read package {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CoderRegistryError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CoderRegistryError(f"{path} does not hold a JSON object")
    if payload.get("format") != PACKAGE_FORMAT:
        raise CoderRegistryError(f"{path} has an unknown package format")
    try:
        package = CoderRecalibrationPackage.model_validate(payload["package"])
    except (KeyError, ValueError) as exc:
        raise CoderRegistryError(f"{path} carries no valid package: {exc}") from exc
    expected = package_digest(package)
    if payload.get("package_sha256") != expected:
        raise CoderRegistryError(f"{path} fails its SHA-256 integrity check")
    return SealedCoderPackage(package=package, package_sha256=expected)


class CoderRegistryError(RuntimeError):
    """A coder-package registry operation failed."""


class CoderModelRegistry:
    """MLflow Model Registry for recalibrated coder packages.

    Mirrors the FO-03 bundle registry: immutable versions, a SHA-256 seal, an
    alias that moves on promotion and a local SQLite default that needs no
    server or network.
    """

    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        model_name: str = MODEL_NAME,
        experiment: str = EXPERIMENT_NAME,
    ) -> None:
        """Resolve the tracking target and registered-model name."""
        if not model_name:
            raise CoderRegistryError("model_name must not be empty")
        self._target: TrackingTarget = resolve_target(
            tracking_uri=tracking_uri,
            experiment=experiment,
        )
        self.model_name = model_name
        self.experiment = experiment

    def register(
        self,
        package: CoderRecalibrationPackage,
        *,
        alias: str | None = CANDIDATE_ALIAS,
    ) -> LoadedCoderPackage:
        """Register a new immutable coder package version."""
        if alias is not None and alias not in ALIASES:
            raise CoderRegistryError(f"unknown alias {alias!r}")

        def operation(client: MlflowClient) -> LoadedCoderPackage:
            payload = encode_package(package)
            digest = payload["package_sha256"]
            experiment_id = self._ensure_experiment(client)
            run = client.create_run(
                experiment_id=experiment_id,
                run_name=f"coder-recalibration-{digest[:12]}",
                tags=self._run_tags(package, digest),
            )
            run_id = run.info.run_id
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / PACKAGE_FILE
                path.write_text(
                    json.dumps(
                        payload,
                        indent=2,
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                client.log_artifact(
                    run_id,
                    str(path),
                    artifact_path=PACKAGE_ARTIFACT_PATH,
                )
            client.set_terminated(run_id, status="FINISHED")
            self._ensure_model(client)
            version = client.create_model_version(
                self.model_name,
                source=f"runs:/{run_id}/{PACKAGE_ARTIFACT_PATH}",
                run_id=run_id,
                description=(f"Immutable CDI coder recalibration package {digest}"),
            )
            client.set_model_version_tag(
                self.model_name,
                version.version,
                "cdi.coder_package_sha256",
                digest,
            )
            if alias is not None:
                client.set_registered_model_alias(
                    self.model_name,
                    alias,
                    version.version,
                )
            return LoadedCoderPackage(
                sealed=SealedCoderPackage(
                    package=package,
                    package_sha256=digest,
                ),
                version=str(version.version),
                alias=alias or "",
                source=version.source or "",
                run_id=run_id,
            )

        return self._guard(
            f"could not register coder package in {self._target.tracking_uri}",
            operation,
        )

    def promote(self, version: str, *, alias: str = PRODUCTION_ALIAS) -> str:
        """Point an alias at a registered coder package version."""
        if alias not in ALIASES:
            raise CoderRegistryError(f"unknown alias {alias!r}")

        def operation(client: MlflowClient) -> str:
            self._ensure_model(client)
            client.set_registered_model_alias(self.model_name, alias, version)
            return str(version)

        return self._guard(
            f"could not point @{alias} at version {version}",
            operation,
        )

    def load(self, alias: str = PRODUCTION_ALIAS) -> LoadedCoderPackage:
        """Resolve an alias, download the artifact and verify its digest."""
        if alias not in ALIASES:
            raise CoderRegistryError(f"unknown alias {alias!r}")

        def operation(client: MlflowClient) -> LoadedCoderPackage:
            version = client.get_model_version_by_alias(self.model_name, alias)
            if not version.run_id:
                raise CoderRegistryError(
                    f"{self.model_name} v{version.version} has no run artifacts"
                )
            path = client.download_artifacts(
                version.run_id,
                f"{PACKAGE_ARTIFACT_PATH}/{PACKAGE_FILE}",
            )
            sealed = read_package(Path(path))
            return LoadedCoderPackage(
                sealed=sealed,
                version=str(version.version),
                alias=alias,
                source=version.source or "",
                run_id=version.run_id,
            )

        return self._guard(
            f"could not load @{alias} from {self._target.tracking_uri}",
            operation,
        )

    def _ensure_experiment(self, client: MlflowClient) -> str:
        """Return the experiment id, creating the experiment when missing."""
        existing = client.get_experiment_by_name(self.experiment)
        if existing is not None:
            return existing.experiment_id
        location = self._target.artifact_location
        return client.create_experiment(
            self.experiment,
            artifact_location=None if location is None else str(location),
        )

    def _ensure_model(self, client: MlflowClient) -> None:
        """Create the registered model when the store does not have it yet."""
        from mlflow.exceptions import MlflowException

        try:
            client.get_registered_model(self.model_name)
        except MlflowException:
            client.create_registered_model(
                self.model_name,
                description="Immutable CDI CodiEsp recalibration packages (V2-04)",
            )

    def _run_tags(
        self,
        package: CoderRecalibrationPackage,
        digest: str,
    ) -> dict[str, str]:
        """Return searchable provenance tags for one package version."""
        return {
            "cdi.coder_package_format": PACKAGE_FORMAT,
            "cdi.coder_package_sha256": digest,
            "cdi.coder_model_id": package.model_id,
            "cdi.coder_score_version": package.coder.artifact.version,
            "cdi.coder_train_split": package.train.split,
            "cdi.coder_train_notes": str(package.train.notes),
            "cdi.coder_alpha": str(package.calibration.alpha),
            "cdi.coder_reviewer_error_rate": str(
                package.calibration.reviewer_error_rate
            ),
            "cdi.coder_trigger": "fired" if package.trigger.triggered else "held",
        }

    def _guard(self, action: str, operation: Callable[[MlflowClient], T]) -> T:
        """Run one registry operation, translating MLflow errors."""
        mlflow = _require_mlflow()
        from mlflow.exceptions import MlflowException

        client = mlflow.MlflowClient(
            tracking_uri=self._target.tracking_uri,
            registry_uri=self._target.tracking_uri,
        )
        try:
            return operation(client)
        except MlflowException as exc:
            raise CoderRegistryError(f"{action}: {exc}") from exc


def _require_mlflow() -> Any:
    """Import MLflow lazily and silence its assistant hint."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - mlflow is a dependency
        raise CoderRegistryError(
            "MLflow is not installed; install the project dependencies"
        ) from exc
    return mlflow


def run_recalibration(
    *,
    corpus: CodiEspCorpus,
    split: str = CodiEspSplit.DEV.value,
    index: CodeIndex,
    retriever: Any,
    reranker: CodeReranker,
    dense: DenseIndex | None = None,
    pool_size: int = DEFAULT_POOL_SIZE,
    quality_threshold: float,
    train_notes: int = DEFAULT_TRAIN_NOTES,
    train_seed: int = DEFAULT_TRAIN_SEED,
    alpha: float = DEFAULT_ALPHA,
    reviewer_error_rate: float = 0.0,
    target_critical_miss: float = DEFAULT_TARGET_CRITICAL_MISS,
    alphas: Sequence[float] = _ALPHA_GRID,
    folds: int = DEFAULT_FOLDS,
    fold_seed: int = DEFAULT_FOLD_SEED,
    idf_floor: float = IDF_FLOOR,
    trigger_config: RecalibrationTriggerConfig | None = None,
    trigger_metrics: RecalibrationTriggerMetrics | None = None,
) -> tuple[RecalibrationReport, CoderRecalibrationPackage | None]:
    """Run the trigger-driven CodiEsp-train refit and dev evaluation offline.

    ``dev`` and ``test`` never seed the weights or thresholds. The dev split is
    scored once to produce the acceptance readout.
    """
    if split == CodiEspSplit.TRAIN.value:
        raise ValueError("recalibration must not evaluate on the train split")
    if not 0.0 <= reviewer_error_rate < 1.0:
        raise ValueError("reviewer_error_rate must be within [0, 1)")
    train_cases = select_train_cases(corpus, count=train_notes, seed=train_seed)
    train_ids = tuple(case.article_id for case in train_cases)
    ids_sha256 = hashlib.sha256("\n".join(train_ids).encode("utf-8")).hexdigest()
    train_selection = TrainSelection(
        split=CodiEspSplit.TRAIN.value,
        notes=len(train_cases),
        article_ids=train_ids,
        ids_sha256=ids_sha256,
        seed=train_seed,
    )
    metrics = trigger_metrics or RecalibrationTriggerMetrics(
        ood_auc=None,
        review_volume=1.0,
        drift_alerts=0,
    )
    trigger = evaluate_trigger(metrics, trigger_config)
    split_name = CodiEspSplit(split).value
    dev_cases = tuple(corpus.for_split(split_name))
    if not trigger.triggered:
        return (
            RecalibrationReport(
                split=split_name,
                version=OOD_RECALIBRATED_CODER_VERSION,
                trigger=trigger,
                train=train_selection,
                dev_documents=len(dev_cases),
                dev_mentions=0,
            ),
            None,
        )
    train_rows = collect_oracle_rows(
        train_cases,
        index=index,
        retriever=retriever,
        reranker=reranker,
        dense=dense,
        pool_size=pool_size,
        quality_threshold=quality_threshold,
        idf_floor=idf_floor,
    )
    if not train_rows:
        raise ValueError(
            "CodiEsp train selection produced no lexically evidenced coder rows"
        )
    calibration_run = f"codiesp-train-{len(train_cases)}-notes"
    (
        weights,
        calibration,
        scorer_train,
        _artifact,
        samples,
        _oof,
    ) = fit_recalibrated_coder(
        train_rows,
        quality_threshold=quality_threshold,
        alpha=alpha,
        reviewer_error_rate=reviewer_error_rate,
        folds=folds,
        fold_seed=fold_seed,
        calibration_run=calibration_run,
    )
    dev_rows = collect_oracle_rows(
        dev_cases,
        index=index,
        retriever=retriever,
        reranker=reranker,
        dense=dense,
        pool_size=pool_size,
        quality_threshold=quality_threshold,
        idf_floor=idf_floor,
    )
    dev_scores = list(weights.score_rows([row.row for row in dev_rows]))
    coverage = coverage_summary(
        dev_rows,
        dev_scores,
        calibration,
        reviewer_error_rate=reviewer_error_rate,
    )
    pareto = build_codiesp_pareto(
        dev_rows,
        dev_scores,
        samples,
        quality_threshold=quality_threshold,
        calibration_run=calibration_run,
        calibration_documents=len(train_cases),
        alphas=alphas,
        operating_alpha=alpha,
        reviewer_error_rate=reviewer_error_rate,
        target_critical_miss=target_critical_miss,
    )
    package = CoderRecalibrationPackage(
        model_id=f"{OOD_RECALIBRATED_CODER_VERSION}-{split_name}",
        coder=weights,
        calibration=calibration,
        train=train_selection,
        trigger=trigger,
        scorer=scorer_train,
    )
    report = RecalibrationReport(
        split=split_name,
        version=OOD_RECALIBRATED_CODER_VERSION,
        trigger=trigger,
        train=train_selection,
        scorer_train=scorer_train,
        scorer_dev=_metric_summary(dev_scores, [row.correct for row in dev_rows]),
        calibration=calibration,
        dev_documents=len(dev_cases),
        dev_mentions=len(dev_rows),
        coverage=coverage,
        pareto=pareto,
        package_sha256=package_digest(package),
    )
    return report, package


def _pct(value: float | None, decimals: int = 1) -> str:
    """Format a rate for markdown, or an em dash when undefined."""
    if value is None:
        return "—"
    return f"{value * 100:.{decimals}f}%"


def render_recalibration_markdown(report: RecalibrationReport) -> str:
    """Render the V2-04 recalibration report as Markdown."""
    trigger = report.trigger
    lines = [
        f"# CodiEsp OOD recalibration loop ({report.split})",
        "",
        f"- Version: `{report.version}`",
        f"- Trigger: **{'FIRED' if trigger.triggered else 'held'}**"
        + (f" ({'; '.join(trigger.reasons)})" if trigger.reasons else ""),
        f"- Documents evaluated: {report.dev_documents}; mentions: {report.dev_mentions}",
    ]
    if report.train is not None:
        lines.append(
            f"- Train selection: {report.train.notes} CodiEsp `train` notes "
            f"(seed {report.train.seed}, ids `{report.train.ids_sha256[:16]}…`, "
            f"disjoint from {', '.join(report.train.disjoint_from)})"
        )
    if report.scorer_train is not None:
        m = report.scorer_train
        lines.append(
            f"- Train OOF scorer: {m.rows} rows, wrong {_pct(m.wrong_rate)}, "
            f"AUC {m.auc:.3f}, Brier {m.brier:.3f}, log loss {m.log_loss:.3f}"
        )
    if report.scorer_dev is not None:
        m = report.scorer_dev
        lines.append(
            f"- Dev scorer: {m.rows} rows, wrong {_pct(m.wrong_rate)}, "
            f"AUC {m.auc:.3f}, Brier {m.brier:.3f}, log loss {m.log_loss:.3f}"
        )
    if report.calibration is not None:
        c = report.calibration
        lines.append(
            f"- Calibration: alpha {c.alpha:g}, reviewer error rate "
            f"{c.reviewer_error_rate:.3f}, score `{c.score_version}`, proxy "
            f"`{c.quality_proxy}`"
        )
    lines.append("")

    if report.coverage is not None:
        cov = report.coverage
        lines.extend(
            [
                "## CodiEsp dev per-stratum coverage",
                "",
                (
                    f"Target coverage {_pct(cov.target_coverage)}; reviewer error "
                    f"rate {cov.reviewer_error_rate:.3f}. Coverage subtracts "
                    "`accepted_errors` and `reviewer_error_rate * review_volume`."
                ),
                "",
                "| Stratum | Fields | Accepted | Escalated | Review vol. | Accepted errors | Reviewer errors | Threshold | Coverage | Perfect reviewer | Target |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in cov.strata:
            status = (
                "—"
                if row.meets_target is None
                else ("pass" if row.meets_target else "FAIL")
            )
            threshold = "none" if row.threshold is None else f"{row.threshold:.4f}"
            lines.append(
                f"| {row.label} | {row.fields} | {row.accepted} | "
                f"{row.escalated} | {_pct(row.review_volume)} | "
                f"{row.accepted_errors} | {row.reviewer_errors:.2f} | "
                f"{threshold} | {_pct(row.coverage)} | "
                f"{_pct(row.coverage_perfect_reviewer)} | {status} |"
            )
        lines.extend(
            [
                "",
                f"- Pooled: {cov.fields} fields, review volume "
                f"{_pct(cov.review_volume)}, coverage {_pct(cov.coverage)} "
                f"(perfect reviewer {_pct(cov.coverage_perfect_reviewer)}), "
                f"target {'pass' if cov.meets_target else 'FAIL' if cov.meets_target is False else 'n/a'}.",
                "",
            ]
        )

    if report.pareto is not None:
        curve = report.pareto
        lines.extend(
            [
                "## CodiEsp dev Pareto curve",
                "",
                (
                    f"Policy `{curve.policy}`: thresholds are refitted on CodiEsp "
                    "train OOF samples at each alpha; dev never enters a threshold."
                ),
                "",
                "| Alpha | Reviewed | Review vol. | Accepted errors | Reviewer errors | Critical miss | Frontier |",
                "|---:|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for point in curve.points:
            lines.append(
                f"| {point.alpha:.4g} | {point.reviewed_fields:,} | "
                f"{_pct(point.review_volume)} | {point.accepted_errors} | "
                f"{point.reviewer_errors:.2f} | {_pct(point.critical_miss, 2)} | "
                f"{'yes' if point.frontier else ''} |"
            )
        if curve.operating is not None:
            op = curve.operating
            lines.extend(
                [
                    "",
                    f"- Operating alpha {op.alpha:g}: {_pct(op.review_volume)} "
                    f"review at {_pct(op.critical_miss, 2)} post-review miss.",
                ]
            )
        if curve.at_target is not None:
            tgt = curve.at_target
            lines.append(
                f"- Least-review point at ≤{_pct(curve.target_critical_miss)} "
                f"miss: alpha {tgt.alpha:g}, {_pct(tgt.review_volume)} review."
            )
        lines.append("")

    if report.registry is not None:
        lines.extend(
            [
                "## Registry promotion",
                "",
                f"- `{report.registry.model_name}` v{report.registry.version} "
                f"promoted to `@{report.registry.alias}` "
                f"(sha256 `{report.registry.package_sha256}`)",
                "",
            ]
        )
    lines.extend(
        [
            "## Method notes",
            "",
            "- The refit is triggered by the contract readings, then fitted only "
            "on the sampled CodiEsp train notes; dev/test labels never enter a "
            "weight or a threshold.",
            "- The scorer is an L2 logistic regression over the domain-agnostic "
            "uncertainty buckets, fitted out-of-fold with patient-grouped folds; "
            "the partial reviewer error bound is "
            "`(wrong_accepted + e_r * escalated + 1) / (n + 1) <= alpha`.",
            "- The offline population uses the FR-02 lexical mention localiser "
            "(oracle-mention bound), not an LLM extractor, so all numbers replay "
            "with no network or model call.",
            "",
        ]
    )
    return "\n".join(lines)


def write_recalibration_report(
    report: RecalibrationReport, out_dir: Path
) -> tuple[Path, Path]:
    """Write ``codiesp-recalibrate.json`` and its Markdown sibling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_REPORT
    md_path = out_dir / MARKDOWN_REPORT
    json_path.write_text(
        json.dumps(
            report.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_recalibration_markdown(report), encoding="utf-8")
    return json_path, md_path


__all__ = [
    "DEFAULT_TRAIN_NOTES",
    "DEFAULT_TRAIN_SEED",
    "DEFAULT_TRIGGER_MAX_REVIEW_VOLUME",
    "DEFAULT_TRIGGER_MIN_AUC",
    "EXPERIMENT_NAME",
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "MAX_TRAIN_NOTES",
    "MIN_TRAIN_NOTES",
    "MODEL_NAME",
    "PACKAGE_FORMAT",
    "CoderModelRegistry",
    "CoderRegistryError",
    "CoderRecalibrationPackage",
    "CodiEspCoverageSummary",
    "CodiEspCurvePoint",
    "CodiEspParetoCurve",
    "LoadedCoderPackage",
    "RecalibrationReport",
    "RecalibrationStratumRow",
    "RecalibrationTriggerConfig",
    "RecalibrationTriggerDecision",
    "RecalibrationTriggerMetrics",
    "RegistryInfo",
    "ScorerMetrics",
    "SealedCoderPackage",
    "StratifiedCoderRow",
    "TrainSelection",
    "build_codiesp_pareto",
    "collect_oracle_rows",
    "coverage_summary",
    "encode_package",
    "evaluate_trigger",
    "fit_recalibrated_coder",
    "package_digest",
    "read_package",
    "render_recalibration_markdown",
    "run_recalibration",
    "samples_from_scored_rows",
    "seal_package",
    "select_train_cases",
    "write_package",
    "write_recalibration_report",
]
