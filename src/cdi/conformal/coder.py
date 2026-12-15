"""Domain-agnostic calibrated scorer for coded diagnosis mentions.

The FR-14 field scorer (:mod:`cdi.conformal.calibrated`) learned formatting and
OCR-damage cues from synthetic notes. Those cues vanish on clean real-world
prose: its synthetic OOF AUC of 0.921 collapsed to 0.458 on CodiEsp because
real coding errors come from lexical retrieval mismatch, not mojibake. This
module builds the replacement scorer for the coding stage from uncertainty
signals that exist in both domains:

- **retrieval and reranker margins** — how far top-1 is ahead of top-2;
- **top-k candidate entropy** — how flat the candidate score distribution is;
- **semantic alignment** — mention-to-selected-description embedding cosine;
- **LLM uncertainty** — selection status/rank/agreement, optional logprob or
  N=2-3 self-consistency agreement on critical fields.

Features are bucketed into strings so the model stays a portable one-hot L2
logistic regression, fitted out-of-fold with patient-grouped folds. No label
or fold assignment leaks between a patient's rows.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from cdi.conformal.calibrated import _auc, _brier, _log_loss

CALIBRATED_CODER_VERSION: Final = "calibrated-coder-v1"
OOD_RECALIBRATED_CODER_VERSION: Final = "calibrated-coder-ood-v1"
CODER_FEATURE_VERSION: Final = "coder-uncertainty-v1"
DEFAULT_FOLDS: Final = 5
DEFAULT_FOLD_SEED: Final = 20260101
DEFAULT_REGULARISATION: Final = 1.0
DEFAULT_MAX_ITER: Final = 2000
ESTIMATOR: Final = "logistic-regression-l2"

# Every feature is an observable uncertainty bucket, not a note-format cue.
FEATURES: Final[tuple[str, ...]] = (
    "retrieval_margin",
    "retrieval_entropy",
    "rerank_margin",
    "rerank_entropy",
    "semantic_similarity",
    "top1_similarity",
    "llm_status",
    "llm_rank",
    "llm_agreement",
    "llm_self_consistency",
    "llm_logprob",
    "view_consistency",
)


@dataclass(frozen=True, slots=True)
class CoderSignals:
    """Label-free uncertainty measurements for one coded mention.

    Attributes:
        retrieval_margin: Relative top-1/top-2 gap in retrieval scores.
        retrieval_entropy: Normalised entropy of the top-k retrieval scores.
        rerank_margin: Relative top-1/top-2 gap in reranker scores.
        rerank_entropy: Normalised entropy of the top-k reranker scores.
        semantic_similarity: Cosine similarity between mention and selected
            code description.
        top1_similarity: Cosine similarity between mention and offline top-1
            code description.
        llm_status: LLM selection status (``selected``, ``none``, ``invalid``,
            ``missing``, ``failed`` or ``not_run``).
        llm_rank: Rank of the LLM-selected code in the offline candidate list.
        llm_offline_agreement: Whether the LLM selected the offline top-1 code.
        llm_self_consistency: Majority agreement fraction across N>=2 LLM
            samples; ``None`` when fewer than two samples exist.
        llm_logprob: Provider log probability of the selected token/code, when
            exposed; ``None`` otherwise.
        view_consistency: Agreement fraction across retrieval, rerank and LLM
            top-1 views.
    """

    retrieval_margin: float | None = None
    retrieval_entropy: float | None = None
    rerank_margin: float | None = None
    rerank_entropy: float | None = None
    semantic_similarity: float | None = None
    top1_similarity: float | None = None
    llm_status: str = "not_run"
    llm_rank: int | None = None
    llm_offline_agreement: bool | None = None
    llm_self_consistency: float | None = None
    llm_logprob: float | None = None
    view_consistency: float | None = None


def _margin_bucket(value: float | None) -> str:
    """Bucket a relative top-1/top-2 score margin."""
    if value is None or not math.isfinite(value):
        return "na"
    if value <= 1e-9:
        return "none"
    if value < 0.02:
        return "tiny"
    if value < 0.08:
        return "small"
    if value < 0.20:
        return "moderate"
    return "large"


def _entropy_bucket(value: float | None) -> str:
    """Bucket a normalised candidate-score entropy in ``[0, 1]``."""
    if value is None or not math.isfinite(value):
        return "na"
    if value < 0.25:
        return "low"
    if value < 0.5:
        return "mid"
    if value < 0.75:
        return "high"
    return "flat"


def _similarity_bucket(value: float | None) -> str:
    """Bucket a mention-to-description cosine similarity."""
    if value is None or not math.isfinite(value):
        return "na"
    if value < 0.35:
        return "low"
    if value < 0.5:
        return "mid"
    if value < 0.65:
        return "high"
    if value < 0.78:
        return "very_high"
    return "near"


def _rank_bucket(value: int | None) -> str:
    """Bucket the selected code's rank in the offline candidate list."""
    if value is None:
        return "na"
    if value == 1:
        return "top1"
    if value <= 3:
        return "top3"
    if value <= 10:
        return "top10"
    return "deep"


def _consistency_bucket(value: float | None) -> str:
    """Bucket a majority-agreement fraction across N samples or views."""
    if value is None or not math.isfinite(value):
        return "na"
    if value >= 1.0 - 1e-9:
        return "unanimous"
    if value >= 0.5:
        return "majority"
    if value > 0.0:
        return "split"
    return "none"


def _logprob_bucket(value: float | None) -> str:
    """Bucket an optional mean log probability (0 is certain, negative risky)."""
    if value is None or not math.isfinite(value):
        return "na"
    if value >= -0.1:
        return "high"
    if value >= -0.5:
        return "medium"
    if value >= -1.5:
        return "low"
    return "very_low"


def coder_features(signals: CoderSignals) -> dict[str, str]:
    """Return the fixed-schema bucket vector for one coded mention."""
    status = signals.llm_status.strip().casefold() or "not_run"
    agreement = (
        "na"
        if signals.llm_offline_agreement is None
        else ("true" if signals.llm_offline_agreement else "false")
    )
    return {
        "retrieval_margin": _margin_bucket(signals.retrieval_margin),
        "retrieval_entropy": _entropy_bucket(signals.retrieval_entropy),
        "rerank_margin": _margin_bucket(signals.rerank_margin),
        "rerank_entropy": _entropy_bucket(signals.rerank_entropy),
        "semantic_similarity": _similarity_bucket(signals.semantic_similarity),
        "top1_similarity": _similarity_bucket(signals.top1_similarity),
        "llm_status": status,
        "llm_rank": _rank_bucket(signals.llm_rank),
        "llm_agreement": agreement,
        "llm_self_consistency": _consistency_bucket(signals.llm_self_consistency),
        "llm_logprob": _logprob_bucket(signals.llm_logprob),
        "view_consistency": _consistency_bucket(signals.view_consistency),
    }


def normalised_entropy(scores: Sequence[float]) -> float:
    """Return the normalised Shannon entropy of a non-negative score list.

    Args:
        scores: Candidate scores. Negative values are clamped to zero.

    Returns:
        A value in ``[0, 1]``; zero for fewer than two positive scores.
    """
    if len(scores) < 2:
        return 0.0
    values = [max(float(score), 0.0) for score in scores]
    total = sum(values)
    if total <= 0.0:
        return 0.0
    probabilities = [value / total for value in values if value > 0.0]
    entropy = -sum(p * math.log(p) for p in probabilities)
    return max(0.0, min(1.0, entropy / math.log(len(scores))))


def relative_margin(scores: Sequence[float]) -> float | None:
    """Return ``(top1 - top2) / max(|top1|, eps)`` or ``None`` for <2 scores."""
    if len(scores) < 2:
        return None if not scores else 0.0
    top, second = float(scores[0]), float(scores[1])
    return (top - second) / max(abs(top), 1e-9)


def self_consistency_score(selections: Sequence[str | None]) -> float | None:
    """Return majority agreement fraction over N>=2 LLM sample selections.

    Args:
        selections: One selected code (or ``None`` abstention) per sample.

    Returns:
        ``max_count / N`` in ``(0, 1]``, or ``None`` when fewer than two
        samples were collected.
    """
    if len(selections) < 2:
        return None
    counts = Counter(selections)
    return max(counts.values()) / len(selections)


def view_consistency_score(choices: Sequence[str | None]) -> float | None:
    """Return agreement fraction across non-null coder views."""
    valid = [choice for choice in choices if choice is not None]
    if not valid:
        return None
    return max(Counter(valid).values()) / len(valid)


def patient_grouped_folds(
    patient_ids: Sequence[str], *, folds: int, seed: int
) -> list[int]:
    """Assign each row the fold of its patient, deterministically."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    patients = sorted(set(patient_ids))
    if len(patients) < folds:
        raise ValueError(
            f"{len(patients)} patients cannot fill {folds} patient-grouped folds"
        )
    rng = random.Random(seed)
    rng.shuffle(patients)
    fold_of = {patient: index % folds for index, patient in enumerate(patients)}
    return [fold_of[patient] for patient in patient_ids]


@dataclass(frozen=True, slots=True)
class CoderScoreRow:
    """One labelled coded mention with its uncertainty buckets."""

    patient_id: str
    document_id: str
    mention_id: str
    variant: str
    correct: bool
    features: Mapping[str, str]


class CoderScoreArtifact(BaseModel):
    """Provenance and out-of-fold quality of one fitted coder scorer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    feature_version: str = Field(min_length=1)
    estimator: str = Field(min_length=1)
    regularisation: float = Field(gt=0.0)
    features: tuple[str, ...] = Field(min_length=1)
    folds: int = Field(ge=2)
    fold_seed: int
    rows: int = Field(gt=0)
    patients: int = Field(gt=0)
    wrong_rate: float = Field(ge=0.0, le=1.0)
    auc: float = Field(ge=0.0, le=1.0)
    log_loss: float = Field(ge=0.0)
    brier: float = Field(ge=0.0, le=1.0)


@dataclass(frozen=True, slots=True)
class CoderScore:
    """Shared encoder and one fitted classifier per patient fold."""

    encoder: OneHotEncoder
    folds: tuple[LogisticRegression, ...]
    artifact: CoderScoreArtifact

    def score(self, rows: Sequence[CoderScoreRow]) -> tuple[float, ...]:
        """Score new rows with the average probability of the fold models."""
        if not rows:
            return ()
        matrix = _feature_matrix(self.encoder, rows)
        probabilities = [
            model.predict_proba(matrix)[:, 1].tolist() for model in self.folds
        ]
        return tuple(
            sum(values[index] for values in probabilities) / len(probabilities)
            for index in range(len(rows))
        )


def _feature_matrix(encoder: OneHotEncoder, rows: Sequence[CoderScoreRow]):
    """Encode rows into the shared one-hot matrix."""
    return encoder.transform(
        [[row.features[feature] for feature in FEATURES] for row in rows]
    )


def fit_coder_score(
    rows: Sequence[CoderScoreRow],
    *,
    folds: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_FOLD_SEED,
    regularisation: float = DEFAULT_REGULARISATION,
    max_iter: int = DEFAULT_MAX_ITER,
    version: str = CALIBRATED_CODER_VERSION,
) -> tuple[CoderScore, tuple[float, ...]]:
    """Fit the coder score out-of-fold with patient-grouped CV.

    Args:
        rows: Labelled coded mentions from a calibration split.
        folds: Patient-grouped folds.
        seed: Fixed fold-assignment and estimator seed.
        regularisation: Inverse L2 strength (``C`` in scikit-learn).
        max_iter: Solver iteration cap.
        version: Model version recorded in the fitted artifact. Defaults to
            the synthetic zero-shot version; an OOD refit passes its own.

    Returns:
        The fitted score and each row's out-of-fold probability, aligned with
        ``rows``.

    Raises:
        ValueError: If the input is empty, a parameter is out of domain, a
            row misses a schema feature, or patients cannot fill the folds.
    """
    if not rows:
        raise ValueError("a calibrated coder score needs at least one labelled row")
    if regularisation <= 0.0:
        raise ValueError("regularisation must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    if not version:
        raise ValueError("version must not be empty")
    for row in rows:
        missing = set(FEATURES) - set(row.features)
        if missing:
            raise ValueError(f"row is missing features: {sorted(missing)}")
    assignment = patient_grouped_folds(
        [row.patient_id for row in rows], folds=folds, seed=seed
    )
    encoder = OneHotEncoder(handle_unknown="ignore")
    matrix = encoder.fit_transform(
        [[row.features[feature] for feature in FEATURES] for row in rows]
    )
    labels = [0 if row.correct else 1 for row in rows]
    models: list[LogisticRegression] = []
    for fold in range(folds):
        indices = [
            index for index, assigned in enumerate(assignment) if assigned != fold
        ]
        model = LogisticRegression(
            C=regularisation,
            solver="liblinear",
            max_iter=max_iter,
            random_state=seed,
        )
        model.fit(matrix[indices], [labels[index] for index in indices])
        models.append(model)
    oof_scores = [0.0] * len(rows)
    for index, fold in enumerate(assignment):
        oof_scores[index] = float(
            models[fold].predict_proba(matrix[index : index + 1])[0, 1]
        )
    correct = [row.correct for row in rows]
    artifact = CoderScoreArtifact(
        version=version,
        feature_version=CODER_FEATURE_VERSION,
        estimator=ESTIMATOR,
        regularisation=regularisation,
        features=FEATURES,
        folds=folds,
        fold_seed=seed,
        rows=len(rows),
        patients=len({row.patient_id for row in rows}),
        wrong_rate=sum(1 for value in correct if not value) / len(correct),
        auc=_auc(oof_scores, correct),
        log_loss=_log_loss(oof_scores, correct),
        brier=_brier(oof_scores, correct),
    )
    return (
        CoderScore(encoder=encoder, folds=tuple(models), artifact=artifact),
        tuple(oof_scores),
    )


def _sigmoid(logit: float) -> float:
    """Return a numerically stable logistic sigmoid probability."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


class CoderFoldWeights(BaseModel):
    """One fold's L2 logistic regression intercept and one-hot weights."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    intercept: float
    coefficients: tuple[float, ...] = Field(min_length=1)


class CoderScoreWeights(BaseModel):
    """Pure-JSON, zero-pickle portable representation of a fitted CoderScore."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact: CoderScoreArtifact
    categories: tuple[tuple[str, ...], ...] = Field(min_length=1)
    folds: tuple[CoderFoldWeights, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _check_dimensions(self) -> CoderScoreWeights:
        """Verify categories align with feature names and every fold vector."""
        if len(self.categories) != len(self.artifact.features):
            raise ValueError("categories count must match artifact.features count")
        width = sum(len(cats) for cats in self.categories)
        for index, fold in enumerate(self.folds):
            if len(fold.coefficients) != width:
                raise ValueError(
                    f"fold {index} has {len(fold.coefficients)} weights, "
                    f"expected {width}"
                )
        return self

    def score_features(self, features: Mapping[str, str]) -> float:
        """Return the fold-averaged error probability for one feature mapping."""
        active_indices: list[int] = []
        offset = 0
        for name, cats in zip(self.artifact.features, self.categories, strict=True):
            value = features.get(name)
            if value is not None:
                with suppress(ValueError):
                    active_indices.append(offset + cats.index(value))
            offset += len(cats)

        total = 0.0
        for fold in self.folds:
            logit = fold.intercept + sum(
                fold.coefficients[idx] for idx in active_indices
            )
            total += _sigmoid(logit)
        return max(0.0, min(1.0, total / len(self.folds)))

    def score_rows(self, rows: Sequence[CoderScoreRow]) -> tuple[float, ...]:
        """Return the fold-averaged error probability for each row."""
        return tuple(self.score_features(row.features) for row in rows)


def export_coder_weights(score: CoderScore) -> CoderScoreWeights:
    """Export a fitted :class:`CoderScore` into pure JSON-safe weights."""
    categories = tuple(
        tuple(str(cat) for cat in cats.tolist()) for cats in score.encoder.categories_
    )
    folds = tuple(
        CoderFoldWeights(
            intercept=float(model.intercept_[0]),
            coefficients=tuple(float(w) for w in model.coef_[0].tolist()),
        )
        for model in score.folds
    )
    return CoderScoreWeights(
        artifact=score.artifact,
        categories=categories,
        folds=folds,
    )


__all__ = [
    "CALIBRATED_CODER_VERSION",
    "CODER_FEATURE_VERSION",
    "DEFAULT_FOLDS",
    "DEFAULT_FOLD_SEED",
    "DEFAULT_MAX_ITER",
    "DEFAULT_REGULARISATION",
    "ESTIMATOR",
    "FEATURES",
    "OOD_RECALIBRATED_CODER_VERSION",
    "CoderFoldWeights",
    "CoderScore",
    "CoderScoreArtifact",
    "CoderScoreRow",
    "CoderScoreWeights",
    "CoderSignals",
    "coder_features",
    "export_coder_weights",
    "fit_coder_score",
    "normalised_entropy",
    "patient_grouped_folds",
    "relative_margin",
    "self_consistency_score",
    "view_consistency_score",
]
