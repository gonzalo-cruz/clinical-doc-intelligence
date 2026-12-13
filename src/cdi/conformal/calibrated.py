"""Out-of-fold calibrated nonconformity score from observable field features.

``heuristic-v1`` (:mod:`cdi.conformal.scores`) is one hand-set formula applied to
every field: it cannot tell a condition display term from a clinical status, or
an OCR-confused value from a clean one. This module learns a score from the
labels the calibration split already carries, using only signals observable at
inference:

- **field context** — the catalogue key, which carries the harm tier;
- **presence** — the extractor's ``present`` / ``negated`` / ``absent`` answer,
  and whether the document produced no extraction at all;
- **evidence quality** — digits embedded in alphabetic tokens (``mi9rana``,
  ``Atria1``), mojibake and non-ASCII ratios, upper-case anomalies, clause
  punctuation, a span that starts or ends mid-token, normalised edit distance
  between a printed value and its quoted span, and the span length;
- **document quality** — the structure-damage proxy and duplicated sections;
- **conflict / negation cues** — cue words inside the evidence clause and the
  prediction's own conflict flag.

The model is an **L2-regularised logistic regression** over the one-hot feature
vector. The linear form is deliberate: it can trade weight across correlated
signals (a condition display term on a failed document is not the same risk as
the same term in a clean note), which independent per-feature penalties cannot.
The score is the estimated probability that the field is wrong; a high score is
a nonconformity signal. It is not a claim that a specific field is wrong.

**Out-of-fold, patient-grouped, no dev leakage.** Calibration documents are
grouped by patient and split into ``folds`` disjoint groups. Every calibration
row is scored by the model fitted on the other groups, so the threshold later
fitted on those scores never saw the row it accepts. A dev row is scored by the
average probability of the same fold models: no fold saw a dev document, and
the average keeps the score distribution aligned with the out-of-fold
calibration scores. Dev labels are read only to measure the policy afterwards;
they never feed the model or a threshold.

The encoder is unsupervised and fitted once on the calibration feature values;
no label enters it. The model is fitted on a few tens of thousands of
calibration fields with deterministic folds and a fixed seed, so the artifact
replays byte for byte. Feature weights are not exported — the report carries
the estimator, feature names, fold count and out-of-fold quality (AUC, log
loss, Brier score) so a reader can see how much signal the score has.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from cdi.conformal.calibration import CalibrationSample
from cdi.conformal.evaluation import ScoredField, scored_fields
from cdi.conformal.quality import QualityBucket, QualitySignals
from cdi.conformal.scores import MondrianStratum
from cdi.eval.harness import SplitGroundTruth
from cdi.eval.predictions import Variant
from cdi.eval.scoring import FieldInstance
from cdi.extract import (
    DocumentExtraction,
    ExtractedField,
    Presence,
    ValueForm,
    value_form_for,
)

CALIBRATED_SCORE_VERSION = "calibrated-lr-v1"
FEATURE_VERSION = "observable-v1"
DEFAULT_FOLDS = 5
DEFAULT_FOLD_SEED = 20260101
DEFAULT_REGULARISATION = 1.0
DEFAULT_MAX_ITER = 2000
ESTIMATOR = "logistic-regression-l2"

_WORD = re.compile(r"\S+")
_MOJIBAKE = re.compile("[\u00c3\u00c2\u00e2\ufffd]")
_NEGATION_CUES: Final[tuple[str, ...]] = (
    "niega",
    "no presenta",
    "sin ",
    "no constatar",
    "denies",
    "no evidence of",
    "without",
    "cannot confirm",
)
_UNCERTAINTY_CUES: Final[tuple[str, ...]] = (
    "posible",
    "probable",
    "descartar",
    "no descartado",
    "possible",
    "rule out",
    "not excluded",
)
_CONFLICT_CUES: Final[tuple[str, ...]] = (
    "pero",
    "sin embargo",
    "contradic",
    "however",
    "conflict",
)

FEATURES: Final[tuple[str, ...]] = (
    "field",
    "presence",
    "quality",
    "duplicates",
    "failed",
    "printed",
    "conflict",
    "digit_words",
    "value_digits",
    "mojibake",
    "nonascii",
    "edit",
    "casing",
    "clauses",
    "midword",
    "span_len",
    "negcue",
    "unccue",
    "confcue",
)


def _bucket(count: int) -> str:
    """Return a four-level count bucket."""
    if count == 0:
        return "none"
    if count == 1:
        return "one"
    if count == 2:
        return "two"
    return "many"


def _levenshtein(left: str, right: str) -> int:
    """Return the edit distance between two short strings."""
    if left == right:
        return 0
    if not left or not right:
        return max(len(left), len(right))
    previous = list(range(len(right) + 1))
    for row, char_left in enumerate(left, 1):
        current = [row]
        for column, char_right in enumerate(right, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (char_left != char_right),
                )
            )
        previous = current
    return previous[-1]


def _normalise(text: str) -> str:
    """Return a comparison form that ignores case and repeated whitespace."""
    return " ".join(text.casefold().split())


def _is_midword(text: str, start: int, end: int) -> bool:
    """Return whether a span boundary cuts through an alphanumeric token."""
    before = text[start - 1] if start > 0 else " "
    after = text[end] if end < len(text) else " "
    return before.isalnum() or after.isalnum()


def _cue_state(text: str | None) -> tuple[bool, bool, bool]:
    """Return whether negation, uncertainty and conflict cues occur in a span."""
    lowered = (text or "").casefold()
    return (
        any(cue in lowered for cue in _NEGATION_CUES),
        any(cue in lowered for cue in _UNCERTAINTY_CUES),
        any(cue in lowered for cue in _CONFLICT_CUES),
    )


def _flag(value: bool) -> str:
    """Return a stable lower-case boolean bucket."""
    return "true" if value else "false"


def field_observable_features(
    claim: ExtractedField | None,
    *,
    instance: FieldInstance | None = None,
    text: str,
    signals: QualitySignals,
    quality: QualityBucket,
    failed: bool = False,
) -> dict[str, str]:
    """Return the observable feature vector of one field at inference or eval.

    Every value is a string bucket so the one-hot encoder needs no numeric
    scaling and offline/online scoring share one feature implementation.

    Args:
        claim: Extracted claim, or ``None`` when the extractor abstained.
        instance: Explicit field identity when ``claim`` is ``None`` or
            paired with a ground-truth label.
        text: Verbatim clinical note text.
        signals: Measured structure-damage quality signals of the note.
        quality: Observable quality bucket of the note.
        failed: Whether document-level extraction failed.

    Returns:
        A mapping from each name in :data:`FEATURES` to its bucket.
    """
    resolved_instance = instance if instance is not None else _claim_instance(claim)
    field = f"{resolved_instance.resource_type.value}.{resolved_instance.field_path}"
    presence = Presence.ABSENT.value if claim is None else claim.presence.value
    printed = (
        value_form_for(resolved_instance.resource_type, resolved_instance.field_path)
        is ValueForm.PRINTED
    )
    features = {
        "field": field,
        "presence": presence,
        "quality": quality.value,
        "duplicates": _bucket(min(signals.duplicate_sections, 2)),
        "failed": _flag(failed),
        "printed": _flag(printed),
    }
    if claim is None or claim.value is None:
        features.update(
            dict.fromkeys(
                (
                    "conflict",
                    "digit_words",
                    "value_digits",
                    "mojibake",
                    "nonascii",
                    "edit",
                    "casing",
                    "clauses",
                    "midword",
                    "span_len",
                    "negcue",
                    "unccue",
                    "confcue",
                ),
                "na",
            )
        )
        return features

    features["conflict"] = _flag(claim.conflict_present)
    evidence_text = claim.evidence.text if claim.evidence is not None else None
    words = _WORD.findall(evidence_text or "")
    features["digit_words"] = _bucket(
        sum(
            1
            for word in words
            if any(char.isdigit() for char in word)
            and any(char.isalpha() for char in word)
        )
    )
    features["value_digits"] = _flag(any(char.isdigit() for char in claim.value))
    features["mojibake"] = _flag(bool(_MOJIBAKE.search(evidence_text or "")))
    nonspace = [char for char in (evidence_text or "") if not char.isspace()]
    non_ascii = (
        sum(1 for char in nonspace if ord(char) > 127) / len(nonspace)
        if nonspace
        else 0.0
    )
    features["nonascii"] = (
        "none" if non_ascii == 0 else ("some" if non_ascii < 0.01 else "many")
    )
    letters = [char for char in (evidence_text or "") if char.isalpha()]
    upper = (
        sum(1 for char in letters if char.isupper()) / len(letters) if letters else 0.0
    )
    features["casing"] = "low" if upper < 0.2 else ("mixed" if upper < 0.6 else "upper")
    if printed:
        value = _normalise(claim.value)
        distance = _levenshtein(value, _normalise(evidence_text or "")) / max(
            len(value), 1
        )
        features["edit"] = (
            "exact"
            if value in _normalise(evidence_text or "")
            else ("close" if distance <= 0.35 else "far")
        )
    else:
        features["edit"] = "na"
    negation, uncertainty, conflict = _cue_state(evidence_text)
    features["negcue"] = _flag(negation)
    features["unccue"] = _flag(uncertainty)
    features["confcue"] = _flag(conflict)
    separators = sum((evidence_text or "").count(mark) for mark in "|;.")
    features["clauses"] = _bucket(min(separators, 3))
    if claim.evidence is None:
        features["midword"] = "na"
        features["span_len"] = "na"
    else:
        features["midword"] = _flag(
            _is_midword(text, claim.evidence.start, claim.evidence.end)
        )
        length = len(claim.evidence.text)
        features["span_len"] = (
            "short"
            if length <= 80
            else "medium"
            if length <= 200
            else "long"
            if length <= 500
            else "huge"
        )
    return features


def observable_features(row: ScoredField) -> dict[str, str]:
    """Return the observable feature vector of one scored field.

    Args:
        row: One evaluator field, with its variant text and quality signals.

    Returns:
        A mapping from each name in :data:`FEATURES` to its bucket.
    """
    instance = (
        row.label.instance if row.label is not None else _claim_instance(row.claim)
    )
    return field_observable_features(
        row.claim,
        instance=instance,
        text=row.text,
        signals=row.signals,
        quality=row.stratum.quality,
        failed=row.failed,
    )


def _claim_instance(claim: ExtractedField | None) -> FieldInstance:
    """Return the field identity of a fabricated claim."""
    if claim is None:  # pragma: no cover - callers never pass a bare None
        raise ValueError("a fabricated row needs its claim")
    return FieldInstance(
        resource_type=claim.resource_type,
        field_path=claim.field_path,
        occurrence_index=claim.occurrence_index,
    )


@dataclass(frozen=True, slots=True)
class ScoreRow:
    """One calibration or evaluation field with its features and label.

    Attributes:
        patient_id: The grouping key for the folds. A patient never appears in
            two folds, so the same person's other language cannot leak in.
        document_id: The owning document.
        instance: The field instance inside the document.
        variant: Clean or degraded.
        stratum: The observable ``quality x criticality`` stratum.
        correct: Whether the claim agrees with the variant label.
        features: The observable feature vector.
        score: The ``heuristic-v1`` score of the same field, kept so the
            ablation compares both scores on one population.
    """

    patient_id: str
    document_id: str
    instance: FieldInstance
    variant: str
    stratum: MondrianStratum
    correct: bool
    features: Mapping[str, str]
    score: float


class CalibratedScoreArtifact(BaseModel):
    """Provenance and out-of-fold quality of one fitted score.

    The coefficients are deliberately not serialised: the estimator is refitted
    from the calibration split with the same encoder, folds and seed, so the
    report stays small and the fit remains reproducible.
    """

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
class CalibratedScore:
    """The shared encoder and one fitted classifier per patient fold."""

    encoder: OneHotEncoder
    folds: tuple[LogisticRegression, ...]
    artifact: CalibratedScoreArtifact

    def score(self, rows: Sequence[ScoreRow]) -> tuple[float, ...]:
        """Score new rows with the average probability of the fold models.

        No fold was fitted on a dev document, so the average is an approximate
        cross-conformal (bagged) score; averaging keeps its distribution close
        to the out-of-fold scores the thresholds were fitted on.
        """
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


def collect_score_rows(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
    quality_threshold: float,
) -> list[ScoreRow]:
    """Return every evaluable field of one variant with its features.

    The population is exactly :func:`cdi.conformal.evaluation.scored_fields`,
    so the calibrated score and the heuristic score cannot score different
    field sets.
    """
    return [
        ScoreRow(
            patient_id=row.patient_id,
            document_id=row.document_id,
            instance=(
                row.label.instance
                if row.label is not None
                else _claim_instance(row.claim)
            ),
            variant=variant.value,
            stratum=row.stratum,
            correct=row.correct,
            features=observable_features(row),
            score=row.score,
        )
        for row in scored_fields(ground_truth, predictions, variant, quality_threshold)
    ]


def fold_assignment(rows: Sequence[ScoreRow], *, folds: int, seed: int) -> list[int]:
    """Assign each row the fold index of its patient, deterministically."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    patients = sorted({row.patient_id for row in rows})
    if len(patients) < folds:
        raise ValueError(
            f"{len(patients)} patients cannot fill {folds} patient-grouped folds"
        )
    rng = random.Random(seed)
    rng.shuffle(patients)
    fold_of = {patient: index % folds for index, patient in enumerate(patients)}
    return [fold_of[row.patient_id] for row in rows]


def _feature_matrix(encoder: OneHotEncoder, rows: Sequence[ScoreRow]):
    """Encode rows into the shared one-hot matrix."""
    return encoder.transform(
        [[row.features[feature] for feature in FEATURES] for row in rows]
    )


def _auc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Return the tie-aware area under the ROC curve."""
    pairs = sorted(zip(scores, labels, strict=True))
    positives = sum(1 for _, correct in pairs if not correct)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return 0.5
    rank = 1
    total = 0.0
    index = 0
    while index < len(pairs):
        end = index
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        average_rank = (2 * rank + (end - index) - 1) / 2
        total += average_rank * sum(
            1 for position in range(index, end) if not pairs[position][1]
        )
        rank += end - index
        index = end
    return (total - positives * (positives + 1) / 2) / (positives * negatives)


def _log_loss(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Return the mean negative log-likelihood of the calibrated probability."""
    epsilon = 1e-12
    total = 0.0
    for score, correct in zip(scores, labels, strict=True):
        probability = min(max(score, epsilon), 1.0 - epsilon)
        total -= math.log(1.0 - probability) if correct else math.log(probability)
    return total / len(scores)


def _brier(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Return the mean squared error of the calibrated probability."""
    return sum(
        (score - (0.0 if correct else 1.0)) ** 2
        for score, correct in zip(scores, labels, strict=True)
    ) / len(scores)


def fit_calibrated_score(
    rows: Sequence[ScoreRow],
    *,
    folds: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_FOLD_SEED,
    regularisation: float = DEFAULT_REGULARISATION,
    max_iter: int = DEFAULT_MAX_ITER,
) -> tuple[CalibratedScore, tuple[float, ...]]:
    """Fit the score out-of-fold and return it with every row's OOF score.

    The estimator is an L2-regularised logistic regression on the one-hot
    feature vector, so it can allocate weight across correlated signals instead
    of treating each feature as independent. The encoder is unsupervised and is
    fitted once on the calibration feature values; no label enters it. Each fold
    model is then trained on the other patient groups only, and every row is
    scored by the model that never saw its patient.

    Args:
        rows: Labelled calibration fields from both variants.
        folds: Patient-grouped folds. Each row is scored by the model fitted on
            every other fold.
        seed: Fixed fold-assignment and estimator seed.
        regularisation: Inverse L2 strength (``C`` in scikit-learn).
        max_iter: Solver iteration cap.

    Returns:
        The fitted score and the out-of-fold probability of each row, aligned
        with ``rows``.

    Raises:
        ValueError: If there are too few patients for the requested folds, a
            row carries a feature outside the fixed schema, or a parameter is
            outside its domain.
    """
    if not rows:
        raise ValueError("a calibrated score needs at least one labelled row")
    if regularisation <= 0.0:
        raise ValueError("regularisation must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    for row in rows:
        missing = set(FEATURES) - set(row.features)
        if missing:
            raise ValueError(f"row is missing features: {sorted(missing)}")
    assignment = fold_assignment(rows, folds=folds, seed=seed)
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
    artifact = CalibratedScoreArtifact(
        version=CALIBRATED_SCORE_VERSION,
        feature_version=FEATURE_VERSION,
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
        CalibratedScore(encoder=encoder, folds=tuple(models), artifact=artifact),
        tuple(oof_scores),
    )


def calibration_samples(
    rows: Sequence[ScoreRow], scores: Sequence[float]
) -> dict[MondrianStratum, list[CalibrationSample]]:
    """Group scored calibration rows into per-stratum calibration samples."""
    if len(rows) != len(scores):
        raise ValueError("every row needs exactly one score")
    samples: dict[MondrianStratum, list[CalibrationSample]] = {}
    for row, score in zip(rows, scores, strict=True):
        samples.setdefault(row.stratum, []).append(
            CalibrationSample(score=score, correct=row.correct)
        )
    return samples


def fit_calibrated_from_run(
    calibration_ground_truth: SplitGroundTruth,
    calibration_predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
    *,
    quality_threshold: float,
    folds: int = DEFAULT_FOLDS,
    fold_seed: int = DEFAULT_FOLD_SEED,
) -> tuple[CalibratedScore, dict[MondrianStratum, list[CalibrationSample]]]:
    """Fit the out-of-fold score on every calibration variant.

    The calibration split's clean and degraded twins are both used, exactly as
    the heuristic calibration pools them. No evaluated row is read here.

    Args:
        calibration_ground_truth: The calibration split.
        calibration_predictions: Its predictions by variant.
        quality_threshold: Cutoff that buckets the notes into quality strata.
        folds: Patient-grouped folds.
        fold_seed: Fixed fold-assignment seed.

    Returns:
        The fitted score and the per-stratum out-of-fold calibration samples.
    """
    rows: list[ScoreRow] = []
    for variant in (item for item in Variant if item in calibration_predictions):
        rows.extend(
            collect_score_rows(
                calibration_ground_truth,
                calibration_predictions[variant],
                variant,
                quality_threshold,
            )
        )
    score, oof_scores = fit_calibrated_score(rows, folds=folds, seed=fold_seed)
    return score, calibration_samples(rows, oof_scores)


def _sigmoid(logit: float) -> float:
    """Return a numerically stable logistic sigmoid probability."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


class LogisticFoldWeights(BaseModel):
    """One fold's L2 logistic regression intercept and one-hot weights."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    intercept: float
    coefficients: tuple[float, ...] = Field(min_length=1)


class CalibratedScoreWeights(BaseModel):
    """Pure-JSON, zero-pickle portable representation of a fitted CalibratedScore."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact: CalibratedScoreArtifact
    categories: tuple[tuple[str, ...], ...] = Field(min_length=1)
    folds: tuple[LogisticFoldWeights, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _check_dimensions(self) -> CalibratedScoreWeights:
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

    def score_field(
        self,
        claim: ExtractedField,
        text: str,
        signals: QualitySignals,
        quality: QualityBucket,
    ) -> float:
        """Score one extracted field at inference time without ground truth."""
        features = field_observable_features(
            claim,
            text=text,
            signals=signals,
            quality=quality,
        )
        return self.score_features(features)


def export_calibrated_weights(score: CalibratedScore) -> CalibratedScoreWeights:
    """Export a fitted :class:`CalibratedScore` into pure JSON-safe weights."""
    categories = tuple(
        tuple(str(cat) for cat in cats.tolist()) for cats in score.encoder.categories_
    )
    folds = tuple(
        LogisticFoldWeights(
            intercept=float(model.intercept_[0]),
            coefficients=tuple(float(w) for w in model.coef_[0].tolist()),
        )
        for model in score.folds
    )
    return CalibratedScoreWeights(
        artifact=score.artifact,
        categories=categories,
        folds=folds,
    )


__all__ = [
    "CALIBRATED_SCORE_VERSION",
    "DEFAULT_FOLDS",
    "DEFAULT_FOLD_SEED",
    "DEFAULT_MAX_ITER",
    "DEFAULT_REGULARISATION",
    "ESTIMATOR",
    "FEATURE_VERSION",
    "FEATURES",
    "CalibratedScore",
    "CalibratedScoreArtifact",
    "CalibratedScoreWeights",
    "LogisticFoldWeights",
    "ScoreRow",
    "calibration_samples",
    "collect_score_rows",
    "export_calibrated_weights",
    "field_observable_features",
    "fit_calibrated_from_run",
    "fit_calibrated_score",
    "fold_assignment",
    "observable_features",
]
