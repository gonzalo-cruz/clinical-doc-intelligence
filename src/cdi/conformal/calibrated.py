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

The model is a **Naive-Bayes additive log-odds score** with Laplace smoothing,
mapped to a probability by **Platt scaling** fitted on the out-of-fold scores.
The score is the estimated probability that the field is wrong; a high score is
a nonconformity signal. It is not a claim that a specific field is wrong.

**Out-of-fold, patient-grouped, no dev leakage.** Calibration documents are
grouped by patient and split into ``folds`` disjoint groups. Every calibration
row is scored by the model fitted on the other groups, so the threshold later
fitted on those scores never saw the row it accepts. A dev row is scored by the
average log-odds of the same fold models: no fold saw a dev document, and the
average keeps the score distribution aligned with the out-of-fold calibration
scores. Dev labels are read only to measure the policy afterwards; they never
feed the model or a threshold.

The model is deliberately additive and small: it is fitted on a few tens of
thousands of calibration fields with fixed smoothing, deterministic folds and a
fixed seed, so the artifact replays byte for byte. Feature weights are not
exported — the report carries the feature names, fold count and out-of-fold
quality (AUC, log loss, Brier score) so a reader can see how much signal the
score has.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from cdi.conformal.calibration import CalibrationSample
from cdi.conformal.evaluation import ScoredField, scored_fields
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

CALIBRATED_SCORE_VERSION = "calibrated-v1"
FEATURE_VERSION = "observable-v1"
DEFAULT_FOLDS = 5
DEFAULT_FOLD_SEED = 20260101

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


def observable_features(row: ScoredField) -> dict[str, str]:
    """Return the observable feature vector of one scored field.

    Every value is a string bucket, so the additive model needs no scaling and
    the fitted artifact is reproducible. Nothing here reads a label: the
    field key and presence come from the claim or the instance, and the rest
    from the note text and the evidence span.

    Args:
        row: One evaluator field, with its variant text and quality signals.

    Returns:
        A mapping from each name in :data:`FEATURES` to its bucket.
    """
    claim = row.claim
    instance = row.label.instance if row.label is not None else _claim_instance(claim)
    field = f"{instance.resource_type.value}.{instance.field_path}"
    presence = Presence.ABSENT.value if claim is None else claim.presence.value
    printed = (
        value_form_for(instance.resource_type, instance.field_path) is ValueForm.PRINTED
    )
    features = {
        "field": field,
        "presence": presence,
        "quality": row.stratum.quality.value,
        "duplicates": _bucket(min(row.signals.duplicate_sections, 2)),
        "failed": _flag(row.failed),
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
    text = claim.evidence.text if claim.evidence is not None else None
    words = _WORD.findall(text or "")
    features["digit_words"] = _bucket(
        sum(
            1
            for word in words
            if any(char.isdigit() for char in word)
            and any(char.isalpha() for char in word)
        )
    )
    features["value_digits"] = _flag(any(char.isdigit() for char in claim.value))
    features["mojibake"] = _flag(bool(_MOJIBAKE.search(text or "")))
    nonspace = [char for char in (text or "") if not char.isspace()]
    non_ascii = (
        sum(1 for char in nonspace if ord(char) > 127) / len(nonspace)
        if nonspace
        else 0.0
    )
    features["nonascii"] = (
        "none" if non_ascii == 0 else ("some" if non_ascii < 0.01 else "many")
    )
    letters = [char for char in (text or "") if char.isalpha()]
    upper = (
        sum(1 for char in letters if char.isupper()) / len(letters) if letters else 0.0
    )
    features["casing"] = "low" if upper < 0.2 else ("mixed" if upper < 0.6 else "upper")
    if printed:
        value = _normalise(claim.value)
        distance = _levenshtein(value, _normalise(text or "")) / max(len(value), 1)
        features["edit"] = (
            "exact"
            if value in _normalise(text or "")
            else ("close" if distance <= 0.35 else "far")
        )
    else:
        features["edit"] = "na"
    negation, uncertainty, conflict = _cue_state(text)
    features["negcue"] = _flag(negation)
    features["unccue"] = _flag(uncertainty)
    features["confcue"] = _flag(conflict)
    separators = sum((text or "").count(mark) for mark in "|;.")
    features["clauses"] = _bucket(min(separators, 3))
    if claim.evidence is None:
        features["midword"] = "na"
        features["span_len"] = "na"
    else:
        features["midword"] = _flag(
            _is_midword(row.text, claim.evidence.start, claim.evidence.end)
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


@dataclass(frozen=True, slots=True)
class _FoldModel:
    """Naive-Bayes counts fitted on every calibration patient outside a fold."""

    wrong: Mapping[str, Counter[str]]
    right: Mapping[str, Counter[str]]
    categories: Mapping[str, int]
    wrong_total: int
    right_total: int

    def log_odds(self, features: Mapping[str, str]) -> float:
        """Return the additive log-odds that the field is wrong."""
        value = math.log((self.wrong_total + 1) / (self.right_total + 1))
        for feature in FEATURES:
            categories = max(self.categories[feature], 1)
            bucket = features[feature]
            p_wrong = (self.wrong[feature].get(bucket, 0) + 1) / (
                self.wrong_total + categories
            )
            p_right = (self.right[feature].get(bucket, 0) + 1) / (
                self.right_total + categories
            )
            value += math.log(p_wrong / p_right)
        return value


@dataclass(frozen=True, slots=True)
class _Platt:
    """A monotone map from additive log-odds to an error probability."""

    slope: float
    intercept: float
    mean: float
    scale: float

    def probability(self, raw: float) -> float:
        """Return the calibrated probability in ``(0, 1)``."""
        z = self.slope * (raw - self.mean) / self.scale + self.intercept
        return _sigmoid(max(-60.0, min(60.0, z)))


class CalibratedScoreArtifact(BaseModel):
    """Provenance and out-of-fold quality of one fitted score.

    The counts are deliberately not serialised: the model is refitted from the
    calibration split with the same folds and seed, so the report stays small
    and the fit remains reproducible.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    feature_version: str = Field(min_length=1)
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
    """The fitted fold models and their shared probability map."""

    folds: tuple[_FoldModel, ...]
    platt: _Platt
    artifact: CalibratedScoreArtifact

    def score(self, rows: Sequence[ScoreRow]) -> tuple[float, ...]:
        """Score new rows with the average of the fold models.

        No fold was fitted on a dev document, so the average is a valid
        cross-conformal score; averaging keeps its distribution close to the
        out-of-fold scores the thresholds were fitted on.
        """
        return tuple(
            self.platt.probability(
                sum(model.log_odds(row.features) for model in self.folds)
                / len(self.folds)
            )
            for row in rows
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


def _fit_fold(rows: Iterable[ScoreRow]) -> _FoldModel:
    """Fit one Naive-Bayes fold model."""
    wrong = {feature: Counter() for feature in FEATURES}
    right = {feature: Counter() for feature in FEATURES}
    wrong_total = 0
    right_total = 0
    for row in rows:
        target = right if row.correct else wrong
        for feature in FEATURES:
            target[feature][row.features[feature]] += 1
        if row.correct:
            right_total += 1
        else:
            wrong_total += 1
    categories = {
        feature: len(set(wrong[feature]) | set(right[feature])) for feature in FEATURES
    }
    return _FoldModel(
        wrong={feature: dict(counts) for feature, counts in wrong.items()},
        right={feature: dict(counts) for feature, counts in right.items()},
        categories=categories,
        wrong_total=wrong_total,
        right_total=right_total,
    )


def _sigmoid(value: float) -> float:
    """Return a numerically stable logistic function."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _fit_platt(
    scores: Sequence[float], labels: Sequence[bool], *, l2: float = 1.0
) -> _Platt:
    """Fit a two-parameter logistic map on out-of-fold log-odds.

    Newton-Raphson on the standardised score, with a small L2 penalty so the
    map cannot run away when the additive score separates the calibration
    labels. The penalty is a stabiliser, not a modelling claim.
    """
    mean = sum(scores) / len(scores)
    variance = sum((value - mean) ** 2 for value in scores) / len(scores)
    scale = math.sqrt(variance) or 1.0
    standardised = [(value - mean) / scale for value in scores]
    slope = 1.0
    intercept = 0.0
    for _ in range(100):
        gradient_slope = gradient_intercept = 0.0
        hessian_slope = hessian_cross = hessian_intercept = 0.0
        for value, correct in zip(standardised, labels, strict=True):
            probability = _sigmoid(max(-60.0, min(60.0, slope * value + intercept)))
            difference = probability - (0.0 if correct else 1.0)
            weight = probability * (1.0 - probability)
            gradient_slope += difference * value
            gradient_intercept += difference
            hessian_slope += weight * value * value
            hessian_cross += weight * value
            hessian_intercept += weight
        gradient_slope += 2.0 * l2 * slope
        hessian_slope += 2.0 * l2
        determinant = hessian_slope * hessian_intercept - hessian_cross**2
        if abs(determinant) < 1e-12:
            break
        slope_step = (
            hessian_intercept * gradient_slope - hessian_cross * gradient_intercept
        ) / determinant
        intercept_step = (
            hessian_slope * gradient_intercept - hessian_cross * gradient_slope
        ) / determinant
        slope -= slope_step
        intercept -= intercept_step
        if abs(slope_step) < 1e-10 and abs(intercept_step) < 1e-10:
            break
    return _Platt(
        slope=slope,
        intercept=intercept,
        mean=mean,
        scale=scale,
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
) -> tuple[CalibratedScore, tuple[float, ...]]:
    """Fit the score out-of-fold and return it with every row's OOF score.

    Args:
        rows: Labelled calibration fields from both variants.
        folds: Patient-grouped folds. Each row is scored by the model fitted on
            every other fold.
        seed: Fixed shuffle seed, so the fold partition replays.

    Returns:
        The fitted score and the out-of-fold probability of each row, aligned
        with ``rows``.

    Raises:
        ValueError: If there are too few patients for the requested folds, or a
            row carries a feature outside the fixed schema.
    """
    if not rows:
        raise ValueError("a calibrated score needs at least one labelled row")
    for row in rows:
        missing = set(FEATURES) - set(row.features)
        if missing:
            raise ValueError(f"row is missing features: {sorted(missing)}")
    assignment = fold_assignment(rows, folds=folds, seed=seed)
    models = tuple(
        _fit_fold(
            row for row, fold in zip(rows, assignment, strict=True) if fold != index
        )
        for index in range(folds)
    )
    oof_raw = [
        models[fold].log_odds(row.features)
        for row, fold in zip(rows, assignment, strict=True)
    ]
    labels = [row.correct for row in rows]
    platt = _fit_platt(oof_raw, labels)
    oof_scores = tuple(platt.probability(raw) for raw in oof_raw)
    artifact = CalibratedScoreArtifact(
        version=CALIBRATED_SCORE_VERSION,
        feature_version=FEATURE_VERSION,
        features=FEATURES,
        folds=folds,
        fold_seed=seed,
        rows=len(rows),
        patients=len({row.patient_id for row in rows}),
        wrong_rate=sum(1 for correct in labels if not correct) / len(labels),
        auc=_auc(oof_scores, labels),
        log_loss=_log_loss(oof_scores, labels),
        brier=_brier(oof_scores, labels),
    )
    return CalibratedScore(folds=models, platt=platt, artifact=artifact), oof_scores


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


__all__ = [
    "CALIBRATED_SCORE_VERSION",
    "DEFAULT_FOLDS",
    "DEFAULT_FOLD_SEED",
    "FEATURE_VERSION",
    "FEATURES",
    "CalibratedScore",
    "CalibratedScoreArtifact",
    "ScoreRow",
    "calibration_samples",
    "collect_score_rows",
    "fit_calibrated_from_run",
    "fit_calibrated_score",
    "fold_assignment",
    "observable_features",
]
