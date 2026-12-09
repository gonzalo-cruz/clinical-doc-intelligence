"""Fit a calibration artifact and evaluate it against a held-out split.

This module is the glue between the harness artifacts and the pure conformal
math: it reads a prediction run over the calibration split, derives the quality
threshold from the notes themselves, collects labelled scores per stratum and
fits the risk-controlled thresholds. The evaluated run is loaded independently,
so the caller can enforce that calibration and evaluation never share a split.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from pathlib import Path

from cdi.conformal.calibration import (
    CalibrationSample,
    MondrianCalibration,
    calibrate,
)
from cdi.conformal.degradation import evaluate_degradation_classes
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import (
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    collect_calibration_samples,
    collect_outcomes,
    evaluate_strata,
)
from cdi.conformal.policy import summarize_review_policy
from cdi.conformal.quality import QUALITY_PROXY_VERSION, quality_score
from cdi.conformal.report import ConformalReport
from cdi.conformal.scores import SCORE_VERSION, MondrianStratum
from cdi.eval.harness import (
    SplitGroundTruth,
    load_split_ground_truth,
    load_variant_predictions,
)
from cdi.eval.predictions import PredictionRun, Variant, load_prediction_run
from cdi.extract import DocumentExtraction


def load_run(
    split_dir: Path,
    run_dir: Path,
) -> tuple[
    SplitGroundTruth, PredictionRun, dict[Variant, dict[str, DocumentExtraction]]
]:
    """Load a split and every variant of the prediction run that targets it.

    Args:
        split_dir: Split directory written by ``uv run eval splits``.
        run_dir: Prediction-run directory.

    Returns:
        The ground truth, the run manifest and its predictions by variant.

    Raises:
        ConformalError: If the run targets another split.
    """
    ground_truth = load_split_ground_truth(split_dir)
    run = load_prediction_run(run_dir)
    if run.split is not ground_truth.manifest.split:
        raise ConformalError(
            f"run {run.run_id!r} targets split {run.split.value!r}, but "
            f"{split_dir} is the {ground_truth.manifest.split.value!r} split"
        )
    predictions = {
        variant: load_variant_predictions(run_dir, ground_truth, run, variant)
        for variant in run.variants
    }
    return ground_truth, run, predictions


def calibration_quality_threshold(
    ground_truth: SplitGroundTruth,
    variants: tuple[Variant, ...],
) -> float:
    """Return the median quality score of the calibration notes.

    The median splits the calibration note variants into two buckets of equal
    count, which keeps the four strata from being lopsided. The value is
    stored in the artifact; production buckets with it.

    Args:
        ground_truth: The calibration split.
        variants: Variants the calibration run scored.

    Returns:
        The cutoff in ``[0, 1]``.

    Raises:
        ConformalError: If there is no note to measure.
    """
    scores = [
        quality_score(ground_truth.texts[entry.document_id][variant], entry.language)
        for variant in variants
        for entry in ground_truth.manifest.documents
    ]
    if not scores:
        raise ConformalError("the calibration split holds no notes")
    return statistics.median(scores)


def collect_calibration_data(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
) -> tuple[float, dict[MondrianStratum, list[CalibrationSample]]]:
    """Return the quality cutoff and every labelled calibration sample.

    The online ACI loop refits its thresholds at a moving budget, so it needs
    the samples the initial calibration was fitted from rather than the fitted
    artifact alone. Both paths share this function, so a refit can never use a
    different population from the F3-01 calibration.

    Args:
        ground_truth: The calibration split.
        predictions: Its predictions by variant.

    Returns:
        The median quality cutoff and the samples keyed by stratum.
    """
    variants = tuple(variant for variant in Variant if variant in predictions)
    threshold = calibration_quality_threshold(ground_truth, variants)
    samples: dict[MondrianStratum, list[CalibrationSample]] = {}
    for variant in variants:
        for stratum, values in collect_calibration_samples(
            ground_truth, predictions[variant], variant, threshold
        ).items():
            samples.setdefault(stratum, []).extend(values)
    return threshold, samples


def calibration_and_samples(
    ground_truth: SplitGroundTruth,
    run: PredictionRun,
    predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
    *,
    alpha: float,
    non_critical_alpha: float | None = None,
) -> tuple[MondrianCalibration, dict[MondrianStratum, list[CalibrationSample]]]:
    """Fit the calibration and return the samples it was fitted from.

    Args:
        ground_truth: The calibration split.
        run: The calibration run's manifest.
        predictions: Its predictions by variant.
        alpha: Accepted-error budget in ``(0, 1)`` for critical strata.
        non_critical_alpha: Optional budget for non-critical strata. ``None``
            keeps the uniform budget, which is the default.

    Returns:
        The calibration artifact and its per-stratum samples.
    """
    threshold, samples = collect_calibration_data(ground_truth, predictions)
    calibration = calibrate(
        samples,
        alpha=alpha,
        non_critical_alpha=non_critical_alpha,
        quality_threshold=threshold,
        calibration_split=run.split.value,
        calibration_run=run.run_id,
        calibration_documents=ground_truth.manifest.document_count,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=SCORE_VERSION,
    )
    return calibration, samples


def fit_calibration(
    ground_truth: SplitGroundTruth,
    run: PredictionRun,
    predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
    *,
    alpha: float,
    non_critical_alpha: float | None = None,
) -> MondrianCalibration:
    """Fit the four Mondrian thresholds from a calibration run.

    Args:
        ground_truth: The calibration split.
        run: The calibration run's manifest.
        predictions: Its predictions by variant.
        alpha: Accepted-error budget in ``(0, 1)`` for critical strata.
        non_critical_alpha: Optional budget for non-critical strata. ``None``
            keeps the uniform budget, which is the default.

    Returns:
        The calibration artifact, including the quality threshold it used.
    """
    calibration, _ = calibration_and_samples(
        ground_truth,
        run,
        predictions,
        alpha=alpha,
        non_critical_alpha=non_critical_alpha,
    )
    return calibration


def evaluate_conformal(
    calibration: MondrianCalibration,
    ground_truth: SplitGroundTruth,
    run: PredictionRun,
    predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> ConformalReport:
    """Measure the calibration's coverage on a held-out split.

    Args:
        calibration: The fitted artifact.
        ground_truth: The evaluated split.
        run: The evaluated run's manifest.
        predictions: Its predictions by variant.
        resamples: Bootstrap resamples per stratum.
        confidence: Interval confidence.
        seed: Fixed bootstrap seed.

    Returns:
        The typed report.
    """
    outcomes = []
    for variant in (item for item in Variant if item in predictions):
        outcomes.extend(
            collect_outcomes(ground_truth, predictions[variant], variant, calibration)
        )
    strata = evaluate_strata(
        outcomes,
        calibration,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    verdicts = [row.meets_threshold for row in strata]
    degradation = evaluate_degradation_classes(
        ground_truth,
        predictions,
        calibration,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    return ConformalReport(
        alpha=calibration.alpha,
        target_coverage=calibration.target_coverage,
        quality_threshold=calibration.quality_threshold,
        quality_proxy=calibration.quality_proxy,
        score_version=calibration.score_version,
        calibration=calibration,
        confidence=confidence,
        evaluation_split=run.split.value,
        evaluation_run=run.run_id,
        documents=len({outcome.document_id for outcome in outcomes}),
        fields=len(outcomes),
        strata=strata,
        all_strata_meet_threshold=None if None in verdicts else all(verdicts),
        degradation=degradation,
        policy=summarize_review_policy(outcomes, calibration),
    )
