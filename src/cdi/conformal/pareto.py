"""Review-cost / critical-miss Pareto curve (F3-07).

``docs/08-evaluation-design.md`` §4 fixes the two axes: ``x`` is the share of
fields sent to review, ``y`` is the critical-field miss rate that survives the
review. A reviewer resolves an escalated field, so a wrong critical field is a
miss only when the policy auto-accepts it; review is modelled as perfect, which
is the same model B3 uses (D60).

Three policies are measured on the same held-out outcomes:

- **heuristic-v1 threshold** — one global cutoff on the label-free score. It
  needs no calibration and makes no coverage claim, so it is the naive
  reference.
- **Mondrian CRC** — the F3-01 risk-controlled thresholds, refitted on the
  calibration split at each swept ``alpha``. It is the deployed policy, and it
  is the only curve with a finite-sample coverage claim.
- **calibrated Mondrian CRC** — the F3-08 out-of-fold error probability with the
  same per-stratum risk control, refitted at each alpha from the out-of-fold
  calibration scores. It answers whether the hand-set score is the bottleneck.
- **decoupled calibrated Mondrian CRC** — the same calibrated score, but only
  the critical strata inherit the swept ``alpha``. The two non-critical strata
  stay on a fixed ``alpha_non_critical`` (0.10 by default), so tightening
  critical safety to the 2 % miss target does not over-cover non-critical
  fields and waste reviewer capacity.

The calibrated score is fitted on the calibration split alone; the evaluated
split never touches a weight or a threshold.

**The frontier is computed, not assumed.** A sweep point is dominated when
another point reaches no more review and a lower miss; only non-dominated
points are plotted. The sweep stays in the JSON (consecutive duplicate outcomes
collapsed) so the curve can be audited.

The curve is measured on the degraded variant by default. That is where the
critical miss lives; the clean variant sits near (0 %, 0 %) and would flatten
the axes. ``--variant clean`` still works for a sanity check.

The SVG is generated in pure Python so the committed figure has no plotting
dependency and replays byte for byte, like every other report in the project.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from html import escape
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.conformal.calibrated import (
    CALIBRATED_SCORE_VERSION,
    DEFAULT_FOLD_SEED,
    DEFAULT_FOLDS,
    CalibratedScoreArtifact,
    ScoreRow,
    collect_score_rows,
    fit_calibrated_from_run,
)
from cdi.conformal.calibration import (
    CalibrationSample,
    Decision,
    MondrianCalibration,
    calibrate,
    decision_for,
)
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import FieldOutcome, collect_outcomes
from cdi.conformal.fit import calibration_and_samples, load_run
from cdi.conformal.scores import MondrianStratum
from cdi.eval.harness import SplitGroundTruth, expected_fields
from cdi.eval.predictions import Variant
from cdi.eval.scoring import ExpectedField, FieldInstance
from cdi.extract import CriticalityStratum, Presence

JSON_REPORT = "pareto.json"
MARKDOWN_REPORT = "pareto.md"
FIGURE = "pareto.svg"

DEFAULT_VARIANT = Variant.DEGRADED
DEFAULT_TARGET = 0.02
DEFAULT_THRESHOLD_STEP = 0.01
DEFAULT_OPERATING_ALPHA = 0.1
# The decoupled curve holds the non-critical budget at the deployed alpha and
# tightens only the critical strata. The 0.10 budget is the coverage target the
# non-critical review policy is already evaluated at.
DEFAULT_NON_CRITICAL_ALPHA = 0.1
# The grid is tight near the 2 % target: one alpha step there moves review by
# several points, so a coarse grid would make the reported workload an artefact
# of where the grid happened to land.
DEFAULT_ALPHAS = (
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

_HEURISTIC_POLICY = "heuristic-v1"
_MONDRIAN_POLICY = "mondrian-crc"
_CALIBRATED_POLICY = "calibrated-mondrian-crc"
_DECOUPLED_POLICY = "decoupled-calibrated-mondrian-crc"

# The plot palette is deliberately sober: this figure is read next to a table,
# not instead of one.
_INK = "#23211d"
_MUTED = "#6b675f"
_GRID = "#e4dfd3"
_PANEL = "#fdfdfb"
_PAPER = "#fbfaf7"
_HEURISTIC_COLOR = "#b5532c"
_MONDRIAN_COLOR = "#1d4e6f"
_CALIBRATED_COLOR = "#4a7c59"
_DECOUPLED_COLOR = "#8a6d2f"

_FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


class CurvePoint(BaseModel):
    """One policy setting and the review it buys on the evaluated split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parameter: float
    fields: int = Field(ge=0)
    reviewed_fields: int = Field(ge=0)
    review_volume: float = Field(ge=0.0, le=1.0)
    critical_stated: int = Field(ge=0)
    critical_missed: int = Field(ge=0)
    critical_miss: float = Field(ge=0.0, le=1.0)
    frontier: bool = False

    @model_validator(mode="after")
    def _check_counts(self) -> CurvePoint:
        """Require the counts to fit their denominators."""
        if self.reviewed_fields > self.fields:
            raise ValueError("reviewed fields cannot exceed fields")
        if self.critical_missed > self.critical_stated:
            raise ValueError("missed critical fields cannot exceed stated ones")
        return self


class PolicyCurve(BaseModel):
    """One policy's sweep, its non-dominated points and its key readings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: str = Field(min_length=1)
    label: str = Field(min_length=1)
    parameter: str = Field(min_length=1)
    points: tuple[CurvePoint, ...] = Field(min_length=1)
    at_target: CurvePoint | None = Field(
        default=None,
        description=(
            "The least-review point whose critical miss meets the product "
            "target, on the swept grid."
        ),
    )
    operating: CurvePoint | None = Field(
        default=None,
        description=(
            "The point at the deployed alpha, when the sweep contains it. "
            "F3-06's B3 row is this point for Mondrian."
        ),
    )


class ParetoReport(BaseModel):
    """The two curves plus the split and calibration they were measured on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    documents: int = Field(ge=0)
    fields: int = Field(ge=0)
    evaluation_run: str = Field(min_length=1)
    calibration_split: str = Field(min_length=1)
    calibration_run: str = Field(min_length=1)
    calibration_fields: int = Field(ge=0)
    quality_threshold: float = Field(ge=0.0, le=1.0)
    quality_proxy: str = Field(min_length=1)
    score_version: str = Field(min_length=1)
    target_critical_miss: float = Field(ge=0.0, le=1.0)
    operating_alpha: float = Field(gt=0.0, lt=1.0)
    non_critical_alpha: float = Field(
        default=DEFAULT_NON_CRITICAL_ALPHA,
        gt=0.0,
        lt=1.0,
        description=(
            "Non-critical error budget the decoupled calibrated curve holds "
            "fixed while it sweeps the critical alpha."
        ),
    )
    curves: tuple[PolicyCurve, ...] = Field(min_length=1)
    calibrated: CalibratedScoreArtifact | None = Field(
        default=None,
        description=(
            "Out-of-fold provenance and quality of the calibrated score behind "
            "the calibrated Mondrian curve. None when only the heuristic score "
            "was swept."
        ),
    )

    def curve(self, policy: str) -> PolicyCurve:
        """Return one policy's curve by id.

        Raises:
            KeyError: If the report does not carry that policy.
        """
        for curve in self.curves:
            if curve.policy == policy:
                return curve
        raise KeyError(f"policy {policy!r} is not in the report")


def _rate(numerator: int, denominator: int) -> float:
    """Return the ratio, or zero for an empty denominator."""
    return numerator / denominator if denominator else 0.0


def _labels_by_instance(
    ground_truth: SplitGroundTruth,
    variant: Variant,
) -> dict[str, dict[FieldInstance, ExpectedField]]:
    """Index one variant's labels by document and field instance."""
    labels: dict[str, dict[FieldInstance, ExpectedField]] = {}
    for entry in ground_truth.manifest.documents:
        document_id = entry.document_id
        labels[document_id] = {
            label.instance: label
            for label in expected_fields(
                ground_truth.documents[document_id],
                ground_truth.labels[document_id][variant],
                language=entry.language,
            )
        }
    return labels


def measure_point(
    outcomes: Sequence[FieldOutcome],
    labels: Mapping[str, Mapping[FieldInstance, ExpectedField]],
    *,
    reviewed: Callable[[FieldOutcome], bool],
    parameter: float,
) -> CurvePoint:
    """Measure one policy setting on the evaluated outcomes.

    The critical denominator is **stated** critical labels, matching the
    harness's ``critical_stated``: an absent critical field is not a miss when
    the extractor also says absent. A fabricated claim at an absent instance
    is a false positive, not a critical miss.

    Args:
        outcomes: Every evaluable field of the variant, fabricated claims
            included.
        labels: The variant's labels, keyed by document and field instance.
        reviewed: Whether the policy escalates the outcome to a reviewer.
        parameter: The policy setting: threshold or alpha.

    Returns:
        The point's counts, rates and the parameter that produced it.
    """
    reviewed_fields = 0
    critical_stated = 0
    critical_missed = 0
    for outcome in outcomes:
        escalated = reviewed(outcome)
        if escalated:
            reviewed_fields += 1
        if outcome.instance is None:
            continue
        label = labels.get(outcome.document_id, {}).get(outcome.instance)
        if (
            label is None
            or label.presence is Presence.ABSENT
            or outcome.stratum.criticality is not CriticalityStratum.CRITICAL
        ):
            continue
        critical_stated += 1
        if not outcome.correct and not escalated:
            critical_missed += 1
    return CurvePoint(
        parameter=parameter,
        fields=len(outcomes),
        reviewed_fields=reviewed_fields,
        review_volume=_rate(reviewed_fields, len(outcomes)),
        critical_stated=critical_stated,
        critical_missed=critical_missed,
        critical_miss=_rate(critical_missed, critical_stated),
    )


def threshold_grid(step: float) -> tuple[float, ...]:
    """Return the heuristic thresholds from below zero to one.

    ``-step`` is the "review everything" setting: no score is at or below it,
    so every field escalates. ``1.0`` is the other endpoint and accepts every
    field, including the top of the score domain.

    Args:
        step: Spacing in ``(0, 1]``.

    Returns:
        The increasing thresholds, rounded so the sweep is byte-reproducible.

    Raises:
        ValueError: If ``step`` is outside ``(0, 1]``.
    """
    if not 0.0 < step <= 1.0:
        raise ValueError("threshold step must be within (0, 1]")
    thresholds = [-step]
    index = 0
    while True:
        value = round(index * step, 10)
        if value > 1.0:
            break
        thresholds.append(value)
        index += 1
    if thresholds[-1] < 1.0:
        thresholds.append(1.0)
    return tuple(thresholds)


def _dedupe(points: Sequence[CurvePoint]) -> tuple[CurvePoint, ...]:
    """Drop consecutive points that spend the same review on the same miss.

    The sweep is ordered by parameter, so duplicates are adjacent. Keeping the
    first one preserves the lowest threshold or tightest alpha that produced
    the outcome.
    """
    kept: list[CurvePoint] = []
    for point in points:
        if kept and (
            point.reviewed_fields == kept[-1].reviewed_fields
            and point.critical_missed == kept[-1].critical_missed
        ):
            continue
        kept.append(point)
    return tuple(kept)


def mark_frontier(points: Sequence[CurvePoint]) -> tuple[CurvePoint, ...]:
    """Mark the non-dominated points of one sweep.

    Review volume is the cost and critical miss the harm, so a point is
    dominated when another point needs no more review and misses less. Points
    with equal miss and more review are dominated too: they add cost without
    buying anything.
    """
    order = sorted(
        range(len(points)),
        key=lambda index: (
            points[index].review_volume,
            points[index].critical_miss,
        ),
    )
    best_miss = math.inf
    frontier: set[int] = set()
    for index in order:
        if points[index].critical_miss < best_miss:
            best_miss = points[index].critical_miss
            frontier.add(index)
    return tuple(
        point.model_copy(update={"frontier": index in frontier})
        for index, point in enumerate(points)
    )


def _at_target(points: Sequence[CurvePoint], target: float) -> CurvePoint | None:
    """Return the least-review point meeting the critical-miss target."""
    eligible = [point for point in points if point.critical_miss <= target]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda point: (
            point.review_volume,
            point.critical_miss,
            point.parameter,
        ),
    )


def heuristic_curve(
    outcomes: Sequence[FieldOutcome],
    labels: Mapping[str, Mapping[FieldInstance, ExpectedField]],
    *,
    step: float = DEFAULT_THRESHOLD_STEP,
    target: float = DEFAULT_TARGET,
    policy: str = _HEURISTIC_POLICY,
    label: str = "heuristic-v1 threshold",
    parameter: str = "score threshold",
) -> PolicyCurve:
    """Sweep one global score threshold.

    The decision is the same inclusive comparison the calibrated policy uses:
    ``score <= threshold`` auto-accepts. A single cutoff makes no per-stratum
    or coverage claim; it is the reference the deployed policy must beat. The
    overrides let the calibrated global-threshold row reuse the same sweep
    arithmetic on a different score.
    """
    points = _dedupe(
        [
            measure_point(
                outcomes,
                labels,
                reviewed=lambda outcome, threshold=threshold: outcome.score > threshold,
                parameter=threshold,
            )
            for threshold in threshold_grid(step)
        ]
    )
    marked = mark_frontier(points)
    return PolicyCurve(
        policy=policy,
        label=label,
        parameter=parameter,
        points=marked,
        at_target=_at_target(marked, target),
    )


def mondrian_curve(
    outcomes: Sequence[FieldOutcome],
    labels: Mapping[str, Mapping[FieldInstance, ExpectedField]],
    samples: Mapping[MondrianStratum, Sequence[CalibrationSample]],
    base: MondrianCalibration,
    *,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    target: float = DEFAULT_TARGET,
    operating_alpha: float = DEFAULT_OPERATING_ALPHA,
    non_critical_alpha: float | None = None,
    policy: str = _MONDRIAN_POLICY,
    label: str = "Mondrian CRC (alpha sweep)",
    score_version: str | None = None,
) -> PolicyCurve:
    """Refit the Mondrian thresholds at each alpha and measure the sweep.

    Calibration happens on the calibration split only; the evaluated outcomes
    never touch a threshold. ``base`` supplies the quality cutoff and the
    provenance strings the refits share. ``non_critical_alpha`` holds the two
    non-critical strata at a fixed budget while the swept ``alpha`` tightens
    only the critical strata; ``None`` keeps every stratum on ``alpha``. The
    ``policy``, ``label`` and ``score_version`` overrides let the calibrated
    lines reuse the same arithmetic without pretending to be the heuristic
    policy.
    """
    points: list[CurvePoint] = []
    for alpha in alphas:
        calibration = calibrate(
            samples,
            alpha=alpha,
            non_critical_alpha=non_critical_alpha,
            quality_threshold=base.quality_threshold,
            calibration_split=base.calibration_split,
            calibration_run=base.calibration_run,
            calibration_documents=base.calibration_documents,
            quality_proxy=base.quality_proxy,
            score_version=score_version or base.score_version,
        )
        points.append(
            measure_point(
                outcomes,
                labels,
                reviewed=lambda outcome, fitted=calibration: (
                    decision_for(fitted, outcome.stratum, outcome.score)
                    is Decision.REVIEW
                ),
                parameter=alpha,
            )
        )
    # Read the operating point from the raw sweep: it is a named reference
    # (F3-06's B3 row), so a consecutive duplicate must not make it disappear.
    operating = next(
        (point for point in points if point.parameter == operating_alpha),
        None,
    )
    marked = mark_frontier(_dedupe(points))
    return PolicyCurve(
        policy=policy,
        label=label,
        parameter="alpha",
        points=marked,
        at_target=_at_target(marked, target),
        operating=operating,
    )


def _calibrated_outcomes(
    rows: Sequence[ScoreRow], scores: Sequence[float]
) -> list[FieldOutcome]:
    """Return the calibrated-score evaluation outcomes from scored rows."""
    return [
        FieldOutcome(
            document_id=row.document_id,
            stratum=row.stratum,
            score=score,
            correct=row.correct,
            instance=row.instance,
            variant=row.variant,
        )
        for row, score in zip(rows, scores, strict=True)
    ]


def build_pareto(
    split_dir: Path,
    predictions: Path,
    calibration_split_dir: Path,
    calibration_predictions: Path,
    *,
    variant: Variant = DEFAULT_VARIANT,
    target: float = DEFAULT_TARGET,
    threshold_step: float = DEFAULT_THRESHOLD_STEP,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    operating_alpha: float = DEFAULT_OPERATING_ALPHA,
    non_critical_alpha: float = DEFAULT_NON_CRITICAL_ALPHA,
    folds: int = DEFAULT_FOLDS,
    fold_seed: int = DEFAULT_FOLD_SEED,
) -> ParetoReport:
    """Measure the review-cost / critical-miss curves on one split.

    Args:
        split_dir: Split to measure on.
        predictions: Prediction run for that split.
        calibration_split_dir: Split whose labels fit the Mondrian thresholds.
        calibration_predictions: Prediction run for the calibration split.
        variant: Clean or degraded labels and text.
        target: Critical-miss target in ``[0, 1]``.
        threshold_step: Heuristic sweep spacing.
        alphas: Mondrian error-budget grid in ``(0, 1)``.
        operating_alpha: Alpha whose point is reported as the operating point.
        non_critical_alpha: Fixed non-critical budget of the decoupled
            calibrated curve in ``(0, 1)``.
        folds: Patient-grouped folds of the calibrated score.
        fold_seed: Fixed fold-assignment seed.

    Returns:
        The typed report with one curve per policy.

    Raises:
        ConformalError: If calibration and evaluation use the same split.
        ValueError: If a sweep parameter is outside its domain.
    """
    if not 0.0 <= target <= 1.0:
        raise ValueError("target must be within [0, 1]")
    if not 0.0 < operating_alpha < 1.0:
        raise ValueError("operating alpha must be within (0, 1)")
    if not 0.0 < non_critical_alpha < 1.0:
        raise ValueError("non-critical alpha must be within (0, 1)")
    if not alphas:
        raise ValueError("at least one alpha is required")
    if any(not 0.0 < alpha < 1.0 for alpha in alphas):
        raise ValueError("every alpha must be within (0, 1)")

    ground_truth, run, run_predictions = load_run(split_dir, predictions)
    calibration_ground_truth, calibration_run, calibration_predictions_data = load_run(
        calibration_split_dir, calibration_predictions
    )
    if calibration_ground_truth.manifest.split is ground_truth.manifest.split:
        raise ConformalError(
            "calibration and evaluation must use different splits; reusing one "
            "puts dev labels in the thresholds"
        )

    if variant not in run_predictions:
        available = ", ".join(
            item.value for item in sorted(run_predictions, key=lambda v: v.value)
        )
        raise ConformalError(
            f"run {run.run_id!r} has no {variant.value!r} predictions; "
            f"it carries {available}"
        )

    base, samples = calibration_and_samples(
        calibration_ground_truth,
        calibration_run,
        calibration_predictions_data,
        alpha=operating_alpha,
        non_critical_alpha=non_critical_alpha,
    )
    variant_predictions = run_predictions[variant]
    outcomes = collect_outcomes(ground_truth, variant_predictions, variant, base)
    labels = _labels_by_instance(ground_truth, variant)
    heuristic = heuristic_curve(outcomes, labels, step=threshold_step, target=target)
    mondrian = mondrian_curve(
        outcomes,
        labels,
        samples,
        base,
        alphas=alphas,
        target=target,
        operating_alpha=operating_alpha,
    )
    calibrated_score, calibrated_samples = fit_calibrated_from_run(
        calibration_ground_truth,
        calibration_predictions_data,
        quality_threshold=base.quality_threshold,
        folds=folds,
        fold_seed=fold_seed,
    )
    calibrated_rows = collect_score_rows(
        ground_truth, variant_predictions, variant, base.quality_threshold
    )
    calibrated_outcomes = _calibrated_outcomes(
        calibrated_rows, calibrated_score.score(calibrated_rows)
    )
    calibrated = mondrian_curve(
        calibrated_outcomes,
        labels,
        calibrated_samples,
        base,
        alphas=alphas,
        target=target,
        operating_alpha=operating_alpha,
        policy=_CALIBRATED_POLICY,
        label="calibrated Mondrian CRC",
        score_version=CALIBRATED_SCORE_VERSION,
    )
    decoupled = mondrian_curve(
        calibrated_outcomes,
        labels,
        calibrated_samples,
        base,
        alphas=alphas,
        target=target,
        operating_alpha=operating_alpha,
        non_critical_alpha=non_critical_alpha,
        policy=_DECOUPLED_POLICY,
        label="calibrated Mondrian CRC (decoupled)",
        score_version=CALIBRATED_SCORE_VERSION,
    )
    if heuristic.points[0].critical_stated == 0:
        raise ConformalError(
            f"the {variant.value} variant states no critical field; the "
            "critical-miss axis would be a vacuous zero"
        )
    return ParetoReport(
        split=ground_truth.manifest.split.value,
        variant=variant.value,
        documents=ground_truth.manifest.document_count,
        fields=len(outcomes),
        evaluation_run=run.run_id,
        calibration_split=base.calibration_split,
        calibration_run=base.calibration_run,
        calibration_fields=base.calibration_fields,
        quality_threshold=base.quality_threshold,
        quality_proxy=base.quality_proxy,
        score_version=base.score_version,
        target_critical_miss=target,
        operating_alpha=operating_alpha,
        non_critical_alpha=non_critical_alpha,
        curves=(heuristic, mondrian, calibrated, decoupled),
        calibrated=calibrated_score.artifact,
    )


def render_markdown(report: ParetoReport) -> str:
    """Render the curve as the Markdown block the docs quote."""
    lines = [
        f"# Review-cost / critical-miss Pareto curve — {report.split}",
        "",
        f"- Evaluated run: `{report.evaluation_run}` ({report.variant} variant)",
        f"- Calibration: `{report.calibration_run}` on"
        f" `{report.calibration_split}`"
        f" ({report.calibration_fields:,} fields)",
        f"- Documents: {report.documents}; evaluable fields: {report.fields:,}",
        f"- Target: {report.target_critical_miss * 100:.1f} % critical miss",
        "- Review is modelled as perfect: an escalated critical error is resolved.",
        "",
        "## At the target",
        "",
        "| Policy | Parameter | Review volume | Critical miss | Missed / stated |",
        "|---|---:|---:|---:|---:|",
    ]
    for curve in report.curves:
        point = curve.at_target
        if point is None:
            lines.append(
                f"| {curve.label} | — | not reached on the swept grid | — | — |"
            )
            continue
        lines.append(
            f"| {curve.label} | {point.parameter:.4g} | "
            f"{point.review_volume * 100:.1f} % "
            f"({point.reviewed_fields:,} / {point.fields:,}) | "
            f"{point.critical_miss * 100:.2f} % | "
            f"{point.critical_missed:,} / {point.critical_stated:,} |"
        )
    lines.append("")

    operating = report.curve(_MONDRIAN_POLICY).operating
    if operating is not None:
        lines.extend(
            [
                f"## Operating point (alpha {report.operating_alpha:.2f})",
                "",
                f"{operating.review_volume * 100:.1f} % of fields reviewed"
                f" ({operating.reviewed_fields:,} / {operating.fields:,});"
                f" critical miss {operating.critical_miss * 100:.2f} %"
                f" ({operating.critical_missed:,}"
                f" / {operating.critical_stated:,}).",
                "",
            ]
        )
    calibrated_operating = report.curve(_CALIBRATED_POLICY).operating
    if calibrated_operating is not None:
        lines.extend(
            [
                f"The calibrated Mondrian policy at alpha"
                f" {report.operating_alpha:.2f} reviews"
                f" {calibrated_operating.review_volume * 100:.1f} %"
                f" ({calibrated_operating.reviewed_fields:,}"
                f" / {calibrated_operating.fields:,}) at"
                f" {calibrated_operating.critical_miss * 100:.2f} % critical miss"
                f" ({calibrated_operating.critical_missed:,}"
                f" / {calibrated_operating.critical_stated:,}).",
                "",
            ]
        )

    lines.extend(
        [
            "## Mondrian CRC sweep",
            "",
            "Every alpha is refitted on the calibration split; the evaluated"
            " split never touches a threshold. The Frontier column marks a"
            " non-dominated point.",
            "",
            "| Alpha | Fields reviewed | Review | Critical miss | Frontier |",
            "|---:|---:|---:|---:|:---:|",
        ]
    )
    for point in report.curve(_MONDRIAN_POLICY).points:
        lines.append(
            f"| {point.parameter:.4g} | {point.reviewed_fields:,} | "
            f"{point.review_volume * 100:.1f} % | "
            f"{point.critical_miss * 100:.2f} % |"
            f" {'yes' if point.frontier else ''} |"
        )
    lines.extend(
        [
            "",
            "## Calibrated Mondrian CRC sweep",
            "",
            "The same risk control on the out-of-fold calibrated score. Every"
            " alpha refits from the out-of-fold calibration scores; the"
            " evaluated split never touches a weight or a threshold.",
            "",
            "| Alpha | Fields reviewed | Review | Critical miss | Frontier |",
            "|---:|---:|---:|---:|:---:|",
        ]
    )
    for point in report.curve(_CALIBRATED_POLICY).points:
        lines.append(
            f"| {point.parameter:.4g} | {point.reviewed_fields:,} | "
            f"{point.review_volume * 100:.1f} % | "
            f"{point.critical_miss * 100:.2f} % |"
            f" {'yes' if point.frontier else ''} |"
        )
    lines.extend(
        [
            "",
            "## Decoupled calibrated Mondrian CRC sweep",
            "",
            "The same calibrated score, but only the critical strata are"
            f" tightened: `alpha_non_critical` is fixed at"
            f" {report.non_critical_alpha:.2f} while `alpha_critical` sweeps."
            " Non-critical fields keep their"
            f" {(1.0 - report.non_critical_alpha) * 100:.0f} % coverage budget"
            " instead of inheriting the critical one, so the left tail of the"
            " curve is not paid for with review capacity the critical target"
            " does not need.",
            "",
            "| Alpha critical | Fields reviewed | Review | Critical miss | Frontier |",
            "|---:|---:|---:|---:|:---:|",
        ]
    )
    for point in report.curve(_DECOUPLED_POLICY).points:
        lines.append(
            f"| {point.parameter:.4g} | {point.reviewed_fields:,} | "
            f"{point.review_volume * 100:.1f} % | "
            f"{point.critical_miss * 100:.2f} % |"
            f" {'yes' if point.frontier else ''} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Heuristic-v1 threshold sweep (selected)",
            "",
            "A single global cutoff, no calibration and no coverage claim."
            " Thresholds are shown at 0.05 steps plus the target point; the"
            " JSON carries the full grid.",
            "",
            "| Threshold | Fields reviewed | Review | Critical miss | Frontier |",
            "|---:|---:|---:|---:|:---:|",
        ]
    )
    selected = _selected_heuristic(report.curve(_HEURISTIC_POLICY))
    for point in selected:
        lines.append(
            f"| {point.parameter:.2f} | {point.reviewed_fields:,} | "
            f"{point.review_volume * 100:.1f} % | "
            f"{point.critical_miss * 100:.2f} % |"
            f" {'yes' if point.frontier else ''} |"
        )

    lines.extend(
        [
            "",
            "## Method notes",
            "",
            "- `x` is reviewed fields over evaluable fields. An escalated field"
            " is one a reviewer opens; the policy's workload is its complement.",
            "- `y` is stated critical fields still wrong after review over stated"
            " critical fields. An absent critical label is not a miss, and a"
            " fabricated claim is a false positive, not a critical miss."
            " An escalated wrong field is resolved because review is perfect.",
            "- The endpoint at zero review is the raw extraction; the endpoint at"
            " full review is a zero miss by construction. The curve between them"
            " is the measured trade.",
            "- The heuristic is one score cutoff applied to every stratum. The"
            " Mondrian curve is the F3-01 risk-controlled policy refitted at each"
            " alpha, so it keeps the per-stratum coverage claim; the heuristic"
            " does not.",
            "- The calibrated curve replaces the hand-set score with an"
            " out-of-fold, patient-grouped logistic probability fitted on the"
            " calibration split only. Its Mondrian thresholds are refitted from"
            " the out-of-fold scores, never from the evaluated split.",
            "- The decoupled curve keeps that calibrated score and fits two"
            " budgets: `alpha_critical` on the critical strata and a fixed"
            f" `alpha_non_critical` = {report.non_critical_alpha:.2f}. A uniform"
            " alpha over-covers non-critical fields, which spends reviewer"
            " capacity the critical target never asked for.",
            "- The non-dominated frontier is plotted, not every sweep point;"
            " the JSON carries the full sweep (duplicate outcomes collapsed)"
            " and the `frontier` flag.",
            "- This is a single-split measurement, not a held-out gate. It does"
            " not replace Gate 3 and does not establish the product target on"
            " unseen documents.",
        ]
    )
    return "\n".join(lines) + "\n"


def _selected_heuristic(curve: PolicyCurve) -> list[CurvePoint]:
    """Return the heuristic points the markdown table shows."""
    chosen = [curve.points[0], curve.points[-1]]
    for point in curve.points[1:-1]:
        if not point.frontier:
            continue
        if abs(point.parameter * 20 - round(point.parameter * 20)) < 1e-9:
            chosen.append(point)
    target = curve.at_target
    if target is not None and all(
        point.parameter != target.parameter for point in chosen
    ):
        chosen.append(target)
    return sorted(chosen, key=lambda point: point.parameter)


def _percent(value: float) -> str:
    """Render a rate as one-decimal percent."""
    return f"{value * 100:.1f}%"


def _curve_path(
    curve: PolicyCurve,
    *,
    x_of: Callable[[float], float],
    y_of: Callable[[float], float],
) -> str:
    """Return the SVG path of one curve's non-dominated points."""
    points = sorted(
        (point for point in curve.points if point.frontier),
        key=lambda point: (point.review_volume, point.critical_miss),
    )
    commands: list[str] = []
    for index, point in enumerate(points):
        command = "M" if index == 0 else "L"
        commands.append(
            f"{command}{x_of(point.review_volume):.1f},{y_of(point.critical_miss):.1f}"
        )
    return " ".join(commands)


def render_svg(report: ParetoReport) -> str:
    """Render the README figure as a dependency-free SVG.

    The y axis is scaled to the data, not to a fixed 100 %, so the region where
    the curves actually separate is readable. Every coordinate is rounded to
    one decimal, which keeps the committed figure stable across runs.
    """
    width, height = 980, 650
    left, top, right, bottom = 84.0, 120.0, 756.0, 512.0

    max_miss = max(
        (point.critical_miss for curve in report.curves for point in curve.points),
        default=0.0,
    )
    y_max = max(10.0, math.ceil(max_miss * 100 / 10) * 10.0)

    def x_of(volume: float) -> float:
        return left + volume * (right - left)

    def y_of(miss: float) -> float:
        return bottom - (miss * 100.0 / y_max) * (bottom - top)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}"'
        f' height="{height}" viewBox="0 0 {width} {height}"'
        f' role="img" aria-labelledby="pareto-title pareto-desc">',
        '<title id="pareto-title">Review volume versus critical-field miss</title>',
        '<desc id="pareto-desc">Critical-field miss rate that survives'
        " review, against the share of fields sent to review, for the"
        " heuristic score, the Mondrian risk-controlled policy, the"
        " out-of-fold calibrated score with Mondrian thresholds, and the"
        " same calibrated score with a decoupled non-critical budget.</desc>",
        f'<rect width="{width}" height="{height}" fill="{_PAPER}"/>',
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{right - left:.1f}"'
        f' height="{bottom - top:.1f}" fill="{_PANEL}"/>',
        f'<text x="48" y="50" font-family="{_FONT}" font-size="21"'
        f' font-weight="600" fill="{_INK}">Catching critical-field errors:'
        " what review costs</text>",
        f'<text x="48" y="76" font-family="{_FONT}" font-size="12.5"'
        f' fill="{_MUTED}">{escape(report.split)} split ·'
        f" {escape(report.variant)} notes ·"
        f" {escape(report.evaluation_run)} ·"
        f" {report.documents} documents · {report.fields:,} fields</text>",
    ]

    for tick in range(0, int(y_max) + 1, 5):
        y = y_of(tick / 100.0)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right:.1f}"'
            f' y2="{y:.1f}" stroke="{_GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10:.1f}" y="{y + 3.5:.1f}" text-anchor="end"'
            f' font-family="{_FONT}" font-size="11" fill="{_MUTED}">'
            f"{tick}%</text>"
        )
    for tick in range(0, 101, 10):
        x = x_of(tick / 100.0)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}"'
            f' y2="{bottom:.1f}" stroke="{_GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{bottom + 20:.1f}" text-anchor="middle"'
            f' font-family="{_FONT}" font-size="11" fill="{_MUTED}">'
            f"{tick}%</text>"
        )

    parts.extend(
        [
            f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}"'
            f' y2="{bottom:.1f}" stroke="{_INK}" stroke-width="1.2"/>',
            f'<line x1="{left:.1f}" y1="{top:.1f}" x2="{left:.1f}"'
            f' y2="{bottom:.1f}" stroke="{_INK}" stroke-width="1.2"/>',
            f'<text x="{(left + right) / 2:.1f}" y="{bottom + 44:.1f}"'
            f' text-anchor="middle" font-family="{_FONT}" font-size="12"'
            f' fill="{_INK}">Fields sent to review</text>',
            f'<text x="28" y="{(top + bottom) / 2:.1f}" text-anchor="middle"'
            f' font-family="{_FONT}" font-size="12" fill="{_INK}"'
            f' transform="rotate(-90 28 {(top + bottom) / 2:.1f})">'
            "Critical-field miss after review</text>",
        ]
    )

    target_y = y_of(report.target_critical_miss)
    parts.extend(
        [
            f'<line x1="{left:.1f}" y1="{target_y:.1f}" x2="{right:.1f}"'
            f' y2="{target_y:.1f}" stroke="{_MUTED}" stroke-width="1.2"'
            ' stroke-dasharray="6 4"/>',
            f'<text x="{left + 8:.1f}" y="{target_y - 7:.1f}"'
            f' font-family="{_FONT}" font-size="10.5" fill="{_MUTED}">'
            f"{report.target_critical_miss * 100:.0f}% critical-miss"
            " target</text>",
        ]
    )

    colors = {
        _HEURISTIC_POLICY: _HEURISTIC_COLOR,
        _MONDRIAN_POLICY: _MONDRIAN_COLOR,
        _CALIBRATED_POLICY: _CALIBRATED_COLOR,
        _DECOUPLED_POLICY: _DECOUPLED_COLOR,
    }
    dashes = {
        _HEURISTIC_POLICY: "7 4",
        _MONDRIAN_POLICY: "",
        _CALIBRATED_POLICY: "",
        _DECOUPLED_POLICY: "",
    }
    for curve in report.curves:
        color = colors.get(curve.policy, _MUTED)
        path = _curve_path(curve, x_of=x_of, y_of=y_of)
        parts.append(
            f'<path d="{path}" fill="none" stroke="{color}"'
            f' stroke-width="2.2" stroke-linecap="round"'
            f' stroke-linejoin="round"'
            f' stroke-dasharray="{dashes.get(curve.policy, "")}"/>'
        )
        for point in curve.points:
            if not point.frontier:
                continue
            parts.append(
                f'<circle cx="{x_of(point.review_volume):.1f}"'
                f' cy="{y_of(point.critical_miss):.1f}" r="2.4"'
                f' fill="{color}"/>'
            )

    for curve in report.curves:
        point = curve.at_target
        if point is None:
            continue
        color = colors.get(curve.policy, _MUTED)
        parts.append(
            f'<circle cx="{x_of(point.review_volume):.1f}"'
            f' cy="{y_of(point.critical_miss):.1f}" r="4.6" fill="{_PANEL}"'
            f' stroke="{color}" stroke-width="2"/>'
        )

    operating = next(
        (
            curve.operating
            for curve in report.curves
            if curve.policy == _MONDRIAN_POLICY
        ),
        None,
    )
    if operating is not None:
        x = x_of(operating.review_volume)
        y = y_of(operating.critical_miss)
        parts.extend(
            [
                f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x + 34:.1f}"'
                f' y2="{y - 30:.1f}" stroke="{_MUTED}" stroke-width="1"/>',
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{_PAPER}"'
                f' stroke="{_MONDRIAN_COLOR}" stroke-width="2.2"/>',
                f'<text x="{x + 38:.1f}" y="{y - 32:.1f}"'
                f' font-family="{_FONT}" font-size="11" fill="{_INK}">'
                f"alpha {operating.parameter:.2f}:"
                f" {_percent(operating.review_volume)} review,"
                f" {_percent(operating.critical_miss)} miss</text>",
            ]
        )

    legend_x = 780.0
    legend_top = 148
    legend_step = 28
    legend_entries = (
        (_MONDRIAN_COLOR, "", "Mondrian CRC"),
        (_CALIBRATED_COLOR, "", "calibrated Mondrian"),
        (_DECOUPLED_COLOR, "", "decoupled calibrated"),
        (_HEURISTIC_COLOR, "7 4", "heuristic-v1"),
        (_MUTED, "6 4", "target"),
    )
    for index, (color, dash, text) in enumerate(legend_entries):
        y = legend_top + legend_step * index
        parts.append(
            f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 30}" y2="{y}"'
            f' stroke="{color}" stroke-width="2.4" stroke-dasharray="{dash}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 40}" y="{y + 4}" font-family="{_FONT}"'
            f' font-size="12" fill="{_INK}">{escape(text)}</text>'
        )
    heading_y = legend_top + legend_step * len(legend_entries) + 12
    parts.append(
        f'<text x="{legend_x}" y="{heading_y}" font-family="{_FONT}"'
        f' font-size="10.5" fill="{_MUTED}" letter-spacing="1.2">'
        "AT OR BELOW TARGET</text>"
    )
    for index, curve in enumerate(report.curves):
        point = curve.at_target
        if point is None:
            text = "not reached"
        else:
            text = f"{_percent(point.review_volume)} review"
        parts.append(
            f'<text x="{legend_x}" y="{heading_y + 24 + 40 * index}"'
            f' font-family="{_FONT}" font-size="12.5" fill="{_INK}">'
            f"{escape(text)}</text>"
        )
        parts.append(
            f'<text x="{legend_x}" y="{heading_y + 40 + 40 * index}"'
            f' font-family="{_FONT}" font-size="10.5" fill="{_MUTED}">'
            f"{escape(curve.label)}</text>"
        )

    parts.extend(
        [
            f'<text x="48" y="596" font-family="{_FONT}" font-size="10.5"'
            f' fill="{_MUTED}">x: fields reviewed over evaluable fields. y:'
            " stated critical fields still wrong after review; an escalated"
            " wrong field is resolved.</text>",
            f'<text x="48" y="612" font-family="{_FONT}" font-size="10.5"'
            f' fill="{_MUTED}">Mondrian refits the F3-01 per-stratum thresholds'
            " at each alpha and keeps the coverage claim. The heuristic is one"
            " global cutoff and makes none. The calibrated line scores the"
            " same fields with an out-of-fold label-fitted score.</text>",
            f'<text x="48" y="628" font-family="{_FONT}" font-size="10.5"'
            f' fill="{_MUTED}">Full sweep and method:'
            f" data/reports/pareto-{escape(report.evaluation_run)}"
            f"-{escape(report.variant)}/pareto.json.</text>",
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def write_pareto_report(
    report: ParetoReport,
    out_dir: Path,
    *,
    figure: Path | None = None,
) -> tuple[Path, Path, Path | None]:
    """Write the JSON, Markdown and optional SVG figure.

    Args:
        report: The typed report.
        out_dir: Destination directory, created when missing.
        figure: Optional SVG path. The committed README figure is written
            here; the report directory is gitignored.

    Returns:
        The JSON, Markdown and figure paths (``None`` when no figure is asked
        for).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_REPORT
    markdown_path = out_dir / MARKDOWN_REPORT
    payload = report.model_dump(mode="json")
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    figure_path: Path | None = None
    if figure is not None:
        figure.parent.mkdir(parents=True, exist_ok=True)
        figure.write_text(render_svg(report), encoding="utf-8")
        figure_path = figure
    return json_path, markdown_path, figure_path


__all__ = [
    "DEFAULT_ALPHAS",
    "DEFAULT_NON_CRITICAL_ALPHA",
    "DEFAULT_OPERATING_ALPHA",
    "DEFAULT_TARGET",
    "DEFAULT_THRESHOLD_STEP",
    "DEFAULT_VARIANT",
    "FIGURE",
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "CurvePoint",
    "ParetoReport",
    "PolicyCurve",
    "build_pareto",
    "heuristic_curve",
    "mark_frontier",
    "measure_point",
    "mondrian_curve",
    "render_markdown",
    "render_svg",
    "threshold_grid",
    "write_pareto_report",
]
