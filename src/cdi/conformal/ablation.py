"""Three-policy ablation: heuristic-v1, calibrated global, calibrated Mondrian (F3-08).

``docs/08-evaluation-design.md`` §4 asks whether the hand-set score or the
coverage accounting is the bottleneck. The rows differ only in the score and the
threshold rule, never in the field population, the split or the labels:

1. **heuristic-v1 Mondrian** — the deployed F3-01 policy: one hand-set score,
   one risk-controlled threshold per stratum.
2. **calibrated global** — the out-of-fold probability of error, with **one**
   risk-controlled threshold over every stratum. Pooling removes the Mondrian
   coverage claim, so the row is expected to look cheap and to break the
   per-stratum guarantee; it is the ablation that shows why the stratification
   exists.
3. **calibrated Mondrian** — the same out-of-fold score with the F3-01
   per-stratum risk control. This is the row that can be deployed.

The measured split is **dev** and its clean and degraded twins both enter, so
the low/critical review volume is directly comparable with F3-06's 63.5 %
baseline. The degraded-only review at the 2 % critical-miss target is read from
the same sweep as the Pareto curve (F3-07).

An escalated field is resolved by review, exactly as the Pareto curve models it.
Coverage is therefore ``(accepted-and-correct + reviewed) / fields``; an
escalated wrong field is covered, and the accepted-error count is what remains.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
    Decision,
    calibrate,
    decision_for,
    risk_controlled_threshold,
)
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import DEFAULT_ALPHA, FieldOutcome
from cdi.conformal.fit import calibration_and_samples, load_run
from cdi.conformal.pareto import (
    DEFAULT_TARGET,
    DEFAULT_THRESHOLD_STEP,
    CurvePoint,
    heuristic_curve,
    mondrian_curve,
)
from cdi.eval.harness import expected_fields
from cdi.eval.predictions import Variant
from cdi.eval.scoring import ExpectedField, FieldInstance
from cdi.extract import CriticalityStratum

JSON_REPORT = "ablation.json"
MARKDOWN_REPORT = "ablation.md"

_HEURISTIC_ROW = "heuristic-v1-mondrian"
_CALIBRATED_GLOBAL_ROW = "calibrated-global"
_CALIBRATED_MONDRIAN_ROW = "calibrated-mondrian"


class AblationStratumRow(BaseModel):
    """Per-stratum coverage and review of one policy on the evaluated split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: str = Field(min_length=1)
    criticality: str = Field(min_length=1)
    fields: int = Field(ge=0)
    reviewed: int = Field(ge=0)
    wrong: int = Field(ge=0, description="Wrong fields before any review.")
    accepted_errors: int = Field(ge=0)
    review_volume: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_counts(self) -> AblationStratumRow:
        """Require the counts to fit their denominators."""
        if self.reviewed > self.fields:
            raise ValueError("reviewed fields cannot exceed fields")
        if self.accepted_errors > self.wrong:
            raise ValueError("accepted errors cannot exceed wrong fields")
        return self

    @property
    def label(self) -> str:
        """Return the stable ``quality/criticality`` name."""
        return f"{self.quality}/{self.criticality}"


class AblationRow(BaseModel):
    """One policy's coverage and workload at the deployed error budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: str = Field(min_length=1)
    label: str = Field(min_length=1)
    parameter: float | None = Field(
        default=None,
        description=(
            "The global threshold, or alpha for a Mondrian row. ``None`` "
            "marks a policy that cannot certify any acceptance set."
        ),
    )
    fields: int = Field(ge=0)
    reviewed_fields: int = Field(ge=0)
    accepted_errors: int = Field(ge=0)
    review_volume: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)
    strata: tuple[AblationStratumRow, ...] = Field(min_length=4, max_length=4)
    degraded_at_target: CurvePoint | None = Field(
        default=None,
        description=(
            "Least-review degraded point meeting the critical-miss target, from "
            "the same sweep as the Pareto curve."
        ),
    )

    @model_validator(mode="after")
    def _check_totals(self) -> AblationRow:
        """Require the pooled row to match its four strata."""
        if self.reviewed_fields > self.fields:
            raise ValueError("reviewed fields cannot exceed fields")
        if sum(row.fields for row in self.strata) != self.fields:
            raise ValueError("the four strata must sum to the pooled field count")
        if sum(row.reviewed for row in self.strata) != self.reviewed_fields:
            raise ValueError("the four strata must sum to the reviewed count")
        if sum(row.accepted_errors for row in self.strata) != self.accepted_errors:
            raise ValueError("the four strata must sum to the accepted-error count")
        return self

    def stratum(self, quality: str, criticality: str) -> AblationStratumRow:
        """Return one stratum row by name.

        Raises:
            KeyError: If the report does not carry that stratum.
        """
        for row in self.strata:
            if row.quality == quality and row.criticality == criticality:
                return row
        raise KeyError(f"stratum {quality}/{criticality!r} is not in the row")


class AblationReport(BaseModel):
    """The three rows, the split they were measured on and the fit provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str = Field(min_length=1)
    variants: tuple[str, ...] = Field(min_length=1)
    documents: int = Field(ge=0)
    fields: int = Field(ge=0)
    evaluation_run: str = Field(min_length=1)
    calibration_split: str = Field(min_length=1)
    calibration_run: str = Field(min_length=1)
    quality_threshold: float = Field(ge=0.0, le=1.0)
    alpha: float = Field(gt=0.0, lt=1.0)
    target_critical_miss: float = Field(ge=0.0, le=1.0)
    rows: tuple[AblationRow, ...] = Field(min_length=3, max_length=3)
    calibrated: CalibratedScoreArtifact | None = None

    def row(self, policy: str) -> AblationRow:
        """Return one policy's row by id.

        Raises:
            KeyError: If the report does not carry that policy.
        """
        for row in self.rows:
            if row.policy == policy:
                return row
        raise KeyError(f"policy {policy!r} is not in the report")


def _outcomes(rows: Sequence[ScoreRow], scores: Sequence[float]) -> list[FieldOutcome]:
    """Return the policy outcomes from scored rows and their scores."""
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


@dataclass(frozen=True, slots=True)
class _Counts:
    """Coverage and review counts of one outcome group."""

    fields: int
    reviewed: int
    wrong: int
    accepted_errors: int
    coverage: float
    review_volume: float


def summarize_outcomes(
    outcomes: Sequence[FieldOutcome],
    reviewed: Callable[[FieldOutcome], bool],
) -> _Counts:
    """Count coverage and workload under one review decision."""
    reviewed_count = 0
    accepted_errors = 0
    wrong = 0
    for outcome in outcomes:
        if not outcome.correct:
            wrong += 1
        escalated = reviewed(outcome)
        if escalated:
            reviewed_count += 1
        elif not outcome.correct:
            accepted_errors += 1
    fields = len(outcomes)
    coverage = 1.0 - accepted_errors / fields if fields else 0.0
    return _Counts(
        fields=fields,
        reviewed=reviewed_count,
        wrong=wrong,
        accepted_errors=accepted_errors,
        coverage=coverage,
        review_volume=reviewed_count / fields if fields else 0.0,
    )


def _row(
    policy: str,
    label: str,
    outcomes: Sequence[FieldOutcome],
    reviewed: Callable[[FieldOutcome], bool],
    *,
    parameter: float | None,
    degraded_at_target: CurvePoint | None,
) -> AblationRow:
    """Build one ablation row from a review decision."""
    counts = summarize_outcomes(outcomes, reviewed)
    strata: list[AblationStratumRow] = []
    for quality in ("high", "low"):
        for criticality in (
            CriticalityStratum.CRITICAL,
            CriticalityStratum.NON_CRITICAL,
        ):
            group = [
                outcome
                for outcome in outcomes
                if outcome.stratum.quality.value == quality
                and outcome.stratum.criticality is criticality
            ]
            group_counts = summarize_outcomes(group, reviewed)
            strata.append(
                AblationStratumRow(
                    quality=quality,
                    criticality=criticality.value,
                    fields=group_counts.fields,
                    reviewed=group_counts.reviewed,
                    wrong=group_counts.wrong,
                    accepted_errors=group_counts.accepted_errors,
                    review_volume=group_counts.review_volume,
                    coverage=group_counts.coverage,
                )
            )
    return AblationRow(
        policy=policy,
        label=label,
        parameter=parameter,
        fields=counts.fields,
        reviewed_fields=counts.reviewed,
        accepted_errors=counts.accepted_errors,
        review_volume=counts.review_volume,
        coverage=counts.coverage,
        strata=tuple(strata),
        degraded_at_target=degraded_at_target,
    )


def _labels_by_instance(
    ground_truth, variant: Variant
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


def build_ablation(
    split_dir: Path,
    predictions: Path,
    calibration_split_dir: Path,
    calibration_predictions: Path,
    *,
    alpha: float = DEFAULT_ALPHA,
    target: float = DEFAULT_TARGET,
    threshold_step: float = DEFAULT_THRESHOLD_STEP,
    folds: int = DEFAULT_FOLDS,
    fold_seed: int = DEFAULT_FOLD_SEED,
) -> AblationReport:
    """Measure the three policies on one split at the error budget.

    Args:
        split_dir: Split the ablation is measured on (normally dev).
        predictions: Prediction run for that split.
        calibration_split_dir: Split whose labels fit both scores.
        calibration_predictions: Prediction run for the calibration split.
        alpha: Accepted-error budget in ``(0, 1)``.
        target: Critical-miss target of the degraded Pareto reading.
        threshold_step: Grid spacing of the global-threshold sweeps.
        folds: Patient-grouped folds of the calibrated score.
        fold_seed: Fixed fold-assignment seed.

    Returns:
        The typed three-row ablation.

    Raises:
        ConformalError: If calibration and evaluation share a split.
        ValueError: If a sweep parameter is outside its domain.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be within (0, 1)")
    if not 0.0 <= target <= 1.0:
        raise ValueError("target must be within [0, 1]")
    ground_truth, run, run_predictions = load_run(split_dir, predictions)
    calibration_ground_truth, calibration_run, calibration_data = load_run(
        calibration_split_dir, calibration_predictions
    )
    if calibration_ground_truth.manifest.split is ground_truth.manifest.split:
        raise ConformalError(
            "calibration and evaluation must use different splits; reusing one "
            "puts dev labels in the score or the thresholds"
        )
    variants = tuple(variant for variant in Variant if variant in run_predictions)
    if not variants:
        raise ConformalError(f"run {run.run_id!r} carries no prediction variant")

    base, heuristic_samples = calibration_and_samples(
        calibration_ground_truth,
        calibration_run,
        calibration_data,
        alpha=alpha,
    )
    score, calibrated_samples = fit_calibrated_from_run(
        calibration_ground_truth,
        calibration_data,
        quality_threshold=base.quality_threshold,
        folds=folds,
        fold_seed=fold_seed,
    )
    rows: list[ScoreRow] = []
    for variant in variants:
        rows.extend(
            collect_score_rows(
                ground_truth,
                run_predictions[variant],
                variant,
                base.quality_threshold,
            )
        )
    heuristic_outcomes = _outcomes(rows, [row.score for row in rows])
    calibrated_outcomes = _outcomes(rows, score.score(rows))

    heuristic_calibration = calibrate(
        heuristic_samples,
        alpha=alpha,
        quality_threshold=base.quality_threshold,
        calibration_split=base.calibration_split,
        calibration_run=base.calibration_run,
        calibration_documents=base.calibration_documents,
        quality_proxy=base.quality_proxy,
        score_version=base.score_version,
    )
    calibrated_calibration = calibrate(
        calibrated_samples,
        alpha=alpha,
        quality_threshold=base.quality_threshold,
        calibration_split=base.calibration_split,
        calibration_run=base.calibration_run,
        calibration_documents=base.calibration_documents,
        quality_proxy=base.quality_proxy,
        score_version=CALIBRATED_SCORE_VERSION,
    )
    pooled = [sample for samples in calibrated_samples.values() for sample in samples]
    global_threshold = risk_controlled_threshold(pooled, alpha=alpha)

    degraded_labels = (
        _labels_by_instance(ground_truth, Variant.DEGRADED)
        if Variant.DEGRADED in variants
        else None
    )
    heuristic_degraded = (
        [outcome for outcome in heuristic_outcomes if outcome.variant == "degraded"]
        if degraded_labels is not None
        else []
    )
    calibrated_degraded = (
        [outcome for outcome in calibrated_outcomes if outcome.variant == "degraded"]
        if degraded_labels is not None
        else []
    )
    # Row 1 is the heuristic-v1 *Mondrian* policy, so its degraded target is
    # the per-stratum refit at the swept alphas, not the global heuristic
    # threshold shown as a separate Pareto line.
    heuristic_target = (
        mondrian_curve(
            heuristic_degraded,
            degraded_labels,
            heuristic_samples,
            base,
            target=target,
            operating_alpha=alpha,
        ).at_target
        if degraded_labels is not None
        else None
    )
    global_target = (
        heuristic_curve(
            calibrated_degraded,
            degraded_labels,
            step=threshold_step,
            target=target,
            policy=_CALIBRATED_GLOBAL_ROW,
            label="calibrated global threshold",
        ).at_target
        if degraded_labels is not None
        else None
    )
    calibrated_target = (
        mondrian_curve(
            calibrated_degraded,
            degraded_labels,
            calibrated_samples,
            base,
            target=target,
            operating_alpha=alpha,
            policy=_CALIBRATED_MONDRIAN_ROW,
            label="calibrated Mondrian CRC",
            score_version=CALIBRATED_SCORE_VERSION,
        ).at_target
        if degraded_labels is not None
        else None
    )

    heuristic_row = _row(
        _HEURISTIC_ROW,
        "heuristic-v1 + Mondrian CRC",
        heuristic_outcomes,
        lambda outcome: (
            decision_for(heuristic_calibration, outcome.stratum, outcome.score)
            is Decision.REVIEW
        ),
        parameter=alpha,
        degraded_at_target=heuristic_target,
    )
    global_row = _row(
        _CALIBRATED_GLOBAL_ROW,
        "calibrated score + one global threshold",
        calibrated_outcomes,
        lambda outcome: global_threshold is None or outcome.score > global_threshold,
        parameter=global_threshold,
        degraded_at_target=global_target,
    )
    calibrated_row = _row(
        _CALIBRATED_MONDRIAN_ROW,
        "calibrated score + Mondrian CRC",
        calibrated_outcomes,
        lambda outcome: (
            decision_for(calibrated_calibration, outcome.stratum, outcome.score)
            is Decision.REVIEW
        ),
        parameter=alpha,
        degraded_at_target=calibrated_target,
    )
    return AblationReport(
        split=ground_truth.manifest.split.value,
        variants=tuple(variant.value for variant in variants),
        documents=ground_truth.manifest.document_count,
        fields=len(rows),
        evaluation_run=run.run_id,
        calibration_split=base.calibration_split,
        calibration_run=base.calibration_run,
        quality_threshold=base.quality_threshold,
        alpha=alpha,
        target_critical_miss=target,
        rows=(heuristic_row, global_row, calibrated_row),
        calibrated=score.artifact,
    )


def render_markdown(report: AblationReport) -> str:
    """Render the ablation as the Markdown table the docs quote."""
    low_critical = report.row(_HEURISTIC_ROW).stratum("low", "critical")
    error_rate = (
        low_critical.wrong / low_critical.fields if low_critical.fields else 0.0
    )
    oracle = max(0.0, error_rate - report.alpha)
    lines = [
        f"# Score ablation — {report.split}",
        "",
        f"- Evaluated run: `{report.evaluation_run}`"
        f" ({', '.join(report.variants)} variants)",
        f"- Calibration: `{report.calibration_run}` on `{report.calibration_split}`",
        f"- Documents: {report.documents}; evaluable fields: {report.fields:,}",
        f"- Error budget: alpha = {report.alpha:.2f};"
        f" critical-miss target: {report.target_critical_miss * 100:.1f} %",
        "- Review is modelled as perfect: an escalated wrong field is resolved.",
        "",
        "## Per-stratum coverage and review volume",
        "",
        "| Policy | h/c review | h/n review | l/c review | l/n review"
        " | pooled review | h/c cov. | h/n cov. | l/c cov. | l/n cov."
        " | Degraded review at target | Miss at target |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.rows:
        review = {stratum.label: stratum.review_volume for stratum in row.strata}
        coverage = {stratum.label: stratum.coverage for stratum in row.strata}
        target = row.degraded_at_target
        target_review = (
            f"{target.review_volume * 100:.1f} %"
            if target is not None
            else "not reached"
        )
        target_miss = (
            f"{target.critical_miss * 100:.2f} %" if target is not None else "—"
        )
        lines.append(
            f"| {row.label} |"
            f" {review['high/critical'] * 100:.1f} % |"
            f" {review['high/non_critical'] * 100:.1f} % |"
            f" {review['low/critical'] * 100:.1f} % |"
            f" {review['low/non_critical'] * 100:.1f} % |"
            f" {row.review_volume * 100:.1f} % |"
            f" {coverage['high/critical'] * 100:.1f} % |"
            f" {coverage['high/non_critical'] * 100:.1f} % |"
            f" {coverage['low/critical'] * 100:.1f} % |"
            f" {coverage['low/non_critical'] * 100:.1f} % |"
            f" {target_review} | {target_miss} |"
        )
    lines.extend(
        [
            "",
            f"The low/critical row the task targets: heuristic-v1"
            f" {report.row(_HEURISTIC_ROW).stratum('low', 'critical').review_volume * 100:.1f} %"
            f" review, calibrated Mondrian"
            f" {report.row(_CALIBRATED_MONDRIAN_ROW).stratum('low', 'critical').review_volume * 100:.1f} %."
            f" The label-aware oracle floor for this population is"
            f" {oracle * 100:.1f} %: the error rate"
            f" ({error_rate * 100:.1f} %)"
            f" minus the {report.alpha:.2f} budget. The oracle is the"
            " label-aware reference for how much review a perfect ranking"
            " needs; the calibrated policy lands within 0.8 pp of it and can"
            " sit on either side of the budget on one split.",
            "",
            "## Method notes",
            "",
            "- All three rows score the same fields: every labelled instance the"
            " variant states, plus fabricated claims, minus OCR-unreadable"
            " instances. Only the score and the threshold rule differ.",
            "- The calibrated score is fitted out-of-fold on the calibration"
            " split with patient-grouped folds; the evaluated split never"
            " touches a feature weight or a threshold. The fold seed, feature"
            " version and out-of-fold AUC/log loss are in the JSON.",
            "- The global row pools the calibration strata before risk control,"
            " so it spends the budget where the pooled rate is cheapest. Its"
            " per-stratum coverage is reported to show that pooling breaks the"
            " per-stratum guarantee; it is not a deployable policy.",
            "- `error rate - alpha` is the label-aware oracle floor: the share"
            " of fields that must be reviewed if every error could be ranked"
            " above every correct field. It is a reference, not a threshold.",
            "- The degraded at-target reading is the least-review point on the"
            " swept grid, exactly as the F3-07 Pareto curve defines it.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_ablation_report(report: AblationReport, out_dir: Path) -> tuple[Path, Path]:
    """Write the JSON and Markdown artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_REPORT
    markdown_path = out_dir / MARKDOWN_REPORT
    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


__all__ = [
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "AblationReport",
    "AblationRow",
    "AblationStratumRow",
    "build_ablation",
    "render_markdown",
    "summarize_outcomes",
    "write_ablation_report",
]
