"""Final golden-split evaluation with thresholds frozen on calibration (FR-09).

The golden split is unsealed once, at the end of the project. Every fitted
quantity comes from the ``calibration`` split: the quality threshold, the
out-of-fold calibrated error probability and the per-stratum risk-controlled
thresholds. The golden labels only measure the frozen policy; nothing in this
module fits a weight, a threshold or an alpha on the evaluated split.

The primary reading is the product policy agreed on dev (F3-14/D63): the
calibrated Mondrian CRC score with a decoupled budget of
``alpha_critical = 0.0075`` on the critical strata and
``alpha_non_critical = 0.10`` on the non-critical strata. The report carries
the degraded variant's critical-field miss and review volume as the headline,
with clean and combined rows for context, per-stratum coverage with document
cluster-bootstrap intervals, and the raw extraction quality from the harness.

The golden split is never gated. The report is a single descriptive read of the
frozen system; changing alpha, weights or thresholds after seeing it would turn
the holdout into a dev set (docs/08-evaluation-design.md §1).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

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
    MondrianCalibration,
    calibrate,
    decision_for,
)
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import (
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    FieldOutcome,
    StratumReport,
    evaluate_strata,
)
from cdi.conformal.fit import (
    calibration_quality_threshold,
    load_run,
)
from cdi.conformal.pareto import CurvePoint, measure_point
from cdi.conformal.policy import ReviewPolicySummary, summarize_review_policy
from cdi.conformal.quality import QUALITY_PROXY_VERSION
from cdi.eval.harness import evaluate, expected_fields
from cdi.eval.predictions import Variant
from cdi.eval.scoring import ExpectedField, FieldInstance
from cdi.eval.splits import SplitName
from cdi.extract import WeightScheme

JSON_REPORT = "golden.json"
MARKDOWN_REPORT = "golden.md"

# Pre-registered product policy (F3-14/D63): tighten only the critical strata
# to the <= 2 % miss budget, hold the non-critical strata at the deployed 0.10.
DEFAULT_ALPHA_CRITICAL = 0.0075
DEFAULT_ALPHA_NON_CRITICAL = 0.10
DEFAULT_TARGET_CRITICAL_MISS = 0.02
POLICY_ID = "decoupled-calibrated-mondrian-crc"


class GoldenVariantReport(BaseModel):
    """One variant's (or the combined pair's) frozen-policy reading."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: str = Field(min_length=1)
    documents: int = Field(ge=0)
    document_variants: int = Field(ge=0)
    fields: int = Field(ge=0)
    reviewed_fields: int = Field(ge=0)
    field_review_volume: float = Field(ge=0.0, le=1.0)
    reviewed_document_variants: int = Field(ge=0)
    document_review_volume: float = Field(ge=0.0, le=1.0)
    critical_stated: int = Field(ge=0)
    critical_missed: int = Field(ge=0)
    critical_miss: float = Field(ge=0.0, le=1.0)
    meets_critical_miss_target: bool
    accepted_errors: int = Field(ge=0)
    accepted_error_rate: float = Field(ge=0.0, le=1.0)
    strata: tuple[StratumReport, ...] = Field(min_length=4, max_length=4)


class GoldenQualityRow(BaseModel):
    """Raw harness extraction quality of one golden variant (before review)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: str = Field(min_length=1)
    documents_expected: int = Field(ge=0)
    documents_scored: int = Field(ge=0)
    macro_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    micro_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    critical_stated: int = Field(ge=0)
    critical_missed: int = Field(ge=0)
    critical_miss: float | None = Field(default=None, ge=0.0, le=1.0)
    weighted_miss_clinical: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_claim_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class GoldenReport(BaseModel):
    """The once-only golden-split read of the frozen pipeline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str = Field(min_length=1)
    policy: str = Field(min_length=1)
    evaluation_run: str = Field(min_length=1)
    evaluation_predictor: str = Field(min_length=1)
    evaluation_regime: str = Field(min_length=1)
    evaluation_metadata: dict[str, str] = Field(default_factory=dict)
    calibration_split: str = Field(min_length=1)
    calibration_run: str = Field(min_length=1)
    quality_threshold: float = Field(ge=0.0, le=1.0)
    quality_proxy: str = Field(min_length=1)
    score_version: str = Field(min_length=1)
    alpha_critical: float = Field(gt=0.0, lt=1.0)
    alpha_non_critical: float = Field(gt=0.0, lt=1.0)
    target_critical_miss: float = Field(ge=0.0, le=1.0)
    resamples: int = Field(ge=1)
    confidence: float = Field(gt=0.0, lt=1.0)
    seed: int
    calibrated: CalibratedScoreArtifact
    calibration: MondrianCalibration
    variants: tuple[GoldenVariantReport, ...] = Field(min_length=1)
    combined: GoldenVariantReport
    quality: tuple[GoldenQualityRow, ...] = Field(min_length=1)

    def variant(self, name: str) -> GoldenVariantReport:
        """Return one variant row by name.

        Raises:
            KeyError: If the report does not carry that variant.
        """
        for row in self.variants:
            if row.variant == name:
                return row
        raise KeyError(f"variant {name!r} is not in the report")


def _labels_by_instance(
    ground_truth,
    variant: Variant,
) -> dict[str, dict[FieldInstance, ExpectedField]]:
    """Index one variant's labels by document and field instance."""
    labels: dict[str, dict[FieldInstance, ExpectedField]] = {}
    for entry in ground_truth.manifest.documents:
        labels[entry.document_id] = {
            label.instance: label
            for label in expected_fields(
                ground_truth.documents[entry.document_id],
                ground_truth.labels[entry.document_id][variant],
                language=entry.language,
            )
        }
    return labels


def _outcomes(
    rows: Sequence[ScoreRow],
    scores: Sequence[float],
) -> list[FieldOutcome]:
    """Return field outcomes carrying the calibrated scores."""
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


def _reviewed(
    calibration: MondrianCalibration,
) -> Callable[[FieldOutcome], bool]:
    """Return the accept/review decision predicate of one calibration."""

    def predicate(outcome: FieldOutcome) -> bool:
        return (
            decision_for(calibration, outcome.stratum, outcome.score) is Decision.REVIEW
        )

    return predicate


def _variant_row(
    name: str,
    documents: int,
    outcomes: Sequence[FieldOutcome],
    labels: Mapping[str, Mapping[FieldInstance, ExpectedField]] | None,
    calibration: MondrianCalibration,
    *,
    point: CurvePoint | None = None,
    resamples: int,
    confidence: float,
    seed: int,
    target: float,
) -> GoldenVariantReport:
    """Assemble one variant row from its outcomes and measured point."""
    if point is None:
        if labels is None:  # pragma: no cover - combined rows pass a point
            raise ValueError("a variant row needs labels or a measured point")
        point = measure_point(
            outcomes,
            labels,
            reviewed=_reviewed(calibration),
            parameter=calibration.alpha,
        )
    policy: ReviewPolicySummary = summarize_review_policy(outcomes, calibration)
    strata = evaluate_strata(
        outcomes,
        calibration,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    return GoldenVariantReport(
        variant=name,
        documents=documents,
        document_variants=policy.document_variants,
        fields=point.fields,
        reviewed_fields=point.reviewed_fields,
        field_review_volume=point.review_volume,
        reviewed_document_variants=policy.reviewed_document_variants,
        document_review_volume=policy.document_review_volume or 0.0,
        critical_stated=point.critical_stated,
        critical_missed=point.critical_missed,
        critical_miss=point.critical_miss,
        meets_critical_miss_target=point.critical_miss <= target,
        accepted_errors=policy.accepted_errors,
        accepted_error_rate=policy.accepted_error_rate or 0.0,
        strata=strata,
    )


def _combined_point(
    parts: Sequence[CurvePoint],
    *,
    fields: int,
) -> CurvePoint:
    """Sum per-variant counts into one combined curve point."""
    reviewed_fields = sum(part.reviewed_fields for part in parts)
    critical_stated = sum(part.critical_stated for part in parts)
    critical_missed = sum(part.critical_missed for part in parts)
    return CurvePoint(
        parameter=parts[0].parameter,
        fields=fields,
        reviewed_fields=reviewed_fields,
        review_volume=reviewed_fields / fields if fields else 0.0,
        critical_stated=critical_stated,
        critical_missed=critical_missed,
        critical_miss=(critical_missed / critical_stated if critical_stated else 0.0),
    )


def build_golden_report(
    split_dir: Path,
    predictions: Path,
    calibration_split_dir: Path,
    calibration_predictions: Path,
    *,
    alpha_critical: float = DEFAULT_ALPHA_CRITICAL,
    alpha_non_critical: float = DEFAULT_ALPHA_NON_CRITICAL,
    target: float = DEFAULT_TARGET_CRITICAL_MISS,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
    folds: int = DEFAULT_FOLDS,
    fold_seed: int = DEFAULT_FOLD_SEED,
) -> GoldenReport:
    """Measure the frozen calibrated decoupled policy on one split.

    Args:
        split_dir: The evaluated split (normally the golden split).
        predictions: Prediction run for that split.
        calibration_split_dir: Split whose labels fit the score and thresholds.
        calibration_predictions: Prediction run for the calibration split.
        alpha_critical: Accepted-error budget of the critical strata.
        alpha_non_critical: Accepted-error budget of the non-critical strata.
        target: Critical-miss target reported descriptively.
        resamples: Bootstrap resamples per stratum.
        confidence: Bootstrap interval confidence.
        seed: Fixed bootstrap seed.
        folds: Patient-grouped folds of the calibrated score.
        fold_seed: Fixed fold-assignment seed.

    Returns:
        The typed golden report.

    Raises:
        ConformalError: If calibration and evaluation use the same split, the
            calibration split is golden, or the evaluated run lacks the
            degraded variant.
        HarnessError: If the run cannot be scored against the split.
        PredictionError: If the split or run artifacts are malformed.
        ValueError: If a policy parameter is outside its domain.
    """
    if not 0.0 < alpha_critical < 1.0:
        raise ValueError("alpha_critical must be within (0, 1)")
    if not 0.0 < alpha_non_critical < 1.0:
        raise ValueError("alpha_non_critical must be within (0, 1)")
    if not 0.0 <= target <= 1.0:
        raise ValueError("target must be within [0, 1]")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be within (0, 1)")
    if folds < 2:
        raise ValueError("folds must be at least 2")

    ground_truth, run, run_predictions = load_run(split_dir, predictions)
    calibration_gt, calibration_run, calibration_data = load_run(
        calibration_split_dir, calibration_predictions
    )
    if calibration_gt.manifest.split is ground_truth.manifest.split:
        raise ConformalError(
            "calibration and evaluation must use different splits; reusing one "
            "puts evaluation labels in the score or the thresholds"
        )
    if calibration_gt.manifest.split is SplitName.GOLDEN:
        raise ConformalError(
            "the golden split never calibrates the score or thresholds; use "
            "calibration (docs/08-evaluation-design.md §1)"
        )
    if Variant.DEGRADED not in run_predictions:
        raise ConformalError(
            f"run {run.run_id!r} has no 'degraded' predictions; the golden "
            "primary reading is the degraded variant"
        )

    quality_threshold = calibration_quality_threshold(
        calibration_gt,
        tuple(variant for variant in Variant if variant in calibration_data),
    )
    score, calibrated_samples = fit_calibrated_from_run(
        calibration_gt,
        calibration_data,
        quality_threshold=quality_threshold,
        folds=folds,
        fold_seed=fold_seed,
    )
    calibration = calibrate(
        calibrated_samples,
        alpha=alpha_critical,
        non_critical_alpha=alpha_non_critical,
        quality_threshold=quality_threshold,
        calibration_split=calibration_gt.manifest.split.value,
        calibration_run=calibration_run.run_id,
        calibration_documents=calibration_gt.manifest.document_count,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=CALIBRATED_SCORE_VERSION,
    )

    variant_rows: list[GoldenVariantReport] = []
    variant_outcomes: list[list[FieldOutcome]] = []
    variant_points: list[CurvePoint] = []
    variant_names: list[str] = []
    for variant in (Variant.CLEAN, Variant.DEGRADED):
        if variant not in run_predictions:
            continue
        rows = collect_score_rows(
            ground_truth,
            run_predictions[variant],
            variant,
            quality_threshold,
        )
        outcomes = _outcomes(rows, score.score(rows))
        labels = _labels_by_instance(ground_truth, variant)
        point = measure_point(
            outcomes,
            labels,
            reviewed=_reviewed(calibration),
            parameter=alpha_critical,
        )
        variant_rows.append(
            _variant_row(
                variant.value,
                len(ground_truth.manifest.documents),
                outcomes,
                labels,
                calibration,
                point=point,
                resamples=resamples,
                confidence=confidence,
                seed=seed,
                target=target,
            )
        )
        variant_outcomes.append(outcomes)
        variant_points.append(point)
        variant_names.append(variant.value)

    combined_outcomes = [
        outcome for outcomes in variant_outcomes for outcome in outcomes
    ]
    combined_point = _combined_point(variant_points, fields=len(combined_outcomes))
    combined = _variant_row(
        "combined",
        len(ground_truth.manifest.documents),
        combined_outcomes,
        None,
        calibration,
        point=combined_point,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
        target=target,
    )

    scored = evaluate(split_dir, predictions)
    quality = tuple(
        GoldenQualityRow(
            variant=row.variant.value,
            documents_expected=row.documents_expected,
            documents_scored=row.documents_scored,
            macro_f1=row.macro.f1,
            micro_f1=row.summary.f1,
            critical_stated=row.summary.critical_stated,
            critical_missed=row.summary.critical_missed,
            critical_miss=row.summary.critical_miss,
            weighted_miss_clinical=row.summary.weighted_miss.get(WeightScheme.CLINICAL),
            unsupported_claim_rate=row.summary.unsupported_claim_rate,
        )
        for row in scored.variants
    )

    return GoldenReport(
        split=ground_truth.manifest.split.value,
        policy=POLICY_ID,
        evaluation_run=run.run_id,
        evaluation_predictor=run.predictor,
        evaluation_regime=run.regime.value,
        evaluation_metadata=dict(run.metadata),
        calibration_split=calibration_gt.manifest.split.value,
        calibration_run=calibration_run.run_id,
        quality_threshold=quality_threshold,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=CALIBRATED_SCORE_VERSION,
        alpha_critical=alpha_critical,
        alpha_non_critical=alpha_non_critical,
        target_critical_miss=target,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
        calibrated=score.artifact,
        calibration=calibration,
        variants=tuple(variant_rows),
        combined=combined,
        quality=quality,
    )


def _pct(value: float | None) -> str:
    """Format a rate as one-decimal percent, or ``n/a``."""
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _format_ci(row: StratumReport) -> str:
    """Format one stratum's coverage with its bootstrap interval."""
    coverage = _pct(row.coverage)
    interval = row.coverage_interval
    if interval is None:
        return coverage
    return f"{coverage} ({interval.low * 100:.1f}–{interval.high * 100:.1f}%)"


def _format_threshold(threshold: float | None) -> str:
    """Format an acceptance threshold, naming an uncalibrated stratum."""
    return "escalate all" if threshold is None else f"{threshold:.4f}"


def render_markdown(report: GoldenReport) -> str:
    """Render the golden report Markdown from the typed numbers."""
    primary = report.variant("degraded")
    metadata = report.evaluation_metadata
    model = metadata.get("model", "n/a")
    prompt = metadata.get("prompt_version", "n/a")
    lines = [
        f"# Final golden run — {report.split}",
        "",
        "> Unsealed once at the end of the project. Thresholds and policy were "
        "frozen on calibration/dev before this read; no tuning afterwards.",
        "",
        "## Frozen protocol",
        "",
        f"- Evaluation run: `{report.evaluation_run}`"
        f" ({report.evaluation_predictor}, {report.evaluation_regime})",
        f"- Model / prompt: `{model}` / `{prompt}`",
        f"- Calibration: `{report.calibration_run}` on"
        f" `{report.calibration_split}` ({report.quality_proxy}, cutoff"
        f" {report.quality_threshold:.3f})",
        f"- Score: `{report.score_version}` fitted out-of-fold on"
        f" `{report.calibration_split}` only",
        f"- Policy: `{report.policy}` with alpha_critical ="
        f" {report.alpha_critical:g} and alpha_non_critical ="
        f" {report.alpha_non_critical:g}",
        f"- Target critical-field miss: {report.target_critical_miss * 100:.1f}%"
        " (descriptive; golden is never gated)",
        "",
        "## Primary endpoint (degraded golden)",
        "",
        f"- Critical-field miss after the frozen policy:"
        f" **{_pct(primary.critical_miss)}**"
        f" ({primary.critical_missed:,} / {primary.critical_stated:,})",
        f"- Review volume: **{_pct(primary.field_review_volume)}** of fields"
        f" ({primary.reviewed_fields:,} / {primary.fields:,}) and"
        f" **{_pct(primary.document_review_volume)}** of note variants"
        f" ({primary.reviewed_document_variants:,} /"
        f" {primary.document_variants:,})",
        "",
        "## Variants",
        "",
        "| Variant | Fields | Field review | Note variants reviewed |"
        " Critical miss | Met target | Accepted-error loss |",
        "|---|---:|---:|---:|---:|:---:|---:|",
    ]
    for row in (*report.variants, report.combined):
        lines.append(
            f"| {row.variant} | {row.fields:,} |"
            f" {_pct(row.field_review_volume)}"
            f" ({row.reviewed_fields:,}/{row.fields:,}) |"
            f" {_pct(row.document_review_volume)}"
            f" ({row.reviewed_document_variants:,}/{row.document_variants:,}) |"
            f" {_pct(row.critical_miss)}"
            f" ({row.critical_missed:,}/{row.critical_stated:,}) |"
            f" {'yes' if row.meets_critical_miss_target else 'no'} |"
            f" {_pct(row.accepted_error_rate)} |"
        )
    lines.extend(
        [
            "",
            "## Per-stratum coverage",
            "",
            "Coverage is the share of fields finally correct after the perfect-"
            "reviewer policy; the interval is the document cluster-bootstrap"
            " 95% interval.",
            "",
            "| Variant | Stratum | Docs | Fields | Coverage (95% CI) |"
            " Review | Threshold |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
    )
    for row in (*report.variants, report.combined):
        for stratum in row.strata:
            review = (
                "n/a"
                if stratum.auto_acceptance is None
                else _pct(1.0 - stratum.auto_acceptance)
            )
            lines.append(
                f"| {row.variant} | {stratum.label} |"
                f" {stratum.documents:,} | {stratum.fields:,} |"
                f" {_format_ci(stratum)} | {review} |"
                f" {_format_threshold(stratum.threshold)} |"
            )
    lines.extend(
        [
            "",
            "## Calibration (frozen before unsealing)",
            "",
            "| Stratum | Fields | Accepted | Errors | Budget | Threshold |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report.calibration.strata:
        lines.append(
            f"| {row.label} | {row.fields:,} | {row.accepted:,} |"
            f" {row.errors:,} | {max(row.allowed_errors, 0):,} |"
            f" {_format_threshold(row.threshold)} |"
        )
    lines.extend(
        [
            "",
            "## Raw extraction quality (before review)",
            "",
            "| Variant | Docs | Macro F1 | Micro F1 | Raw critical miss |"
            " Clinical-weighted miss | Unsupported claims |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report.quality:
        lines.append(
            f"| {row.variant} | {row.documents_scored}/{row.documents_expected}"
            f" | {_pct(row.macro_f1)} | {_pct(row.micro_f1)}"
            f" | {_pct(row.critical_miss)}"
            f" ({row.critical_missed:,}/{row.critical_stated:,})"
            f" | {_pct(row.weighted_miss_clinical)}"
            f" | {_pct(row.unsupported_claim_rate)} |"
        )
    lines.extend(
        [
            "",
            "## Method notes",
            "",
            "- The calibrated score and the four Mondrian thresholds are fitted"
            f" only on `{report.calibration_split}` with the fixed fold seed; the"
            f" `{report.split}` split never touches a weight, threshold or alpha.",
            "- The primary policy was pre-registered from dev (F3-14):"
            f" alpha_critical = {report.alpha_critical:g} on the critical"
            f" strata and alpha_non_critical = {report.alpha_non_critical:g}"
            " on the non-critical strata.",
            "- Review is modelled as perfect: an escalated field is resolved and"
            " contributes no miss. Real reviewer error is outside this contract.",
            "- `combined` pools clean and degraded note variants; document"
            " review counts clean and degraded twins separately because each is"
            " a note a reviewer opens.",
            "- The golden split has 60 patients / 120 documents; per-stratum"
            " intervals are cluster bootstrap over documents and a wide interval"
            " is descriptive, not a guarantee (docs/08-evaluation-design.md"
            " §1a). Golden is never gated.",
            "- This is the one golden read: no tuning, alpha change or threshold"
            " edit after these numbers.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_golden_report(report: GoldenReport, out_dir: Path) -> tuple[Path, Path]:
    """Write the golden JSON and Markdown artifacts."""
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
    "DEFAULT_ALPHA_CRITICAL",
    "DEFAULT_ALPHA_NON_CRITICAL",
    "DEFAULT_TARGET_CRITICAL_MISS",
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "POLICY_ID",
    "GoldenQualityRow",
    "GoldenReport",
    "GoldenVariantReport",
    "build_golden_report",
    "render_markdown",
    "write_golden_report",
]
