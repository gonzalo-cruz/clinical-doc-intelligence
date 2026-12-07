"""The conformal report artifact: JSON plus a readable markdown table.

The artifact bundles the calibration (what threshold each stratum got) with the
coverage measured on a held-out split, so a reviewer can check the guarantee
without rerunning the calibration. It mirrors the harness report: stable JSON
key order, no timestamp, and markdown generated from the same typed models.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from cdi.conformal.calibration import MondrianCalibration
from cdi.conformal.degradation import DegradationDiagnostic
from cdi.conformal.evaluation import BootstrapInterval, StratumReport
from cdi.conformal.policy import ReviewPolicySummary

JSON_REPORT = "conformal.json"
MARKDOWN_REPORT = "conformal.md"


class ConformalReport(BaseModel):
    """Calibration plus per-stratum coverage on one evaluated split."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(gt=0.0, lt=1.0)
    target_coverage: float = Field(gt=0.0, lt=1.0)
    quality_threshold: float = Field(ge=0.0, le=1.0)
    quality_proxy: str = Field(min_length=1)
    score_version: str = Field(min_length=1)
    calibration: MondrianCalibration
    confidence: float = Field(gt=0.0, lt=1.0)
    evaluation_split: str = Field(min_length=1)
    evaluation_run: str = Field(min_length=1)
    documents: int = Field(ge=0)
    fields: int = Field(ge=0)
    strata: tuple[StratumReport, ...] = Field(min_length=4, max_length=4)
    all_strata_meet_threshold: bool | None = Field(
        default=None,
        description=(
            "Every stratum reaches ``1 - alpha - 0.05``. This is the "
            "mechanical Gate 3 check; GT-03 stays a human decision."
        ),
    )
    degradation: DegradationDiagnostic | None = Field(
        default=None,
        description=(
            "Coverage per degradation class on the degraded variant. A "
            "diagnostic of where the marginal claim breaks, not a guarantee: "
            "the class is unobservable at inference."
        ),
    )
    policy: ReviewPolicySummary | None = Field(
        default=None,
        description=(
            "Review workload and accepted-error loss of the calibrated policy "
            "on the evaluated split. The split-driven policy F3-04 asks for; "
            "the calibration and its alpha are the config it reproduces from."
        ),
    )


def _format_ratio(value: float | None) -> str:
    """Render a 0–1 rate for the markdown table."""
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _format_interval(interval: BootstrapInterval | None) -> str:
    """Render a coverage interval, or a dash when the group is empty."""
    if interval is None:
        return "—"
    return f"{interval.low * 100:.1f}–{interval.high * 100:.1f}%"


def _format_threshold(value: float | None) -> str:
    """Render a calibrated threshold or the uncalibrated marker."""
    if value is None:
        return "uncalibrated"
    return f"{value:.3f}"


def _render_degradation(
    diagnostic: DegradationDiagnostic, confidence: float
) -> list[str]:
    """Render the coverage-by-degradation-class diagnostic table."""
    lines = [
        "## Coverage by degradation class (diagnostic)",
        "",
        (
            "The degradation class is not observable at inference. These rows "
            "locate where the pooled claim breaks; they are **not** a "
            "guarantee and do not feed Gate 3. A document usually carries "
            "several classes, so a field appears in every class row whose "
            "scope covers it: rows overlap and never sum to the pooled total."
        ),
        "",
        (
            f"| Class | Scope | Docs | Fields | Excl. | Coverage "
            f"({confidence * 100:.0f}% CI) | Review | Risk | Target | Floor |"
        ),
        "|---|---|---:|---:|---:|---|---:|---:|---|---|",
    ]
    references = [
        ("clean (reference)", diagnostic.clean),
        ("degraded (all)", diagnostic.pooled),
    ]
    rows = [(label, row) for label, row in references if row is not None]
    rows += [(row.label, row) for row in diagnostic.classes]
    for label, row in rows:
        review = None if row.auto_acceptance is None else 1.0 - row.auto_acceptance
        target = (
            "—"
            if row.meets_target is None
            else ("pass" if row.meets_target else "FAIL")
        )
        floor = (
            "—" if row.meets_floor is None else ("pass" if row.meets_floor else "FAIL")
        )
        lines.append(
            f"| {label} | {row.scope} | {row.documents} | {row.fields} | "
            f"{row.excluded_unreadable} | {_format_ratio(row.coverage)} "
            f"({_format_interval(row.coverage_interval)}) | "
            f"{_format_ratio(review)} | {_format_ratio(row.risk)} | "
            f"{target} | {floor} |"
        )
    target = rows[0][1].target
    floor = rows[0][1].floor
    lines += [
        "",
        (
            f"- Target is `1 - alpha` = {target * 100:.0f}%; floor is "
            f"`1 - alpha - 0.05` = {floor * 100:.0f}%, the tolerance the "
            "stratum check uses. A target FAIL locates where the marginal "
            "claim breaks. A class can miss the target and still clear the "
            "floor; both columns are shown so the tolerance is not hidden."
        ),
        (
            "- Scope `fields` means the class's transforms carry a field "
            "target, so only those instances enter the row. Scope `document` "
            "means a structural transform (table flow, section drop, "
            "duplication) put every field of the document in scope. `mixed` "
            "means both happened across the evaluated documents; `none` means "
            "the split had no document where the class touched a scored field."
        ),
        (
            "- A target-less leaf edit, such as an accent lost in a header, "
            "changed no scored field and enters no row."
        ),
        (
            "- A field can enter several rows because classes co-occur; the "
            "counts are not additive. Absent-in-the-variant labels stay in "
            "each class's population. A fabricated claim enters the pooled and "
            "document-wide rows as a wrong outcome; a field-scoped row includes "
            "it only when the claim sits on an edited instance."
        ),
        (
            "- `Excl.` counts in-scope fields dropped because OCR damage made "
            "them unreadable, before the policy runs. A targeted row is "
            "therefore conditioned on the edits that stayed evaluable; a large "
            "exclusion means the row's coverage describes surviving damage."
        ),
        "",
    ]
    return lines


def _render_policy(policy: ReviewPolicySummary) -> list[str]:
    """Render the split-level review policy at the error budget."""
    budget = "n/a"
    if policy.pooled_within_budget is not None:
        budget = "within budget" if policy.pooled_within_budget else "ABOVE budget"
    return [
        "## Review policy at the error budget",
        "",
        (
            f"Alpha **{policy.alpha:g}** (target coverage "
            f"{policy.target_coverage * 100:.0f}%). The calibrated thresholds "
            "escalate:"
        ),
        "",
        "| Workload | Reviewed | Evaluated | Review volume |",
        "|---|---:|---:|---:|",
        (
            f"| Fields | {policy.reviewed_fields:,} | {policy.fields:,} | "
            f"{_format_ratio(policy.field_review_volume)} |"
        ),
        (
            f"| Document variants | {policy.reviewed_document_variants:,} | "
            f"{policy.document_variants:,} | "
            f"{_format_ratio(policy.document_review_volume)} |"
        ),
        "",
        (
            f"- Pooled held-out accepted-error loss: "
            f"**{_format_ratio(policy.accepted_error_rate)}** "
            f"({policy.accepted_errors:,} / {policy.fields:,} fields), "
            f"**{budget}** at alpha {policy.alpha:g}. This is a measured, "
            "pooled rate, not the certified bound and not a per-stratum "
            "verdict: the guarantee is the calibration's per-stratum "
            "`(errors + 1) / (n + 1) <= alpha` shown in the table above."
        ),
        (
            "- `Document variants` counts clean and degraded notes separately: "
            "each is a note a reviewer sees, even when they share a source "
            "document."
        ),
        (
            "- Risk control takes the largest certified threshold per stratum, "
            "so among observed-score thresholds this is the least review "
            "volume that stays within the budget on the calibration split. It "
            "is not a label-aware oracle minimum and not a held-out guarantee; "
            "F3-08 measures the oracle gap."
        ),
        "",
    ]


def render_markdown(report: ConformalReport) -> str:
    """Render the conformal report as markdown."""
    calibration = report.calibration
    lines = [
        "# Mondrian conformal coverage",
        "",
        (
            f"Calibrated on **{calibration.calibration_split}** "
            f"({calibration.calibration_run}), evaluated on "
            f"**{report.evaluation_split}** ({report.evaluation_run}). "
            f"Target coverage **{report.target_coverage * 100:.0f}%** "
            f"per stratum (alpha = {report.alpha:g})."
        ),
        "",
        "## Calibration",
        "",
        "| Stratum | Fields | Accepted | Errors | Budget | Threshold |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in calibration.strata:
        lines.append(
            f"| {row.label} | {row.fields} | {row.accepted} | {row.errors} | "
            f"{max(row.allowed_errors, 0)} | {_format_threshold(row.threshold)} |"
        )
    lines += [
        "",
        f"- Quality proxy: `{report.quality_proxy}` "
        f"(threshold {report.quality_threshold:.3f}).",
        f"- Nonconformity score: `{report.score_version}`.",
        f"- Calibration fields: {calibration.calibration_fields} across "
        f"{calibration.calibration_documents} documents.",
        "",
        "## Coverage on the evaluated split",
        "",
        (
            "Coverage is the share of fields finally correct: auto-accepted "
            "and correct, plus every escalated field the reviewer resolves. "
            "Review is the escalated share; risk is the accepted-error rate "
            "among auto-accepted fields."
        ),
        "",
        (
            f"| Stratum | Docs | Fields | Coverage "
            f"({report.confidence * 100:.0f}% CI) | Review | "
            "Risk | Accuracy | Threshold |"
        ),
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for row in report.strata:
        threshold = (
            "—"
            if row.meets_threshold is None
            else ("pass" if row.meets_threshold else "FAIL")
        )
        review = None if row.auto_acceptance is None else 1.0 - row.auto_acceptance
        lines.append(
            f"| {row.label} | {row.documents} | {row.fields} | "
            f"{_format_ratio(row.coverage)} "
            f"({_format_interval(row.coverage_interval)}) | "
            f"{_format_ratio(review)} | "
            f"{_format_ratio(row.risk)} | {_format_ratio(row.accuracy)} | "
            f"{threshold} |"
        )
    verdict = (
        "not evaluable"
        if report.all_strata_meet_threshold is None
        else ("pass" if report.all_strata_meet_threshold else "FAIL")
    )
    lines += [
        "",
        f"Threshold check (every stratum at least "
        f"{(report.target_coverage - 0.05) * 100:.0f}%): **{verdict}**. "
        "GT-03 remains a human decision.",
        "",
    ]
    if report.policy is not None:
        lines += _render_policy(report.policy)
    if report.degradation is not None:
        lines += _render_degradation(report.degradation, report.confidence)
    lines += [
        "## Method notes",
        "",
        (
            "- Strata are the observable `quality bucket (2) x criticality (2)`: "
            "the bucket comes from the note text alone, never from the "
            "degradation class."
        ),
        (
            "- Calibration uses conformal risk control, not a score quantile: "
            "the loss of a threshold is the accepted-error indicator "
            "`1[score <= threshold and wrong]`, and the chosen threshold is the "
            "largest whose finite-sample bound `(errors + 1) / (n + 1)` meets "
            "alpha. An uncalibrated stratum escalates every field instead of "
            "inventing a threshold."
        ),
        (
            "- The bootstrap resamples documents, not fields, with a fixed "
            "seed: fields inside one document are correlated."
        ),
        (
            "- A field the variant states as absent is part of the population, "
            "because answering absence is a prediction. A fabricated claim "
            "enters as a wrong outcome in its own stratum. OCR-unreadable "
            "instances are excluded."
        ),
        (
            "- Coverage is the correctness coverage after the policy: an "
            "escalated field is covered because review resolves it; an "
            "auto-accepted field is covered only when it was right. Review is "
            "modelled as perfect — a reviewer who accepts a wrong edit lowers "
            "coverage and is outside this contract. Risk control bounds the "
            "expected accepted-error *loss* (accepted-and-wrong fields over "
            "all fields) by alpha, so expected coverage is at least "
            "`1 - alpha` per stratum under exchangeability; the measured rate "
            "can still fluctuate because the split is finite."
        ),
        "",
    ]
    return "\n".join(lines)


def write_conformal_report(
    report: ConformalReport,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write ``conformal.json`` and ``conformal.md`` into one directory.

    Args:
        report: The typed report.
        out_dir: Destination directory, created when missing.

    Returns:
        The JSON and markdown paths.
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
    return json_path, markdown_path
