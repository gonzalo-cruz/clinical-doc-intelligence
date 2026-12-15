"""Tests for the once-only golden-split evaluation (FR-09)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cdi.conformal.calibrated import CALIBRATED_SCORE_VERSION, CalibratedScoreArtifact
from cdi.conformal.calibration import CalibrationSample, calibrate
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import BootstrapInterval, StratumReport
from cdi.conformal.quality import QualityBucket
from cdi.conformal.scores import MondrianStratum
from cdi.eval import golden as golden_module
from cdi.eval.cli import build_parser
from cdi.eval.golden import (
    DEFAULT_ALPHA_CRITICAL,
    DEFAULT_ALPHA_NON_CRITICAL,
    GoldenQualityRow,
    GoldenReport,
    GoldenVariantReport,
    build_golden_report,
    render_markdown,
    write_golden_report,
)
from cdi.eval.splits import SplitName
from cdi.extract import CriticalityStratum


def _calibration():
    samples = {}
    for quality in QualityBucket:
        for criticality in CriticalityStratum:
            samples[MondrianStratum(quality, criticality)] = [
                CalibrationSample(score=0.1, correct=True) for _ in range(10)
            ]
    return calibrate(
        samples,
        alpha=DEFAULT_ALPHA_CRITICAL,
        non_critical_alpha=DEFAULT_ALPHA_NON_CRITICAL,
        quality_threshold=0.84,
        calibration_split="calibration",
        calibration_run="cal-run",
        calibration_documents=600,
        quality_proxy="ocr-noise-perplexity-v2",
        score_version=CALIBRATED_SCORE_VERSION,
    )


def _strata() -> tuple[StratumReport, ...]:
    rows = []
    for quality in ("high", "low"):
        for criticality in ("critical", "non_critical"):
            rows.append(
                StratumReport(
                    quality=quality,
                    criticality=criticality,
                    documents=10,
                    fields=100,
                    accepted=80,
                    reviewed=20,
                    accepted_correct=78,
                    accepted_wrong=2,
                    correct=98,
                    coverage=0.98,
                    coverage_interval=BootstrapInterval(
                        low=0.95,
                        high=1.0,
                        confidence=0.95,
                        resamples=100,
                        seed=1,
                        documents=10,
                    ),
                    auto_acceptance=0.8,
                    target_coverage=0.99,
                    threshold_margin=0.94,
                    meets_threshold=True,
                    risk=0.025,
                    accuracy=0.98,
                    threshold=0.2,
                )
            )
    return tuple(rows)


def _variant(name: str, *, miss: float = 0.01) -> GoldenVariantReport:
    return GoldenVariantReport(
        variant=name,
        documents=120,
        document_variants=240,
        fields=1000,
        reviewed_fields=200,
        field_review_volume=0.2,
        reviewed_document_variants=80,
        document_review_volume=80 / 240,
        critical_stated=200,
        critical_missed=int(round(miss * 200)),
        critical_miss=miss,
        meets_critical_miss_target=miss <= 0.02,
        accepted_errors=5,
        accepted_error_rate=0.005,
        strata=_strata(),
    )


def _report() -> GoldenReport:
    return GoldenReport(
        split="golden",
        policy=golden_module.POLICY_ID,
        evaluation_run="golden-replay",
        evaluation_predictor="litellm:deepseek/deepseek-flash",
        evaluation_regime="replay",
        evaluation_metadata={
            "model": "deepseek/deepseek-flash",
            "prompt_version": "v1",
        },
        calibration_split="calibration",
        calibration_run="cal-run",
        quality_threshold=0.84,
        quality_proxy="ocr-noise-perplexity-v2",
        score_version=CALIBRATED_SCORE_VERSION,
        alpha_critical=DEFAULT_ALPHA_CRITICAL,
        alpha_non_critical=DEFAULT_ALPHA_NON_CRITICAL,
        target_critical_miss=0.02,
        resamples=100,
        confidence=0.95,
        seed=1,
        calibrated=CalibratedScoreArtifact(
            version="calibrated-lr-v1",
            feature_version="observable-v1",
            estimator="logistic-regression-l2",
            regularisation=1.0,
            features=("field",),
            folds=5,
            fold_seed=20260101,
            rows=100,
            patients=10,
            wrong_rate=0.1,
            auc=0.9,
            log_loss=0.2,
            brier=0.05,
        ),
        calibration=_calibration(),
        variants=(_variant("degraded"), _variant("clean", miss=0.0)),
        combined=_variant("combined", miss=0.005),
        quality=(
            GoldenQualityRow(
                variant="degraded",
                documents_expected=120,
                documents_scored=118,
                macro_f1=0.8,
                micro_f1=0.79,
                critical_stated=200,
                critical_missed=30,
                critical_miss=0.15,
                weighted_miss_clinical=0.1,
                unsupported_claim_rate=0.03,
            ),
        ),
    )


def test_golden_parser_defaults_match_the_pre_registered_policy() -> None:
    """The command defaults to the F3-14 decoupled budget and calibration."""
    args = build_parser().parse_args(
        [
            "golden",
            "--predictions",
            "data/runs/golden",
            "--calibration-predictions",
            "data/runs/calibration",
        ]
    )

    assert args.alpha_critical == DEFAULT_ALPHA_CRITICAL
    assert args.alpha_non_critical == DEFAULT_ALPHA_NON_CRITICAL
    assert args.target_critical_miss == 0.02
    assert str(args.split_dir) == "data/splits/golden"
    assert str(args.calibration_split_dir) == "data/splits/calibration"
    assert args.resamples == 1000
    assert args.seed == 20260101


def test_build_golden_report_refuses_to_calibrate_on_the_evaluated_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Golden labels never fit the score or its thresholds."""
    ground_truth = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.GOLDEN))
    monkeypatch.setattr(
        golden_module,
        "load_run",
        lambda *_args: (ground_truth, SimpleNamespace(), {}),
    )

    with pytest.raises(ConformalError, match="different splits"):
        build_golden_report(
            Path("golden"),
            Path("run-golden"),
            Path("golden"),
            Path("run-golden"),
        )


def test_build_golden_report_refuses_a_golden_calibration_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The golden split is never the calibration source."""
    eval_gt = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.DEV))
    cal_gt = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.GOLDEN))
    loads = iter(
        [
            (eval_gt, SimpleNamespace(), {}),
            (cal_gt, SimpleNamespace(), {}),
        ]
    )
    monkeypatch.setattr(golden_module, "load_run", lambda *_args: next(loads))

    with pytest.raises(ConformalError, match="golden split never calibrates"):
        build_golden_report(
            Path("dev"),
            Path("run-dev"),
            Path("golden"),
            Path("run-golden"),
        )


def test_build_golden_report_requires_the_degraded_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The primary endpoint is the degraded variant, so a clean-only run fails."""
    eval_gt = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.DEV))
    cal_gt = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.CALIBRATION))
    loads = iter(
        [
            (
                eval_gt,
                SimpleNamespace(run_id="run-dev"),
                {golden_module.Variant.CLEAN: {}},
            ),
            (cal_gt, SimpleNamespace(), {}),
        ]
    )
    monkeypatch.setattr(golden_module, "load_run", lambda *_args: next(loads))

    with pytest.raises(ConformalError, match="no 'degraded' predictions"):
        build_golden_report(
            Path("dev"),
            Path("run-dev"),
            Path("calibration"),
            Path("run-calibration"),
        )


def test_render_markdown_leads_with_the_primary_endpoint() -> None:
    """The report names the frozen policy, primary numbers and no-tuning rule."""
    markdown = render_markdown(_report())

    assert "# Final golden run — golden" in markdown
    assert "Critical-field miss after the frozen policy: **1.0%**" in markdown
    assert "Review volume: **20.0%** of fields" in markdown
    assert "alpha_critical = 0.0075" in markdown
    assert "alpha_non_critical = 0.1" in markdown
    assert "golden is never gated" in markdown
    assert "no tuning" in markdown.lower()
    assert "| degraded |" in markdown
    assert "| combined |" in markdown
    assert "| low/non_critical |" in markdown


def test_write_golden_report_writes_stable_artifacts(tmp_path: Path) -> None:
    """JSON and Markdown replay byte for byte."""
    report = _report()
    out = tmp_path / "golden"

    json_path, markdown_path = write_golden_report(report, out)
    payload = json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")

    assert json_path == out / "golden.json"
    assert markdown_path == out / "golden.md"
    assert json.loads(payload)["policy"] == golden_module.POLICY_ID
    assert json.loads(payload)["variants"][0]["variant"] == "degraded"
    assert markdown == render_markdown(report)

    write_golden_report(report, out)

    assert json_path.read_text(encoding="utf-8") == payload
    assert markdown_path.read_text(encoding="utf-8") == markdown
