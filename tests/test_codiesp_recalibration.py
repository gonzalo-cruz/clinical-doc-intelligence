"""Tests for the CodiEsp-train recalibration loop and reviewer-error bound."""

from __future__ import annotations

from pathlib import Path

import pytest

from cdi.code import Candidate, CodeEntry, CodeIndex, TableSource, Terminology
from cdi.code.rerank import CodeReranker
from cdi.conformal.aci import StreamDocument, StreamField, run_aci
from cdi.conformal.calibration import (
    CalibrationSample,
    calibrate,
    risk_controlled_threshold,
)
from cdi.conformal.coder import (
    OOD_RECALIBRATED_CODER_VERSION,
    CoderScoreRow,
    CoderSignals,
    coder_features,
    export_coder_weights,
    fit_coder_score,
)
from cdi.conformal.quality import QualityBucket
from cdi.conformal.scores import MondrianStratum
from cdi.eval.cli import build_parser, main
from cdi.eval.codiesp import CodiEspArchive, CodiEspCase, CodiEspCorpus, CodiEspSplit
from cdi.eval.codiesp_recalibration import (
    CoderModelRegistry,
    CoderRecalibrationPackage,
    CoderRegistryError,
    RecalibrationTriggerConfig,
    RecalibrationTriggerMetrics,
    StratifiedCoderRow,
    TrainSelection,
    evaluate_trigger,
    fit_recalibrated_coder,
    package_digest,
    read_package,
    run_recalibration,
    select_train_cases,
    write_package,
)
from cdi.extract import CriticalityStratum

ALL_STRATA = tuple(
    MondrianStratum(quality=quality, criticality=criticality)
    for quality in QualityBucket
    for criticality in CriticalityStratum
)
SOURCE = TableSource(
    name="test table",
    edition="test",
    url="https://example.test/table.xlsx",
    sha256="0" * 64,
    sheet="test",
    license="test fixture",
)
ENTRIES = (
    CodeEntry("I10", "Hipertensión esencial (primaria)"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2"),
    CodeEntry("J18.9", "Neumonía, no especificada"),
)


def _samples(*, wrong_from: int = 85, fields: int = 100):
    return {
        stratum: [
            CalibrationSample(score=index / fields, correct=index < wrong_from)
            for index in range(fields)
        ]
        for stratum in ALL_STRATA
    }


def _row(patient: str, *, correct: bool, risky: bool) -> CoderScoreRow:
    signals = (
        CoderSignals(
            retrieval_margin=0.0,
            retrieval_entropy=1.0,
            rerank_margin=0.0,
            rerank_entropy=1.0,
            semantic_similarity=0.2,
            top1_similarity=0.2,
        )
        if risky
        else CoderSignals(
            retrieval_margin=0.5,
            retrieval_entropy=0.1,
            rerank_margin=0.5,
            rerank_entropy=0.1,
            semantic_similarity=0.9,
            top1_similarity=0.9,
        )
    )
    return CoderScoreRow(
        patient_id=patient,
        document_id=f"doc-{patient}",
        mention_id=f"{patient}-{'risky' if risky else 'clean'}",
        variant="codiesp",
        correct=correct,
        features=coder_features(signals),
    )


def _calibration(reviewer_error_rate: float):
    return calibrate(
        _samples(),
        alpha=0.1,
        reviewer_error_rate=reviewer_error_rate,
        quality_threshold=0.5,
        calibration_split="codiesp-train",
        calibration_run="train-run",
        calibration_documents=20,
        quality_proxy="test-proxy",
        score_version="test-score",
    )


def test_reviewer_error_enters_the_crc_bound_and_tightens_thresholds() -> None:
    """A nonzero reviewer error spends part of the budget on escalations."""
    perfect = risk_controlled_threshold(_samples()[ALL_STRATA[0]], alpha=0.1)
    imperfect = risk_controlled_threshold(
        _samples()[ALL_STRATA[0]],
        alpha=0.1,
        reviewer_error_rate=0.05,
    )
    assert perfect is not None
    assert imperfect is not None
    assert imperfect < perfect
    calibration = _calibration(0.05)
    assert calibration.reviewer_error_rate == pytest.approx(0.05)
    row = calibration.row(ALL_STRATA[0])
    escalated = row.fields - row.accepted
    bound = (row.errors + 0.05 * escalated + 1) / (row.fields + 1)
    assert bound <= 0.1 + 1e-12


def test_reviewer_error_can_make_a_stratum_uncertifiable() -> None:
    """When even review-all exceeds alpha after reviewer errors, escalate all."""
    assert (
        risk_controlled_threshold(
            _samples()[ALL_STRATA[0]],
            alpha=0.1,
            reviewer_error_rate=0.2,
        )
        is None
    )
    assert _calibration(0.0).row(ALL_STRATA[0]).threshold is not None


def test_reviewer_error_rate_is_validated() -> None:
    """A rate outside [0, 1) is rejected rather than silently clipped."""
    with pytest.raises(ValueError, match="reviewer_error_rate"):
        risk_controlled_threshold(
            _samples()[ALL_STRATA[0]],
            alpha=0.1,
            reviewer_error_rate=1.0,
        )
    with pytest.raises(ValueError, match="reviewer_error_rate"):
        run_aci([], _samples(), reviewer_error_rate=-0.1)


def test_exported_coder_weights_reproduce_the_fitted_scores() -> None:
    """Pure-JSON weights score exactly like the sklearn fold ensemble."""
    rows = []
    for index in range(10):
        patient = f"p{index:02d}"
        rows.append(_row(patient, correct=False, risky=True))
        rows.append(_row(patient, correct=True, risky=False))
    model, oof = fit_coder_score(rows, folds=5, seed=3, version="test-v1")
    weights = export_coder_weights(model)
    assert model.artifact.version == "test-v1"
    assert weights.score_rows(rows) == pytest.approx(model.score(rows))
    assert weights.score_rows(rows) == pytest.approx(oof)


def test_per_stratum_aci_only_tightens_the_drifting_stratum() -> None:
    """Healthy strata keep their budget while one drifting stratum tightens."""
    drifting = MondrianStratum(
        quality=QualityBucket.HIGH, criticality=CriticalityStratum.CRITICAL
    )
    docs = [
        StreamDocument(
            document_id=f"doc-{index}",
            fields=(
                StreamField(stratum=drifting, score=0.0, correct=False),
                *(
                    StreamField(stratum=stratum, score=0.0, correct=True)
                    for stratum in ALL_STRATA
                    if stratum != drifting
                ),
            ),
        )
        for index in range(40)
    ]
    report = run_aci(
        docs,
        _samples(),
        alpha=0.1,
        gamma=0.02,
        audit_rate=1.0,
        window_documents=10,
        epochs=3,
        seed=1,
    )
    assert report.final_alphas[drifting.label] < 0.1
    for stratum in ALL_STRATA:
        if stratum == drifting:
            continue
        assert report.final_alphas[stratum.label] > 0.1
    rows = {row.label: row for row in report.strata}
    assert rows[drifting.label].final_alpha is not None
    assert rows[drifting.label].final_alpha < rows[ALL_STRATA[1].label].final_alpha


def test_aci_reviewer_error_reduces_coverage_and_reports_expected_errors() -> None:
    """Escalated fields are charged e_r instead of being perfectly covered."""
    samples = {
        stratum: [
            CalibrationSample(score=index / 10, correct=True) for index in range(3)
        ]
        for stratum in ALL_STRATA
    }
    docs = [
        StreamDocument(
            document_id="doc-0",
            fields=tuple(
                StreamField(stratum=stratum, score=0.0, correct=False)
                for stratum in ALL_STRATA
            ),
        )
    ]
    report = run_aci(
        docs,
        samples,
        alpha=0.1,
        audit_rate=1.0,
        window_documents=10,
        seed=1,
        reviewer_error_rate=0.15,
    )
    assert report.reviewer_error_rate == pytest.approx(0.15)
    assert report.cumulative_coverage == pytest.approx(0.85)
    assert all(row.reviewer_errors == pytest.approx(0.15) for row in report.strata)
    assert report.meets_target is False


def test_trigger_fires_on_bad_contract_readings_only() -> None:
    """Low AUC, high review volume or drift alerts request a refit."""
    config = RecalibrationTriggerConfig(
        min_ood_auc=0.8, max_review_volume=0.5, max_drift_alerts=0
    )
    fired = evaluate_trigger(
        RecalibrationTriggerMetrics(ood_auc=0.70, review_volume=1.0, drift_alerts=2),
        config,
    )
    assert fired.triggered is True
    assert len(fired.reasons) == 3
    held = evaluate_trigger(
        RecalibrationTriggerMetrics(ood_auc=0.9, review_volume=0.1, drift_alerts=0),
        config,
    )
    assert held.triggered is False
    assert held.reasons == ()
    assert evaluate_trigger(RecalibrationTriggerMetrics()).triggered is False


def _corpus() -> CodiEspCorpus:
    archive = CodiEspArchive(
        path=Path("codiesp.zip"),
        sha256="0" * 64,
        md5="0" * 32,
        doi="test",
        license="test",
        citation="test",
    )
    cases = [
        CodiEspCase(
            article_id=f"train-{index:03d}",
            split=CodiEspSplit.TRAIN,
            text=(
                "Hipertensión esencial."
                if index % 2 == 0
                else "Diabetes mellitus tipo 2."
            ),
            codes=("I10",) if index % 2 == 0 else ("E11.9",),
        )
        for index in range(105)
    ]
    cases.extend(
        CodiEspCase(
            article_id=f"dev-{index:03d}",
            split=CodiEspSplit.DEV,
            text=(
                "Hipertensión esencial."
                if index % 2 == 0
                else "Diabetes mellitus tipo 2."
            ),
            codes=("I10",) if index % 2 == 0 else ("E11.9",),
        )
        for index in range(5)
    )
    return CodiEspCorpus(cases=tuple(cases), archive=archive)


class _I10Retriever:
    """Returns I10 first for every mention, creating right and wrong labels."""

    def __init__(self, index: CodeIndex) -> None:
        self.index = index

    def retrieve(self, mention: str, k: int = 20):
        return [
            Candidate(
                code="I10",
                description=self.index.terminology.require("I10").description,
                score=0.9,
            )
        ]


def test_train_selection_is_deterministic_bounded_and_disjoint() -> None:
    """Train sampling enforces the 100-200 range and never touches dev/test."""
    corpus = _corpus()
    first = select_train_cases(corpus, count=100, seed=7)
    second = select_train_cases(corpus, count=100, seed=7)
    assert [case.article_id for case in first] == [case.article_id for case in second]
    assert len(first) == 100
    assert all(case.split is CodiEspSplit.TRAIN for case in first)
    assert all(case.article_id.startswith("train-") for case in first)
    with pytest.raises(ValueError, match="between 100 and 200"):
        select_train_cases(corpus, count=99)
    with pytest.raises(ValueError, match="between 100 and 200"):
        select_train_cases(corpus, count=201)


def _package():
    rows = []
    for index in range(12):
        patient = f"train-{index:03d}"
        correct = index % 3 != 0
        rows.append(
            StratifiedCoderRow(
                row=_row(patient, correct=correct, risky=not correct),
                stratum=MondrianStratum(
                    quality=QualityBucket.HIGH,
                    criticality=CriticalityStratum.CRITICAL,
                ),
                quality_score=0.9,
            )
        )
    weights, calibration, metrics, _artifact, _samples, _oof = fit_recalibrated_coder(
        rows, quality_threshold=0.5, alpha=0.1
    )
    train = TrainSelection(
        split="train",
        notes=100,
        article_ids=tuple(f"train-{index:03d}" for index in range(100)),
        ids_sha256="a" * 64,
        seed=1,
    )
    trigger = evaluate_trigger(RecalibrationTriggerMetrics(review_volume=1.0))
    return CoderRecalibrationPackage(
        model_id="test-coder",
        coder=weights,
        calibration=calibration,
        train=train,
        trigger=trigger,
        scorer=metrics,
    )


def test_package_registry_round_trips_and_promotes(tmp_path: Path) -> None:
    """Register, promote and load a package through a local MLflow store."""
    package = _package()
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    registry = CoderModelRegistry(tracking_uri=uri, experiment="test-recal")
    registered = registry.register(package, alias="candidate")
    assert registered.version == "1"
    assert registered.package_sha256 == package_digest(package)
    registry.promote(registered.version, alias="production")
    loaded = registry.load("production")
    assert loaded.package == package
    assert loaded.package_sha256 == package_digest(package)


def test_package_file_detects_tampering(tmp_path: Path) -> None:
    """A modified payload fails the SHA-256 seal."""
    package = _package()
    path = write_package(package, tmp_path / "package.json")
    assert read_package(path).package == package
    original = path.read_text(encoding="utf-8")
    text = original.replace('"alpha": 0.1', '"alpha": 0.2')
    assert text != original
    path.write_text(text, encoding="utf-8")
    with pytest.raises(CoderRegistryError, match="integrity"):
        read_package(path)


def test_run_recalibration_end_to_end_offline() -> None:
    """Train refit, dev Pareto and per-stratum coverage replay with no network."""
    terminology = Terminology(ENTRIES, SOURCE)
    index = CodeIndex(terminology)
    corpus = _corpus()
    report, package = run_recalibration(
        corpus=corpus,
        index=index,
        retriever=_I10Retriever(index),
        reranker=CodeReranker(index),
        quality_threshold=0.5,
        train_notes=100,
        alpha=0.1,
        alphas=(0.05, 0.1, 0.2),
        folds=5,
        idf_floor=0.0,
        trigger_metrics=RecalibrationTriggerMetrics(review_volume=1.0),
    )
    assert report.trigger.triggered is True
    assert package is not None
    assert report.train is not None and report.train.notes == 100
    assert report.coverage is not None
    assert report.coverage.fields > 0
    assert len(report.coverage.strata) == 4
    assert report.pareto is not None
    assert report.pareto.operating is not None
    assert report.pareto.points
    assert report.scorer_dev is not None
    assert report.version == OOD_RECALIBRATED_CODER_VERSION


def test_recalibration_cli_defaults_and_validation() -> None:
    """The new eval subcommand parses its defaults and rejects bad settings."""
    parsed = build_parser().parse_args(["codiesp-recalibrate"])
    assert parsed.command == "codiesp-recalibrate"
    assert parsed.train_notes == 150
    assert parsed.alpha == 0.1
    assert parsed.reviewer_error_rate == 0.0
    assert parsed.split == "dev"
    assert main(["codiesp-recalibrate", "--train-notes", "50"]) == 2
    assert main(["codiesp-recalibrate", "--folds", "1"]) == 2
    assert main(["codiesp-recalibrate", "--reviewer-error-rate", "1.0"]) == 2
