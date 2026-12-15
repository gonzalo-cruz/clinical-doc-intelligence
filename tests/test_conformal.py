"""Tests for the Mondrian conformal contract (F3-01).

The arithmetic is pure, so most cases are built from synthetic samples. The
two branches the Gate 2 calendar note calls out get explicit coverage: a
stratum whose calibration fields were all correct (no division by zero, zero
risk, finite threshold) and a stratum with no calibration fields (uncalibrated,
everything escalated, no ``NaN``). A real rendered note pins the quality proxy
to the pipeline's own segmenter.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from clinical_degradations import TextClass, TransformKind

from cdi.conformal.calibration import (
    CalibrationSample,
    Decision,
    MondrianCalibration,
    StratumCalibration,
    calibrate,
    decision_for,
    error_budget,
    risk_controlled_threshold,
    threshold_for,
)
from cdi.conformal.degradation import (
    degradation_scope_by_document,
    evaluate_degradation_classes,
)
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import (
    FieldOutcome,
    bootstrap_coverage,
    collect_calibration_samples,
    collect_outcomes,
    evaluate_strata,
)
from cdi.conformal.policy import summarize_review_policy
from cdi.conformal.quality import (
    QualityBucket,
    quality_bucket,
    quality_score,
    quality_signals,
)
from cdi.conformal.report import ConformalReport, write_conformal_report
from cdi.conformal.scores import MondrianStratum, nonconformity_score
from cdi.eval.harness import VariantField
from cdi.eval.predictions import Variant
from cdi.eval.splits import SplitName
from cdi.extract import (
    ClinicalRecord,
    CriticalityStratum,
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
)
from cdi.ingest import GroundTruthDocument, GroundTruthField, flatten_record
from cdi.render import render_document

FIXTURES = Path(__file__).parent / "fixtures"
HIGH_CRITICAL = MondrianStratum(QualityBucket.HIGH, CriticalityStratum.CRITICAL)
HIGH_NON = MondrianStratum(QualityBucket.HIGH, CriticalityStratum.NON_CRITICAL)
LOW_CRITICAL = MondrianStratum(QualityBucket.LOW, CriticalityStratum.CRITICAL)
LOW_NON = MondrianStratum(QualityBucket.LOW, CriticalityStratum.NON_CRITICAL)
ALL_STRATA = (HIGH_CRITICAL, HIGH_NON, LOW_CRITICAL, LOW_NON)


def _samples(
    scores: list[float],
    *,
    wrong: frozenset[int] = frozenset(),
) -> list[CalibrationSample]:
    """Build labelled calibration samples, marking the given indices wrong."""
    return [
        CalibrationSample(score=score, correct=index not in wrong)
        for index, score in enumerate(scores)
    ]


def _calibration(
    samples: dict[MondrianStratum, list[CalibrationSample]] | None = None,
    *,
    alpha: float = 0.1,
) -> MondrianCalibration:
    """Fit an artifact on the supplied samples, defaulting to all-correct."""
    if samples is None:
        samples = {
            stratum: _samples([index / 20 for index in range(10)])
            for stratum in ALL_STRATA
        }
    return calibrate(
        samples,
        alpha=alpha,
        quality_threshold=0.5,
        calibration_split="calibration",
        calibration_run="synthetic",
        calibration_documents=10,
        quality_proxy="test-proxy",
        score_version="test-score",
    )


def _graded_calibration(alpha: float = 0.1) -> MondrianCalibration:
    """Twenty-one fields per stratum with two wrong past a one-error budget.

    At alpha 0.1 with n = 21 the budget is one accepted error, so the wrong
    field at 0.5 caps the threshold there and the wrong field at 0.6, like
    everything above 0.5, escalates.
    """
    scores = [0.0] * 19 + [0.5, 0.6]
    return _calibration(
        {
            stratum: _samples(scores, wrong=frozenset({19, 20}))
            for stratum in ALL_STRATA
        },
        alpha=alpha,
    )


def _field(
    presence: Presence = Presence.PRESENT,
    *,
    resource_type: ResourceType = ResourceType.CONDITION,
    field_path: str = "code",
    value: str | None = "asma",
    evidence_text: str = "asma",
) -> ExtractedField:
    """Build one extraction field for the score tests."""
    evidence = (
        None
        if evidence_text == ""
        else EvidenceSpan(text=evidence_text, start=0, end=len(evidence_text))
    )
    return ExtractedField(
        resource_type=resource_type,
        field_path=field_path,
        presence=presence,
        value=None if presence is Presence.ABSENT else value,
        evidence=None if presence is Presence.ABSENT else evidence,
    )


def _outcome(
    document_id: str,
    stratum: MondrianStratum,
    score: float,
    correct: bool,
    *,
    variant: str | None = None,
) -> FieldOutcome:
    """Build one scored field outcome."""
    return FieldOutcome(
        document_id=document_id,
        stratum=stratum,
        score=score,
        correct=correct,
        variant=variant,
    )


@pytest.mark.parametrize(
    ("fields", "alpha", "expected"),
    [
        (0, 0.1, -1),
        (1, 0.1, -1),
        (9, 0.1, 0),
        (10, 0.1, 0),
        (19, 0.1, 1),
        (99, 0.1, 9),
        (9, 0.3, 2),
        (9, 0.05, -1),
        (19, 0.05, 0),
        (9, 0.2, 1),
    ],
)
def test_error_budget_matches_the_finite_sample_bound(
    fields: int, alpha: float, expected: int
) -> None:
    """The budget is ``floor(alpha * (n + 1) - 1)`` without float drift."""
    assert error_budget(fields, alpha) == expected


@pytest.mark.parametrize("fields", [-1])
def test_error_budget_rejects_negative_sizes(fields: int) -> None:
    """A negative population is a caller bug, not an empty stratum."""
    with pytest.raises(ValueError):
        error_budget(fields, 0.1)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.1])
def test_error_budget_rejects_out_of_range_alpha(alpha: float) -> None:
    """Alpha must be an error budget strictly inside (0, 1)."""
    with pytest.raises(ValueError):
        error_budget(10, alpha)


def test_risk_control_takes_the_largest_threshold_within_budget() -> None:
    """One wrong field at 0.5 caps the threshold there at alpha 0.1."""
    samples = _samples([0.0] * 19 + [0.5, 0.6], wrong=frozenset({19, 20}))

    threshold = risk_controlled_threshold(samples, alpha=0.1)

    assert threshold == pytest.approx(0.5)


def test_risk_control_accepts_everything_on_a_zero_error_stratum() -> None:
    """With no accepted error to spend, every field is safely accepted."""
    samples = _samples([index / 20 for index in range(10)])

    assert risk_controlled_threshold(samples, alpha=0.1) == 1.0


def test_risk_control_is_uncalibrated_when_even_the_empty_set_fails() -> None:
    """``1 / (n + 1) > alpha`` leaves no threshold to certify."""
    samples = _samples([0.1, 0.2, 0.3])

    assert risk_controlled_threshold(samples, alpha=0.1) is None


def test_risk_control_keeps_the_empty_set_just_below_the_smallest_score() -> None:
    """A wrong minimum with a zero-error budget is not accepted."""
    samples = _samples(
        [0.1] + [0.2 + index / 100 for index in range(8)],
        wrong=frozenset({0}),
    )

    threshold = risk_controlled_threshold(samples, alpha=0.1)

    assert threshold is not None
    assert threshold < 0.1
    assert math.nextafter(threshold, math.inf) == pytest.approx(0.1)


def test_error_budget_does_not_round_an_alpha_up() -> None:
    """A value just below a decimal boundary stays below it."""
    below = math.nextafter(0.1, 0.0)
    samples = _samples([index / 20 for index in range(9)])

    assert error_budget(9, below) == -1
    assert risk_controlled_threshold(samples, alpha=below) is None


def test_risk_control_escalates_all_when_the_only_threshold_is_negative() -> None:
    """A wrong zero-scored minimum leaves no threshold inside [0, 1]."""
    samples = _samples(
        [0.0] + [0.2 + index / 100 for index in range(8)],
        wrong=frozenset({0}),
    )

    assert risk_controlled_threshold(samples, alpha=0.1) is None


def test_calibration_records_the_budget_and_accepted_errors() -> None:
    """The artifact shows the empirical loss the threshold actually spent."""
    calibration = _graded_calibration()

    row = calibration.row(HIGH_CRITICAL)

    assert row.fields == 21
    assert row.allowed_errors == 1
    assert row.threshold == pytest.approx(0.5)
    assert row.accepted == 20
    assert row.errors == 1


def test_uniform_calibration_keeps_the_default_budget_everywhere() -> None:
    """Omitting the decoupled budget leaves every stratum on ``alpha``."""
    calibration = _calibration(alpha=0.1)

    assert calibration.non_critical_alpha is None
    assert calibration.alpha_for(CriticalityStratum.CRITICAL) == 0.1
    assert calibration.alpha_for(CriticalityStratum.NON_CRITICAL) == 0.1


def test_decoupled_calibration_uses_a_budget_per_criticality() -> None:
    """Critical and non-critical strata can spend different error budgets."""
    scores = [0.0] * 19 + [0.5, 0.6]
    samples = {
        stratum: _samples(scores, wrong=frozenset({19, 20})) for stratum in ALL_STRATA
    }
    calibration = calibrate(
        samples,
        alpha=0.05,
        non_critical_alpha=0.2,
        quality_threshold=0.5,
        calibration_split="calibration",
        calibration_run="synthetic",
        calibration_documents=10,
        quality_proxy="test-proxy",
        score_version="test-score",
    )

    assert calibration.alpha == 0.05
    assert calibration.non_critical_alpha == 0.2
    assert calibration.alpha_for(CriticalityStratum.CRITICAL) == 0.05
    assert calibration.alpha_for(CriticalityStratum.NON_CRITICAL) == 0.2
    assert calibration.target_coverage_for(
        CriticalityStratum.CRITICAL
    ) == pytest.approx(0.95)
    assert calibration.target_coverage_for(
        CriticalityStratum.NON_CRITICAL
    ) == pytest.approx(0.8)

    critical = calibration.row(HIGH_CRITICAL)
    non_critical = calibration.row(HIGH_NON)
    assert critical.allowed_errors == 0
    assert critical.threshold == pytest.approx(0.0)
    assert non_critical.allowed_errors == 3
    assert non_critical.threshold == pytest.approx(1.0)


def test_decoupled_calibration_reports_a_target_per_stratum() -> None:
    """Coverage rows read their own criticality's budget, not only ``alpha``."""
    scores = [0.0] * 19 + [0.5, 0.6]
    samples = {
        stratum: _samples(scores, wrong=frozenset({19, 20})) for stratum in ALL_STRATA
    }
    calibration = calibrate(
        samples,
        alpha=0.05,
        non_critical_alpha=0.2,
        quality_threshold=0.5,
        calibration_split="calibration",
        calibration_run="synthetic",
        calibration_documents=10,
        quality_proxy="test-proxy",
        score_version="test-score",
    )

    rows = evaluate_strata([], calibration)
    by_label = {row.label: row for row in rows}

    assert by_label[HIGH_CRITICAL.label].target_coverage == pytest.approx(0.95)
    assert by_label[HIGH_NON.label].target_coverage == pytest.approx(0.8)


@pytest.mark.parametrize("non_critical_alpha", [0.0, 1.0, -0.1, 1.5])
def test_calibration_rejects_an_out_of_range_non_critical_alpha(
    non_critical_alpha: float,
) -> None:
    """A decoupled budget outside (0, 1) has no coverage interpretation."""
    with pytest.raises(ValueError, match="non_critical_alpha"):
        calibrate(
            {},
            alpha=0.1,
            non_critical_alpha=non_critical_alpha,
            quality_threshold=0.5,
            calibration_split="calibration",
            calibration_run="synthetic",
            calibration_documents=10,
            quality_proxy="test-proxy",
            score_version="test-score",
        )


def test_zero_error_stratum_keeps_a_finite_threshold_and_zero_risk() -> None:
    """A stratum where every field was correct is not degenerate.

    Risk control still yields a finite threshold, nothing is divided by zero,
    and the accepted risk is zero rather than ``NaN``.
    """
    calibration = _calibration()
    outcomes = [
        _outcome(f"doc-{index}", HIGH_CRITICAL, 0.10, True) for index in range(4)
    ]

    report = evaluate_strata(outcomes, calibration)[0]

    assert report.threshold is not None
    assert math.isfinite(report.threshold)
    assert report.risk == 0.0
    assert report.coverage == 1.0
    assert report.accepted_wrong == 0


def test_empty_stratum_is_uncalibrated_and_reviews_every_field() -> None:
    """No calibration fields means no invented threshold: escalate everything."""
    calibration = _calibration({})
    outcome = _outcome("doc-1", LOW_NON, 0.1, False)

    report = next(
        row
        for row in evaluate_strata([outcome], calibration)
        if row.label == LOW_NON.label
    )

    assert threshold_for(calibration, LOW_NON) is None
    assert decision_for(calibration, LOW_NON, 0.1) is Decision.REVIEW
    assert report.fields == 1
    assert report.accepted == 0
    assert report.coverage == 1.0
    assert report.auto_acceptance == 0.0
    assert report.risk is None
    assert report.meets_threshold is True


def test_too_few_fields_to_certify_a_threshold_is_uncalibrated() -> None:
    """``1 / (n + 1) > alpha`` has no threshold; the policy must not guess one."""
    calibration = _calibration({stratum: _samples([0.2]) for stratum in ALL_STRATA})

    row = calibration.row(HIGH_CRITICAL)

    assert row.fields == 1
    assert row.allowed_errors == -1
    assert row.threshold is None
    assert decision_for(calibration, HIGH_CRITICAL, 0.2) is Decision.REVIEW


def test_decision_is_inclusive_at_the_threshold() -> None:
    """A score on the threshold is accepted; one above it is reviewed."""
    calibration = _graded_calibration()
    threshold = threshold_for(calibration, HIGH_CRITICAL)

    assert threshold == pytest.approx(0.5)
    assert decision_for(calibration, HIGH_CRITICAL, threshold) is Decision.ACCEPT
    assert decision_for(calibration, HIGH_CRITICAL, threshold + 1e-9) is Decision.REVIEW


def test_coverage_acceptance_and_risk_use_distinct_denominators() -> None:
    """Coverage includes review; acceptance and risk answer different questions."""
    calibration = _graded_calibration()
    outcomes = [
        _outcome("doc-a", HIGH_CRITICAL, 0.0, True),
        _outcome("doc-b", HIGH_CRITICAL, 0.0, False),
        _outcome("doc-c", HIGH_CRITICAL, 1.0, False),
    ]

    report = evaluate_strata(outcomes, calibration)[0]

    assert report.fields == 3
    assert report.accepted == 2
    assert report.reviewed == 1
    assert report.auto_acceptance == pytest.approx(2 / 3)
    assert report.coverage == pytest.approx(2 / 3)
    assert report.risk == pytest.approx(1 / 2)
    assert report.accuracy == pytest.approx(1 / 3)


def test_review_policy_counts_fields_and_note_variants() -> None:
    """The workload counts fields and note variants, not source documents."""
    calibration = _graded_calibration()
    outcomes = [
        _outcome("doc-a", HIGH_CRITICAL, 0.1, True, variant="clean"),
        _outcome("doc-a", HIGH_CRITICAL, 0.6, False, variant="clean"),
        _outcome("doc-a", HIGH_CRITICAL, 0.1, False, variant="degraded"),
        _outcome("doc-b", HIGH_CRITICAL, 0.1, True, variant="clean"),
    ]

    summary = summarize_review_policy(outcomes, calibration)

    assert summary.fields == 4
    assert summary.reviewed_fields == 1
    assert summary.field_review_volume == pytest.approx(0.25)
    # doc-a clean, doc-a degraded and doc-b clean are three notes.
    assert summary.document_variants == 3
    assert summary.reviewed_document_variants == 1
    assert summary.document_review_volume == pytest.approx(1 / 3)
    assert summary.accepted_errors == 1
    assert summary.accepted_error_rate == pytest.approx(0.25)
    assert summary.pooled_within_budget is False


def test_review_policy_reports_a_budget_verdict() -> None:
    """A held-out loss at or below alpha is within budget."""
    calibration = _graded_calibration()
    outcomes = [
        _outcome(f"doc-{index}", HIGH_CRITICAL, 0.1, True, variant="clean")
        for index in range(20)
    ]

    summary = summarize_review_policy(outcomes, calibration)

    assert summary.field_review_volume == 0.0
    assert summary.accepted_errors == 0
    assert summary.pooled_within_budget is True


def test_review_policy_without_outcomes_has_no_rates() -> None:
    """An empty evaluation has no review volume and no budget verdict."""
    summary = summarize_review_policy([], _calibration())

    assert summary.fields == 0
    assert summary.field_review_volume is None
    assert summary.document_variants == 0
    assert summary.document_review_volume is None
    assert summary.accepted_error_rate is None
    assert summary.pooled_within_budget is None


def test_review_policy_escalates_every_field_of_an_uncalibrated_stratum() -> None:
    """Without a certified threshold, review volume is the whole stratum."""
    calibration = _calibration({LOW_CRITICAL: []})
    outcomes = [
        _outcome("doc-a", LOW_CRITICAL, 0.0, True, variant="clean"),
        _outcome("doc-b", LOW_CRITICAL, 0.0, True, variant="degraded"),
    ]

    summary = summarize_review_policy(outcomes, calibration)

    assert summary.reviewed_fields == summary.fields
    assert summary.field_review_volume == 1.0
    assert summary.reviewed_document_variants == 2
    assert summary.accepted_errors == 0


def test_bootstrap_replays_with_the_same_seed() -> None:
    """A fixed seed makes the interval part of the deterministic report."""
    calibration = _calibration()
    outcomes = [
        _outcome(f"doc-{index}", HIGH_CRITICAL, 0.0 if index % 2 else 0.9, True)
        for index in range(20)
    ]

    first = bootstrap_coverage(outcomes, calibration, resamples=200, seed=7)
    second = bootstrap_coverage(outcomes, calibration, resamples=200, seed=7)

    assert first == second
    assert first is not None
    assert 0.0 <= first.low <= first.high <= 1.0


def test_bootstrap_returns_none_for_an_empty_stratum() -> None:
    """An empty stratum has no interval, not a zero-width one."""
    assert bootstrap_coverage([], _calibration()) is None


def test_quality_threshold_bucket_is_inclusive_on_the_high_side() -> None:
    """A note exactly at the cutoff is clean, like an accepted score."""
    assert quality_bucket(0.84, 0.84) is QualityBucket.HIGH
    assert quality_bucket(0.8399, 0.84) is QualityBucket.LOW


def _render_note(language: Language = Language.ES) -> str:
    """Render the committed clinical fixture as a clean note."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    record = ClinicalRecord.model_validate(payload)
    document = flatten_record(record, "syn-es-conformal")
    return render_document(document, language).text


def test_clean_note_scores_high_and_damaged_note_scores_low() -> None:
    """The template-free proxy reads noise, not the degradation label or headers."""
    clean = _render_note()
    damaged = "Ã‚Â Informe de alta hospitalaria\n\n" + "daÃ±o " * 40

    clean_signals = quality_signals(clean, Language.ES)
    damaged_signals = quality_signals(damaged, Language.ES)

    assert clean_signals.ocr_noise == pytest.approx(0.0)
    assert clean_signals.character_noise == pytest.approx(0.0)
    assert clean_signals.score > 0.8
    assert damaged_signals.character_noise > 0.5
    assert damaged_signals.score < 0.7
    assert quality_score(clean, Language.ES) > quality_score(damaged, Language.ES)


def test_template_free_proxy_does_not_require_discharge_summary_headers() -> None:
    """Real headerless prose scores high; noise components are observable."""
    prose = (
        "Mujer de 29 años con antecedentes de ulcus duodenal y estreñimiento "
        "que consulta por dolor en fosa renal derecha compatible con crisis "
        "renoureteral. No antecedentes de nefrolitiasis ni hematuria. La "
        "ecografía objetiva ectasia pielocalicial renal derecha. " * 4
    )
    signals = quality_signals(prose, Language.ES)
    assert signals.score > 0.8
    assert signals.ocr_noise == pytest.approx(0.0)
    assert signals.character_noise == pytest.approx(0.0)

    ocr = quality_signals(prose + " Atria1 mi9rana l0s 5O ml 2O24.", Language.ES)
    assert ocr.ocr_noise > 0.0
    assert ocr.score < signals.score

    mojibake = quality_signals(prose.replace("a", "Ã¡", 40), Language.ES)
    assert mojibake.character_noise > 0.0
    assert mojibake.score < signals.score


def test_nonconformity_score_worsens_as_note_quality_drops() -> None:
    """A worse note makes the same claim more suspicious."""
    field = _field()

    clean = nonconformity_score(field, quality=0.95)
    damaged = nonconformity_score(field, quality=0.1)

    assert 0.0 <= clean <= damaged <= 1.0


def test_abstaining_and_negating_score_above_asserting_a_value() -> None:
    """A missed (absent) field and a negation are riskier than a value."""
    present = nonconformity_score(_field(Presence.PRESENT), quality=0.9)
    negated = nonconformity_score(_field(Presence.NEGATED), quality=0.9)
    absent = nonconformity_score(None, quality=0.9)

    assert present < absent < negated


def test_score_rejects_a_quality_outside_the_unit_interval() -> None:
    """A quality proxy outside [0, 1] is a caller bug."""
    with pytest.raises(ValueError):
        nonconformity_score(_field(), quality=1.2)


def test_calibration_rejects_a_duplicated_or_missing_stratum() -> None:
    """The artifact always carries each of the four strata exactly once."""
    calibration = _calibration()
    payload = calibration.model_dump(mode="json")
    payload["strata"][0] = dict(payload["strata"][1])

    with pytest.raises(ValueError):
        type(calibration).model_validate(payload)


def test_report_writes_stable_json_and_markdown(tmp_path: Path) -> None:
    """The artifact bundles the calibration and the four coverage rows."""
    calibration = _calibration()
    outcomes = [
        _outcome(f"doc-{index}", HIGH_CRITICAL, 0.1, index % 3 != 0)
        for index in range(12)
    ]
    strata = evaluate_strata(outcomes, calibration, confidence=0.90)
    report = ConformalReport(
        alpha=calibration.alpha,
        target_coverage=calibration.target_coverage,
        quality_threshold=calibration.quality_threshold,
        quality_proxy=calibration.quality_proxy,
        score_version=calibration.score_version,
        calibration=calibration,
        confidence=0.90,
        evaluation_split="dev",
        evaluation_run="synthetic",
        documents=12,
        fields=len(outcomes),
        strata=strata,
        all_strata_meet_threshold=None,
    )

    json_path, markdown_path = write_conformal_report(report, tmp_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["score_version"] == "test-score"
    assert len(payload["strata"]) == 4
    assert payload["strata"][0]["quality"] == "high"
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Mondrian conformal coverage" in markdown
    assert "90% CI" in markdown
    assert "95% CI" not in markdown
    assert "high/critical" in markdown
    assert "low/non_critical" in markdown


def test_report_renders_the_review_policy_at_the_budget(tmp_path: Path) -> None:
    """The artifact carries both workload numbers and the budget caveat."""
    calibration = _graded_calibration()
    outcomes = [
        _outcome("doc-a", HIGH_CRITICAL, 0.1, True, variant="clean"),
        _outcome("doc-a", HIGH_CRITICAL, 0.6, False, variant="clean"),
        _outcome("doc-a", HIGH_CRITICAL, 0.1, False, variant="degraded"),
        _outcome("doc-b", HIGH_CRITICAL, 0.1, True, variant="clean"),
    ]
    report = ConformalReport(
        alpha=calibration.alpha,
        target_coverage=calibration.target_coverage,
        quality_threshold=calibration.quality_threshold,
        quality_proxy=calibration.quality_proxy,
        score_version=calibration.score_version,
        calibration=calibration,
        confidence=0.90,
        evaluation_split="dev",
        evaluation_run="synthetic",
        documents=2,
        fields=len(outcomes),
        strata=evaluate_strata(outcomes, calibration, confidence=0.90),
        all_strata_meet_threshold=None,
        policy=summarize_review_policy(outcomes, calibration),
    )

    json_path, markdown_path = write_conformal_report(report, tmp_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["policy"]["fields"] == 4
    assert payload["policy"]["document_variants"] == 3
    assert payload["policy"]["pooled_within_budget"] is False
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "## Review policy at the error budget" in markdown
    assert "| Fields | 1 | 4 | 25.0% |" in markdown
    assert "| Document variants | 1 | 3 | 33.3% |" in markdown
    assert "ABOVE budget" in markdown
    assert "oracle minimum" in markdown


def test_stratum_calibration_label_is_stable() -> None:
    """Artifacts are keyed by ``quality/criticality``."""
    row = StratumCalibration(
        quality=QualityBucket.LOW,
        criticality=CriticalityStratum.NON_CRITICAL,
        fields=10,
        allowed_errors=0,
        accepted=10,
        errors=0,
        threshold=1.0,
    )

    assert row.label == "low/non_critical"


def _fake_split_ground_truth(field: object, variant_label: object, text: str) -> object:
    """Build the duck-typed slice of ``SplitGroundTruth`` the collector reads."""
    from types import SimpleNamespace

    entry = SimpleNamespace(document_id="doc-1", language=Language.EN)
    document = GroundTruthDocument(document_id="doc-1", fields=[field])
    return SimpleNamespace(
        manifest=SimpleNamespace(documents=[entry]),
        documents={"doc-1": document},
        texts={"doc-1": {Variant.CLEAN: text}},
        labels={"doc-1": {Variant.CLEAN: (variant_label,)}},
        languages={"doc-1": Language.EN},
    )


def test_failed_document_earns_no_credit_for_absent_labels() -> None:
    """A missing prediction is a failure, not a correct claim of absence."""
    from cdi.eval.predictions import Variant

    field = GroundTruthField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.ABSENT,
    )
    label = VariantField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.ABSENT,
    )
    ground_truth = _fake_split_ground_truth(field, label, "Patient: none\n")

    outcomes = collect_outcomes(
        ground_truth,  # type: ignore[arg-type]
        {},
        Variant.CLEAN,
        _calibration(),
    )

    assert len(outcomes) == 1
    assert outcomes[0].correct is False


def test_review_policy_keeps_a_failed_document_in_both_denominators() -> None:
    """A document with no extraction stays in the field and note counts."""
    from cdi.eval.predictions import Variant

    field = GroundTruthField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.PRESENT,
        value="Ana",
    )
    label = VariantField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.PRESENT,
        span=EvidenceSpan(text="Ana", start=0, end=3),
    )
    ground_truth = _fake_split_ground_truth(field, label, "Ana")

    outcomes = collect_outcomes(
        ground_truth,  # type: ignore[arg-type]
        {},
        Variant.CLEAN,
        _calibration(),
    )
    summary = summarize_review_policy(outcomes, _calibration())

    assert outcomes[0].variant == "clean"
    assert summary.fields == 1
    assert summary.document_variants == 1
    assert summary.accepted_errors == 1
    assert summary.pooled_within_budget is False


def test_malformed_evidence_span_is_rejected() -> None:
    """Conformal scoring reuses the harness span check instead of trusting it."""
    from cdi.eval.predictions import Variant

    field = GroundTruthField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.PRESENT,
        value="Ana",
    )
    label = VariantField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.PRESENT,
        span=EvidenceSpan(text="Ana", start=0, end=3),
    )
    ground_truth = _fake_split_ground_truth(field, label, "Ana")
    prediction = DocumentExtraction(
        document_id="doc-1",
        language=Language.EN,
        fields=[
            ExtractedField(
                resource_type=ResourceType.PATIENT,
                field_path="name",
                presence=Presence.PRESENT,
                value="Ana",
                evidence=EvidenceSpan(text="Ana", start=1, end=4),
            )
        ],
    )

    with pytest.raises(ConformalError):
        collect_outcomes(
            ground_truth,  # type: ignore[arg-type]
            {"doc-1": prediction},
            Variant.CLEAN,
            _calibration(),
        )


def test_alpha_at_the_tolerance_boundary_is_vacuous_not_a_crash() -> None:
    """Alpha 0.95 makes the Gate 3 margin zero; the row must still validate."""
    calibration = _calibration(alpha=0.95)
    outcome = _outcome("doc-1", HIGH_CRITICAL, 0.0, True)

    report = evaluate_strata([outcome], calibration)[0]

    assert report.threshold_margin == pytest.approx(0.0, abs=1e-12)
    assert report.meets_threshold is True


def test_fabricated_claim_enters_as_a_wrong_outcome() -> None:
    """A claim at an unlabelled instance cannot inflate coverage."""
    field = GroundTruthField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.PRESENT,
        value="Ana",
    )
    label = VariantField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.PRESENT,
        span=EvidenceSpan(text="Ana", start=0, end=3),
    )
    ground_truth = _fake_split_ground_truth(field, label, "asma")
    prediction = DocumentExtraction(
        document_id="doc-1",
        language=Language.EN,
        fields=[
            ExtractedField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                presence=Presence.PRESENT,
                value="asma",
                evidence=EvidenceSpan(text="asma", start=0, end=4),
            )
        ],
    )

    outcomes = collect_outcomes(
        ground_truth,  # type: ignore[arg-type]
        {"doc-1": prediction},
        Variant.CLEAN,
        _calibration(),
    )

    fabricated = [
        outcome
        for outcome in outcomes
        if outcome.stratum.criticality is CriticalityStratum.CRITICAL
    ]
    assert len(outcomes) == 2
    assert len(fabricated) == 1
    assert fabricated[0].correct is False


def test_failed_document_is_a_wrong_calibration_sample() -> None:
    """Calibration shares coverage's rule: silence is failure, not absence."""
    field = GroundTruthField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.ABSENT,
    )
    label = VariantField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.ABSENT,
    )
    ground_truth = _fake_split_ground_truth(field, label, "Patient: none\n")

    samples = collect_calibration_samples(
        ground_truth,  # type: ignore[arg-type]
        {},
        Variant.CLEAN,
        0.5,
    )

    values = [sample for group in samples.values() for sample in group]
    assert len(values) == 1
    assert values[0].correct is False


def test_fabricated_claim_is_a_wrong_calibration_sample() -> None:
    """Calibration cannot reward a claim the label log never stated."""
    field = GroundTruthField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.PRESENT,
        value="Ana",
    )
    label = VariantField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=Presence.PRESENT,
        span=EvidenceSpan(text="Ana", start=0, end=3),
    )
    ground_truth = _fake_split_ground_truth(field, label, "asma")
    prediction = DocumentExtraction(
        document_id="doc-1",
        language=Language.EN,
        fields=[
            ExtractedField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                presence=Presence.PRESENT,
                value="asma",
                evidence=EvidenceSpan(text="asma", start=0, end=4),
            )
        ],
    )

    samples = collect_calibration_samples(
        ground_truth,  # type: ignore[arg-type]
        {"doc-1": prediction},
        Variant.CLEAN,
        0.5,
    )

    fabricated = [
        sample
        for stratum, group in samples.items()
        if stratum.criticality is CriticalityStratum.CRITICAL
        for sample in group
    ]
    assert len(fabricated) == 1
    assert fabricated[0].correct is False


def _glue_ground_truth() -> object:
    """A one-document, ten-field split exercising the fit/evaluate glue."""
    from types import SimpleNamespace

    text = " ".join(["Ana"] * 10)
    fields = [
        GroundTruthField(
            resource_type=ResourceType.PATIENT,
            field_path="name",
            occurrence_index=index,
            presence=Presence.PRESENT,
            value="Ana",
        )
        for index in range(10)
    ]
    labels = tuple(
        VariantField(
            resource_type=ResourceType.PATIENT,
            field_path="name",
            occurrence_index=index,
            presence=Presence.PRESENT,
            span=EvidenceSpan(text="Ana", start=4 * index, end=4 * index + 3),
        )
        for index in range(10)
    )
    document = GroundTruthDocument(document_id="doc-1", fields=fields)
    entry = SimpleNamespace(document_id="doc-1", language=Language.EN)
    return SimpleNamespace(
        manifest=SimpleNamespace(
            documents=[entry],
            document_count=1,
            split=SplitName.CALIBRATION,
        ),
        documents={"doc-1": document},
        texts={"doc-1": {Variant.CLEAN: text, Variant.DEGRADED: text}},
        labels={"doc-1": {Variant.CLEAN: labels, Variant.DEGRADED: labels}},
        languages={"doc-1": Language.EN},
    )


def _glue_prediction() -> DocumentExtraction:
    """The extraction the glue test scores: all ten fields correct."""
    return DocumentExtraction(
        document_id="doc-1",
        language=Language.EN,
        fields=[
            ExtractedField(
                resource_type=ResourceType.PATIENT,
                field_path="name",
                occurrence_index=index,
                presence=Presence.PRESENT,
                value="Ana",
                evidence=EvidenceSpan(text="Ana", start=4 * index, end=4 * index + 3),
            )
            for index in range(10)
        ],
    )


def test_fit_and_evaluate_glue_produces_a_replayable_report() -> None:
    """The fit/evaluate path runs end to end on a tiny run without the CLI."""
    from types import SimpleNamespace

    from cdi.conformal.fit import evaluate_conformal, fit_calibration

    ground_truth = _glue_ground_truth()
    predictions = {Variant.CLEAN: {"doc-1": _glue_prediction()}}
    calibration = fit_calibration(
        ground_truth,  # type: ignore[arg-type]
        SimpleNamespace(split=SplitName.CALIBRATION, run_id="cal-run"),  # type: ignore[arg-type]
        predictions,
        alpha=0.1,
    )

    report = evaluate_conformal(
        calibration,
        ground_truth,  # type: ignore[arg-type]
        SimpleNamespace(split=SplitName.DEV, run_id="eval-run"),  # type: ignore[arg-type]
        predictions,
        resamples=10,
        seed=3,
    )

    assert report.fields == 10
    assert report.documents == 1
    assert report.all_strata_meet_threshold is None
    high_non = next(row for row in report.strata if row.label == "high/non_critical")
    assert high_non.fields == 10
    assert high_non.coverage == 1.0
    assert high_non.risk == 0.0
    assert report.policy is not None
    assert report.policy.fields == report.fields
    assert report.policy.reviewed_fields == sum(row.reviewed for row in report.strata)


def test_load_run_rejects_a_run_from_another_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The glue refuses to calibrate on a split the run did not target."""
    from types import SimpleNamespace

    from cdi.conformal import fit as fit_module

    ground_truth = _glue_ground_truth()
    monkeypatch.setattr(fit_module, "load_split_ground_truth", lambda _: ground_truth)
    monkeypatch.setattr(
        fit_module,
        "load_prediction_run",
        lambda _: SimpleNamespace(split=SplitName.DEV, run_id="dev-run"),
    )

    with pytest.raises(ConformalError):
        fit_module.load_run(tmp_path, tmp_path)


def _degradation_ground_truth(*, lexical_unreadable: bool = False) -> object:
    """Two degraded documents, each carrying one distinct degradation class."""
    from types import SimpleNamespace

    entries = []
    documents = {}
    texts = {}
    labels = {}
    for document_id, text_class in (
        ("doc-lexical", TextClass.LEXICAL),
        ("doc-structural", TextClass.STRUCTURAL_LOSS),
    ):
        targeted = text_class is TextClass.LEXICAL
        target = (
            SimpleNamespace(
                resource_type=ResourceType.PATIENT,
                field_path="name",
                occurrence_index=0,
            )
            if targeted
            else None
        )
        kind = TransformKind.SHORTHAND if targeted else TransformKind.SECTION_DROP
        entries.append(
            SimpleNamespace(
                document_id=document_id,
                language=Language.EN,
                transforms=[
                    SimpleNamespace(text_class=text_class, target=target, kind=kind)
                ],
            )
        )
        documents[document_id] = GroundTruthDocument(
            document_id=document_id,
            fields=[
                GroundTruthField(
                    resource_type=ResourceType.PATIENT,
                    field_path="name",
                    presence=Presence.PRESENT,
                    value="Ana",
                )
            ],
        )
        texts[document_id] = {Variant.CLEAN: "Ana", Variant.DEGRADED: "Ana"}
        labels[document_id] = {
            Variant.CLEAN: (
                VariantField(
                    resource_type=ResourceType.PATIENT,
                    field_path="name",
                    presence=Presence.PRESENT,
                    span=EvidenceSpan(text="Ana", start=0, end=3),
                ),
            ),
            Variant.DEGRADED: (
                VariantField(
                    resource_type=ResourceType.PATIENT,
                    field_path="name",
                    presence=Presence.PRESENT,
                    span=EvidenceSpan(text="Ana", start=0, end=3),
                    unreadable=lexical_unreadable and targeted,
                ),
            ),
        }
    return SimpleNamespace(
        manifest=SimpleNamespace(documents=entries),
        documents=documents,
        texts=texts,
        labels=labels,
        languages={entry.document_id: Language.EN for entry in entries},
    )


def _degradation_prediction(document_id: str) -> DocumentExtraction:
    """A correct extraction for one patient name field."""
    return DocumentExtraction(
        document_id=document_id,
        language=Language.EN,
        fields=[
            ExtractedField(
                resource_type=ResourceType.PATIENT,
                field_path="name",
                presence=Presence.PRESENT,
                value="Ana",
                evidence=EvidenceSpan(text="Ana", start=0, end=3),
            )
        ],
    )


def test_degradation_scope_follows_field_targets_and_document_wide_edits() -> None:
    """A targeted class names instances; a target-less class names the document."""
    from cdi.eval.scoring import FieldInstance

    scopes = degradation_scope_by_document(_degradation_ground_truth())  # type: ignore[arg-type]

    name = FieldInstance(ResourceType.PATIENT, "name", 0)
    assert scopes["doc-lexical"] == {TextClass.LEXICAL: frozenset({name})}
    assert scopes["doc-structural"] == {TextClass.STRUCTURAL_LOSS: None}


def test_degradation_diagnostic_uses_each_class_scope() -> None:
    """A targeted class scores edited fields; a wide class scores the document."""
    ground_truth = _degradation_ground_truth()
    predictions = {
        Variant.DEGRADED: {"doc-lexical": _degradation_prediction("doc-lexical")},
        Variant.CLEAN: {
            document_id: _degradation_prediction(document_id)
            for document_id in ("doc-lexical", "doc-structural")
        },
    }

    diagnostic = evaluate_degradation_classes(
        ground_truth,  # type: ignore[arg-type]
        predictions,
        _calibration(),
        resamples=10,
        seed=3,
    )

    assert diagnostic is not None
    assert diagnostic.clean is not None
    assert diagnostic.clean.fields == 2
    assert diagnostic.clean.coverage == 1.0
    assert diagnostic.pooled.fields == 2
    assert diagnostic.pooled.coverage == 0.5

    rows = {row.label: row for row in diagnostic.classes}
    assert len(rows) == len(TextClass)
    assert rows["lexical"].scope == "fields"
    assert rows["lexical"].documents == 1
    assert rows["lexical"].fields == 1
    assert rows["lexical"].coverage == 1.0
    assert rows["lexical"].meets_floor is True
    # The failure to produce doc-structural is a wrong outcome, not absence.
    assert rows["structural_loss"].scope == "document"
    assert rows["structural_loss"].coverage == 0.0
    assert rows["structural_loss"].meets_floor is False
    assert rows["capture"].fields == 0
    assert rows["capture"].coverage is None
    assert rows["capture"].meets_floor is None


def test_degradation_row_counts_unreadable_exclusions() -> None:
    """A targeted field the harness drops is counted, not silently missing."""
    ground_truth = _degradation_ground_truth(lexical_unreadable=True)
    predictions = {
        Variant.DEGRADED: {"doc-lexical": _degradation_prediction("doc-lexical")}
    }

    diagnostic = evaluate_degradation_classes(
        ground_truth,  # type: ignore[arg-type]
        predictions,
        _calibration(),
        resamples=10,
        seed=3,
    )

    assert diagnostic is not None
    rows = {row.label: row for row in diagnostic.classes}
    assert rows["lexical"].fields == 0
    assert rows["lexical"].excluded_unreadable == 1
    assert rows["lexical"].coverage is None
    assert diagnostic.pooled.excluded_unreadable == 1


def test_degradation_diagnostic_is_skipped_without_a_degraded_variant() -> None:
    """A clean-only run has no degradation class to diagnose."""
    assert (
        evaluate_degradation_classes(
            _degradation_ground_truth(),  # type: ignore[arg-type]
            {Variant.CLEAN: {}},
            _calibration(),
        )
        is None
    )


def test_report_renders_the_degradation_diagnostic_table(tmp_path: Path) -> None:
    """The report shows the diagnostic table and its overlap caveat."""
    ground_truth = _degradation_ground_truth()
    predictions = {
        Variant.DEGRADED: {"doc-lexical": _degradation_prediction("doc-lexical")}
    }
    calibration = _calibration()
    diagnostic = evaluate_degradation_classes(
        ground_truth,  # type: ignore[arg-type]
        predictions,
        calibration,
        resamples=10,
        seed=3,
    )
    assert diagnostic is not None
    outcomes = collect_outcomes(
        ground_truth,  # type: ignore[arg-type]
        predictions[Variant.DEGRADED],
        Variant.DEGRADED,
        calibration,
    )
    report = ConformalReport(
        alpha=calibration.alpha,
        target_coverage=calibration.target_coverage,
        quality_threshold=calibration.quality_threshold,
        quality_proxy=calibration.quality_proxy,
        score_version=calibration.score_version,
        calibration=calibration,
        confidence=0.90,
        evaluation_split="dev",
        evaluation_run="synthetic",
        documents=2,
        fields=len(outcomes),
        strata=evaluate_strata(outcomes, calibration, confidence=0.90),
        all_strata_meet_threshold=None,
        degradation=diagnostic,
    )

    json_path, markdown_path = write_conformal_report(report, tmp_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["degradation"]["version"] == "degradation-classes-v1"
    assert len(payload["degradation"]["classes"]) == len(TextClass)
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "## Coverage by degradation class (diagnostic)" in markdown
    assert "| lexical |" in markdown
    assert "rows overlap" in markdown
    assert "FAIL" in markdown
