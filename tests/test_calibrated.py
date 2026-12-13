"""Tests for the out-of-fold calibrated score (F3-08).

The score is a fitted model, so the cases pin the contracts that would silently
invalidate an ablation: the feature buckets, the patient-grouped disjoint folds,
determinism, and the fact that the OOF probability is an error probability
(high means suspicious) inside ``(0, 1)``.
"""

from __future__ import annotations

import pytest

from cdi.conformal.calibrated import (
    DEFAULT_FOLD_SEED,
    FEATURES,
    CalibratedScoreWeights,
    ScoreRow,
    export_calibrated_weights,
    fit_calibrated_score,
    fold_assignment,
    observable_features,
)
from cdi.conformal.evaluation import ScoredField
from cdi.conformal.quality import QualityBucket, QualitySignals
from cdi.conformal.scores import MondrianStratum
from cdi.eval.predictions import Variant
from cdi.eval.scoring import ExpectedField, FieldInstance
from cdi.extract import (
    CriticalityStratum,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
)

HIGH_CRITICAL = MondrianStratum(
    quality=QualityBucket.HIGH,
    criticality=CriticalityStratum.CRITICAL,
)


def _signals(score: float = 0.9, duplicates: int = 0) -> QualitySignals:
    """Return a hand-set quality signal bundle."""
    return QualitySignals(
        segmentation_ok=True,
        structural=1.0,
        cleanliness=1.0,
        duplicate_sections=duplicates,
        score=score,
        section_drop=0,
    )


def _claim(
    value: str | None = "asma",
    *,
    presence: Presence = Presence.PRESENT,
    evidence_text: str | None = None,
    start: int = 0,
) -> ExtractedField:
    """Return one extracted field with an optional evidence span."""
    text = value if evidence_text is None else evidence_text
    evidence = (
        None
        if text is None
        else EvidenceSpan(text=text, start=start, end=start + len(text))
    )
    return ExtractedField(
        resource_type=ResourceType.CONDITION,
        field_path="code",
        presence=presence,
        value=None if presence is Presence.ABSENT else value,
        evidence=evidence,
    )


def _row(
    claim: ExtractedField | None,
    *,
    text: str | None = None,
    signals: QualitySignals | None = None,
    failed: bool = False,
    label: ExpectedField | None = None,
    stratum: MondrianStratum = HIGH_CRITICAL,
) -> ScoredField:
    """Return one evaluator field for feature tests."""
    instance = FieldInstance(ResourceType.CONDITION, "code", 0)
    if label is None:
        label = ExpectedField(
            instance=instance,
            presence=Presence.PRESENT,
            value="asma",
            expected_form="asma",
        )
    return ScoredField(
        document_id="doc-1",
        patient_id="patient-1",
        document_language=Language.ES,
        variant=Variant.DEGRADED,
        stratum=stratum,
        signals=_signals() if signals is None else signals,
        text=text if text is not None else ("" if claim is None else claim.value or ""),
        score=0.1,
        label=label,
        claim=claim,
        failed=failed,
    )


def test_ocr_digits_inside_words_are_flagged() -> None:
    """A digit embedded in an alphabetic token is the capture signal F3-02 found."""
    features = observable_features(_row(_claim(value="mi9rana")))

    assert features["digit_words"] == "one"
    assert features["value_digits"] == "true"
    assert features["edit"] == "exact"


def test_mojibake_is_flagged_and_clean_text_is_not() -> None:
    """Encoding damage is observable in the span; a clean accent is not damage."""
    damaged = observable_features(_row(_claim(value="revisiÃ³n")))
    clean = observable_features(_row(_claim(value="revisión")))

    assert damaged["mojibake"] == "true"
    assert damaged["nonascii"] == "many"
    assert clean["mojibake"] == "false"


def test_missing_claim_is_an_absent_answer_with_na_evidence_features() -> None:
    """A missing claim is scored as an absent answer, not a missing row."""
    features = observable_features(_row(None, failed=True))

    assert features["presence"] == "absent"
    assert features["failed"] == "true"
    assert features["digit_words"] == "na"
    assert features["span_len"] == "na"


def test_span_cutting_a_token_is_midword() -> None:
    """A span that starts inside a word is a boundary anomaly."""
    claim = _claim(value="asma", evidence_text="asma", start=1)
    features = observable_features(_row(claim, text="xasma y"))

    assert features["midword"] == "true"


def test_negation_cue_is_visible_in_the_evidence_clause() -> None:
    """The cue state is the observable consequence of a negation edit."""
    claim = _claim(value="asma", evidence_text="no presenta asma")
    features = observable_features(_row(claim, text="no presenta asma"))

    assert features["negcue"] == "true"


def _score_row(patient: str, correct: bool, **overrides: str) -> ScoreRow:
    """Return one labelled calibration row with a full feature mapping."""
    features = {
        "field": "Condition.code",
        "presence": "present",
        "quality": "high",
        "duplicates": "none",
        "failed": "false",
        "printed": "true",
        "conflict": "false",
        "digit_words": "none",
        "value_digits": "false",
        "mojibake": "false",
        "nonascii": "none",
        "edit": "exact",
        "casing": "low",
        "clauses": "none",
        "midword": "false",
        "span_len": "short",
        "negcue": "false",
        "unccue": "false",
        "confcue": "false",
    }
    features.update(overrides)
    return ScoreRow(
        patient_id=patient,
        document_id=f"doc-{patient}",
        instance=FieldInstance(ResourceType.CONDITION, "code", 0),
        variant="degraded",
        stratum=HIGH_CRITICAL,
        correct=correct,
        features=features,
        score=0.1,
    )


def _calibration_rows() -> list[ScoreRow]:
    """Return ten patients, each with one clean and one failed field."""
    rows: list[ScoreRow] = []
    for index in range(10):
        patient = f"patient-{index:02d}"
        rows.append(_score_row(patient, correct=True))
        rows.append(
            _score_row(patient, correct=False, failed="true", presence="absent")
        )
    return rows


def test_fold_assignment_keeps_each_patient_in_one_fold() -> None:
    """A patient never straddles two folds, so the other language cannot leak."""
    rows = _calibration_rows()
    assignment = fold_assignment(rows, folds=5, seed=DEFAULT_FOLD_SEED)

    by_patient: dict[str, set[int]] = {}
    for row, fold in zip(rows, assignment, strict=True):
        by_patient.setdefault(row.patient_id, set()).add(fold)

    assert {fold for folds in by_patient.values() for fold in folds} == {0, 1, 2, 3, 4}
    assert all(len(folds) == 1 for folds in by_patient.values())
    assert len({next(iter(folds)) for folds in by_patient.values()}) == 5


def test_fold_assignment_is_deterministic() -> None:
    """The same rows and seed replay the same partition byte for byte."""
    rows = _calibration_rows()

    first = fold_assignment(rows, folds=5, seed=7)
    second = fold_assignment(rows, folds=5, seed=7)

    assert first == second


def test_fewer_patients_than_folds_is_loud() -> None:
    """A fold that would train on nothing is an input error, not a silent model."""
    rows = _calibration_rows()[:2]

    with pytest.raises(ValueError, match="patients cannot fill"):
        fit_calibrated_score(rows, folds=5, seed=1)


def test_fit_is_deterministic_and_scores_are_probabilities() -> None:
    """The fit and its scores replay, and every score is a probability."""
    rows = _calibration_rows()

    first, first_oof = fit_calibrated_score(rows, folds=5, seed=3)
    second, second_oof = fit_calibrated_score(rows, folds=5, seed=3)

    assert first_oof == second_oof
    assert first.artifact == second.artifact
    assert first.artifact.estimator == "logistic-regression-l2"
    assert first.artifact.regularisation == 1.0
    assert first.score(rows) == second.score(rows)
    assert all(0.0 < score < 1.0 for score in first.score(rows))


def test_failed_rows_score_above_clean_rows() -> None:
    """The learned score ranks the failure signal the calibration taught it."""
    rows = _calibration_rows()
    model, _ = fit_calibrated_score(rows, folds=5, seed=3)
    clean = ScoreRow(
        patient_id="new-patient",
        document_id="doc-new",
        instance=FieldInstance(ResourceType.CONDITION, "code", 0),
        variant="degraded",
        stratum=HIGH_CRITICAL,
        correct=True,
        features=rows[0].features,
        score=0.1,
    )
    failed = ScoreRow(
        patient_id="new-patient-2",
        document_id="doc-new-2",
        instance=FieldInstance(ResourceType.CONDITION, "code", 0),
        variant="degraded",
        stratum=HIGH_CRITICAL,
        correct=False,
        features=rows[1].features,
        score=0.1,
    )

    assert model.score([failed])[0] > model.score([clean])[0]


def test_every_feature_is_present_in_the_observable_vector() -> None:
    """A new feature must be wired into the vector, not silently dropped."""
    features = observable_features(_row(_claim()))

    assert set(features) == set(FEATURES)


def test_an_unseen_category_scores_instead_of_crashing() -> None:
    """A dev bucket the calibration never saw must not break the encoder."""
    rows = _calibration_rows()
    model, _ = fit_calibrated_score(rows, folds=5, seed=3)
    unseen = ScoreRow(
        patient_id="new-patient",
        document_id="doc-new",
        instance=FieldInstance(ResourceType.CONDITION, "code", 0),
        variant="degraded",
        stratum=HIGH_CRITICAL,
        correct=True,
        features={**rows[0].features, "casing": "rare-unseen-bucket"},
        score=0.1,
    )

    score = model.score([unseen])[0]

    assert 0.0 < score < 1.0


def test_invalid_fit_parameters_are_loud() -> None:
    """A non-positive C or iteration cap is an input error, not a silent fit."""
    rows = _calibration_rows()
    with pytest.raises(ValueError, match="regularisation must be positive"):
        fit_calibrated_score(rows, folds=5, seed=1, regularisation=0.0)
    with pytest.raises(ValueError, match="max_iter must be positive"):
        fit_calibrated_score(rows, folds=5, seed=1, max_iter=0)


def test_a_row_missing_a_feature_is_rejected() -> None:
    """The model refuses a partial vector rather than smoothing a missing one."""
    row = _score_row("patient-00", correct=True)
    broken = ScoreRow(
        patient_id=row.patient_id,
        document_id=row.document_id,
        instance=row.instance,
        variant=row.variant,
        stratum=row.stratum,
        correct=row.correct,
        features={"field": "Condition.code"},
        score=row.score,
    )

    with pytest.raises(ValueError, match="missing features"):
        fit_calibrated_score([broken], folds=2, seed=1)


def test_features_do_not_read_a_label() -> None:
    """The feature vector is unchanged when only the label's correctness flips."""
    claim = _claim(value="asma")
    present = _row(claim)
    wrong = _row(claim)
    wrong = ScoredField(
        document_id=wrong.document_id,
        patient_id=wrong.patient_id,
        document_language=wrong.document_language,
        variant=wrong.variant,
        stratum=wrong.stratum,
        signals=wrong.signals,
        text=wrong.text,
        score=wrong.score,
        label=None,
        claim=claim,
        failed=wrong.failed,
    )

    assert observable_features(present) == observable_features(wrong)


def test_fabricated_claim_gets_its_instance_from_the_claim() -> None:
    """A fabricated claim has no label, but the feature vector still exists."""
    base = _row(_claim(value="asma"))
    fabricated = ScoredField(
        document_id=base.document_id,
        patient_id=base.patient_id,
        document_language=base.document_language,
        variant=base.variant,
        stratum=base.stratum,
        signals=base.signals,
        text=base.text,
        score=base.score,
        label=None,
        claim=base.claim,
        failed=False,
    )

    features = observable_features(fabricated)

    assert features["field"] == "Condition.code"
    assert features["presence"] == "present"


def test_exported_json_weights_match_sklearn_fold_average() -> None:
    """Pure-JSON calibrated weights match sklearn predict_proba to 1e-12."""
    rows = [
        _score_row(f"patient-{index:02d}", correct=index % 2 == 0)
        for index in range(20)
    ]
    fitted, _ = fit_calibrated_score(rows, folds=4, seed=DEFAULT_FOLD_SEED)

    weights = export_calibrated_weights(fitted)
    round_tripped = CalibratedScoreWeights.model_validate_json(
        weights.model_dump_json()
    )

    sklearn_scores = fitted.score(rows)
    json_scores = tuple(round_tripped.score_features(row.features) for row in rows)
    assert json_scores == pytest.approx(sklearn_scores, abs=1e-12)

    unknown = {**rows[0].features, "field": "Condition.unknown_future_path"}
    unknown_row = ScoreRow(
        patient_id=rows[0].patient_id,
        document_id=rows[0].document_id,
        instance=rows[0].instance,
        variant=rows[0].variant,
        stratum=rows[0].stratum,
        correct=rows[0].correct,
        features=unknown,
        score=rows[0].score,
    )
    assert round_tripped.score_features(unknown) == pytest.approx(
        fitted.score([unknown_row])[0], abs=1e-12
    )
