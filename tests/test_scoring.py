"""Unit tests for field scoring, independent of the corpus and the filesystem."""

from __future__ import annotations

import pytest

from cdi.eval.scoring import (
    ExpectedField,
    FieldInstance,
    Tally,
    macro_metrics,
    normalise_value,
    score_document,
    summarise,
)
from cdi.extract import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    FieldKey,
    Language,
    Presence,
    ResourceType,
    WeightScheme,
)

TEXT = "Paciente: Ana\n"
NAME = FieldInstance(ResourceType.PATIENT, "name", 0)
BIRTH = FieldInstance(ResourceType.PATIENT, "birthDate", 0)


def expected_fields(
    *,
    name_presence: Presence = Presence.PRESENT,
    name_value: str | None = "Ana",
    name_form: str | None = "Ana",
    unreadable: bool = False,
    conflict: bool = False,
    uncertain: bool = False,
) -> list[ExpectedField]:
    """Return the name label and one source-absent field."""
    return [
        ExpectedField(
            instance=NAME,
            presence=name_presence,
            value=name_value,
            expected_form=name_form,
            uncertain=uncertain,
            conflict_present=conflict,
            unreadable=unreadable,
        ),
        ExpectedField(
            instance=BIRTH,
            presence=Presence.ABSENT,
            value=None,
            expected_form=None,
        ),
    ]


def name_claim(
    *,
    value: str | None = "Ana",
    presence: Presence = Presence.PRESENT,
    start: int = 10,
    end: int = 13,
    text: str = "Ana",
) -> ExtractedField:
    """Return a patient-name prediction with a span inside ``TEXT``."""
    return ExtractedField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        presence=presence,
        value=value,
        evidence=EvidenceSpan(text=text, start=start, end=end),
    )


def extraction(*fields: ExtractedField) -> DocumentExtraction:
    """Return a prediction document holding the given fields."""
    return DocumentExtraction(
        document_id="doc", language=Language.ES, fields=list(fields)
    )


def summary_of(
    tallies: dict[tuple[Language, FieldKey], Tally],
    language: Language = Language.ES,
):
    """Summarise every field scored for one language."""
    return summarise(
        {
            key: tally
            for (row_language, key), tally in tallies.items()
            if row_language is language
        }
    )


def score(
    expected: list[ExpectedField],
    prediction: DocumentExtraction | None,
) -> dict[tuple[Language, FieldKey], Tally]:
    """Score one document against the shared test note."""
    return score_text(expected, prediction, TEXT)


def score_text(
    expected: list[ExpectedField],
    prediction: DocumentExtraction | None,
    text: str,
) -> dict[tuple[Language, FieldKey], Tally]:
    """Score one document against an explicit note text."""
    tallies: dict[tuple[Language, FieldKey], Tally] = {}
    score_document(expected, prediction, Language.ES, text, tallies)
    return tallies


def test_normalise_value_folds_case_unicode_and_whitespace() -> None:
    """Matching is exact after a symmetric normalisation."""
    assert normalise_value("  Hipertensión\tARTERIAL ") == "hipertensión arterial"
    assert normalise_value("５ mg") == normalise_value("5 mg")


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("1/24 h", "1/1 d"),
        ("1 d", "1/1 d"),
        ("1/7 d", "1/1 wk"),
        ("1/168 h", "1/1 wk"),
        ("1/60 min", "1/1 h"),
        ("1/60 s", "1/1 min"),
        ("1/12 mo", "1/1 a"),
        ("2/24 h", "2/1 d"),
        ("1/48 h", "1/2 d"),
    ],
)
def test_normalise_value_canonicalises_equivalent_timing_units(
    left: str, right: str
) -> None:
    """Equivalent timing period units canonicalise to one comparison form."""
    key = FieldKey(ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing")
    assert normalise_value(left, key=key) == normalise_value(right, key=key)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("1/12 h", "2/1 d"),
        ("2/1 wk", "1/1 wk"),
        ("1/4 h", "1/1 d"),
        ("168/1 h", "1/1 wk"),
        ("Q8H", "BID"),
    ],
)
def test_normalise_value_keeps_distinct_timings_separate(left: str, right: str) -> None:
    """Different clinical schedules must not collapse under unit canonicalisation."""
    key = FieldKey(ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing")
    assert normalise_value(left, key=key) != normalise_value(right, key=key)


@pytest.mark.parametrize(
    ("predicted", "ground_truth"),
    [
        ("Animal dander", "Animal dander (substance)"),
        ("Mold", "Mold (organism)"),
        ("Allergic disposition", "Allergic disposition (finding)"),
        ("Contact dermatitis", "Contact dermatitis (disorder)"),
        ("Eggs (edible)", "Eggs (edible) (substance)"),
    ],
)
def test_normalise_value_strips_synthea_tags_on_allergy_code(
    predicted: str, ground_truth: str
) -> None:
    """Synthea semantic parenthetical tags are stripped on AllergyIntolerance.code."""
    key = FieldKey(ResourceType.ALLERGY_INTOLERANCE, "code")
    assert normalise_value(predicted, key=key) == normalise_value(ground_truth, key=key)


def test_normalise_value_preserves_inner_parentheticals_and_other_fields() -> None:
    """Non-tag parentheticals and non-allergy fields keep their parentheticals."""
    allergy_key = FieldKey(ResourceType.ALLERGY_INTOLERANCE, "code")
    assert normalise_value("Eggs", key=allergy_key) != normalise_value(
        "Eggs (edible) (substance)", key=allergy_key
    )

    condition_key = FieldKey(ResourceType.CONDITION, "code")
    assert normalise_value("Stress", key=condition_key) != normalise_value(
        "Stress (finding)", key=condition_key
    )


def test_score_document_applies_timing_and_allergy_canonicalisation() -> None:
    """Equivalent timing units and untagged allergy names score as correct."""
    text = "Allergy: Animal dander (substance)\nMed: Aspirin every 24 hours\n"
    allergy_instance = FieldInstance(ResourceType.ALLERGY_INTOLERANCE, "code", 0)
    timing_instance = FieldInstance(
        ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing", 0
    )
    expected = [
        ExpectedField(
            instance=allergy_instance,
            presence=Presence.PRESENT,
            value="Animal dander (substance)",
            expected_form="Animal dander (substance)",
        ),
        ExpectedField(
            instance=timing_instance,
            presence=Presence.PRESENT,
            value="1/1 d",
            expected_form="every 24 hours",
        ),
    ]
    allergy_start = text.index("Animal dander")
    timing_start = text.index("every 24 hours")
    prediction = extraction(
        ExtractedField(
            resource_type=ResourceType.ALLERGY_INTOLERANCE,
            field_path="code",
            presence=Presence.PRESENT,
            value="Animal dander",
            evidence=EvidenceSpan(
                text="Animal dander",
                start=allergy_start,
                end=allergy_start + len("Animal dander"),
            ),
        ),
        ExtractedField(
            resource_type=ResourceType.MEDICATION_REQUEST,
            field_path="dosageInstruction.timing",
            presence=Presence.PRESENT,
            value="1/24 h",
            evidence=EvidenceSpan(
                text="every 24 hours",
                start=timing_start,
                end=timing_start + len("every 24 hours"),
            ),
        ),
    )

    summary = summary_of(score_text(expected, prediction, text))

    assert summary.correct == 2
    assert summary.missed == 0
    assert summary.fabricated == 0
    assert summary.f1 == 1.0


def test_condition_is_grounded_by_its_display_term_not_its_code() -> None:
    """The cited span must contain the display term; the code proves copying (D30)."""
    text = "Juicio clínico: hipertensión arterial esencial. CIE-10: I10."
    instance = FieldInstance(ResourceType.CONDITION, "code", 0)

    def expected(form: str) -> list[ExpectedField]:
        return [
            ExpectedField(
                instance=instance,
                presence=Presence.PRESENT,
                value="I10",
                expected_form=form,
            )
        ]

    def claim(surface: str) -> DocumentExtraction:
        start = text.index(surface)
        return extraction(
            ExtractedField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                presence=Presence.PRESENT,
                value="hipertensión arterial esencial",
                evidence=EvidenceSpan(
                    text=surface, start=start, end=start + len(surface)
                ),
            )
        )

    display = "hipertensión arterial esencial"
    grounded = summary_of(score_text(expected(display), claim(display), text))
    assert grounded.grounded == 1
    assert grounded.grounded_fraction == 1.0

    normalised = summary_of(
        score_text(
            expected("  HIPERTENSIÓN   arterial esencial "), claim(display), text
        )
    )
    assert normalised.grounded_fraction == 1.0

    code_only = summary_of(score_text(expected(display), claim("I10"), text))
    assert code_only.grounded == 0
    assert code_only.grounded_fraction == 0.0
    assert code_only.unsupported_claims == 1
    assert code_only.unsupported_claim_rate == 1.0


def test_unsupported_claim_rate_is_the_complement_over_checkable_claims() -> None:
    """The complement is taken over claims with a printable expected form."""
    summary = summary_of(
        score(
            expected_fields(),
            extraction(name_claim(value="Ana", start=0, end=8, text="Paciente")),
        )
    )

    assert summary.correct == 1
    assert summary.grounded_claims == 1
    assert summary.grounded == 0
    assert summary.unsupported_claims == 1
    assert summary.unsupported_claim_rate == 1.0


def test_claims_without_an_expected_form_stay_out_of_the_grounding_denominator() -> (
    None
):
    """A fabricated claim is already counted as fabricated, not as unsupported."""
    birth_claim = ExtractedField(
        resource_type=ResourceType.PATIENT,
        field_path="birthDate",
        presence=Presence.PRESENT,
        value="1962-03-14",
        evidence=EvidenceSpan(text="Ana", start=10, end=13),
    )

    summary = summary_of(
        score(expected_fields(), extraction(name_claim(), birth_claim))
    )

    assert summary.predicted_present == 2
    assert summary.fabricated == 1
    assert summary.grounded_claims == 1
    assert summary.unsupported_claim_rate == 0.0


def test_grounding_rates_are_undefined_without_a_checkable_claim() -> None:
    """No printable claim means no denominator, not a zero rate."""
    summary = summary_of(
        score(
            [
                ExpectedField(
                    instance=NAME,
                    presence=Presence.ABSENT,
                    value=None,
                    expected_form=None,
                )
            ],
            extraction(),
        )
    )

    assert summary.grounded_claims == 0
    assert summary.grounded_fraction is None
    assert summary.unsupported_claim_rate is None


def test_correct_and_absent_predictions_score_perfectly() -> None:
    """A correct value plus an absent field leaves nothing missed or invented."""
    summary = summary_of(score(expected_fields(), extraction(name_claim())))

    assert summary.gt_instances == 2
    assert summary.gt_stated == 1
    assert summary.gt_present == 1
    assert summary.predicted_present == 1
    assert summary.correct == 1
    assert summary.missed == 0
    assert summary.fabricated == 0
    assert summary.precision == 1.0
    assert summary.recall == 1.0
    assert summary.f1 == 1.0
    assert summary.presence_accuracy == 1.0
    assert summary.grounded_fraction == 1.0


def test_wrong_value_is_missed_and_fabricated() -> None:
    """A wrong value costs recall and precision, and is ungrounded when cited elsewhere."""
    claim = name_claim(value="Bea", start=0, end=8, text="Paciente")

    summary = summary_of(score(expected_fields(), extraction(claim)))

    assert summary.correct == 0
    assert summary.missed == 1
    assert summary.fabricated == 1
    assert summary.precision == 0.0
    assert summary.recall == 0.0
    assert summary.f1 == 0.0
    assert summary.grounded == 0
    assert summary.grounded_fraction == 0.0


def test_negated_label_is_correct_only_with_the_negation_flag() -> None:
    """Returning a negated finding un-negated is a critical error, not a near miss."""
    expected = expected_fields(name_presence=Presence.NEGATED)
    negated = name_claim(presence=Presence.NEGATED)

    correct = summary_of(score(expected, extraction(negated)))
    assert correct.correct == 1
    assert correct.negated_expected == 1
    assert correct.negated_correct == 1
    assert correct.negated_accuracy == 1.0
    assert correct.f1 == 1.0

    unnegated = summary_of(score(expected, extraction(name_claim())))
    assert unnegated.correct == 0
    assert unnegated.missed == 1
    assert unnegated.fabricated == 1
    assert unnegated.negated_correct == 0
    assert unnegated.negated_accuracy == 0.0
    assert unnegated.presence_accuracy == 0.5


def test_structurally_absent_field_is_not_a_miss() -> None:
    """A field the degraded document no longer states is correct as absent."""
    expected = expected_fields(
        name_presence=Presence.ABSENT, name_value=None, name_form=None
    )

    honest = summary_of(score(expected, extraction()))
    assert honest.gt_stated == 0
    assert honest.missed == 0
    assert honest.fabricated == 0
    assert honest.presence_accuracy == 1.0
    assert honest.f1 is None

    fabricated = summary_of(score(expected, extraction(name_claim())))
    assert fabricated.fabricated == 1
    assert fabricated.presence_accuracy == 0.5


def test_unreadable_field_is_excluded_and_counted() -> None:
    """OCR-damaged labels leave accuracy and enter the integrity count."""
    expected = expected_fields(unreadable=True)

    summary = summary_of(score(expected, extraction()))

    assert summary.unreadable == 1
    assert summary.gt_instances == 1
    assert summary.gt_stated == 0
    assert summary.missed == 0
    assert summary.predicted_present == 0
    assert summary.f1 is None


def test_unreadable_keeps_overlapping_integrity_flags() -> None:
    """Excluding a damaged mention from accuracy must not hide its flags."""
    expected = expected_fields(
        name_presence=Presence.NEGATED,
        unreadable=True,
        conflict=True,
        uncertain=True,
    )

    summary = summary_of(score(expected, extraction()))

    assert summary.unreadable == 1
    assert summary.negated_total == 1
    assert summary.negated_expected == 0
    assert summary.conflict == 1
    assert summary.uncertain == 1
    assert summary.gt_instances == 1


def test_conflict_and_uncertainty_are_counted_but_scored() -> None:
    """A conflict keeps the source value authoritative; a cue does not change the value."""
    expected = expected_fields(conflict=True, uncertain=True)

    summary = summary_of(score(expected, extraction(name_claim())))

    assert summary.conflict == 1
    assert summary.uncertain == 1
    assert summary.correct == 1
    assert summary.f1 == 1.0


def test_missing_prediction_document_is_scored_as_absent() -> None:
    """A run with no output for a document misses it instead of dropping it."""
    summary = summary_of(score(expected_fields(), None))

    assert summary.gt_stated == 1
    assert summary.predicted_present == 0
    assert summary.missed == 1
    assert summary.fabricated == 0
    assert summary.recall == 0.0
    assert summary.presence_accuracy == 0.0


def test_unknown_instance_counts_as_a_fabricated_field() -> None:
    """A value at an instance the variant never states costs precision."""
    claim = ExtractedField(
        resource_type=ResourceType.PATIENT,
        field_path="gender",
        presence=Presence.PRESENT,
        value="female",
        evidence=EvidenceSpan(text="Ana", start=10, end=13),
    )

    tallies = score(expected_fields(), extraction(claim))
    summary = summary_of(tallies)

    assert summary.gt_stated == 1
    assert summary.predicted_present == 1
    assert summary.correct == 0
    assert summary.fabricated == 1
    assert summary.precision == 0.0
    assert summary.missed == 1
    gender = tallies[(Language.ES, FieldKey(ResourceType.PATIENT, "gender"))]
    assert gender.gt_stated == 0
    assert gender.predicted_present == 1


def test_an_extra_occurrence_of_a_stated_field_is_fabricated() -> None:
    """A second patient name on a one-patient note is a claim, not a duplicate."""
    extra = ExtractedField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        occurrence_index=1,
        presence=Presence.PRESENT,
        value="Ana",
        evidence=EvidenceSpan(text="Ana", start=10, end=13),
    )

    summary = summary_of(score(expected_fields(), extraction(name_claim(), extra)))

    assert summary.predicted_present == 2
    assert summary.correct == 1
    assert summary.fabricated == 1
    assert summary.precision == 0.5


def test_claiming_absence_for_an_unlabelled_instance_is_not_fabricated() -> None:
    """The label log omits the field, so reporting it absent claims nothing."""
    claim = ExtractedField(
        resource_type=ResourceType.PATIENT,
        field_path="gender",
        presence=Presence.ABSENT,
        value=None,
        evidence=None,
    )

    summary = summary_of(score(expected_fields(), extraction(claim)))

    assert summary.predicted_present == 0
    assert summary.fabricated == 0


def test_an_extra_occurrence_lowers_macro_f1_only() -> None:
    """A fabricated claim costs macro precision; it is not a presence error."""
    extra = ExtractedField(
        resource_type=ResourceType.PATIENT,
        field_path="name",
        occurrence_index=1,
        presence=Presence.PRESENT,
        value="Ana",
        evidence=EvidenceSpan(text="Ana", start=10, end=13),
    )
    key = FieldKey(ResourceType.PATIENT, "name")

    baseline = score(expected_fields(), extraction(name_claim()))
    widened = score(expected_fields(), extraction(name_claim(), extra))
    macro = macro_metrics([summarise({key: widened[(Language.ES, key)]})])

    assert macro.f1 == pytest.approx(2 / 3)
    assert (
        summary_of(widened).presence_accuracy == summary_of(baseline).presence_accuracy
    )
    assert summary_of(widened).weighted_miss == summary_of(baseline).weighted_miss
    assert summary_of(widened).correct == 1
    assert summary_of(widened).fabricated == 1


def test_evidence_span_must_sit_at_its_offsets() -> None:
    """A span that does not match the text is malformed input, not a miss."""
    claim = name_claim(value="Bea", start=0, end=3, text="Ana")

    with pytest.raises(ValueError, match="evidence span"):
        score(expected_fields(), extraction(claim))


def test_weighted_miss_uses_each_scheme() -> None:
    """The three weightings disagree, which is the point of the sensitivity test."""
    name = FieldKey(ResourceType.PATIENT, "name")
    code = FieldKey(ResourceType.CONDITION, "code")
    tallies = {
        name: Tally(gt_instances=1, gt_stated=1, gt_present=1),
        code: Tally(
            gt_instances=1,
            gt_stated=1,
            gt_present=1,
            predicted_present=1,
            correct=1,
        ),
    }

    summary = summarise(tallies)

    assert summary.critical_miss == 0.0
    assert summary.missed == 1
    assert summary.weighted_miss[WeightScheme.CLINICAL] == pytest.approx(1 / 6)
    assert summary.weighted_miss[WeightScheme.FLAT] == pytest.approx(1 / 2)
    assert summary.weighted_miss[WeightScheme.CLINICAL_TEN] == pytest.approx(1 / 11)


def test_macro_metrics_use_one_common_field_population() -> None:
    """A field with no stated instances cannot dilute precision or recall."""
    perfect = summarise(
        {
            FieldKey(ResourceType.PATIENT, "name"): Tally(
                gt_instances=1,
                gt_stated=1,
                gt_present=1,
                predicted_present=1,
                correct=1,
            )
        }
    )
    fabrication_only = summarise(
        {
            FieldKey(ResourceType.PATIENT, "gender"): Tally(
                gt_instances=1, gt_stated=0, predicted_present=1
            )
        }
    )

    macro = macro_metrics([perfect, fabrication_only])

    assert macro.fields == 1
    assert macro.precision == 1.0
    assert macro.recall == 1.0
    assert macro.f1 == 1.0
