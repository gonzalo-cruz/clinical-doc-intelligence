"""Tests for FHIR validation of a field extraction (FE-04)."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cdi.extract import (
    ClinicalRecord,
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Presence,
    ResourceType,
)
from cdi.extract.llm import _CLINICAL_STATUSES, _GENDERS
from cdi.validate import (
    ADMINISTRATIVE_SEXES,
    CLINICAL_STATUSES,
    PERIOD_UNITS,
    ClinicalValidationError,
    FieldValueError,
    validate_extraction,
)
from cdi.validate.record import _issues_from_pydantic
from cdi.validate.values import parse_date, parse_dose, parse_timing, ucum_code

FIXTURES = Path(__file__).parent / "fixtures"


def load_extraction() -> DocumentExtraction:
    """Load the hand-written Spanish extraction, which is canonical."""
    payload = json.loads((FIXTURES / "extraction_es.json").read_text(encoding="utf-8"))
    return DocumentExtraction.model_validate(payload)


def update_field(
    extraction: DocumentExtraction,
    resource_type: ResourceType,
    field_path: str,
    *,
    occurrence_index: int = 0,
    **changes: Any,
) -> DocumentExtraction:
    """Return a copy of the extraction with one matching field changed."""
    matched = False
    fields = []
    for field in extraction.fields:
        if (
            field.resource_type is resource_type
            and field.field_path == field_path
            and field.occurrence_index == occurrence_index
        ):
            matched = True
            fields.append(field.model_copy(update=changes))
        else:
            fields.append(field)
    assert matched, f"{resource_type}.{field_path}[{occurrence_index}] is missing"
    return extraction.model_copy(update={"fields": fields})


def add_field(
    extraction: DocumentExtraction,
    resource_type: ResourceType,
    field_path: str,
    value: str,
    *,
    occurrence_index: int = 0,
) -> DocumentExtraction:
    """Append one present field with a placeholder evidence span."""
    field = ExtractedField(
        resource_type=resource_type,
        field_path=field_path,
        occurrence_index=occurrence_index,
        presence=Presence.PRESENT,
        value=value,
        evidence=EvidenceSpan(text=value, start=0, end=len(value)),
    )
    return extraction.model_copy(update={"fields": [*extraction.fields, field]})


def expect_issue(extraction: DocumentExtraction, field: str, reason: str) -> None:
    """Assert that validation fails with the named field and reason fragment."""
    with pytest.raises(ClinicalValidationError) as caught:
        validate_extraction(extraction)

    assert field in caught.value.fields
    issue = next(item for item in caught.value.issues if item.field == field)
    assert reason in issue.reason
    assert f"{field}: {issue.reason}" in str(caught.value)


def test_reference_extraction_becomes_a_valid_record() -> None:
    """The canonical fixture assembles into the four-resource record."""
    record = validate_extraction(load_extraction())

    assert record.patient.id == "syn-es-000123"
    assert record.patient.name[0].text == "Lucía García Ruiz"
    assert record.patient.birthDate == date(1962, 3, 14)
    assert record.patient.gender == "female"
    assert [condition.code.text for condition in record.conditions] == [
        "hipertensión arterial esencial",
        "diabetes mellitus tipo 2",
    ]
    assert record.conditions[0].onsetDateTime == "2015"
    assert record.conditions[0].subject.reference == "Patient/syn-es-000123"


def test_medication_request_is_completed_with_fhir_plumbing() -> None:
    """A stated medication gets its reference and the documented defaults."""
    record = validate_extraction(load_extraction())

    medication = record.medication_requests[0]
    assert medication.status == "unknown"
    assert medication.intent == "order"
    assert medication.subject.reference == "Patient/syn-es-000123"
    assert medication.medicationCodeableConcept.text == "ramipril"

    quantity = medication.dosageInstruction[0].doseAndRate[0].doseQuantity
    assert quantity.value == 5
    assert quantity.unit == "mg"
    assert quantity.system == "http://unitsofmeasure.org"
    assert quantity.code == "mg"

    repeat = medication.dosageInstruction[0].timing.repeat
    assert (repeat.frequency, repeat.period, repeat.periodUnit) == (1, 1, "d")


def test_negated_and_absent_rows_are_not_materialised() -> None:
    """A denied allergy and an absent code must not become findings."""
    extraction = load_extraction()
    extraction = update_field(
        extraction,
        ResourceType.CONDITION,
        "code",
        occurrence_index=1,
        presence=Presence.ABSENT,
        value=None,
        evidence=None,
    )

    record = validate_extraction(extraction)

    assert [condition.code.text for condition in record.conditions] == [
        "hipertensión arterial esencial"
    ]
    assert record.allergy_intolerances == []


def test_negated_code_suppresses_the_whole_condition() -> None:
    """A denied diagnosis must not surface as a code-less Condition."""
    extraction = update_field(
        load_extraction(),
        ResourceType.CONDITION,
        "code",
        presence=Presence.NEGATED,
    )

    record = validate_extraction(extraction)

    assert [condition.code.text for condition in record.conditions] == [
        "diabetes mellitus tipo 2"
    ]


def test_negated_substance_suppresses_the_whole_allergy() -> None:
    """The fixture denies penicillin; a stated reaction must not resurrect it."""
    extraction = update_field(
        load_extraction(),
        ResourceType.ALLERGY_INTOLERANCE,
        "reaction.manifestation",
        presence=Presence.PRESENT,
        value="exantema",
        evidence=EvidenceSpan(text="exantema", start=0, end=8),
    )

    assert validate_extraction(extraction).allergy_intolerances == []


def test_negated_medication_name_suppresses_the_request() -> None:
    """A denied drug cannot keep its dose as a bare MedicationRequest."""
    extraction = update_field(
        load_extraction(),
        ResourceType.MEDICATION_REQUEST,
        "medicationCodeableConcept",
        presence=Presence.NEGATED,
    )

    assert validate_extraction(extraction).medication_requests == []


def test_negated_values_still_meet_the_canonical_contract() -> None:
    """A denied field is output too, so a damaged date is still rejected."""
    extraction = load_extraction()
    negated_onset = ExtractedField(
        resource_type=ResourceType.CONDITION,
        field_path="onsetDateTime",
        occurrence_index=1,
        presence=Presence.NEGATED,
        value="2015-13-01",
        evidence=EvidenceSpan(text="2015-13-01", start=0, end=10),
    )
    extraction = extraction.model_copy(
        update={"fields": [*extraction.fields, negated_onset]}
    )

    expect_issue(
        extraction,
        "Condition[1].onsetDateTime",
        "months run 1-12",
    )


def test_occurrence_indices_stay_independent() -> None:
    """Two conditions keep their own status when both state one."""
    extraction = load_extraction()
    extraction = add_field(
        extraction, ResourceType.CONDITION, "clinicalStatus", "active"
    )
    extraction = add_field(
        extraction,
        ResourceType.CONDITION,
        "clinicalStatus",
        "resolved",
        occurrence_index=1,
    )

    record = validate_extraction(extraction)

    codes = [condition.clinicalStatus.coding[0].code for condition in record.conditions]
    assert codes == ["active", "resolved"]


def test_patient_name_is_required_to_identify_the_record() -> None:
    """A name the note does not state leaves the patient unidentified."""
    extraction = update_field(
        load_extraction(),
        ResourceType.PATIENT,
        "name",
        presence=Presence.ABSENT,
        value=None,
        evidence=None,
    )

    expect_issue(
        extraction,
        "Patient[0].name",
        "must identify the patient",
    )


def test_blank_printed_value_is_rejected() -> None:
    """Whitespace is not a stated medication name."""
    extraction = update_field(
        load_extraction(),
        ResourceType.MEDICATION_REQUEST,
        "medicationCodeableConcept",
        value="   ",
    )

    expect_issue(
        extraction,
        "MedicationRequest[0].medicationCodeableConcept",
        "value is blank",
    )


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("14/03/1962", "not an ISO 8601 date"),
        ("62-03-14", "not an ISO 8601 date"),
        ("1962-13-01", "months run 1-12"),
        ("1961-02-29", "not a calendar date"),
        ("0000", "years start at 1"),
    ],
    ids=["printed-es", "short-year", "bad-month", "bad-day", "year-zero"],
)
def test_invalid_birth_date_names_the_field_and_reason(value: str, reason: str) -> None:
    """A date the canonical contract does not allow fails by name."""
    extraction = update_field(
        load_extraction(), ResourceType.PATIENT, "birthDate", value=value
    )

    expect_issue(extraction, "Patient[0].birthDate", reason)


def test_invalid_onset_date_names_the_condition() -> None:
    """The field name carries the owning condition's occurrence index."""
    extraction = update_field(
        load_extraction(),
        ResourceType.CONDITION,
        "onsetDateTime",
        value="2015-02-30",
    )

    expect_issue(extraction, "Condition[0].onsetDateTime", "not a calendar date")


def test_partial_dates_keep_their_precision() -> None:
    """Year- and month-precision dates survive as FHIR partial dates."""
    extraction = update_field(
        load_extraction(), ResourceType.PATIENT, "birthDate", value="1940-07"
    )
    extraction = update_field(
        extraction,
        ResourceType.CONDITION,
        "onsetDateTime",
        value="2015-03",
    )

    record = validate_extraction(extraction)

    assert record.patient.birthDate == "1940-07"
    assert record.conditions[0].onsetDateTime == "2015-03"


def test_invalid_gender_is_rejected() -> None:
    """The Spanish surface word is not a FHIR administrative sex."""
    extraction = update_field(
        load_extraction(), ResourceType.PATIENT, "gender", value="mujer"
    )

    expect_issue(extraction, "Patient[0].gender", "administrative sex")


def test_invalid_clinical_status_is_rejected() -> None:
    """A status outside condition-clinical fails even though FHIR types it."""
    extraction = add_field(
        load_extraction(), ResourceType.CONDITION, "clinicalStatus", "activo"
    )

    expect_issue(extraction, "Condition[0].clinicalStatus", "FHIR clinical status")


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("five mg", "is not a dose"),
        ("5mg", "is not a dose"),
        ("0 mg", "must be positive"),
        ("-5 mg", "is not a dose"),
    ],
    ids=["words", "no-space", "zero", "negative"],
)
def test_invalid_dose_names_the_dose_field(value: str, reason: str) -> None:
    """A dose outside the canonical form fails with its nested path."""
    extraction = update_field(
        load_extraction(),
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
        value=value,
    )

    expect_issue(
        extraction,
        "MedicationRequest[0].dosageInstruction.doseAndRate.doseQuantity",
        reason,
    )


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("cada 24 h", "canonical timing"),
        ("1/0 d", "period must be at least 1"),
        ("0/1 d", "frequency must be at least 1"),
        ("1/1 days", "period unit"),
    ],
    ids=["prose", "zero-period", "zero-frequency", "spanish-unit"],
)
def test_invalid_timing_names_the_timing_field(value: str, reason: str) -> None:
    """Timing has to be canonical; the rendering of the note is not."""
    extraction = update_field(
        load_extraction(),
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.timing",
        value=value,
    )

    expect_issue(extraction, "MedicationRequest[0].dosageInstruction.timing", reason)


def test_named_timing_becomes_a_timing_code() -> None:
    """A named timing is canonical and keeps its stated code."""
    extraction = update_field(
        load_extraction(),
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.timing",
        value="QD",
    )

    timing = (
        validate_extraction(extraction)
        .medication_requests[0]
        .dosageInstruction[0]
        .timing
    )

    assert timing.code.text == "QD"
    assert timing.repeat is None


def test_a_suppressed_instance_still_checks_its_present_values() -> None:
    """Leaving an instance out of FHIR must not hide a damaged sibling."""
    extraction = update_field(
        load_extraction(),
        ResourceType.CONDITION,
        "code",
        occurrence_index=1,
        presence=Presence.NEGATED,
    )
    onset = ExtractedField(
        resource_type=ResourceType.CONDITION,
        field_path="onsetDateTime",
        occurrence_index=1,
        presence=Presence.PRESENT,
        value="2015-13-01",
        evidence=EvidenceSpan(text="2015-13-01", start=0, end=10),
    )
    extraction = extraction.model_copy(update={"fields": [*extraction.fields, onset]})

    expect_issue(extraction, "Condition[1].onsetDateTime", "months run 1-12")


def test_every_issue_is_collected_before_raising() -> None:
    """One retry should see all the failures of a document."""
    extraction = update_field(
        load_extraction(), ResourceType.PATIENT, "gender", value="mujer"
    )
    extraction = update_field(
        extraction,
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.timing",
        value="cada 24 h",
    )
    extraction = add_field(
        extraction, ResourceType.CONDITION, "clinicalStatus", "activo"
    )

    with pytest.raises(ClinicalValidationError) as caught:
        validate_extraction(extraction)

    assert caught.value.fields == (
        "Patient[0].gender",
        "Condition[0].clinicalStatus",
        "MedicationRequest[0].dosageInstruction.timing",
    )
    message = str(caught.value)
    for field in caught.value.fields:
        assert field in message


def test_invalid_document_id_names_the_patient_id() -> None:
    """The id the record is built from must be a usable FHIR id."""
    extraction = load_extraction().model_copy(update={"document_id": "not a valid id"})

    expect_issue(extraction, "Patient[0].id", "not a valid FHIR id")


def test_fhir_gate_keeps_the_document_occurrence_index() -> None:
    """A safety-net FHIR error must not report a compacted list position."""
    payload = {
        "patient": {
            "resourceType": "Patient",
            "id": "pat-1",
            "name": [{"text": "Lucía García Ruiz"}],
        },
        "medication_requests": [
            {
                "resourceType": "MedicationRequest",
                "status": "active",
                "intent": "order",
                "medicationCodeableConcept": {"text": "ramipril"},
            }
        ],
    }
    with pytest.raises(ValidationError) as caught:
        ClinicalRecord.model_validate(payload)

    issues = _issues_from_pydantic(
        caught.value, {ResourceType.MEDICATION_REQUEST: {0: 2}}
    )

    assert issues[0].field == "MedicationRequest[2].subject"


def test_unknown_dose_unit_stays_free_text() -> None:
    """An unmapped unit is still a valid Quantity; only the code is omitted."""
    extraction = update_field(
        load_extraction(),
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
        value="3 gotas",
    )

    quantity = (
        validate_extraction(extraction)
        .medication_requests[0]
        .dosageInstruction[0]
        .doseAndRate[0]
        .doseQuantity
    )
    assert quantity.value == 3
    assert quantity.unit == "gotas"
    assert quantity.code is None


@pytest.mark.parametrize(
    ("unit", "code"),
    [
        ("mg", "mg"),
        ("mcg", "ug"),
        ("µg", "ug"),
        ("ml", "mL"),
        ("UI", "[IU]"),
        ("[IU]", "[IU]"),
    ],
)
def test_known_units_map_to_ucum(unit: str, code: str) -> None:
    """The common units carry a UCUM code beside the stated unit."""
    extraction = update_field(
        load_extraction(),
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
        value=f"5 {unit}",
    )

    quantity = (
        validate_extraction(extraction)
        .medication_requests[0]
        .dosageInstruction[0]
        .doseAndRate[0]
        .doseQuantity
    )
    assert quantity.unit == unit
    assert quantity.code == code


def test_compound_ucum_unit_stays_free_text() -> None:
    """A UCUM code such as mg/kg is a valid unit without a single-code mapping."""
    extraction = update_field(
        load_extraction(),
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
        value="5 mg/kg",
    )

    quantity = (
        validate_extraction(extraction)
        .medication_requests[0]
        .dosageInstruction[0]
        .doseAndRate[0]
        .doseQuantity
    )
    assert quantity.unit == "mg/kg"
    assert quantity.code is None


def test_dose_parser_accepts_a_bare_amount() -> None:
    """The corpus states some doses without a unit; that is canonical."""
    assert parse_dose("1") == (Decimal("1"), None)
    assert ucum_code("gotas") is None


def test_timing_parser_accepts_a_missing_period() -> None:
    """Flattening omits the period when the record has none."""
    assert parse_timing("1 d") == (1, None, "d")
    assert parse_timing("2/1 wk") == (2, 1, "wk")


def test_timing_parser_accepts_named_abbreviations() -> None:
    """Named timings survive flattening as stated (D25), so they are valid."""
    assert parse_timing("QD") == "QD"
    assert parse_timing("q8h") == "q8h"
    with pytest.raises(FieldValueError):
        parse_timing("cada 24 h")


def test_date_parser_returns_typed_full_dates() -> None:
    """A full date becomes a ``date``; a partial one stays a string."""
    assert parse_date("1962-03-14") == date(1962, 3, 14)
    assert parse_date("2015") == "2015"


def test_value_errors_are_exceptions() -> None:
    """A parser failure is catchable as a ``ValueError`` too."""
    with pytest.raises(FieldValueError):
        parse_date("14/03/1962")
    with pytest.raises(ValueError):
        parse_timing("cada 24 h")


def test_value_sets_match_the_extraction_prompt() -> None:
    """Validation and the prompt cannot drift apart."""
    assert set(CLINICAL_STATUSES) == set(_CLINICAL_STATUSES)
    assert set(ADMINISTRATIVE_SEXES) == set(_GENDERS)
    assert PERIOD_UNITS == ("s", "min", "h", "d", "wk", "mo", "a")
