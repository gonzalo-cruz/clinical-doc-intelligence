"""Tests for flattening the FHIR record into ground-truth rows."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cdi.extract import FIELD_SPECS, ClinicalRecord, Presence, ResourceType
from cdi.ingest import GroundTruthDocument, GroundTruthField, flatten_record

FIXTURES = Path(__file__).parent / "fixtures"
DOCUMENT_ID = "syn-es-000123"

EXPECTED_VALUES: dict[tuple[ResourceType, str, int], str | None] = {
    (ResourceType.PATIENT, "name", 0): "Lucía García Ruiz",
    (ResourceType.PATIENT, "birthDate", 0): "1962-03-14",
    (ResourceType.PATIENT, "gender", 0): "female",
    (ResourceType.CONDITION, "code", 0): "I10",
    (ResourceType.CONDITION, "clinicalStatus", 0): "active",
    (ResourceType.CONDITION, "onsetDateTime", 0): "2015",
    (ResourceType.CONDITION, "code", 1): "E11",
    (ResourceType.CONDITION, "clinicalStatus", 1): "active",
    (ResourceType.CONDITION, "onsetDateTime", 1): None,
    (ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept", 0): "ramipril",
    (
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
        0,
    ): "5 mg",
    (ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing", 0): "1/1 d",
    (ResourceType.ALLERGY_INTOLERANCE, "code", 0): "amoxicilina",
    (ResourceType.ALLERGY_INTOLERANCE, "reaction.manifestation", 0): "exantema",
}

EXPECTED_DISPLAYS: dict[tuple[ResourceType, str, int], str | None] = {
    (ResourceType.CONDITION, "code", 0): "hipertensión arterial esencial",
    (ResourceType.CONDITION, "code", 1): "diabetes mellitus tipo 2",
}


def load_payload() -> dict[str, Any]:
    """Load the hand-written discharge-summary record."""
    path = FIXTURES / "clinical_record.json"
    return json.loads(path.read_text(encoding="utf-8"))


def minimal_record(**overrides: Any) -> ClinicalRecord:
    """Return the smallest valid record, with overrides applied."""
    payload: dict[str, Any] = {
        "patient": {
            "resourceType": "Patient",
            "name": [{"family": "García"}],
        }
    }
    payload.update(overrides)
    return ClinicalRecord.model_validate(payload)


def index(
    document: GroundTruthDocument,
) -> dict[tuple[ResourceType, str, int], GroundTruthField]:
    """Index rows by their field identity."""
    return {
        (field.resource_type, field.field_path, field.occurrence_index): field
        for field in document.fields
    }


@pytest.fixture(scope="module")
def flattened() -> GroundTruthDocument:
    """Flatten the committed record once for the reading tests."""
    return flatten_record(ClinicalRecord.model_validate(load_payload()), DOCUMENT_ID)


def test_fixture_flattening_yields_known_values(
    flattened: GroundTruthDocument,
) -> None:
    """Every catalogue path carries the value the fixture states."""
    rows = index(flattened)

    assert {key: field.value for key, field in rows.items()} == EXPECTED_VALUES
    assert flattened.document_id == DOCUMENT_ID


def test_condition_rows_keep_the_label_beside_the_code(
    flattened: GroundTruthDocument,
) -> None:
    """A condition's human label is display, never its scored value."""
    rows = index(flattened)
    displays = {
        key: field.display for key, field in rows.items() if field.display is not None
    }

    assert displays == EXPECTED_DISPLAYS
    for field in flattened.fields:
        if field.display is not None:
            assert field.display != field.value


def test_condition_label_falls_back_to_the_coding_display() -> None:
    """A concept with no stated text still contributes its coded label."""
    payload = load_payload()
    del payload["conditions"][0]["code"]["text"]
    record = ClinicalRecord.model_validate(payload)

    document = flatten_record(record, DOCUMENT_ID)

    code = index(document)[(ResourceType.CONDITION, "code", 0)]
    assert code.value == "I10"
    assert code.display == "Essential (primary) hypertension"


def test_whitespace_text_does_not_suppress_the_coding_display() -> None:
    """Missing text is missing even when the JSON carries spaces."""
    payload = load_payload()
    payload["conditions"][0]["code"]["text"] = "   "
    record = ClinicalRecord.model_validate(payload)

    document = flatten_record(record, DOCUMENT_ID)

    code = index(document)[(ResourceType.CONDITION, "code", 0)]
    assert code.display == "Essential (primary) hypertension"


def test_every_catalogue_path_is_emitted(flattened: GroundTruthDocument) -> None:
    """The fixture exercises the whole closed catalogue, once per instance."""
    emitted = {(field.resource_type, field.field_path) for field in flattened.fields}
    catalogued = {(spec.resource_type, spec.field_path) for spec in FIELD_SPECS}

    assert emitted == catalogued
    assert len(flattened.fields) == len(EXPECTED_VALUES)


def test_absent_rows_keep_the_resource_index(
    flattened: GroundTruthDocument,
) -> None:
    """A condition without onset keeps its index instead of shifting later rows."""
    onsets = [
        field for field in flattened.fields if field.field_path == "onsetDateTime"
    ]

    assert [
        (field.occurrence_index, field.presence, field.value) for field in onsets
    ] == [
        (0, Presence.PRESENT, "2015"),
        (1, Presence.ABSENT, None),
    ]


def test_rows_survive_a_json_round_trip(flattened: GroundTruthDocument) -> None:
    """Serialised rows validate again and keep the known values."""
    payload = flattened.model_dump(mode="json")
    restored = GroundTruthDocument.model_validate(payload)

    assert restored == flattened
    assert restored.model_dump(mode="json") == payload
    assert index(restored)[(ResourceType.CONDITION, "code", 0)].value == "I10"
    assert index(restored)[(ResourceType.PATIENT, "name", 0)].value == (
        "Lucía García Ruiz"
    )


def test_references_are_not_followed(flattened: GroundTruthDocument) -> None:
    """Dangling references change nothing: flattening reads no other resource."""
    payload = copy.deepcopy(load_payload())
    for condition in payload["conditions"]:
        condition["subject"] = {"reference": "Patient/not-in-this-record"}
        condition["encounter"] = {"reference": "Encounter/not-in-this-record"}
    for medication in payload["medication_requests"]:
        medication["subject"] = {"reference": "Patient/not-in-this-record"}
        medication["reasonReference"] = [{"reference": "Condition/not-in-this-record"}]
    for allergy in payload["allergy_intolerances"]:
        allergy["patient"] = {"reference": "Patient/not-in-this-record"}
        allergy["encounter"] = {"reference": "Encounter/not-in-this-record"}

    mutated = flatten_record(ClinicalRecord.model_validate(payload), DOCUMENT_ID)

    assert mutated == flattened
    for field in flattened.fields:
        assert "Patient/" not in (field.value or "")
        assert "urn:uuid" not in (field.value or "")


def test_a_resource_with_no_optional_values_still_yields_rows() -> None:
    """A bare condition produces three absent rows, not zero rows."""
    record = minimal_record(
        conditions=[
            {
                "resourceType": "Condition",
                "subject": {"reference": "Patient/pat-1"},
            }
        ]
    )

    document = flatten_record(record, "doc-1")
    conditions = [
        field
        for field in document.fields
        if field.resource_type is ResourceType.CONDITION
    ]

    assert len(conditions) == 3
    assert all(
        field.presence is Presence.ABSENT and field.value is None
        for field in conditions
    )
    assert all(field.display is None for field in conditions)


def test_names_join_given_names_before_family() -> None:
    """A compound given name stays together, in the Spanish order."""
    record = minimal_record(
        patient={
            "resourceType": "Patient",
            "name": [{"given": ["Ana", "María"], "family": "García Ruiz"}],
        }
    )

    document = flatten_record(record, "doc-1")

    assert index(document)[(ResourceType.PATIENT, "name", 0)].value == (
        "Ana María García Ruiz"
    )


def test_datetimes_are_reduced_to_dates() -> None:
    """Generator timestamps become the date a note would state."""
    payload = load_payload()
    payload["conditions"][0]["onsetDateTime"] = "2026-11-20T08:30:00+00:00"
    record = ClinicalRecord.model_validate(payload)

    document = flatten_record(record, DOCUMENT_ID)

    assert index(document)[(ResourceType.CONDITION, "onsetDateTime", 0)].value == (
        "2026-11-20"
    )


@pytest.mark.parametrize(
    ("quantity", "expected"),
    [
        ({"value": 5.0, "unit": "mg"}, "5 mg"),
        ({"value": "0.50", "code": "mg"}, "0.5 mg"),
        ({"value": 1}, "1"),
    ],
    ids=["trailing-zero", "ucum-code-fallback", "bare-number"],
)
def test_doses_are_canonical(quantity: dict[str, Any], expected: str) -> None:
    """Dose values drop trailing zeros and use the unit or UCUM code."""
    payload = load_payload()
    payload["medication_requests"][0]["dosageInstruction"] = [
        {"doseAndRate": [{"doseQuantity": quantity}]}
    ]
    record = ClinicalRecord.model_validate(payload)

    document = flatten_record(record, DOCUMENT_ID)

    dose = index(document)[
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.doseAndRate.doseQuantity",
            0,
        )
    ]
    assert dose.value == expected


def test_timing_is_structured_not_language_specific() -> None:
    """The canonical timing is frequency/period + unit, not Spanish prose."""
    payload = load_payload()
    payload["medication_requests"][0]["dosageInstruction"][0]["timing"] = {
        "repeat": {"frequency": 2, "period": 1, "periodUnit": "d"}
    }
    record = ClinicalRecord.model_validate(payload)

    document = flatten_record(record, DOCUMENT_ID)

    timing = index(document)[
        (ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing", 0)
    ]
    assert timing.value == "2/1 d"


@pytest.mark.parametrize(
    "payload",
    [
        {
            "resource_type": "Condition",
            "field_path": "code",
            "presence": "absent",
            "value": "I10",
        },
        {
            "resource_type": "Condition",
            "field_path": "code",
            "presence": "absent",
            "display": "Essential hypertension",
        },
        {
            "resource_type": "Condition",
            "field_path": "code",
            "presence": "present",
        },
        {
            "resource_type": "Condition",
            "field_path": "code",
            "presence": "negated",
            "value": "I10",
        },
        {
            "resource_type": "Condition",
            "field_path": "not_catalogued",
            "presence": "absent",
        },
    ],
    ids=[
        "absent-with-value",
        "absent-with-display",
        "present-without-value",
        "negated",
        "uncatalogued",
    ],
)
def test_ground_truth_contract_is_enforced(payload: dict[str, Any]) -> None:
    """Rows cannot claim a presence the source record cannot support."""
    with pytest.raises(ValidationError):
        GroundTruthField.model_validate(payload)


def test_duplicate_rows_are_rejected() -> None:
    """The same (resource, path, occurrence) may appear only once."""
    field = GroundTruthField.model_validate(
        {
            "resource_type": "Condition",
            "field_path": "code",
            "presence": "absent",
        }
    )

    with pytest.raises(ValidationError):
        GroundTruthDocument.model_validate(
            {"document_id": "doc-1", "fields": [field, field]}
        )
