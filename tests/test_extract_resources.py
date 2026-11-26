"""Tests for the four-resource clinical record schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cdi.extract import ClinicalRecord

FIXTURES = Path(__file__).parent / "fixtures"


def load_example() -> dict[str, Any]:
    """Load the hand-written discharge-summary record."""
    return json.loads((FIXTURES / "clinical_record.json").read_text(encoding="utf-8"))


def minimal_record(**overrides: Any) -> dict[str, Any]:
    """Return the smallest valid record, with overrides applied."""
    record: dict[str, Any] = {
        "patient": {
            "resourceType": "Patient",
            "id": "pat-1",
            "name": [{"family": "García Ruiz"}],
        }
    }
    record.update(overrides)
    return record


def test_hand_written_example_validates() -> None:
    """The committed example parses into the four resource lists."""
    record = ClinicalRecord.model_validate(load_example())

    assert record.patient.id == "pat-000123"
    assert [condition.code.coding[0].code for condition in record.conditions] == [
        "I10",
        "E11",
    ]
    assert record.medication_requests[0].medicationCodeableConcept.text == "ramipril"
    assert record.allergy_intolerances[0].criticality == "high"


def test_record_survives_a_fhir_json_round_trip() -> None:
    """Serialised output validates again and keeps FHIR field names."""
    record = ClinicalRecord.model_validate(load_example())

    dumped = record.to_fhir_dict()

    assert dumped["patient"]["resourceType"] == "Patient"
    assert dumped["conditions"][0]["resourceType"] == "Condition"
    assert "birth_date" not in dumped["patient"]
    assert ClinicalRecord.model_validate(dumped).patient.id == "pat-000123"


def test_optional_lists_default_to_empty() -> None:
    """A patient-only record is valid; the resource lists are optional."""
    record = ClinicalRecord.model_validate(minimal_record())

    assert record.conditions == []
    assert record.medication_requests == []
    assert record.allergy_intolerances == []


def test_patient_is_required() -> None:
    """A record cannot exist without its patient."""
    with pytest.raises(ValidationError):
        ClinicalRecord.model_validate({})


@pytest.mark.parametrize(
    "payload",
    [{"resourceType": "Patient", "id": "pat-2"}],
    ids=["id-only"],
)
def test_patient_must_be_identifiable(payload: dict[str, Any]) -> None:
    """A patient with neither name nor identifier cannot be reviewed."""
    with pytest.raises(ValidationError):
        ClinicalRecord.model_validate(minimal_record(patient=payload))


def test_identifier_alone_identifies_the_patient() -> None:
    """An identifier is enough when the document gives no name."""
    record = ClinicalRecord.model_validate(
        minimal_record(
            patient={"resourceType": "Patient", "identifier": [{"value": "1"}]}
        )
    )

    assert record.patient.name is None


def test_condition_required_fields_are_enforced() -> None:
    """A Condition without its subject reference is rejected."""
    with pytest.raises(ValidationError):
        ClinicalRecord.model_validate(
            minimal_record(
                conditions=[
                    {"resourceType": "Condition", "code": {"text": "hipertensión"}}
                ]
            )
        )


def test_condition_optional_fields_may_be_omitted() -> None:
    """clinicalStatus, code and onset are FHIR-optional and may be absent."""
    record = ClinicalRecord.model_validate(
        minimal_record(
            conditions=[
                {
                    "resourceType": "Condition",
                    "subject": {"reference": "Patient/pat-1"},
                }
            ]
        )
    )

    assert record.conditions[0].code is None
    assert record.conditions[0].clinicalStatus is None


@pytest.mark.parametrize(
    "payload",
    [
        {
            "resourceType": "MedicationRequest",
            "status": "active",
            "intent": "order",
            "medicationCodeableConcept": {"text": "ramipril"},
        },
        {
            "resourceType": "MedicationRequest",
            "status": "active",
            "subject": {"reference": "Patient/pat-1"},
            "medicationCodeableConcept": {"text": "ramipril"},
        },
        {
            "resourceType": "MedicationRequest",
            "intent": "order",
            "subject": {"reference": "Patient/pat-1"},
            "medicationCodeableConcept": {"text": "ramipril"},
        },
        {
            "resourceType": "MedicationRequest",
            "status": "active",
            "intent": "order",
            "subject": {"reference": "Patient/pat-1"},
        },
    ],
    ids=["no-subject", "no-intent", "no-status", "no-medication"],
)
def test_medication_request_required_fields_are_enforced(
    payload: dict[str, Any],
) -> None:
    """subject, status, intent and a medication choice are all required."""
    with pytest.raises(ValidationError):
        ClinicalRecord.model_validate(minimal_record(medication_requests=[payload]))


def test_medication_request_optional_fields_may_be_omitted() -> None:
    """Dosage and authored date are optional in FHIR."""
    record = ClinicalRecord.model_validate(
        minimal_record(
            medication_requests=[
                {
                    "resourceType": "MedicationRequest",
                    "status": "active",
                    "intent": "order",
                    "subject": {"reference": "Patient/pat-1"},
                    "medicationCodeableConcept": {"text": "ramipril"},
                }
            ]
        )
    )

    assert record.medication_requests[0].dosageInstruction is None


def test_allergy_intolerance_requires_a_patient() -> None:
    """An AllergyIntolerance without its patient reference is rejected."""
    with pytest.raises(ValidationError):
        ClinicalRecord.model_validate(
            minimal_record(
                allergy_intolerances=[
                    {
                        "resourceType": "AllergyIntolerance",
                        "code": {"text": "penicilina"},
                    }
                ]
            )
        )


def test_allergy_intolerance_optional_fields_may_be_omitted() -> None:
    """Reaction, code and criticality may all be absent."""
    record = ClinicalRecord.model_validate(
        minimal_record(
            allergy_intolerances=[
                {
                    "resourceType": "AllergyIntolerance",
                    "patient": {"reference": "Patient/pat-1"},
                }
            ]
        )
    )

    assert record.allergy_intolerances[0].reaction is None
    assert record.allergy_intolerances[0].code is None


def test_unknown_top_level_key_is_rejected() -> None:
    """A typo in the record shape fails loudly instead of being ignored."""
    with pytest.raises(ValidationError):
        ClinicalRecord.model_validate(minimal_record(observations=[]))


def test_wrong_resource_type_is_rejected() -> None:
    """A Condition in the medication list is a shape error, not a datum."""
    with pytest.raises(ValidationError):
        ClinicalRecord.model_validate(
            minimal_record(
                medication_requests=[
                    {
                        "resourceType": "Condition",
                        "subject": {"reference": "Patient/pat-1"},
                    }
                ]
            )
        )
