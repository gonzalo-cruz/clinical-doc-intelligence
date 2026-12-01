"""Tests for the field-level extraction schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cdi.extract import (
    CriticalityStratum,
    DocumentExtraction,
    ExtractedField,
    HarmTier,
    Presence,
    WeightScheme,
)

FIXTURES = Path(__file__).parent / "fixtures"


def load_extraction() -> dict[str, Any]:
    """Load the hand-written extraction for the Spanish summary."""
    path = FIXTURES / "extraction_es.json"
    return json.loads(path.read_text(encoding="utf-8"))


def field_payload(**overrides: Any) -> dict[str, Any]:
    """Return a valid present field, with overrides applied."""
    payload: dict[str, Any] = {
        "resource_type": "Condition",
        "field_path": "code",
        "presence": "present",
        "value": "I10",
        "evidence": {"text": "I10", "start": 0, "end": 3},
    }
    payload.update(overrides)
    return payload


def test_hand_written_example_validates() -> None:
    """The committed extraction parses and covers every presence state."""
    extraction = DocumentExtraction.model_validate(load_extraction())

    assert extraction.document_id == "syn-es-000123"
    assert len(extraction.fields) == 11
    assert {field.presence for field in extraction.fields} == {
        Presence.PRESENT,
        Presence.NEGATED,
        Presence.ABSENT,
    }


def test_example_spans_point_at_their_text() -> None:
    """Every evidence offset slices the source document to the quoted text."""
    extraction = DocumentExtraction.model_validate(load_extraction())
    source = (FIXTURES / "discharge_summary_es.txt").read_text(encoding="utf-8")

    for field in extraction.fields:
        if field.evidence is not None:
            assert source[field.evidence.start : field.evidence.end] == (
                field.evidence.text
            )


def test_occurrence_index_separates_repeated_fields() -> None:
    """Two conditions score as two independent field instances."""
    extraction = DocumentExtraction.model_validate(load_extraction())
    codes = [
        field
        for field in extraction.fields
        if field.field_path == "code" and field.resource_type == "Condition"
    ]

    assert [field.value for field in codes] == [
        "hipertensión arterial esencial",
        "diabetes mellitus tipo 2",
    ]
    assert [field.occurrence_index for field in codes] == [0, 1]


def test_occurrence_index_follows_the_resource_not_the_field() -> None:
    """A missing onset keeps its condition's index instead of shifting onto #1."""
    onset_absent = field_payload(
        field_path="onsetDateTime",
        occurrence_index=0,
        presence="absent",
        value=None,
        evidence=None,
    )
    onset_present = field_payload(
        field_path="onsetDateTime", occurrence_index=1, value="2015"
    )
    codes = [field_payload(occurrence_index=0), field_payload(occurrence_index=1)]
    extraction = DocumentExtraction.model_validate(
        {
            "document_id": "doc-1",
            "language": "es",
            "fields": [codes[0], onset_absent, codes[1], onset_present],
        }
    )
    onsets = [
        field for field in extraction.fields if field.field_path == "onsetDateTime"
    ]

    assert [field.occurrence_index for field in onsets] == [0, 1]
    assert [field.value for field in onsets] == [None, "2015"]


def test_duplicate_field_instance_is_rejected() -> None:
    """The same (resource, path, occurrence) may appear only once."""
    field = ExtractedField.model_validate(field_payload())

    with pytest.raises(ValidationError):
        DocumentExtraction.model_validate(
            {
                "document_id": "doc-1",
                "language": "en",
                "fields": [field, field],
            }
        )


def test_empty_extraction_is_allowed() -> None:
    """Structural loss can leave no fields; that is a valid extraction."""
    extraction = DocumentExtraction.model_validate(
        {"document_id": "doc-1", "language": "en"}
    )

    assert extraction.fields == []


@pytest.mark.parametrize("presence", ["present", "negated"])
def test_stated_fields_require_an_evidence_span(presence: str) -> None:
    """A field the document states must cite where it came from."""
    with pytest.raises(ValidationError):
        ExtractedField.model_validate(field_payload(presence=presence, evidence=None))


@pytest.mark.parametrize("presence", ["present", "negated"])
def test_stated_fields_require_a_value(presence: str) -> None:
    """Present and negated fields carry the entity they refer to."""
    with pytest.raises(ValidationError):
        ExtractedField.model_validate(field_payload(presence=presence, value=None))


def test_absent_field_needs_no_evidence_or_value() -> None:
    """Reporting absence is explicit and carries nothing else."""
    field = ExtractedField.model_validate(
        field_payload(presence="absent", value=None, evidence=None)
    )

    assert field.presence is Presence.ABSENT
    assert field.value is None


def test_absent_field_must_not_carry_a_value() -> None:
    """An absent field with a value is a contradiction."""
    with pytest.raises(ValidationError):
        ExtractedField.model_validate(field_payload(presence="absent"))


def test_absent_field_may_cite_the_statement_of_absence() -> None:
    """Absence can be grounded in "no known allergies" without carrying a value."""
    field = ExtractedField.model_validate(
        field_payload(
            resource_type="AllergyIntolerance",
            presence="absent",
            value=None,
            evidence={"text": "No refiere alergias conocidas", "start": 0, "end": 29},
        )
    )

    assert field.value is None
    assert field.evidence is not None


def test_empty_value_is_rejected() -> None:
    """An empty string is not a value."""
    with pytest.raises(ValidationError):
        ExtractedField.model_validate(field_payload(value=""))


def test_field_outside_the_catalogue_is_rejected() -> None:
    """Fields must be catalogued, or they would score at an arbitrary weight."""
    with pytest.raises(ValidationError):
        ExtractedField.model_validate(field_payload(field_path="note"))


def test_unknown_resource_type_is_rejected() -> None:
    """Only the four in-scope resources are accepted."""
    with pytest.raises(ValidationError):
        ExtractedField.model_validate(field_payload(resource_type="Observation"))


@pytest.mark.parametrize(
    "evidence",
    [
        {"text": "I10", "start": 2, "end": 2},
        {"text": "I10", "start": 3, "end": 2},
        {"text": "I10", "start": -1, "end": 3},
        {"text": "", "start": 0, "end": 3},
    ],
    ids=["empty-span", "reversed-span", "negative-start", "empty-text"],
)
def test_invalid_evidence_spans_are_rejected(evidence: dict[str, Any]) -> None:
    """Offsets must be a non-empty, forward half-open interval."""
    with pytest.raises(ValidationError):
        ExtractedField.model_validate(field_payload(evidence=evidence))


def test_conflict_flag_defaults_to_false() -> None:
    """Conflict is opt-in and tracks degradation, not absence."""
    field = ExtractedField.model_validate(field_payload())

    assert field.conflict_present is False


def test_field_exposes_its_criticality() -> None:
    """Each field reports tier, stratum and weight without a lookup table."""
    critical = ExtractedField.model_validate(field_payload())
    contextual = ExtractedField.model_validate(
        field_payload(
            resource_type="Patient",
            field_path="name",
            value="Lucía",
            evidence={"text": "Lucía", "start": 0, "end": 5},
        )
    )

    assert critical.tier is HarmTier.CRITICAL
    assert critical.stratum is CriticalityStratum.CRITICAL
    assert critical.weight() == 5
    assert contextual.tier is HarmTier.CONTEXTUAL
    assert contextual.stratum is CriticalityStratum.NON_CRITICAL
    assert contextual.weight(WeightScheme.FLAT) == 1


def test_unknown_keys_are_rejected() -> None:
    """A misspelt key must not silently drop a field attribute."""
    with pytest.raises(ValidationError):
        ExtractedField.model_validate(field_payload(confidence=0.9))


def test_schema_serialises_for_llm_structured_output() -> None:
    """The model emits a JSON Schema for providers; Pydantic stays authoritative.

    The generated schema does not encode catalogue membership or the
    presence/value/evidence rules, so FE-02 must validate model output with
    ``DocumentExtraction`` rather than trust the provider's schema.
    """
    schema = DocumentExtraction.model_json_schema()

    assert schema["title"] == "DocumentExtraction"
    assert "present" in schema["$defs"]["Presence"]["enum"]
    assert "presence" in schema["$defs"]["ExtractedField"]["properties"]
