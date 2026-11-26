"""Tests for the deterministic ES/EN discharge-summary renderer.

The acceptance check is the first test: for every rendered note, each present
critical field's span is exactly the language's expected form, sits at its
recorded offsets, and appears in the note text.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cdi.extract import (
    ClinicalRecord,
    HarmTier,
    Language,
    Presence,
    ResourceType,
)
from cdi.ingest import GroundTruthDocument, GroundTruthField, flatten_record
from cdi.render import (
    RenderError,
    expected_form,
    render_document,
    verify_critical_fields,
    verify_render,
)

FIXTURES = Path(__file__).parent / "fixtures"
DOCUMENT_ID = "syn-es-000123"
LANGUAGES = [Language.ES, Language.EN]
LANGUAGE_IDS = ["es", "en"]


def load_payload() -> dict[str, Any]:
    """Load the hand-written discharge-summary record."""
    path = FIXTURES / "clinical_record.json"
    return json.loads(path.read_text(encoding="utf-8"))


def eight_hourly_payload() -> dict[str, Any]:
    """Return the fixture with a medicine taken every 8 hours."""
    payload = copy.deepcopy(load_payload())
    payload["medication_requests"][0]["dosageInstruction"][0]["timing"] = {
        "repeat": {"frequency": 1, "period": 8, "periodUnit": "h"}
    }
    return payload


def build_document(payload: dict[str, Any]) -> GroundTruthDocument:
    """Validate a payload and flatten it into ground-truth rows."""
    record = ClinicalRecord.model_validate(payload)
    return flatten_record(record, DOCUMENT_ID)


@pytest.fixture(scope="module")
def document() -> GroundTruthDocument:
    """Flatten the committed record once for the rendering tests."""
    return build_document(load_payload())


def row(resource_type: ResourceType, field_path: str, value: str) -> GroundTruthField:
    """Build one present row for a formatter test."""
    return GroundTruthField(
        resource_type=resource_type,
        field_path=field_path,
        presence=Presence.PRESENT,
        value=value,
    )


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
@pytest.mark.parametrize(
    "payload_factory",
    [load_payload, eight_hourly_payload],
    ids=["once-daily", "every-8h"],
)
def test_every_critical_field_appears_in_its_expected_form(
    language: Language,
    payload_factory: Callable[[], dict[str, Any]],
) -> None:
    """Each note proves every present critical field reads its expected form."""
    flattened = build_document(payload_factory())
    note = render_document(flattened, language)

    verify_critical_fields(note, flattened, language)
    rendered = note.field_index()
    critical = [
        field
        for field in flattened.fields
        if field.presence is Presence.PRESENT and field.tier is HarmTier.CRITICAL
    ]

    assert critical
    for field in critical:
        expected = expected_form(field, language)
        entry = rendered[
            (field.resource_type, field.field_path, field.occurrence_index)
        ]
        assert entry.span.text == expected
        assert note.text[entry.span.start : entry.span.end] == expected
        assert expected in note.text


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_rendering_is_deterministic(
    document: GroundTruthDocument, language: Language
) -> None:
    """Two renders of one record are identical."""
    first = render_document(document, language)
    second = render_document(document, language)

    assert first == second


def test_every_present_field_has_a_span_and_absent_ones_do_not(
    document: GroundTruthDocument,
) -> None:
    """Span presence mirrors the ground truth's presence state."""
    note = render_document(document, Language.ES)
    rendered = note.field_index()

    for field in document.fields:
        key = (field.resource_type, field.field_path, field.occurrence_index)
        assert (key in rendered) is (field.presence is Presence.PRESENT)


def test_span_text_matches_note_offsets(document: GroundTruthDocument) -> None:
    """Every recorded span is the substring at its own offsets."""
    note = render_document(document, Language.EN)

    for field in note.fields:
        assert note.text[field.span.start : field.span.end] == field.span.text


def test_titles_and_sections_follow_the_language(
    document: GroundTruthDocument,
) -> None:
    """Each language uses its own fixed template wording."""
    spanish = render_document(document, Language.ES)
    english = render_document(document, Language.EN)

    assert spanish.text.startswith("Informe de alta hospitalaria\n")
    assert "Tratamiento al alta:" in spanish.text
    assert english.text.startswith("Discharge Summary\n")
    assert "Treatment at discharge:" in english.text


def test_every_ground_truth_value_used_in_the_fixture_appears(
    document: GroundTruthDocument,
) -> None:
    """The committed fixture's codes, doses and allergy values are stated."""
    note = render_document(document, Language.ES)

    for value in ("I10", "E11", "5 mg", "cada 24 h", "amoxicilina", "exantema"):
        assert value in note.text


def test_tampered_note_is_rejected(document: GroundTruthDocument) -> None:
    """A note whose text no longer matches its spans fails both checks."""
    note = render_document(document, Language.ES)
    tampered = note.model_copy(update={"text": note.text.replace("I10", "I99", 1)})

    with pytest.raises(RenderError):
        verify_render(tampered, document)
    with pytest.raises(RenderError):
        verify_critical_fields(tampered, document, Language.ES)


def test_absent_critical_field_has_no_span_and_no_expected_form(
    document: GroundTruthDocument,
) -> None:
    """An absent row cannot be asserted as appearing in the note."""
    absent = next(
        field
        for field in document.fields
        if field.field_path == "onsetDateTime" and field.presence is Presence.ABSENT
    )
    note = render_document(document, Language.EN)

    key = (absent.resource_type, absent.field_path, absent.occurrence_index)
    assert key not in note.field_index()
    with pytest.raises(RenderError):
        expected_form(absent, Language.EN)


def test_empty_optional_sections_are_omitted() -> None:
    """A record with only a patient renders no invented clinical sections."""
    record = ClinicalRecord.model_validate(
        {
            "patient": {
                "resourceType": "Patient",
                "name": [{"family": "García"}],
            }
        }
    )
    flattened = flatten_record(record, "doc-min")

    note = render_document(flattened, Language.EN)

    assert "Patient: García" in note.text
    for section in ("Diagnoses:", "Allergies:", "Treatment at discharge:"):
        assert section not in note.text


@pytest.mark.parametrize(
    ("resource_type", "field_path", "value", "language", "expected"),
    [
        (
            ResourceType.PATIENT,
            "birthDate",
            "1962-03-14",
            Language.ES,
            "14/03/1962",
        ),
        (
            ResourceType.PATIENT,
            "birthDate",
            "1962-03-14",
            Language.EN,
            "1962-03-14",
        ),
        (
            ResourceType.PATIENT,
            "birthDate",
            "2015",
            Language.ES,
            "2015",
        ),
        (ResourceType.PATIENT, "gender", "female", Language.ES, "mujer"),
        (ResourceType.PATIENT, "gender", "female", Language.EN, "female"),
        (
            ResourceType.CONDITION,
            "clinicalStatus",
            "active",
            Language.ES,
            "activo",
        ),
        (
            ResourceType.CONDITION,
            "clinicalStatus",
            "active",
            Language.EN,
            "active",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.doseAndRate.doseQuantity",
            "5 mg",
            Language.ES,
            "5 mg",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
            "1/1 d",
            Language.ES,
            "cada 24 h",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
            "1/1 d",
            Language.EN,
            "every 24 hours",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
            "1/8 h",
            Language.ES,
            "cada 8 h",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
            "1/8 h",
            Language.EN,
            "every 8 hours",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
            "2/1 d",
            Language.ES,
            "dos veces al día",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
            "2/1 d",
            Language.EN,
            "twice daily",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
            "1/1 wk",
            Language.ES,
            "cada 1 semana",
        ),
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
            "QD",
            Language.EN,
            "QD",
        ),
        (
            ResourceType.ALLERGY_INTOLERANCE,
            "reaction.manifestation",
            "exantema",
            Language.EN,
            "exantema",
        ),
    ],
    ids=[
        "date-es",
        "date-en",
        "partial-date",
        "gender-es",
        "gender-en",
        "status-es",
        "status-en",
        "dose",
        "timing-daily-es",
        "timing-daily-en",
        "timing-8h-es",
        "timing-8h-en",
        "timing-twice-es",
        "timing-twice-en",
        "timing-weekly-es",
        "timing-named",
        "allergy-reaction",
    ],
)
def test_expected_forms(
    resource_type: ResourceType,
    field_path: str,
    value: str,
    language: Language,
    expected: str,
) -> None:
    """Language-specific fields have one fixed, proven rendering."""
    assert expected_form(row(resource_type, field_path, value), language) == expected
