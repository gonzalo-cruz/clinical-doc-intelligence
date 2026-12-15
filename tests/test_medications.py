"""Tests for the Spanish medication lexicon and the prose renderer (V2-08)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import realism_gap
from realism_gap import document_metrics

from cdi.eval.harness import VariantField, expected_fields
from cdi.extract import ClinicalRecord, Language, Presence, ResourceType
from cdi.ingest import flatten_record
from cdi.render import (
    RenderStyle,
    expected_form,
    medication_display,
    render_document,
    verify_critical_fields,
    verify_render,
)
from cdi.render.medications import SPANISH_MEDICATION_TERMS

FIXTURES = Path(__file__).parent / "fixtures"
DOCUMENT_ID = "syn-es-000123"
LANGUAGES = (Language.ES, Language.EN)
LANGUAGE_IDS = ("es", "en")


def _payload_with_synthea_medication() -> dict:
    """Return the fixture with a Synthea US combination product."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    payload["medication_requests"][0]["medicationCodeableConcept"] = {
        "coding": [
            {
                "system": "http://www.whocc.no/atc",
                "code": "J01CR02",
                "display": "Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet",
            }
        ],
        "text": "Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet",
    }
    return payload


def _document(payload: dict | None = None):
    """Flatten the committed or supplied fixture."""
    if payload is None:
        payload = json.loads(
            (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
        )
    return flatten_record(ClinicalRecord.model_validate(payload), DOCUMENT_ID)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet",
            "amoxicilina / ácido clavulánico",
        ),
        ("Ibuprofen 400 MG Oral Tablet [Ibu]", "ibuprofeno"),
        ("Penicillin V Potassium 250 MG Oral Tablet", "fenoximetilpenicilina"),
        (
            "Acetaminophen 325 MG / Oxycodone Hydrochloride 10 MG Oral Tablet [Percocet]",
            "paracetamol / oxicodona",
        ),
        ("OxyCODONE Hydrochloride 10 MG Oral Tablet", "oxicodona"),
        ("Insulin Lispro 100 UNT/ML Injectable Solution [Humalog]", "insulina lispro"),
        ("Olanzapine 5 MG Oral Tablet", "Olanzapine 5 MG Oral Tablet"),
    ],
    ids=[
        "combination",
        "brand-suffix",
        "penicillin-v",
        "three-way-combination",
        "mixed-case",
        "insulin",
        "unknown-falls-back",
    ],
)
def test_spanish_medication_lexicon_maps_synthea_products(
    raw: str, expected: str
) -> None:
    """US product strings map to Spanish generic names, unknown names stay."""
    assert medication_display(raw, Language.ES) == expected
    assert medication_display(raw, Language.EN) == raw


def test_lexicon_values_are_spanish_generic_names_not_us_forms() -> None:
    """No translated value leaks an English dosage form or strength."""
    english_form = realism_gap.ENGLISH_PHARMACY
    for spanish in SPANISH_MEDICATION_TERMS.values():
        assert spanish and spanish == spanish.strip()
        assert english_form.search(spanish) is None, spanish


def test_spanish_template_note_prints_the_generic_name_with_a_span() -> None:
    """The translated medication is the field's expected form and keeps a span."""
    document = _document(_payload_with_synthea_medication())
    note = render_document(document, Language.ES, seed=3)
    rendered = note.field_index()
    med = rendered[(ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept", 0)]

    assert med.span.text == "amoxicilina / ácido clavulánico"
    assert "Amoxicillin" not in note.text
    assert "Tablet" not in note.text
    source = next(
        row
        for row in document.fields
        if row.resource_type is ResourceType.MEDICATION_REQUEST
        and row.field_path == "medicationCodeableConcept"
    )
    assert expected_form(source, Language.ES) == med.span.text
    verify_render(note, document)
    verify_critical_fields(note, document, Language.ES)


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_prose_style_keeps_every_field_and_has_no_bullets(language: Language) -> None:
    """Prose renders all fields with valid spans and a sentence-shaped paragraph."""
    document = _document(_payload_with_synthea_medication())
    note = render_document(document, language, seed=7, style=RenderStyle.PROSE)

    verify_render(note, document)
    verify_critical_fields(note, document, language)
    assert "- " not in note.text
    assert document_metrics(note.text).bullet_lines == 0
    assert note.text.rstrip().endswith(".")
    assert document_metrics(note.text).sentence_ends >= 3
    assert note == render_document(document, language, seed=7, style="prose")


def test_prose_style_varies_by_seed_without_changing_field_values() -> None:
    """The seed changes prose wording, never a field's expected form."""
    document = _document()
    first = render_document(document, Language.ES, seed=1, style=RenderStyle.PROSE)
    second = render_document(document, Language.ES, seed=2, style=RenderStyle.PROSE)

    assert first.text != second.text
    first_fields = first.field_index()
    second_fields = second.field_index()
    assert set(first_fields) == set(second_fields)
    for key, entry in first_fields.items():
        assert entry.span.text == second_fields[key].span.text


def test_spanish_prose_removes_english_pharmacy_terms_and_bullets() -> None:
    """The two realism-gap targets move on a record carrying a US drug name."""
    document = _document(_payload_with_synthea_medication())
    english = render_document(document, Language.EN, seed=5)
    template = render_document(document, Language.ES, seed=5)
    prose = render_document(document, Language.ES, seed=5, style=RenderStyle.PROSE)

    assert document_metrics(english.text).english_pharmacy > 0
    assert document_metrics(template.text).english_pharmacy == 0
    assert document_metrics(prose.text).english_pharmacy == 0
    assert document_metrics(template.text).bullet_lines > 0
    assert document_metrics(prose.text).bullet_lines == 0


def test_expected_fields_uses_the_display_the_variant_actually_prints() -> None:
    """New translated spans score the Spanish name; frozen legacy spans stay raw."""
    document = _document(_payload_with_synthea_medication())
    source = next(
        row
        for row in document.fields
        if row.resource_type is ResourceType.MEDICATION_REQUEST
        and row.field_path == "medicationCodeableConcept"
    )
    translated = expected_form(source, Language.ES)
    new_note = render_document(document, Language.ES, seed=1)
    new_labels = [
        VariantField(
            resource_type=field.resource_type,
            field_path=field.field_path,
            occurrence_index=field.occurrence_index,
            presence=Presence.PRESENT,
            span=field.span,
        )
        for field in new_note.fields
    ]
    new_expected = expected_fields(document, new_labels, language=Language.ES)
    new_med = next(
        item
        for item in new_expected
        if item.instance.resource_type is ResourceType.MEDICATION_REQUEST
        and item.instance.field_path == "medicationCodeableConcept"
    )
    assert new_med.value == translated

    legacy_label = next(
        label
        for label in new_labels
        if label.resource_type is ResourceType.MEDICATION_REQUEST
        and label.field_path == "medicationCodeableConcept"
    )
    legacy_span = legacy_label.span.model_copy(update={"text": source.value})
    legacy_labels = [
        legacy_label.model_copy(update={"span": legacy_span})
        if label == legacy_label
        else label
        for label in new_labels
    ]
    legacy_expected = expected_fields(document, legacy_labels, language=Language.ES)
    legacy_med = next(
        item
        for item in legacy_expected
        if item.instance.resource_type is ResourceType.MEDICATION_REQUEST
        and item.instance.field_path == "medicationCodeableConcept"
    )
    assert legacy_med.value == source.value
