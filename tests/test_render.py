"""Tests for the seeded ES/EN discharge-summary renderer.

The FC-05 acceptance check is the first test: for every rendered note, each
present critical field's span is exactly the language's expected form, sits at
its recorded offsets, and appears in the note text. The FC-06 acceptance check
proves two seeds produce different notes over identical ground truth.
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
VARIATION_SEEDS = [1, 2, 3, 5, 8, 13, 21, 34]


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


def multi_instance_payload() -> dict[str, Any]:
    """Return the fixture with repeated conditions, medicines and allergies."""
    payload = copy.deepcopy(load_payload())

    condition = copy.deepcopy(payload["conditions"][0])
    condition["id"] = "cond-000123-3"
    condition["code"] = {
        "coding": [
            {
                "system": "http://hl7.org/fhir/sid/icd-10",
                "code": "J45",
                "display": "Asthma",
            }
        ],
        "text": "asma",
    }
    condition["clinicalStatus"]["coding"][0]["code"] = "resolved"
    condition["onsetDateTime"] = "2020-05-01"
    payload["conditions"].append(condition)

    medication = copy.deepcopy(payload["medication_requests"][0])
    medication["id"] = "med-000123-2"
    medication["medicationCodeableConcept"] = {
        "coding": [{"system": "http://www.whocc.no/atc", "code": "N02BE01"}],
        "text": "paracetamol",
    }
    dosage = medication["dosageInstruction"][0]
    dosage["text"] = "paracetamol 1 g cada 8 h"
    dosage["timing"] = {"repeat": {"frequency": 1, "period": 8, "periodUnit": "h"}}
    dosage["doseAndRate"][0]["doseQuantity"] = {
        "value": 1,
        "unit": "g",
        "system": "http://unitsofmeasure.org",
        "code": "g",
    }
    payload["medication_requests"].append(medication)

    allergy = copy.deepcopy(payload["allergy_intolerances"][0])
    allergy["id"] = "alg-000123-2"
    allergy["code"] = {
        "coding": [{"system": "http://www.whocc.no/atc", "code": "J01CA01"}],
        "text": "penicilina",
    }
    allergy["reaction"][0]["manifestation"][0] = {
        "coding": [
            {
                "system": "http://snomed.info/sct",
                "code": "126485001",
                "display": "Urticaria",
            }
        ],
        "text": "urticaria",
    }
    payload["allergy_intolerances"].append(allergy)
    return payload


def build_document(
    payload: dict[str, Any], document_id: str = DOCUMENT_ID
) -> GroundTruthDocument:
    """Validate a payload and flatten it into ground-truth rows."""
    record = ClinicalRecord.model_validate(payload)
    return flatten_record(record, document_id)


@pytest.fixture(scope="module")
def document() -> GroundTruthDocument:
    """Flatten the committed record once for the rendering tests."""
    return build_document(load_payload())


def row(
    resource_type: ResourceType,
    field_path: str,
    value: str,
    display: str | None = None,
) -> GroundTruthField:
    """Build one present row for a formatter test."""
    return GroundTruthField(
        resource_type=resource_type,
        field_path=field_path,
        presence=Presence.PRESENT,
        value=value,
        display=display,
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


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_two_seeds_produce_different_notes_with_identical_ground_truth(
    document: GroundTruthDocument, language: Language
) -> None:
    """FC-06 acceptance: the seed changes the note, never the ground truth."""
    first = render_document(document, language, seed=1)
    second = render_document(document, language, seed=2)

    assert first.text != second.text
    assert first.seed == 1
    assert second.seed == 2

    first_fields = first.field_index()
    second_fields = second.field_index()
    assert set(first_fields) == set(second_fields)
    for key, entry in first_fields.items():
        assert entry.span.text == second_fields[key].span.text

    verify_render(first, document)
    verify_render(second, document)
    verify_critical_fields(first, document, language)
    verify_critical_fields(second, document, language)


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_same_seed_renders_the_same_note(
    document: GroundTruthDocument, language: Language
) -> None:
    """A fixed seed replays the note byte for byte."""
    first = render_document(document, language, seed=7)
    second = render_document(document, language, seed=7)

    assert first == second


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_each_seed_renders_a_different_note(
    document: GroundTruthDocument, language: Language
) -> None:
    """The seed space yields distinct notes instead of a single template."""
    texts = {
        render_document(document, language, seed=seed).text for seed in VARIATION_SEEDS
    }

    assert len(texts) == len(VARIATION_SEEDS)


def test_variation_is_per_document_not_only_per_seed() -> None:
    """Two records under one seed do not share the same scaffolding."""
    payload = load_payload()
    texts = {
        render_document(build_document(payload, doc_id), Language.EN, seed=7).text
        for doc_id in ("syn-es-000123", "syn-es-000124")
    }

    assert len(texts) == 2


@pytest.mark.parametrize(
    ("language", "canonical", "abbreviations"),
    [
        (
            Language.ES,
            "Diagnósticos:",
            ("Dx:", "Tto. al alta:", "Fecha nac.:", "F. nacimiento:"),
        ),
        (
            Language.EN,
            "Diagnoses:",
            ("DOB:", "Dx:", "Rx at discharge:", "Date of birth (DOB):"),
        ),
    ],
    ids=LANGUAGE_IDS,
)
def test_abbreviations_are_sampled_across_seeds(
    document: GroundTruthDocument,
    language: Language,
    canonical: str,
    abbreviations: tuple[str, ...],
) -> None:
    """Actually abbreviated headings appear, alongside full ones."""
    texts = [
        render_document(document, language, seed=seed).text for seed in VARIATION_SEEDS
    ]
    observed = {
        abbreviation
        for abbreviation in abbreviations
        if any(abbreviation in text for text in texts)
    }

    assert len(observed) >= 2
    assert any(canonical in text for text in texts)


@pytest.mark.parametrize("seed", [1, 2])
def test_repeated_values_keep_their_own_spans_under_variation(seed: int) -> None:
    """Sampled wording never merges two occurrences of a repeated value."""
    document = build_document(multi_instance_payload())
    note = render_document(document, Language.ES, seed=seed)
    rendered = note.field_index()

    repeated = (
        (ResourceType.CONDITION, "code", 0),
        (ResourceType.CONDITION, "code", 1),
        (ResourceType.CONDITION, "code", 2),
        (ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept", 0),
        (ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept", 1),
        (ResourceType.ALLERGY_INTOLERANCE, "code", 0),
        (ResourceType.ALLERGY_INTOLERANCE, "code", 1),
    )
    rows = {
        (field.resource_type, field.field_path, field.occurrence_index): field
        for field in document.fields
    }
    for key in repeated:
        assert rendered[key].span.text == expected_form(rows[key], Language.ES)

    condition_starts = {rendered[key].span.start for key in repeated[:3]}
    assert len(condition_starts) == 3


def test_same_label_on_two_codes_keeps_distinct_spans() -> None:
    """Two codes with one shared label are still two separate occurrences."""
    payload = load_payload()
    twin = copy.deepcopy(payload["conditions"][0])
    twin["id"] = "cond-000123-twin"
    twin["code"] = {
        "coding": [
            {
                "system": "http://hl7.org/fhir/sid/icd-10",
                "code": "I10.0",
                "display": "Essential hypertension",
            }
        ],
        "text": "hipertensión arterial esencial",
    }
    payload["conditions"].append(twin)
    document = build_document(payload)
    note = render_document(document, Language.ES, seed=3)
    rendered = note.field_index()

    first = rendered[(ResourceType.CONDITION, "code", 0)]
    second = rendered[(ResourceType.CONDITION, "code", 2)]
    assert first.span.text == second.span.text == "hipertensión arterial esencial"
    assert first.span.start != second.span.start
    verify_critical_fields(note, document, Language.ES)


def test_section_order_varies_across_seeds(document: GroundTruthDocument) -> None:
    """The three clinical sections are not always in the same position."""
    resource_types = (
        ResourceType.CONDITION,
        ResourceType.ALLERGY_INTOLERANCE,
        ResourceType.MEDICATION_REQUEST,
    )
    orders: set[tuple[ResourceType, ...]] = set()
    for seed in VARIATION_SEEDS:
        note = render_document(document, Language.ES, seed=seed)
        first_start = {
            resource_type: min(
                field.span.start
                for field in note.fields
                if field.resource_type is resource_type
            )
            for resource_type in resource_types
        }
        orders.add(tuple(sorted(resource_types, key=first_start.__getitem__)))

    assert len(orders) > 1


@pytest.mark.parametrize("seed", VARIATION_SEEDS)
def test_seeded_notes_keep_every_field_in_its_expected_form(
    document: GroundTruthDocument, seed: int
) -> None:
    """Sampled wording never changes a field value, for any seed."""
    note = render_document(document, Language.ES, seed=seed)
    rendered = note.field_index()

    for field in document.fields:
        if field.presence is not Presence.PRESENT:
            continue
        key = (field.resource_type, field.field_path, field.occurrence_index)
        assert rendered[key].span.text == expected_form(field, Language.ES)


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
    """The canonical template uses each language's own wording."""
    spanish = render_document(document, Language.ES)
    english = render_document(document, Language.EN)

    assert spanish.text.startswith("Informe de alta hospitalaria\n")
    assert "Tratamiento al alta:" in spanish.text
    assert english.text.startswith("Discharge Summary\n")
    assert "Treatment at discharge:" in english.text


def test_every_ground_truth_value_used_in_the_fixture_appears(
    document: GroundTruthDocument,
) -> None:
    """The committed fixture's labels, doses and allergy values are stated."""
    note = render_document(document, Language.ES)

    for value in (
        "hipertensión arterial esencial",
        "diabetes mellitus tipo 2",
        "5 mg",
        "cada 24 h",
        "amoxicilina",
        "exantema",
    ):
        assert value in note.text
    for code in ("I10", "E11"):
        assert code not in note.text


def test_condition_labels_replace_codes_in_every_language(
    document: GroundTruthDocument,
) -> None:
    """A diagnosis is a display term; its code never leaks into the note."""
    for language in LANGUAGES:
        note = render_document(document, language)
        rendered = note.field_index()

        for index in (0, 1):
            code = rendered[(ResourceType.CONDITION, "code", index)]
            source = next(
                field
                for field in document.fields
                if field.resource_type is ResourceType.CONDITION
                and field.field_path == "code"
                and field.occurrence_index == index
            )
            assert source.value not in note.text
            assert code.span.text == expected_form(source, language)
            assert code.span.text != source.value


def test_tampered_note_is_rejected(document: GroundTruthDocument) -> None:
    """A note whose text no longer matches its spans fails both checks."""
    note = render_document(document, Language.ES)
    tampered = note.model_copy(
        update={"text": note.text.replace("hipertensión arterial esencial", "HTA", 1)}
    )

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


@pytest.mark.parametrize(
    ("code", "display", "language", "expected"),
    [
        ("44054006", None, Language.ES, "diabetes mellitus tipo 2"),
        (
            "44054006",
            "Diabetes mellitus type 2 (disorder)",
            Language.EN,
            "Diabetes mellitus type 2 (disorder)",
        ),
        (
            "123456789",
            "Rare finding (finding)",
            Language.ES,
            "Rare finding (finding)",
        ),
        (
            "123456789",
            "Rare finding (finding)",
            Language.EN,
            "Rare finding (finding)",
        ),
    ],
    ids=["curated-es", "curated-en", "fallback-es", "fallback-en"],
)
def test_expected_forms_for_condition_labels(
    code: str,
    display: str | None,
    language: Language,
    expected: str,
) -> None:
    """A diagnosis is rendered as a label, never as its code."""
    field = row(ResourceType.CONDITION, "code", code, display)

    assert expected_form(field, language) == expected
    assert expected != code
