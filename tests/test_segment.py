"""Tests for section segmentation (FE-01).

The contract has two halves. Section spans must tile the rendered note and
re-slice to exactly the text they claim, for both languages and for every
sampled wording variant; and input outside the discharge-summary schema must
raise instead of producing a plausible-looking cut. The last test pins the
duplicated vocabulary to the renderer, the same guard B0 uses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cdi.extract import ClinicalRecord, Language
from cdi.ingest import (
    SectionKind,
    SegmentationError,
    flatten_record,
    segment_document,
)
from cdi.ingest import segment as segment_module
from cdi.render import render_document
from cdi.render import templates as render_templates

FIXTURES = Path(__file__).parent / "fixtures"
DOCUMENT_ID = "syn-es-000123"
LANGUAGES = (Language.ES, Language.EN)
LANGUAGE_IDS = ("es", "en")
VARIATION_SEEDS = (1, 2, 3, 5, 8, 13, 21, 34)


def load_note(language: Language, seed: int | None = None) -> str:
    """Render the committed fixture as a discharge summary."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    record = ClinicalRecord.model_validate(payload)
    document = flatten_record(record, DOCUMENT_ID)
    return render_document(document, language, seed=seed).text


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_section_spans_round_trip_on_fixture(language: Language) -> None:
    """Spans tile the note, re-slice exactly, and name the canonical sections."""
    text = load_note(language)
    segmented = segment_document(text, language)

    assert segmented.language is language
    assert segmented.round_trip() == text
    assert [section.kind for section in segmented.sections] == [
        SectionKind.TITLE,
        SectionKind.PATIENT,
        SectionKind.CONDITIONS,
        SectionKind.ALLERGIES,
        SectionKind.MEDICATIONS,
    ]
    for section in segmented.sections:
        assert text[section.span.start : section.span.end] == section.span.text
        if section.heading is not None:
            heading = section.heading
            assert text[heading.start : heading.end] == heading.text

    conditions = segmented.first(SectionKind.CONDITIONS)
    allergies = segmented.first(SectionKind.ALLERGIES)
    medications = segmented.first(SectionKind.MEDICATIONS)
    assert conditions is not None and allergies is not None and medications is not None
    expected = (
        ("Diagnósticos:", "Alergias:", "Tratamiento al alta:")
        if language is Language.ES
        else ("Diagnoses:", "Allergies:", "Treatment at discharge:")
    )
    assert conditions.heading is not None
    assert allergies.heading is not None
    assert medications.heading is not None
    assert (
        conditions.heading.text,
        allergies.heading.text,
        medications.heading.text,
    ) == expected


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_language_is_detected_from_the_title(language: Language) -> None:
    """Omitting the language lets the title decide, with no ambiguity."""
    segmented = segment_document(load_note(language))
    assert segmented.language is language


@pytest.mark.parametrize("seed", VARIATION_SEEDS)
@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_every_wording_variant_round_trips(language: Language, seed: int) -> None:
    """Abbreviated headings and reordered sections still cut and tile exactly."""
    text = load_note(language, seed=seed)
    segmented = segment_document(text, language)

    assert segmented.round_trip() == text
    kinds = [section.kind for section in segmented.sections]
    assert kinds[0] is SectionKind.TITLE
    assert SectionKind.PATIENT in kinds
    for kind in (
        SectionKind.CONDITIONS,
        SectionKind.ALLERGIES,
        SectionKind.MEDICATIONS,
    ):
        assert kind in kinds


def test_inline_first_bullet_stays_in_its_section() -> None:
    """Table-flow degradation joins the heading and its first bullet."""
    text = (
        "Informe de alta hospitalaria\n"
        "\n"
        "Paciente: Lucía García Ruiz\n"
        "\n"
        "Diagnósticos: hipertensión arterial esencial | diabetes mellitus tipo 2\n"
        "\n"
        "Alergias:\n"
        "- amoxicilina: exantema\n"
    )
    segmented = segment_document(text, Language.ES)

    conditions = segmented.first(SectionKind.CONDITIONS)
    assert conditions is not None
    assert conditions.heading is not None
    assert conditions.heading.text == "Diagnósticos:"
    assert conditions.span.text.startswith("Diagnósticos: hipertensión")
    assert segmented.round_trip() == text


@pytest.mark.parametrize("language", LANGUAGES, ids=LANGUAGE_IDS)
def test_duplicate_section_is_preserved(language: Language) -> None:
    """Redundancy appends a verbatim section; both copies keep their span."""
    text = load_note(language)
    original = segment_document(text, language)
    allergies = original.first(SectionKind.ALLERGIES)
    assert allergies is not None

    extended = f"{text}\n{allergies.span.text.strip()}\n"
    segmented = segment_document(extended, language)

    assert len(segmented.all(SectionKind.ALLERGIES)) == 2
    assert segmented.round_trip() == extended


def test_missing_patient_header_is_allowed() -> None:
    """A record may state no patient fields, leaving title and sections."""
    text = (
        "Informe de alta hospitalaria\n"
        "\n"
        "Diagnósticos:\n"
        "- hipertensión arterial esencial\n"
    )
    segmented = segment_document(text, Language.ES)

    assert segmented.first(SectionKind.PATIENT) is None
    assert [section.kind for section in segmented.sections] == [
        SectionKind.TITLE,
        SectionKind.CONDITIONS,
    ]
    assert segmented.round_trip() == text


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("   \n\n", "empty"),
        (
            "Clinical Note\n\nDiagnósticos:\n- hipertensión\n",
            "recognised title",
        ),
        (
            "basura\n\nInforme de alta hospitalaria\n\nDiagnósticos:\n- HTA\n",
            "recognised title",
        ),
        (
            "Informe de alta hospitalaria\n\nPaciente: X\n",
            "no clinical section",
        ),
        (
            "Informe de alta hospitalaria\n\nPaciente: X\n\n"
            "Juicio clínico: HTA\n\nDiagnósticos:\n- HTA\n",
            "unknown heading",
        ),
        (
            "Informe de alta hospitalaria\n\nPaciente X\n\nDiagnósticos:\n- HTA\n",
            "unrecognised header line",
        ),
        (
            "Informe de alta hospitalaria\n\nDiagnósticos:\n- HTA\n\nSexo: mujer\n",
            "patient header after",
        ),
        (
            "Informe de alta hospitalaria\n\nDiagnósticos:\n- HTA\n\n"
            "Juicio clínico: HTA\n",
            "unknown heading",
        ),
    ],
)
def test_malformed_input_fails_loudly(text: str, message: str) -> None:
    """A document outside the section schema raises instead of being cut."""
    with pytest.raises(SegmentationError, match=message):
        segment_document(text)


def test_declared_language_must_match_the_title() -> None:
    """Passing the wrong language names the mismatch instead of guessing."""
    text = "Discharge Summary\n\nDiagnoses:\n- essential hypertension\n"
    with pytest.raises(SegmentationError, match="not a es title"):
        segment_document(text, Language.ES)


def test_vocabulary_matches_the_renderer() -> None:
    """The duplicated headings and labels cannot drift from their source."""
    for language in LANGUAGES:
        variants = render_templates._WORDING_VARIANTS[language]
        assert (
            segment_module._CLINICAL_HEADINGS[SectionKind.CONDITIONS][language]
            == (variants["diagnoses"])
        )
        assert (
            segment_module._CLINICAL_HEADINGS[SectionKind.ALLERGIES][language]
            == (variants["allergies"])
        )
        assert (
            segment_module._CLINICAL_HEADINGS[SectionKind.MEDICATIONS][language]
            == (variants["treatment"])
        )
        assert segment_module._TITLES[language] == variants["title"]
        assert (
            segment_module._PATIENT_LABELS["birth_date"][language]
            == (variants["birth_date"])
        )

        lexicon = render_templates._LEXICONS[language]
        assert segment_module._PATIENT_LABELS["name"][language] == (lexicon.patient,)
        assert segment_module._PATIENT_LABELS["sex"][language] == (lexicon.sex,)
