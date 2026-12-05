"""Tests for the seeded text-class degradation engine.

One acceptance test per class — lexical, negation, redundancy/conflict — plus
the two invariants every class must keep: a fixed seed replays byte for byte,
and every field span still matches the degraded text.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

import cdi.degrade.tables as tables
from cdi.degrade import (
    CaptureConfig,
    DegradationConfig,
    DegradationError,
    DegradedField,
    EncodingConfig,
    LayoutConfig,
    LexicalConfig,
    NegationConfig,
    RedundancyConfig,
    StructuralLossConfig,
    TextClass,
    TransformKind,
    degrade,
)
from cdi.degrade.engine import _apply_edit, _State
from cdi.extract import (
    ClinicalRecord,
    EvidenceSpan,
    Language,
    Presence,
    ResourceType,
)
from cdi.ingest import flatten_record
from cdi.render import RenderedNote, render_document
from cdi.render.model import RenderedField

FIXTURES = Path(__file__).parent / "fixtures"
DOCUMENT_ID = "syn-es-000123"
SEED = 20260101

LEXICAL_KINDS = {
    TransformKind.ABBREVIATION,
    TransformKind.SHORTHAND,
    TransformKind.CODE_SWITCH,
}


def render_fixture(language: Language = Language.ES) -> RenderedNote:
    """Render the hand-written discharge summary into a clean note."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    record = ClinicalRecord.model_validate(payload)
    document = flatten_record(record, DOCUMENT_ID)
    return render_document(document, language)


def config_for(
    *,
    lexical: LexicalConfig | None = None,
    negation: NegationConfig | None = None,
    redundancy: RedundancyConfig | None = None,
) -> DegradationConfig:
    """Build a config that runs exactly the requested text class."""
    return DegradationConfig(
        seed=SEED,
        lexical=lexical or LexicalConfig(enabled=False),
        negation=negation or NegationConfig(enabled=False),
        redundancy=redundancy
        or RedundancyConfig(duplication_rate=0.0, conflict_rate=0.0),
        layout=LayoutConfig(enabled=False),
        capture=CaptureConfig(enabled=False),
        encoding=EncodingConfig(enabled=False),
        structural_loss=StructuralLossConfig(enabled=False),
    )


def assert_spans_match(note) -> None:
    """Check every field span and every transform range in the degraded note."""
    for field in note.fields:
        assert note.text[field.span.start : field.span.end] == field.span.text
    for transform in note.manifest.transforms:
        assert note.text[transform.start : transform.end] == transform.replacement


def condition_note(text: str, label: str) -> RenderedNote:
    """Build a minimal rendered note with one condition label and no newline."""
    start = text.index(label)
    return RenderedNote(
        document_id="syn-es-minimal",
        language=Language.ES,
        text=text,
        fields=[
            RenderedField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                occurrence_index=0,
                span=EvidenceSpan(text=label, start=start, end=start + len(label)),
            )
        ],
    )


def test_cdi_degrade_reexports_the_standalone_package() -> None:
    """The project surface is the package, not a second implementation."""
    import clinical_degradations

    import cdi.degrade

    assert cdi.degrade.degrade is clinical_degradations.degrade
    assert cdi.degrade.DegradationConfig is clinical_degradations.DegradationConfig
    assert cdi.degrade.DEGRADATION_VERSION == clinical_degradations.DEGRADATION_VERSION


def test_lexical_class_rewrites_surfaces_and_records_transforms() -> None:
    """Every eligible field is abbreviated, shortened or code-switched."""
    note = render_fixture()
    degraded = degrade(note, config_for(lexical=LexicalConfig(rate=1.0)))

    transforms = degraded.manifest.transforms_for(TextClass.LEXICAL)
    assert len(transforms) == 4  # two diagnoses, one allergy, one timing
    assert {item.kind for item in transforms} <= LEXICAL_KINDS
    assert all(
        item.original and item.original != item.replacement for item in transforms
    )
    assert all(item.target is not None for item in transforms)

    # The full diagnosis labels and the spelled-out timing are gone; the
    # abbreviation, shorthand or the other language's term is in their place.
    assert "hipertensión arterial esencial" not in degraded.text
    assert "diabetes mellitus tipo 2" not in degraded.text
    assert "cada 24 h" not in degraded.text

    assert degraded.manifest.count_by_class()[TextClass.LEXICAL] == len(transforms)
    assert_spans_match(degraded)


def test_negation_class_marks_the_field_negated_and_inserts_a_cue() -> None:
    """A negation cue flips the field label and sits before its value."""
    note = render_fixture()
    degraded = degrade(
        note,
        config_for(negation=NegationConfig(rate=1.0, uncertainty_share=0.0)),
    )

    transforms = degraded.manifest.transforms_for(TextClass.NEGATION)
    assert len(transforms) == 3  # two diagnoses, one allergy
    assert all(item.kind is TransformKind.NEGATION_CUE for item in transforms)

    fields = degraded.field_index()
    for transform in transforms:
        assert transform.target is not None
        field = fields[transform.target.key]
        assert field.presence == Presence.NEGATED
        assert not field.uncertain
        assert field.span.start == transform.end
        assert transform.replacement.endswith(" ")

    assert_spans_match(degraded)


def test_negation_class_can_insert_uncertainty_without_negating() -> None:
    """Uncertainty cues are a separate family and keep the presence label."""
    note = render_fixture()
    degraded = degrade(
        note,
        config_for(negation=NegationConfig(rate=1.0, uncertainty_share=1.0)),
    )

    transforms = degraded.manifest.transforms_for(TextClass.NEGATION)
    assert transforms
    assert all(item.kind is TransformKind.UNCERTAINTY_CUE for item in transforms)

    fields = degraded.field_index()
    for transform in transforms:
        assert transform.target is not None
        field = fields[transform.target.key]
        assert field.uncertain
        assert field.presence == Presence.PRESENT

    assert_spans_match(degraded)


def test_redundancy_conflict_class_copies_a_section_and_contradicts_a_value() -> None:
    """The class both duplicates a section and plants a stale contradictory line."""
    note = render_fixture()
    degraded = degrade(
        note,
        config_for(
            redundancy=RedundancyConfig(duplication_rate=1.0, conflict_rate=1.0)
        ),
    )

    transforms = degraded.manifest.transforms_for(TextClass.REDUNDANCY_CONFLICT)
    kinds = {item.kind for item in transforms}
    assert kinds == {
        TransformKind.SECTION_DUPLICATION,
        TransformKind.CONFLICT,
    }

    duplication = next(
        item for item in transforms if item.kind is TransformKind.SECTION_DUPLICATION
    )
    assert duplication.target is None
    heading = duplication.replacement.strip().splitlines()[0]
    assert heading
    assert degraded.text.count(heading) >= 2

    conflict = next(item for item in transforms if item.kind is TransformKind.CONFLICT)
    assert conflict.target is not None
    field = degraded.field_index()[conflict.target.key]
    assert field.conflict_present
    assert field.presence == Presence.PRESENT
    # The authoritative value stays on the original occurrence; the copied line
    # carries a different value.
    assert field.span.text not in conflict.replacement
    # The stale line lands at the end of the note, separated by a blank line,
    # rather than beside the authoritative occurrence.
    stale_line = conflict.replacement.strip()
    lines = degraded.text.splitlines()
    assert lines[-1] == stale_line
    assert lines[-2] == ""
    assert conflict.end == len(degraded.text)

    assert_spans_match(degraded)


def test_all_classes_together_keep_labels_and_spans() -> None:
    """The seven classes compose on one note without corrupting each other."""
    note = render_fixture()
    degraded = degrade(
        note,
        DegradationConfig(
            seed=SEED,
            lexical=LexicalConfig(rate=1.0),
            negation=NegationConfig(rate=1.0, uncertainty_share=0.5),
            redundancy=RedundancyConfig(duplication_rate=1.0, conflict_rate=1.0),
            layout=LayoutConfig(
                table_flow_rate=1.0,
                column_bleed_rate=1.0,
                footnote_reorder_rate=1.0,
            ),
            capture=CaptureConfig(rate=1.0),
            encoding=EncodingConfig(mojibake_rate=1.0, accent_loss_rate=1.0),
            # Reorder rather than drop: a drop would remove the transforms the
            # earlier classes recorded inside the dropped section.
            structural_loss=StructuralLossConfig(
                drop_rate=0.0, truncate_rate=0.0, reorder_rate=1.0
            ),
        ),
    )

    counts = degraded.manifest.count_by_class()
    assert len(counts) == 7
    assert all(count > 0 for count in counts.values())

    fields = degraded.field_index()
    for transform in degraded.manifest.transforms_for(TextClass.LEXICAL):
        assert transform.target is not None
        assert transform.replacement in fields[transform.target.key].span.text
    for field in degraded.fields:
        if field.uncertain:
            assert not field.conflict_present
        assert not (field.uncertain and field.presence == Presence.NEGATED)

    assert_spans_match(degraded)


def test_conflict_values_are_real_contradictions() -> None:
    """A stale copy must not repeat the value as a translation or annotation."""
    asthma = tables.conflict_value(tables.CONDITION_CODE, "asma", Language.ES)
    assert asthma is not None
    assert asthma not in {"asma", "asthma"}

    hypertension = tables.conflict_value(tables.CONDITION_CODE, "HTA", Language.ES)
    assert hypertension is not None
    assert hypertension not in {
        "HTA",
        "hipertensión arterial esencial",
        "essential hypertension",
        "essential (primary) hypertension",
    }

    allergy = tables.conflict_value(tables.ALLERGY_CODE, "penic.", Language.ES)
    assert allergy is not None
    assert allergy not in {"penic.", "penicilina", "penicillin"}

    # A sulfonamide combination is the same family as the sulfa decoy, so the
    # alias table must resolve both sides to the same concept.
    sulfa = tables._concepts("Sulfamethoxazole / Trimethoprim")
    assert sulfa & tables._concepts("sulfamidas")
    assert "sulfonamides" in sulfa
    assert "sulfonamides" in tables._concepts("sulfametoxazol")
    assert "sulfonamides" in tables._concepts("co-trimoxazole")

    # No real mutation exists, so no conflict may be claimed.
    assert tables.conflict_value(tables.MEDICATION_TIMING, "QOD", Language.ES) is None
    assert tables.conflict_value(tables.MEDICATION_DOSE, "1", Language.ES) is None
    assert tables.conflict_value(tables.MEDICATION_DOSE, "5 mg", Language.ES) == "10 mg"


def test_qualified_surfaces_are_not_contradicted_by_aliases() -> None:
    """Qualified labels and product names still map to their base concept."""
    assert tables._concepts("Asthma (disorder)") & {"asthma"}
    assert tables._concepts("Penicillin V") & {"penicillin"}
    assert tables._concepts("penic. V") & {"penicillin"}
    assert tables._concepts("Acetaminophen 325 MG Oral Tablet") & {"paracetamol"}

    asthma = tables.conflict_value(
        tables.CONDITION_CODE, "Asthma (disorder)", Language.ES
    )
    assert asthma is not None
    assert tables._concepts(asthma).isdisjoint({"asthma"})

    penicillin = tables.conflict_value(tables.ALLERGY_CODE, "Penicillin V", Language.ES)
    assert penicillin is not None
    assert tables._concepts(penicillin).isdisjoint({"penicillin"})

    paracetamol = tables.conflict_value(
        tables.MEDICATION_NAME,
        "Acetaminophen 325 MG Oral Tablet",
        Language.ES,
    )
    assert paracetamol is not None
    assert tables._concepts(paracetamol).isdisjoint({"paracetamol"})


def test_multi_concept_surfaces_exclude_every_contained_concept() -> None:
    """A combined surface must not be contradicted by any concept it names."""
    combined_medication = "Acetaminophen 325 MG / Ibuprofen 200 MG"
    medication = tables.conflict_value(
        tables.MEDICATION_NAME, combined_medication, Language.ES
    )
    assert medication is not None
    assert tables._concepts(medication).isdisjoint(
        tables._concepts(combined_medication)
    )

    combined_condition = "Asthma with essential hypertension"
    condition = tables.conflict_value(
        tables.CONDITION_CODE, combined_condition, Language.ES
    )
    assert condition is not None
    assert tables._concepts(condition).isdisjoint(tables._concepts(combined_condition))


def test_conflict_skips_uncertain_fields() -> None:
    """An uncertain field gets no contradictory copy; that is not a real conflict."""
    note = condition_note("Diagnósticos:\n- asma", "asma")
    degraded = degrade(
        note,
        DegradationConfig(
            seed=SEED,
            lexical=LexicalConfig(enabled=False),
            negation=NegationConfig(rate=1.0, uncertainty_share=1.0),
            redundancy=RedundancyConfig(duplication_rate=0.0, conflict_rate=1.0),
            layout=LayoutConfig(enabled=False),
            capture=CaptureConfig(enabled=False),
            encoding=EncodingConfig(enabled=False),
            structural_loss=StructuralLossConfig(enabled=False),
        ),
    )

    assert degraded.manifest.transforms_for(TextClass.REDUNDANCY_CONFLICT) == []
    field = degraded.fields[0]
    assert field.uncertain
    assert not field.conflict_present


def test_edit_inside_a_transform_composes_its_replacement() -> None:
    """A later insertion inside an earlier change keeps both records true."""
    state = _State(text="abc", fields=[], transforms=[])
    _apply_edit(
        state,
        text_class=TextClass.LEXICAL,
        kind=TransformKind.ABBREVIATION,
        target=None,
        start=1,
        end=2,
        replacement="XY",
    )
    _apply_edit(
        state,
        text_class=TextClass.NEGATION,
        kind=TransformKind.NEGATION_CUE,
        target=None,
        start=2,
        end=2,
        replacement="!",
    )

    assert state.text == "aX!Yc"
    first, second = state.transforms
    assert (first.start, first.end, first.replacement) == (1, 4, "X!Y")
    assert (second.start, second.end, second.replacement) == (2, 3, "!")

    with pytest.raises(DegradationError):
        _apply_edit(
            state,
            text_class=TextClass.LEXICAL,
            kind=TransformKind.ABBREVIATION,
            target=None,
            start=1,
            end=4,
            replacement="z",
        )


def test_edit_that_partially_crosses_a_field_span_is_rejected() -> None:
    """A partial overlap cannot be remapped, so the edit is refused untouched."""
    state = _State(
        text="abcdef",
        fields=[
            DegradedField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                span={"text": "bcd", "start": 1, "end": 4},
                presence=Presence.PRESENT,
            )
        ],
        transforms=[],
    )

    with pytest.raises(DegradationError, match="crosses the range"):
        _apply_edit(
            state,
            text_class=TextClass.LEXICAL,
            kind=TransformKind.ABBREVIATION,
            target=None,
            start=3,
            end=5,
            replacement="X",
        )

    assert state.text == "abcdef"
    assert state.fields[0].span.start == 1
    assert state.fields[0].span.end == 4


def test_lexical_offsets_survive_casefold_expansion() -> None:
    """Matching uses original-string offsets, not a length-changing casefold."""
    surface = "Straße asthma"
    choice = tables.lexical_choice(surface, Language.EN, random.Random(0))
    assert choice is not None
    _, start, end, replacement = choice
    assert surface[:start] + replacement + surface[end:] == "Straße asma"


def test_note_without_trailing_newline_and_no_clinical_fields() -> None:
    """Edge layouts degrade without breaking spans or inventing transforms."""
    minimal = condition_note("Diagnósticos:\n- asma", "asma")
    config = DegradationConfig(
        seed=SEED,
        lexical=LexicalConfig(rate=1.0),
        negation=NegationConfig(rate=1.0, uncertainty_share=0.0),
        redundancy=RedundancyConfig(duplication_rate=1.0, conflict_rate=1.0),
    )
    degraded = degrade(minimal, config)
    assert degraded.manifest.transforms
    assert_spans_match(degraded)

    empty = RenderedNote(
        document_id="syn-es-empty",
        language=Language.ES,
        text="Informe de alta hospitalaria\n",
        fields=[],
    )
    unchanged = degrade(empty, config)
    assert unchanged.text == empty.text
    assert unchanged.manifest.transforms == []


def test_same_seed_replays_the_same_degraded_note() -> None:
    """A fixed config and document produce identical text and transforms."""
    note = render_fixture(language=Language.EN)
    config = DegradationConfig(seed=SEED)

    first = degrade(note, config)
    second = degrade(note, config)

    assert first.text == second.text
    assert first.manifest == second.manifest
    assert first.fields == second.fields


def test_different_documents_do_not_share_draws() -> None:
    """The document id enters the generator, as in the renderer's seeding."""
    note = render_fixture()
    other = note.model_copy(update={"document_id": "syn-es-999999"})
    config = DegradationConfig(seed=SEED)

    first = degrade(note, config)
    second = degrade(other, config)

    assert first.manifest.transforms != second.manifest.transforms
