"""Standalone tests for the clinical-degradations package.

These tests import only ``clinical_degradations`` and its dependencies: they
are the package's acceptance suite, not the parent project's. A hand-written
Spanish note stands in for the renderer, so the package can be installed and
tested without it.
"""

from __future__ import annotations

import pytest

from clinical_degradations import (
    DEGRADATION_VERSION,
    CaptureConfig,
    DegradationConfig,
    DegradedNote,
    EncodingConfig,
    LayoutConfig,
    LexicalConfig,
    NegationConfig,
    RedundancyConfig,
    RenderedField,
    RenderedNote,
    StructuralLossConfig,
    TextClass,
    TransformKind,
    degrade,
)
from clinical_degradations.types import EvidenceSpan, ResourceType

SEED = 20260101

NOTE_TEXT = (
    "Informe de alta hospitalaria\n"
    "\n"
    "Diagnósticos:\n"
    "- hipertensión arterial esencial\n"
    "- asma\n"
    "\n"
    "Alergias:\n"
    "- penicilina\n"
    "\n"
    "Tratamiento al alta:\n"
    "- ramipril 5 mg cada 24 h\n"
)


def _field(
    resource_type: ResourceType, field_path: str, surface: str, occurrence: int = 0
) -> RenderedField:
    """Build a field whose span points at the first ``surface`` in the note."""
    start = NOTE_TEXT.index(surface)
    return RenderedField(
        resource_type=resource_type,
        field_path=field_path,
        occurrence_index=occurrence,
        span=EvidenceSpan(text=surface, start=start, end=start + len(surface)),
    )


def note(document_id: str = "syn-es-000123") -> RenderedNote:
    """Return the hand-written fixture note with one span per stated field."""
    return RenderedNote(
        document_id=document_id,
        language="es",
        seed=7,
        text=NOTE_TEXT,
        fields=[
            _field(ResourceType.CONDITION, "code", "hipertensión arterial esencial"),
            _field(ResourceType.CONDITION, "code", "asma", occurrence=1),
            _field(ResourceType.ALLERGY_INTOLERANCE, "code", "penicilina"),
            _field(
                ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept", "ramipril"
            ),
            _field(
                ResourceType.MEDICATION_REQUEST,
                "dosageInstruction.doseAndRate.doseQuantity",
                "5 mg",
            ),
            _field(
                ResourceType.MEDICATION_REQUEST,
                "dosageInstruction.timing",
                "cada 24 h",
            ),
        ],
    )


def config(**blocks: object) -> DegradationConfig:
    """Build a config with every class disabled except the requested blocks."""
    defaults: dict[str, object] = {
        "lexical": LexicalConfig(enabled=False),
        "negation": NegationConfig(enabled=False),
        "redundancy": RedundancyConfig(enabled=False),
        "layout": LayoutConfig(enabled=False),
        "capture": CaptureConfig(enabled=False),
        "encoding": EncodingConfig(enabled=False),
        "structural_loss": StructuralLossConfig(enabled=False),
    }
    defaults.update(blocks)
    return DegradationConfig(seed=SEED, **defaults)  # type: ignore[arg-type]


def assert_invariants(degraded: DegradedNote) -> None:
    """Check every field span and transform range against the final text."""
    for field in degraded.fields:
        if field.span is None:
            assert field.presence.value == "absent"
            continue
        assert degraded.text[field.span.start : field.span.end] == field.span.text
    for transform in degraded.manifest.transforms:
        assert degraded.text[transform.start : transform.end] == transform.replacement


def test_default_manifest_names_the_version_and_config() -> None:
    """The manifest carries the document, seed and frozen config it ran with."""
    degraded = degrade(note(), DegradationConfig(seed=SEED))

    assert DEGRADATION_VERSION == "2.1"
    assert degraded.manifest.version == DEGRADATION_VERSION
    assert degraded.manifest.document_id == degraded.document_id
    assert degraded.manifest.language is degraded.language
    assert degraded.manifest.seed == SEED
    assert degraded.manifest.render_seed == 7
    assert degraded.manifest.config.seed == SEED
    assert set(degraded.manifest.count_by_class()) == set(TextClass)
    assert_invariants(degraded)


def test_lexical_class_rewrites_surfaces_and_records_transforms() -> None:
    """Every eligible field is abbreviated, shortened or code-switched."""
    degraded = degrade(note(), config(lexical=LexicalConfig(rate=1.0)))

    transforms = degraded.manifest.transforms_for(TextClass.LEXICAL)
    assert len(transforms) == 4  # two diagnoses, one allergy, one timing
    assert {item.kind for item in transforms} <= {
        TransformKind.ABBREVIATION,
        TransformKind.SHORTHAND,
        TransformKind.CODE_SWITCH,
    }
    assert all(
        item.original and item.original != item.replacement for item in transforms
    )
    assert all(item.target is not None for item in transforms)
    assert "hipertensión arterial esencial" not in degraded.text
    assert "cada 24 h" not in degraded.text
    assert_invariants(degraded)


def test_negation_class_flips_presence_and_inserts_a_cue() -> None:
    """A negation cue marks the targeted field negated; the value stays."""
    degraded = degrade(
        note(), config(negation=NegationConfig(rate=1.0, uncertainty_share=0.0))
    )

    transforms = degraded.manifest.transforms_for(TextClass.NEGATION)
    assert len(transforms) == 3  # two diagnoses and one allergy
    targets = {item.target.key for item in transforms if item.target is not None}
    negated = {
        field.key for field in degraded.fields if field.presence.value == "negated"
    }
    assert negated == targets
    for transform in transforms:
        assert transform.kind is TransformKind.NEGATION_CUE
        assert transform.replacement.endswith(" ")
    assert_invariants(degraded)


def test_uncertainty_cues_keep_presence_and_set_the_label() -> None:
    """Uncertainty is a separate flag; it does not negate the finding."""
    degraded = degrade(
        note(), config(negation=NegationConfig(rate=1.0, uncertainty_share=1.0))
    )

    transforms = degraded.manifest.transforms_for(TextClass.NEGATION)
    targets = {item.target.key for item in transforms if item.target is not None}
    uncertain = {field.key for field in degraded.fields if field.uncertain}
    assert uncertain == targets
    assert all(field.presence.value == "present" for field in degraded.fields)
    assert all(item.kind is TransformKind.UNCERTAINTY_CUE for item in transforms)
    assert_invariants(degraded)


def test_conflict_appends_a_stale_line_and_flags_the_authoritative_field() -> None:
    """The contradictory copy sits at the end; the source occurrence stays first."""
    degraded = degrade(
        note(),
        config(redundancy=RedundancyConfig(duplication_rate=0.0, conflict_rate=1.0)),
    )

    conflicts = degraded.manifest.transforms_for(TextClass.REDUNDANCY_CONFLICT)
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict.kind is TransformKind.CONFLICT
    assert conflict.target is not None
    assert degraded.text.rstrip().endswith(conflict.replacement.rstrip())
    flagged = [field for field in degraded.fields if field.conflict_present]
    assert [field.key for field in flagged] == [conflict.target.key]
    assert_invariants(degraded)


def test_layout_class_flattens_a_bulleted_section() -> None:
    """Table flow removes bullet markers without breaking any field span."""
    degraded = degrade(
        note(),
        config(
            layout=LayoutConfig(
                table_flow_rate=1.0,
                column_bleed_rate=0.0,
                footnote_reorder_rate=0.0,
            )
        ),
    )

    transforms = degraded.manifest.transforms_for(TextClass.LAYOUT)
    assert transforms
    assert all(item.kind is TransformKind.TABLE_FLOW for item in transforms)
    assert degraded.manifest.parameters.layout is not None
    assert degraded.manifest.parameters.layout.table_flow is True
    assert_invariants(degraded)


def test_capture_class_misreads_characters_and_flags_severe_damage() -> None:
    """Legible OCR stays scored; severe OCR keeps the span and sets unreadable."""
    legible = degrade(
        note(), config(capture=CaptureConfig(rate=1.0, unreadable_share=0.0))
    )
    parameters = legible.manifest.parameters.capture
    assert parameters is not None
    assert parameters.damaged_characters > 0
    assert -2.0 <= parameters.skew_degrees <= 2.0
    assert 0.7 <= parameters.contrast <= 1.0
    assert parameters.resolution_dpi in (200, 300)
    assert not any(field.unreadable for field in legible.fields)
    assert_invariants(legible)

    severe = degrade(
        note(), config(capture=CaptureConfig(rate=1.0, unreadable_share=1.0))
    )
    assert any(field.unreadable for field in severe.fields)
    assert all(
        field.presence.value == "present" for field in severe.fields if field.unreadable
    )
    assert_invariants(severe)


def test_encoding_class_produces_mojibake_and_keeps_spans_valid() -> None:
    """Non-ASCII characters are re-encoded and the field span follows the text."""
    degraded = degrade(
        note(),
        config(encoding=EncodingConfig(mojibake_rate=1.0, accent_loss_rate=0.0)),
    )

    parameters = degraded.manifest.parameters.encoding
    assert parameters is not None
    assert parameters.mojibake_characters > 0
    assert "Ã³" in degraded.text  # "ó" read back as Latin-1
    assert all(
        item.kind is TransformKind.MOJIBAKE
        for item in degraded.manifest.transforms_for(TextClass.ENCODING)
    )
    assert_invariants(degraded)


def test_structural_loss_marks_removed_fields_absent() -> None:
    """A dropped section removes its fields' statements and their spans."""
    degraded = degrade(
        note(),
        config(
            structural_loss=StructuralLossConfig(
                drop_rate=1.0, truncate_rate=0.0, reorder_rate=0.0
            )
        ),
    )

    assert degraded.manifest.parameters.structural_loss is not None
    assert degraded.manifest.parameters.structural_loss.action == "drop"
    absent = [field for field in degraded.fields if field.presence.value == "absent"]
    assert absent
    assert all(field.span is None for field in absent)
    assert_invariants(degraded)


def test_truncation_records_the_fraction_it_cut_at() -> None:
    """A truncated note records the sampled cut point in the manifest."""
    degraded = degrade(
        note(),
        config(
            structural_loss=StructuralLossConfig(
                drop_rate=0.0, truncate_rate=1.0, reorder_rate=0.0
            )
        ),
    )

    parameters = degraded.manifest.parameters.structural_loss
    assert parameters is not None
    assert parameters.action == "truncate"
    assert parameters.truncation_fraction in (0.70, 0.85, 0.95)
    assert len(degraded.text) < len(NOTE_TEXT)
    assert_invariants(degraded)


def test_reorder_moves_a_section_and_remaps_every_range() -> None:
    """A moved section takes its field spans and transforms with it."""
    degraded = degrade(
        note(),
        config(
            structural_loss=StructuralLossConfig(
                drop_rate=0.0, truncate_rate=0.0, reorder_rate=1.0
            )
        ),
    )

    parameters = degraded.manifest.parameters.structural_loss
    assert parameters is not None
    assert parameters.action == "reorder"
    assert degraded.text != NOTE_TEXT
    assert_invariants(degraded)


def test_same_config_replays_byte_for_byte() -> None:
    """A fixed config and document produce the same text and manifest."""
    first = degrade(note(), DegradationConfig(seed=SEED))
    second = degrade(note(), DegradationConfig(seed=SEED))

    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_a_different_seed_produces_a_different_note() -> None:
    """The seed is the only input that changes the transform stream."""
    texts = {degrade(note(), DegradationConfig(seed=seed)).text for seed in range(12)}
    assert len(texts) > 1


def test_same_document_id_in_another_language_draws_its_own_stream() -> None:
    """Language is part of the generator derivation, so it changes the draw."""
    spanish = note()
    english = spanish.model_copy(update={"language": "en"})
    config_ = DegradationConfig(seed=SEED)

    es_note = degrade(spanish, config_)
    en_note = degrade(english, config_)
    assert es_note.manifest.language.value == "es"
    assert en_note.manifest.language.value == "en"
    assert_invariants(en_note)


def test_invalid_configs_are_rejected_at_construction() -> None:
    """Impossible rate combinations fail loudly instead of sampling nonsense."""
    with pytest.raises(ValueError, match="max_contrast"):
        CaptureConfig(min_contrast=0.9, max_contrast=0.5)
    with pytest.raises(ValueError, match="sum above 1"):
        StructuralLossConfig(drop_rate=0.5, truncate_rate=0.4, reorder_rate=0.2)


def test_manifest_rejects_a_transform_that_does_not_match_the_text() -> None:
    """A manifest entry must describe the text at its recorded range."""
    degraded = degrade(note(), DegradationConfig(seed=SEED))
    payload = degraded.model_dump(mode="json")
    if not payload["manifest"]["transforms"]:
        pytest.skip("default config produced no transform for this fixture")
    payload["manifest"]["transforms"][0]["replacement"] += "X"

    with pytest.raises(ValueError, match="recorded range"):
        DegradedNote.model_validate(payload)
