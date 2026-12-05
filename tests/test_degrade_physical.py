"""Tests for the physical degradation classes: layout, capture, encoding, loss.

The acceptance checks in ``docs/07-build-plan.md`` 1.8 are here: OCR, table and
section-drop tests that run offline, plus a manifest that records the sampled
render parameters. The capture class is a seeded OCR model rather than a
Tesseract round-trip, so the suite needs no image library, no binary and no
network; a fixed config and document still replay byte for byte.
"""

from __future__ import annotations

import json
from pathlib import Path

from cdi.degrade import (
    CaptureConfig,
    DegradationConfig,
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
from cdi.extract import ClinicalRecord, Language, Presence
from cdi.ingest import flatten_record
from cdi.render import RenderedNote, render_document

FIXTURES = Path(__file__).parent / "fixtures"
DOCUMENT_ID = "syn-es-000123"
SEED = 20260101


def render_fixture(seed: int | None = None) -> RenderedNote:
    """Render the hand-written discharge summary into a clean note."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    record = ClinicalRecord.model_validate(payload)
    document = flatten_record(record, DOCUMENT_ID)
    return render_document(document, Language.ES, seed=seed)


def physical_config(
    *,
    layout: LayoutConfig | None = None,
    capture: CaptureConfig | None = None,
    encoding: EncodingConfig | None = None,
    structural_loss: StructuralLossConfig | None = None,
) -> DegradationConfig:
    """Run exactly the requested physical class and no text class."""
    return DegradationConfig(
        seed=SEED,
        lexical=LexicalConfig(enabled=False),
        negation=NegationConfig(enabled=False),
        redundancy=RedundancyConfig(duplication_rate=0.0, conflict_rate=0.0),
        layout=layout or LayoutConfig(enabled=False),
        capture=capture or CaptureConfig(enabled=False),
        encoding=encoding or EncodingConfig(enabled=False),
        structural_loss=structural_loss or StructuralLossConfig(enabled=False),
    )


def assert_spans_match(note) -> None:
    """Check every field span and transform range in a degraded note."""
    for field in note.fields:
        if field.span is None:
            assert field.presence == Presence.ABSENT
            continue
        assert note.text[field.span.start : field.span.end] == field.span.text
    for transform in note.manifest.transforms:
        assert note.text[transform.start : transform.end] == transform.replacement


def test_capture_misreads_fields_and_records_render_parameters() -> None:
    """Legible 1-char OCR stays scored; severe multi-char OCR sets unreadable."""
    note = render_fixture()

    legible = degrade(
        note,
        physical_config(capture=CaptureConfig(rate=1.0, unreadable_share=0.0)),
    )
    parameters = legible.manifest.parameters.capture
    assert parameters is not None
    assert parameters.engine == "seeded-ocr-v1"
    assert -2.0 <= parameters.skew_degrees <= 2.0
    assert 0.7 <= parameters.contrast <= 1.0
    assert parameters.resolution_dpi in (200, 300)
    assert parameters.damaged_characters > 0

    transforms = legible.manifest.transforms_for(TextClass.CAPTURE)
    assert len(transforms) == parameters.damaged_characters
    assert all(item.kind is TransformKind.OCR_CONFUSION for item in transforms)
    assert all(item.target is not None for item in transforms)
    assert all(item.original != item.replacement for item in transforms)
    assert [field for field in legible.fields if field.unreadable] == []
    assert_spans_match(legible)

    severe = degrade(
        note,
        physical_config(capture=CaptureConfig(rate=1.0, unreadable_share=1.0)),
    )
    severe_params = severe.manifest.parameters.capture
    assert severe_params is not None
    severe_transforms = severe.manifest.transforms_for(TextClass.CAPTURE)
    assert len(severe_transforms) == severe_params.damaged_characters
    unreadable_fields = [field for field in severe.fields if field.unreadable]
    assert unreadable_fields
    assert all(field.presence == Presence.PRESENT for field in unreadable_fields)
    # Every severe unreadable field received two distinct OCR character edits.
    by_target: dict[tuple[object, str, int], int] = {}
    for item in severe_transforms:
        assert item.target is not None
        by_target[item.target.key] = by_target.get(item.target.key, 0) + 1
    assert all(by_target[field.key] == 2 for field in unreadable_fields)
    assert_spans_match(severe)


def test_capture_is_offline_and_replays_byte_for_byte() -> None:
    """No image library or Tesseract build is needed, and the seed decides."""
    note = render_fixture()
    config = physical_config(capture=CaptureConfig(rate=1.0))

    first = degrade(note, config)
    second = degrade(note, config)

    assert first.text == second.text
    assert first.manifest.parameters == second.manifest.parameters
    assert first.manifest.transforms == second.manifest.transforms


def test_table_flow_flattens_a_bulleted_section() -> None:
    """Bullets collapse into one flow line while the values survive."""
    note = render_fixture()
    degraded = degrade(
        note,
        physical_config(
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
    # One bulleted section lost its row structure; every value survives.
    assert degraded.text.count("\n- ") < note.text.count("\n- ")
    for value in (
        "hipertensión arterial esencial",
        "diabetes mellitus tipo 2",
        "amoxicilina",
        "ramipril",
    ):
        assert value in degraded.text
    assert degraded.manifest.parameters.layout is not None
    assert degraded.manifest.parameters.layout.table_flow
    assert_spans_match(degraded)


def test_column_bleed_splices_a_neighbouring_line() -> None:
    """A fragment of another line is copied into a line, as a column bleed."""
    note = render_fixture()
    degraded = degrade(
        note,
        physical_config(
            layout=LayoutConfig(
                table_flow_rate=0.0,
                column_bleed_rate=1.0,
                footnote_reorder_rate=0.0,
            )
        ),
    )

    transforms = degraded.manifest.transforms_for(TextClass.LAYOUT)
    bleed = next(item for item in transforms if item.kind is TransformKind.COLUMN_BLEED)
    assert bleed.is_insertion
    assert bleed.replacement.startswith(" ")
    assert len(degraded.text) > len(note.text)
    assert_spans_match(degraded)


def test_footnote_reorder_moves_a_line_above_its_heading() -> None:
    """The last line of a section is extracted before the section heading."""
    note = render_fixture()
    degraded = degrade(
        note,
        physical_config(
            layout=LayoutConfig(
                table_flow_rate=0.0,
                column_bleed_rate=0.0,
                footnote_reorder_rate=1.0,
            )
        ),
    )

    transforms = degraded.manifest.transforms_for(TextClass.LAYOUT)
    reorder = next(
        item for item in transforms if item.kind is TransformKind.FOOTNOTE_REORDER
    )
    assert reorder.original == reorder.replacement
    assert degraded.text[reorder.start : reorder.end] == reorder.replacement
    assert degraded.fields and all(field.span is not None for field in degraded.fields)
    assert_spans_match(degraded)


def test_section_drop_marks_the_lost_fields_absent() -> None:
    """Dropping a whole section removes its statements, not its labels."""
    note = render_fixture()
    degraded = degrade(
        note,
        physical_config(
            structural_loss=StructuralLossConfig(
                drop_rate=1.0, truncate_rate=0.0, reorder_rate=0.0
            )
        ),
    )

    assert degraded.manifest.parameters.structural_loss is not None
    assert degraded.manifest.parameters.structural_loss.action == "drop"
    transforms = degraded.manifest.transforms_for(TextClass.STRUCTURAL_LOSS)
    assert len(transforms) == 1
    assert transforms[0].kind is TransformKind.SECTION_DROP

    absent = [field for field in degraded.fields if field.presence == Presence.ABSENT]
    assert absent
    assert all(field.span is None for field in absent)
    assert some_fields_remain(degraded)
    assert degraded.text.startswith("Informe de alta hospitalaria")
    assert_spans_match(degraded)


def test_truncation_cuts_at_a_line_and_records_the_fraction() -> None:
    """Truncating at 70% keeps whole lines and marks the tail fields absent."""
    note = render_fixture()
    degraded = degrade(
        note,
        physical_config(
            structural_loss=StructuralLossConfig(
                drop_rate=0.0,
                truncate_rate=1.0,
                reorder_rate=0.0,
                truncation_fractions=(0.70,),
            )
        ),
    )

    parameters = degraded.manifest.parameters.structural_loss
    assert parameters is not None
    assert parameters.action == "truncate"
    assert parameters.truncation_fraction == 0.70
    assert len(degraded.text) < len(note.text)
    assert degraded.text.endswith("\n")

    transforms = degraded.manifest.transforms_for(TextClass.STRUCTURAL_LOSS)
    assert transforms[0].kind is TransformKind.TRUNCATION
    absent = [field for field in degraded.fields if field.presence == Presence.ABSENT]
    assert absent
    assert some_fields_remain(degraded)
    assert_spans_match(degraded)


def test_section_reorder_moves_a_whole_section() -> None:
    """Reordering preserves every value and moves its spans with it."""
    note = render_fixture()
    degraded = degrade(
        note,
        physical_config(
            structural_loss=StructuralLossConfig(
                drop_rate=0.0, truncate_rate=0.0, reorder_rate=1.0
            )
        ),
    )

    transforms = degraded.manifest.transforms_for(TextClass.STRUCTURAL_LOSS)
    reorder = next(
        item for item in transforms if item.kind is TransformKind.SECTION_REORDER
    )
    assert reorder.original == reorder.replacement
    assert degraded.text != note.text
    assert not any(field.presence == Presence.ABSENT for field in degraded.fields)
    assert len(degraded.fields) == len(note.fields)
    assert_spans_match(degraded)


def test_encoding_mojibake_breaks_accents() -> None:
    """UTF-8 read as Latin-1 produces the classic mojibake sequence."""
    note = render_fixture()
    degraded = degrade(
        note,
        physical_config(
            encoding=EncodingConfig(mojibake_rate=1.0, accent_loss_rate=0.0)
        ),
    )

    parameters = degraded.manifest.parameters.encoding
    assert parameters is not None
    assert parameters.mojibake_characters > 0
    assert parameters.lost_accents == 0
    assert "Ã" in degraded.text
    assert "Lucía" not in degraded.text
    assert all(
        item.kind is TransformKind.MOJIBAKE
        for item in degraded.manifest.transforms_for(TextClass.ENCODING)
    )
    assert_spans_match(degraded)


def test_encoding_accent_loss_strips_diacritics() -> None:
    """The lighter damage keeps the letter and loses the accent."""
    note = render_fixture()
    degraded = degrade(
        note,
        physical_config(
            encoding=EncodingConfig(mojibake_rate=0.0, accent_loss_rate=1.0)
        ),
    )

    parameters = degraded.manifest.parameters.encoding
    assert parameters is not None
    assert parameters.lost_accents > 0
    assert "Lucia Garcia Ruiz" in degraded.text
    assert "Lucía" not in degraded.text
    assert all(
        item.kind is TransformKind.ACCENT_LOSS
        for item in degraded.manifest.transforms_for(TextClass.ENCODING)
    )
    assert_spans_match(degraded)


def test_manifest_records_the_render_seed_and_every_parameter_block() -> None:
    """A split manifest can name both the render and the degradation inputs."""
    note = render_fixture(seed=7)
    degraded = degrade(note, DegradationConfig(seed=SEED))

    manifest = degraded.manifest
    assert manifest.render_seed == 7
    assert manifest.seed == SEED
    assert manifest.parameters.layout is not None
    assert manifest.parameters.capture is not None
    assert manifest.parameters.encoding is not None
    assert manifest.parameters.structural_loss is not None
    assert manifest.version == "2.1"


def test_full_physical_chain_replays_byte_for_byte() -> None:
    """Layout, capture, encoding and loss together stay deterministic."""
    note = render_fixture(seed=11)
    config = DegradationConfig(seed=SEED)
    first = degrade(note, config)
    second = degrade(note, config)

    assert first.text == second.text
    assert first.fields == second.fields
    assert first.manifest == second.manifest


def some_fields_remain(note) -> bool:
    """Return whether any field still points at text in the note."""
    return any(field.span is not None for field in note.fields)
