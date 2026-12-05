"""Seeded degradation across the seven classes of the evaluation design.

The engine takes one rendered note and returns the degraded note with its
manifest. It never touches the ground truth: labels are added beside the text
(``negated``, ``uncertain``, ``conflict_present``, ``unreadable``), while the
authoritative value stays the source record's (``docs/08-evaluation-design.md``
§3). The classes are lexical, negation, redundancy/conflict, layout, capture,
encoding and structural loss.

Three rules keep the output checkable:

1. **Every edit is a recorded transform.** Rewrites, cue insertions, section
   copies, flattened tables, bled columns, reordered lines, OCR confusions,
   mojibake and dropped text all enter the manifest with their class, kind,
   target, removed text, inserted text and final range.
2. **Spans move with the text.** Every field span is remapped after each edit
   or move, so ``note.text[span.start:span.end] == span.text`` always holds in
   the degraded note. Structural loss removes a field's statement instead of
   leaving a stale span: the field becomes ``absent``.
3. **The seed decides.** Each class draws from
   ``SHA-256(class_seed:document_id:language:class)``, so a fixed config and
   document replay byte for byte regardless of process order. The physical
   classes record their sampled parameters (skew, contrast, resolution,
   truncation fraction) in the manifest beside the render seed.
"""

from __future__ import annotations

import hashlib
import random
import unicodedata
from dataclasses import dataclass

from clinical_degradations import tables
from clinical_degradations.config import DegradationConfig
from clinical_degradations.model import (
    CaptureParameters,
    DegradationError,
    DegradationManifest,
    DegradationParameters,
    DegradedField,
    DegradedNote,
    EncodingParameters,
    FieldTarget,
    LayoutParameters,
    StructuralLossParameters,
    TextClass,
    Transform,
    TransformKind,
)
from clinical_degradations.types import (
    EvidenceSpan,
    FieldInstance,
    FieldKey,
    Language,
    Presence,
    RenderedNote,
)


@dataclass(slots=True)
class _State:
    """Mutable note text, field spans and recorded transforms."""

    text: str
    fields: list[DegradedField]
    transforms: list[Transform]


def degrade(note: RenderedNote, config: DegradationConfig) -> DegradedNote:
    """Apply the configured degradations to one rendered note.

    Classes run in the fixed order lexical, negation, redundancy/conflict,
    layout, capture, encoding, structural loss. The order is part of the config
    version: a negation cue inserted into a line that was already abbreviated
    reads differently from the reverse, and the physical classes run last so
    their render parameters describe the note the content classes produced.
    Structural loss closes the chain because it removes text and with it the
    transforms and fields that sit inside the removed range.

    Args:
        note: Clean rendered note with one span per present field.
        config: Frozen seed and per-class settings.

    Returns:
        The degraded note, carrying its manifest of every transform and the
        per-document parameters the physical classes sampled.

    Raises:
        DegradationError: If an edit would cross a field span boundary, which
            means the engine and the renderer disagree about the layout.
    """
    state = _State(
        text=note.text,
        fields=[
            DegradedField(
                resource_type=field.resource_type,
                field_path=field.field_path,
                occurrence_index=field.occurrence_index,
                span=EvidenceSpan(
                    text=field.span.text,
                    start=field.span.start,
                    end=field.span.end,
                ),
                presence=Presence.PRESENT,
            )
            for field in note.fields
        ],
        transforms=[],
    )

    if config.lexical.enabled:
        _apply_lexical(state, note, config)
    if config.negation.enabled:
        _apply_negation(state, note, config)
    if config.redundancy.enabled:
        _apply_redundancy(state, note, config)

    parameters = DegradationParameters()
    if config.layout.enabled:
        parameters = parameters.model_copy(
            update={"layout": _apply_layout(state, note, config)}
        )
    if config.capture.enabled:
        parameters = parameters.model_copy(
            update={"capture": _apply_capture(state, note, config)}
        )
    if config.encoding.enabled:
        parameters = parameters.model_copy(
            update={"encoding": _apply_encoding(state, note, config)}
        )
    if config.structural_loss.enabled:
        parameters = parameters.model_copy(
            update={"structural_loss": _apply_structural_loss(state, note, config)}
        )

    manifest = DegradationManifest(
        document_id=note.document_id,
        language=note.language,
        seed=config.seed,
        render_seed=note.seed,
        config=config,
        parameters=parameters,
        transforms=state.transforms,
    )
    return DegradedNote(
        document_id=note.document_id,
        language=note.language,
        text=state.text,
        fields=state.fields,
        manifest=manifest,
    )


def _rng(
    seed: int,
    document_id: str,
    language: Language,
    text_class: TextClass,
) -> random.Random:
    """Return a generator fixed by seed, document, language and class."""
    material = f"{seed}:{document_id}:{str(language)}:{text_class.value}"
    digest = hashlib.sha256(material.encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _apply_lexical(
    state: _State, note: RenderedNote, config: DegradationConfig
) -> None:
    """Rewrite eligible field surfaces with abbreviations, shorthand or switches."""
    rng = _rng(
        config.lexical.effective_seed(config.seed),
        note.document_id,
        note.language,
        TextClass.LEXICAL,
    )
    keys = _eligible_keys(state, tables.LEXICAL_PATHS)
    for key in keys:
        index = _field_position(state, key)
        if index is None:
            continue
        if rng.random() >= config.lexical.rate:
            continue

        field = state.fields[index]
        choice = tables.lexical_choice(field.span.text, note.language, rng)
        if choice is None:
            continue
        kind, relative_start, relative_end, replacement = choice
        _apply_edit(
            state,
            text_class=TextClass.LEXICAL,
            kind=kind,
            target=key,
            start=field.span.start + relative_start,
            end=field.span.start + relative_end,
            replacement=replacement,
        )


def _apply_negation(
    state: _State, note: RenderedNote, config: DegradationConfig
) -> None:
    """Insert negation or uncertainty cues before eligible field values."""
    rng = _rng(
        config.negation.effective_seed(config.seed),
        note.document_id,
        note.language,
        TextClass.NEGATION,
    )
    keys = _eligible_keys(state, tables.NEGATION_PATHS)
    for key in keys:
        index = _field_position(state, key)
        if index is None:
            continue
        if rng.random() >= config.negation.rate:
            continue

        uncertain = rng.random() < config.negation.uncertainty_share
        family = tables.UNCERTAINTY_CUES if uncertain else tables.NEGATION_CUES
        cue = rng.choice(family[note.language])
        kind = (
            TransformKind.UNCERTAINTY_CUE if uncertain else TransformKind.NEGATION_CUE
        )
        field = state.fields[index]
        _apply_edit(
            state,
            text_class=TextClass.NEGATION,
            kind=kind,
            target=key,
            start=field.span.start,
            end=field.span.start,
            replacement=f"{cue} ",
        )

        index = _field_position(state, key)
        if index is None:  # pragma: no cover - the edit moves spans, not keys
            raise DegradationError(f"field {key} disappeared during negation")
        if uncertain:
            state.fields[index] = state.fields[index].model_copy(
                update={"uncertain": True}
            )
        else:
            state.fields[index] = state.fields[index].model_copy(
                update={"presence": Presence.NEGATED}
            )


def _apply_redundancy(
    state: _State, note: RenderedNote, config: DegradationConfig
) -> None:
    """Copy one clinical section and, separately, plant one contradictory copy."""
    rng = _rng(
        config.redundancy.effective_seed(config.seed),
        note.document_id,
        note.language,
        TextClass.REDUNDANCY_CONFLICT,
    )
    if rng.random() < config.redundancy.duplication_rate:
        _duplicate_section(state, rng)
    if rng.random() < config.redundancy.conflict_rate:
        _introduce_conflict(state, note.language, rng)


def _duplicate_section(state: _State, rng: random.Random) -> None:
    """Append one verbatim copy of a clinical section to the note."""
    blocks: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for field in state.fields:
        key = FieldKey(field.resource_type, field.field_path)
        if key not in tables.CONFLICT_PATHS:
            continue
        bounds = _section_bounds(state.text, field.span.start)
        if bounds not in seen:
            seen.add(bounds)
            blocks.append(bounds)
    if not blocks:
        return

    start, end = rng.choice(blocks)
    block = state.text[start:end]
    if not block.strip():
        return
    prefix = _trailing_separator(state.text)
    _apply_edit(
        state,
        text_class=TextClass.REDUNDANCY_CONFLICT,
        kind=TransformKind.SECTION_DUPLICATION,
        target=None,
        start=len(state.text),
        end=len(state.text),
        replacement=f"{prefix}{block}\n",
    )


def _introduce_conflict(state: _State, language: Language, rng: random.Random) -> None:
    """Append a stale copy of one field's line with a contradictory value.

    The copy goes at the end of the note, not beneath the authoritative line:
    the artifact is a line pasted from an older version of the record, so it
    must be far enough away that resolving the contradiction needs the section,
    not just the neighbouring line. A blank line separates it from the last
    section, including a duplicated one.
    """
    keys = [
        field.key
        for field in state.fields
        if FieldKey(field.resource_type, field.field_path) in tables.CONFLICT_PATHS
        and field.presence is Presence.PRESENT
        and not field.uncertain
    ]
    if not keys:
        return

    key = rng.choice(keys)
    index = _field_position(state, key)
    if index is None:  # pragma: no cover - keys come from the same state
        return
    field = state.fields[index]
    key_path = FieldKey(field.resource_type, field.field_path)
    current = field.span.text
    replacement_value = tables.conflict_value(key_path, current, language)
    if replacement_value is None or replacement_value == current:
        return

    line_start = state.text.rfind("\n", 0, field.span.start) + 1
    newline = state.text.find("\n", field.span.end)
    line_end = len(state.text) if newline == -1 else newline
    line = state.text[line_start:line_end]
    relative_start = field.span.start - line_start
    relative_end = field.span.end - line_start
    modified = f"{line[:relative_start]}{replacement_value}{line[relative_end:]}"

    _apply_edit(
        state,
        text_class=TextClass.REDUNDANCY_CONFLICT,
        kind=TransformKind.CONFLICT,
        target=key,
        start=len(state.text),
        end=len(state.text),
        replacement=f"{_trailing_separator(state.text)}{modified}\n",
    )

    index = _field_position(state, key)
    if index is not None:
        state.fields[index] = state.fields[index].model_copy(
            update={"conflict_present": True}
        )


def _apply_layout(
    state: _State, note: RenderedNote, config: DegradationConfig
) -> LayoutParameters:
    """Flatten a table, bleed a column or reorder a footnote, seeded per note."""
    rng = _rng(
        config.layout.effective_seed(config.seed),
        note.document_id,
        note.language,
        TextClass.LAYOUT,
    )
    table_flow = rng.random() < config.layout.table_flow_rate
    if table_flow:
        table_flow = _table_flow(state, rng)
    column_bleed = rng.random() < config.layout.column_bleed_rate
    if column_bleed:
        column_bleed = _column_bleed(state, rng)
    footnote_reorder = rng.random() < config.layout.footnote_reorder_rate
    if footnote_reorder:
        footnote_reorder = _footnote_reorder(state, rng)
    return LayoutParameters(
        table_flow=table_flow,
        column_bleed=column_bleed,
        footnote_reorder=footnote_reorder,
    )


def _table_flow(state: _State, rng: random.Random) -> bool:
    """Collapse a bulleted section into a flow line, losing its row structure."""
    blocks = _blocks(state.text)
    candidates = [block for block in blocks if _bullet_lines(state.text, *block)]
    rng.shuffle(candidates)

    for start, end in candidates:
        bullets = _bullet_lines(state.text, start, end)
        edits = [
            (line_start - 1, line_start + 2)
            for line_start in bullets
            if line_start > 0 and state.text[line_start - 1] == "\n"
        ]
        if not edits or not all(
            _edit_is_safe(state, edit_start, edit_end) for edit_start, edit_end in edits
        ):
            continue
        # Apply from the end so earlier offsets stay valid; each edit replaces
        # the newline and the bullet marker, never touching a field span.
        for order, line_start in reversed(list(enumerate(bullets))):
            if line_start == 0 or state.text[line_start - 1] != "\n":
                continue
            replacement = " " if order == 0 else " | "
            _apply_edit(
                state,
                text_class=TextClass.LAYOUT,
                kind=TransformKind.TABLE_FLOW,
                target=None,
                start=line_start - 1,
                end=line_start + 2,
                replacement=replacement,
            )
        return True
    return False


def _column_bleed(state: _State, rng: random.Random) -> bool:
    """Splice a fragment of another line into a line, as a column bleed does."""
    blocks = _blocks(state.text)
    if len(blocks) < 2:
        return False

    source_start, source_end = rng.choice(blocks)
    target_start, target_end = rng.choice(
        [block for block in blocks if block != (source_start, source_end)]
    )
    source_line_end = state.text.find("\n", source_start)
    if source_line_end == -1 or source_line_end > source_end:
        source_line_end = source_end
    fragment = state.text[source_start:source_line_end]
    for field in state.fields:
        if field.span is None:
            continue
        if source_start <= field.span.start < source_line_end:
            fragment = state.text[source_start : field.span.start]
            break
    fragment = fragment.strip()
    if len(fragment) < 3:
        return False

    target_line_start = state.text.rfind("\n", target_start, target_end) + 1
    insert_at = state.text.find("\n", target_line_start)
    if insert_at == -1 or insert_at > target_end:
        insert_at = target_end
    if insert_at == 0:
        return False

    _apply_edit(
        state,
        text_class=TextClass.LAYOUT,
        kind=TransformKind.COLUMN_BLEED,
        target=None,
        start=insert_at,
        end=insert_at,
        replacement=f" {fragment}",
    )
    return True


def _footnote_reorder(state: _State, rng: random.Random) -> bool:
    """Move a section's last line above its heading, as a misplaced footnote."""
    blocks = [
        block for block in _blocks(state.text) if _line_count(state.text, *block) > 1
    ]
    rng.shuffle(blocks)
    for start, end in blocks:
        last_start = _last_line_start(state.text, start, end)
        if last_start is None or last_start <= start:
            continue
        if not _can_move(state, last_start, end):
            continue
        if _move_block(
            state,
            text_class=TextClass.LAYOUT,
            kind=TransformKind.FOOTNOTE_REORDER,
            start=last_start,
            end=end,
            destination=start,
        ):
            return True
    return False


def _apply_capture(
    state: _State, note: RenderedNote, config: DegradationConfig
) -> CaptureParameters:
    """Misread characters with the seeded OCR model and record its parameters."""
    rng = _rng(
        config.capture.effective_seed(config.seed),
        note.document_id,
        note.language,
        TextClass.CAPTURE,
    )
    skew = round(
        rng.uniform(-config.capture.max_skew_degrees, config.capture.max_skew_degrees),
        3,
    )
    contrast = round(
        rng.uniform(config.capture.min_contrast, config.capture.max_contrast), 3
    )
    resolution = rng.choice(config.capture.resolutions_dpi)

    # Skew and low contrast are what make a scan harder to read, so they scale
    # the per-field damage probability. At rate 1 an eligible field always
    # degrades, which is what an acceptance test needs.
    skew_share = (
        abs(skew) / config.capture.max_skew_degrees
        if config.capture.max_skew_degrees
        else 0.0
    )
    contrast_share = (
        (config.capture.max_contrast - contrast)
        / (config.capture.max_contrast - config.capture.min_contrast)
        if config.capture.max_contrast > config.capture.min_contrast
        else 0.0
    )
    probability = min(
        1.0, config.capture.rate * (1.0 + 0.5 * skew_share + 0.5 * contrast_share)
    )

    damaged = 0
    for key in [field.key for field in state.fields if field.span is not None]:
        field = _field_by_key(state, key)
        if field is None or field.span is None:
            continue
        positions = [
            index
            for index, character in enumerate(field.span.text)
            if character in tables.OCR_CONFUSIONS
        ]
        if not positions:
            continue
        if rng.random() >= probability:
            continue

        severe = len(positions) >= 2 and rng.random() < config.capture.unreadable_share
        chosen = sorted(rng.sample(positions, 2)) if severe else [rng.choice(positions)]
        for position in chosen:
            field = _field_by_key(state, key)
            if field is None or field.span is None:
                break
            character = field.span.text[position]
            replacement = rng.choice(tables.OCR_CONFUSIONS[character])
            _apply_edit(
                state,
                text_class=TextClass.CAPTURE,
                kind=TransformKind.OCR_CONFUSION,
                target=key,
                start=field.span.start + position,
                end=field.span.start + position + 1,
                replacement=replacement,
            )
            damaged += 1
        if severe:
            index = _field_position(state, key)
            if index is not None:
                state.fields[index] = state.fields[index].model_copy(
                    update={"unreadable": True}
                )

    return CaptureParameters(
        skew_degrees=skew,
        contrast=contrast,
        resolution_dpi=resolution,
        damaged_characters=damaged,
    )


def _apply_encoding(
    state: _State, note: RenderedNote, config: DegradationConfig
) -> EncodingParameters:
    """Break non-ASCII characters into mojibake or strip their accents."""
    rng = _rng(
        config.encoding.effective_seed(config.seed),
        note.document_id,
        note.language,
        TextClass.ENCODING,
    )
    mojibake_count = 0
    lost = 0
    positions = [
        index for index, character in enumerate(state.text) if ord(character) > 127
    ]
    # Descending order keeps every remaining offset valid as text grows.
    for position in reversed(positions):
        character = state.text[position]
        if ord(character) <= 127:
            continue
        target = _field_at(state, position)
        if rng.random() < config.encoding.mojibake_rate:
            replacement = character.encode("utf-8").decode("latin-1")
            if replacement == character:
                continue
            _apply_edit(
                state,
                text_class=TextClass.ENCODING,
                kind=TransformKind.MOJIBAKE,
                target=target,
                start=position,
                end=position + 1,
                replacement=replacement,
            )
            mojibake_count += 1
            continue

        if rng.random() < config.encoding.accent_loss_rate:
            replacement = _strip_accent(character)
            if not replacement or replacement == character:
                continue
            _apply_edit(
                state,
                text_class=TextClass.ENCODING,
                kind=TransformKind.ACCENT_LOSS,
                target=target,
                start=position,
                end=position + 1,
                replacement=replacement,
            )
            lost += 1

    return EncodingParameters(mojibake_characters=mojibake_count, lost_accents=lost)


def _apply_structural_loss(
    state: _State, note: RenderedNote, config: DegradationConfig
) -> StructuralLossParameters:
    """Drop, truncate or reorder one part of the note, seeded per document."""
    rng = _rng(
        config.structural_loss.effective_seed(config.seed),
        note.document_id,
        note.language,
        TextClass.STRUCTURAL_LOSS,
    )
    draw = rng.random()
    drop_ceiling = config.structural_loss.drop_rate
    truncate_ceiling = drop_ceiling + config.structural_loss.truncate_rate
    reorder_ceiling = truncate_ceiling + config.structural_loss.reorder_rate

    if draw < drop_ceiling and _drop_section(state, rng):
        return StructuralLossParameters(action="drop")
    if draw < truncate_ceiling:
        fraction = rng.choice(config.structural_loss.truncation_fractions)
        if _truncate(state, fraction):
            return StructuralLossParameters(
                action="truncate", truncation_fraction=fraction
            )
    if draw < reorder_ceiling and _reorder_section(state, rng):
        return StructuralLossParameters(action="reorder")
    return StructuralLossParameters()


def _drop_section(state: _State, rng: random.Random) -> bool:
    """Remove one whole section, marking the fields it stated as absent."""
    blocks = _blocks(state.text)
    # The first block is the title: dropping it would leave a note without one
    # and teach the extractor nothing about a missing clinical section.
    order = list(range(1, len(blocks)))
    rng.shuffle(order)
    for index in order:
        start = blocks[index][0]
        end = blocks[index + 1][0] if index + 1 < len(blocks) else len(state.text)
        if not state.text[start:end].strip():
            continue
        _delete_range(
            state,
            text_class=TextClass.STRUCTURAL_LOSS,
            kind=TransformKind.SECTION_DROP,
            start=start,
            end=end,
            replacement="\n",
        )
        return True
    return False


def _truncate(state: _State, fraction: float) -> bool:
    """Cut the note at a line boundary and mark the lost fields absent."""
    target = int(len(state.text) * fraction)
    cut = state.text.rfind("\n", 0, target)
    if cut <= 0 or cut >= len(state.text):
        return False
    _delete_range(
        state,
        text_class=TextClass.STRUCTURAL_LOSS,
        kind=TransformKind.TRUNCATION,
        start=cut,
        end=len(state.text),
        replacement="\n",
    )
    return True


def _reorder_section(state: _State, rng: random.Random) -> bool:
    """Move a whole section elsewhere in the note."""
    blocks = _blocks(state.text)
    candidates = [block for block in blocks[1:] if _line_count(state.text, *block) > 0]
    rng.shuffle(candidates)
    for start, end in candidates:
        if not _can_move(state, start, end):
            continue
        destinations = [block[0] for block in blocks if block[0] != start]
        if not destinations:
            continue
        if _move_block(
            state,
            text_class=TextClass.STRUCTURAL_LOSS,
            kind=TransformKind.SECTION_REORDER,
            start=start,
            end=end,
            destination=rng.choice(destinations),
        ):
            return True
    return False


def _eligible_keys(state: _State, paths: frozenset[FieldKey]) -> list[FieldInstance]:
    """Return field identities whose catalogue path belongs to a class."""
    return [
        field.key
        for field in state.fields
        if FieldKey(field.resource_type, field.field_path) in paths
    ]


def _field_position(state: _State, key: FieldInstance) -> int | None:
    """Return the current list position of a field identity."""
    for index, field in enumerate(state.fields):
        if field.key == key:
            return index
    return None


def _field_by_key(state: _State, key: FieldInstance) -> DegradedField | None:
    """Return one field by identity, or ``None`` when it is not in the note."""
    index = _field_position(state, key)
    return None if index is None else state.fields[index]


def _field_at(state: _State, position: int) -> FieldInstance | None:
    """Return the identity of the field whose span contains ``position``."""
    for field in state.fields:
        if field.span is None:
            continue
        if field.span.start <= position < field.span.end:
            return field.key
    return None


def _apply_edit(
    state: _State,
    *,
    text_class: TextClass,
    kind: TransformKind,
    target: FieldInstance | None,
    start: int,
    end: int,
    replacement: str,
) -> None:
    """Apply one edit, remap spans and transforms, and record the transform."""
    if not 0 <= start <= end <= len(state.text):
        raise DegradationError(f"edit range {start}:{end} is outside the note")

    original = state.text[start:end]
    delta = len(replacement) - (end - start)

    for item in state.transforms:
        if start <= item.start and item.end <= end:
            raise DegradationError(
                "an edit cannot overwrite the text of a recorded transform"
            )

    moved_fields = [
        (field, *_shift(field.span.start, field.span.end, start, end, delta))
        for field in state.fields
    ]
    moved_transforms = [
        (item, *_shift(item.start, item.end, start, end, delta))
        for item in state.transforms
    ]

    new_text = f"{state.text[:start]}{replacement}{state.text[end:]}"
    state.text = new_text
    state.fields = [
        field.model_copy(
            update={
                "span": EvidenceSpan(
                    text=new_text[span_start:span_end],
                    start=span_start,
                    end=span_end,
                )
            }
        )
        for field, span_start, span_end in moved_fields
    ]
    state.transforms = [
        item.model_copy(
            update={
                "start": item_start,
                "end": item_end,
                # An edit inside an earlier transform (a cue inserted into
                # abbreviated text, say) composes into its replacement text.
                "replacement": new_text[item_start:item_end],
            }
        )
        for item, item_start, item_end in moved_transforms
    ]
    state.transforms.append(
        Transform(
            text_class=text_class,
            kind=kind,
            target=None if target is None else FieldTarget.from_key(target),
            start=start,
            end=start + len(replacement),
            original=original,
            replacement=replacement,
        )
    )


def _shift(
    span_start: int,
    span_end: int,
    edit_start: int,
    edit_end: int,
    delta: int,
) -> tuple[int, int]:
    """Move one range across an edit that replaces ``[edit_start, edit_end)``."""
    if span_end <= edit_start:
        return span_start, span_end
    if span_start >= edit_end:
        return span_start + delta, span_end + delta
    if edit_start <= span_start and span_end <= edit_end:
        # The edit replaced the whole range; the new range is the replacement.
        new_length = (edit_end - edit_start) + delta
        return edit_start, edit_start + new_length
    if span_start <= edit_start and edit_end <= span_end:
        return span_start, span_end + delta
    raise DegradationError(
        f"edit {edit_start}:{edit_end} crosses the range {span_start}:{span_end}"
    )


def _move_block(
    state: _State,
    *,
    text_class: TextClass,
    kind: TransformKind,
    start: int,
    end: int,
    destination: int,
) -> bool:
    """Move ``text[start:end)`` to ``destination`` and remap every range.

    The moved text is recorded like any other transform: ``original`` is the
    text taken out of its old place and the transform's range is where it now
    sits. Fields and earlier transforms inside the block move with it; a range
    that only partly overlaps the block would be impossible to remap, so the
    move is refused instead of inventing a manifest entry.
    """
    if not 0 < start < end <= len(state.text):
        raise DegradationError(f"move range {start}:{end} is outside the note")
    if not 0 <= destination <= len(state.text):
        raise DegradationError("move destination is outside the note")
    if destination in (start, end):
        return False

    def move_range(range_start: int, range_end: int) -> tuple[int, int]:
        """Move one half-open range across the block, or reject a straddle.

        A range that contains the block keeps its bounds when the block
        lands inside it and shrinks by the block length when the block leaves;
        its replacement text is recomputed from the moved note afterwards.
        """
        length = end - start
        if start <= range_start and range_end <= end:
            new_block_start = destination - length if destination > end else destination
            shift = new_block_start - start
            return range_start + shift, range_end + shift
        if range_end <= start:
            if destination < start and range_start >= destination:
                return range_start + length, range_end + length
            if destination < start and range_start < destination < range_end:
                return range_start, range_end + length
            return range_start, range_end
        if range_start >= end:
            # The block used to sit before this range, so removing it shifts
            # the range left; reinserting the block before the range cancels
            # that, and inserting it inside moves the range's start only.
            if destination >= range_end:
                return range_start - length, range_end - length
            if destination <= range_start:
                return range_start, range_end
            return range_start - length, range_end
        if range_start <= start and end <= range_end:
            if destination < range_start or destination > range_end:
                return range_start, range_end - length
            return range_start, range_end
        raise DegradationError("a move cannot straddle a field or transform")

    remapped_fields: list[tuple[int, int]] = []
    for field in state.fields:
        if field.span is None:
            continue
        try:
            remapped_fields.append(move_range(field.span.start, field.span.end))
        except DegradationError:
            return False

    block = state.text[start:end]
    length = end - start
    if destination > end:
        new_text = (
            f"{state.text[:start]}{state.text[end:destination]}"
            f"{block}{state.text[destination:]}"
        )
        new_start = destination - length
    else:
        new_text = (
            f"{state.text[:destination]}{block}"
            f"{state.text[destination:start]}{state.text[end:]}"
        )
        new_start = destination

    cursor = 0
    for field in state.fields:
        if field.span is None:
            continue
        span_start, span_end = remapped_fields[cursor]
        cursor += 1
        if new_text[span_start:span_end] != field.span.text:
            return False

    try:
        remapped_transforms = [
            move_range(item.start, item.end) for item in state.transforms
        ]
    except DegradationError:
        return False

    state.text = new_text
    fields: list[DegradedField] = []
    cursor = 0
    for field in state.fields:
        if field.span is None:
            fields.append(field)
            continue
        span_start, span_end = remapped_fields[cursor]
        cursor += 1
        fields.append(
            field.model_copy(
                update={
                    "span": EvidenceSpan(
                        text=new_text[span_start:span_end],
                        start=span_start,
                        end=span_end,
                    )
                }
            )
        )
    state.fields = fields
    state.transforms = [
        item.model_copy(
            update={
                "start": span_start,
                "end": span_end,
                # A transform that contained the moved text now quotes a
                # different slice of the note; recompute it so the manifest
                # still describes the text at its recorded range.
                "replacement": new_text[span_start:span_end],
            }
        )
        for item, (span_start, span_end) in zip(
            state.transforms, remapped_transforms, strict=True
        )
    ]
    state.transforms.append(
        Transform(
            text_class=text_class,
            kind=kind,
            target=None,
            start=new_start,
            end=new_start + length,
            original=block,
            replacement=block,
        )
    )
    return True


def _delete_range(
    state: _State,
    *,
    text_class: TextClass,
    kind: TransformKind,
    start: int,
    end: int,
    replacement: str,
) -> None:
    """Delete ``text[start:end)`` and mark the fields it stated absent.

    Structural loss is the only class allowed to remove text a field span
    covers, so it owns the rules: a field wholly inside the range becomes
    ``absent``; a field that only partly overlaps could not be scored honestly
    and raises. Transforms wholly inside the range disappear with the text they
    described; a transform that is cut in half is dropped rather than left
    pointing at text that no longer exists.
    """
    if not 0 <= start < end <= len(state.text):
        raise DegradationError(f"delete range {start}:{end} is outside the note")

    removed = state.text[start:end]
    delta = len(replacement) - (end - start)

    fields: list[DegradedField] = []
    for field in state.fields:
        if field.span is None:
            fields.append(field)
            continue
        span_start, span_end = field.span.start, field.span.end
        if span_end <= start:
            fields.append(field)
        elif span_start >= end:
            fields.append(
                field.model_copy(
                    update={
                        "span": EvidenceSpan(
                            text=field.span.text,
                            start=span_start + delta,
                            end=span_end + delta,
                        )
                    }
                )
            )
        elif start <= span_start and span_end <= end:
            fields.append(
                field.model_copy(
                    update={
                        "span": None,
                        "presence": Presence.ABSENT,
                        "uncertain": False,
                        "conflict_present": False,
                        "unreadable": False,
                    }
                )
            )
        else:
            raise DegradationError("structural loss cannot cut through a field span")

    transforms: list[Transform] = []
    for item in state.transforms:
        if item.end <= start:
            transforms.append(item)
        elif item.start >= end:
            transforms.append(
                item.model_copy(
                    update={"start": item.start + delta, "end": item.end + delta}
                )
            )
        # Anything inside the removed range, wholly or partly, described text
        # that no longer exists and is dropped from the manifest.

    new_text = f"{state.text[:start]}{replacement}{state.text[end:]}"
    state.text = new_text
    state.fields = fields
    state.transforms = transforms
    state.transforms.append(
        Transform(
            text_class=text_class,
            kind=kind,
            target=None,
            start=start,
            end=start + len(replacement),
            original=removed,
            replacement=replacement,
        )
    )


def _partly_overlaps(
    container_start: int, container_end: int, start: int, end: int
) -> bool:
    """Return whether a range overlaps ``[start, end)`` without fitting inside."""
    if container_end <= start or container_start >= end:
        return False
    return not (start <= container_start and container_end <= end)


def _edit_is_safe(state: _State, start: int, end: int) -> bool:
    """Return whether an edit may touch ``[start, end)`` without a false record.

    An edit wholly inside a recorded transform composes into its replacement,
    and one wholly outside leaves it alone. A partial overlap would have to
    guess which side of the replacement survived, so layout refuses it rather
    than writing a transform that does not describe the note.
    """
    for item in state.transforms:
        if item.end <= start or item.start >= end:
            continue
        if item.start <= start and end <= item.end:
            continue
        return False
    return True


def _can_move(state: _State, start: int, end: int) -> bool:
    """Return whether every field and transform is wholly inside or outside."""
    for field in state.fields:
        if field.span is not None and _partly_overlaps(
            field.span.start, field.span.end, start, end
        ):
            return False
    return all(
        not _partly_overlaps(item.start, item.end, start, end)
        for item in state.transforms
    )


def _blocks(text: str) -> list[tuple[int, int]]:
    """Return the non-blank blocks of a note as half-open line ranges."""
    blocks: list[tuple[int, int]] = []
    start: int | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            if start is None:
                start = offset
        elif start is not None:
            blocks.append((start, offset))
            start = None
        offset += len(line)
    if start is not None:
        blocks.append((start, len(text)))
    return blocks


def _bullet_lines(text: str, start: int, end: int) -> list[int]:
    """Return the absolute start offsets of the bullet lines in a block."""
    bullets: list[int] = []
    offset = start
    for line in text[start:end].splitlines(keepends=True):
        if line.startswith("- "):
            bullets.append(offset)
        offset += len(line)
    return bullets


def _line_count(text: str, start: int, end: int) -> int:
    """Return how many non-blank lines a block holds."""
    return sum(1 for line in text[start:end].splitlines() if line.strip())


def _last_line_start(text: str, start: int, end: int) -> int | None:
    """Return where the last non-blank line of a block begins."""
    trimmed = end
    while trimmed > start and text[trimmed - 1] == "\n":
        trimmed -= 1
    if trimmed == start:
        return None
    return text.rfind("\n", start, trimmed) + 1


def _strip_accent(character: str) -> str:
    """Return a character's base letter, or the character itself."""
    decomposed = unicodedata.normalize("NFKD", character)
    return "".join(item for item in decomposed if not unicodedata.combining(item))


def _trailing_separator(text: str) -> str:
    """Return the newlines needed to start a new block after ``text``."""
    if text.endswith("\n\n"):
        return ""
    if text.endswith("\n"):
        return "\n"
    return "\n\n"


def _section_bounds(text: str, offset: int) -> tuple[int, int]:
    """Return the start and end of the non-empty block around ``offset``."""
    line_start = text.rfind("\n", 0, offset) + 1
    start = line_start
    while start > 0:
        previous_end = start - 1
        previous_start = text.rfind("\n", 0, previous_end) + 1
        if not text[previous_start:previous_end].strip():
            break
        start = previous_start

    end = len(text)
    cursor = line_start
    while True:
        newline = text.find("\n", cursor)
        if newline == -1:
            break
        next_start = newline + 1
        next_newline = text.find("\n", next_start)
        next_end = len(text) if next_newline == -1 else next_newline
        if not text[next_start:next_end].strip():
            end = newline
            break
        cursor = next_start
    return start, end
