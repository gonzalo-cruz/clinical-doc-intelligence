"""Seeded text-class degradation: lexical, negation, redundancy and conflict.

The engine takes one rendered note and returns the degraded note with its
manifest. It never touches the ground truth: labels are added beside the text
(``negated``, ``uncertain``, ``conflict_present``), while the authoritative
value stays the source record's (``docs/08-evaluation-design.md`` §3).

Three rules keep the output checkable:

1. **Every edit is a recorded transform.** Lexical rewrites, cue insertions,
   section duplications and contradictory copies all enter the manifest with
   their class, kind, target, removed text, inserted text and final range.
2. **Spans move with the text.** Every field span is remapped after each edit,
   so ``note.text[span.start:span.end] == span.text`` always holds in the
   degraded note.
3. **The seed decides.** Each class draws from
   ``SHA-256(class_seed:document_id:language:class)``, so a fixed config and
   document replay byte for byte regardless of process order.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from cdi.degrade import tables
from cdi.degrade.config import DegradationConfig
from cdi.degrade.model import (
    DegradationError,
    DegradationManifest,
    DegradedField,
    DegradedNote,
    FieldTarget,
    TextClass,
    Transform,
    TransformKind,
)
from cdi.extract import EvidenceSpan, FieldKey, Language, Presence
from cdi.render.model import FieldInstance, RenderedNote


@dataclass(slots=True)
class _State:
    """Mutable note text, field spans and recorded transforms."""

    text: str
    fields: list[DegradedField]
    transforms: list[Transform]


def degrade(note: RenderedNote, config: DegradationConfig) -> DegradedNote:
    """Apply the configured text degradations to one rendered note.

    Classes run in the fixed order lexical, negation, redundancy/conflict. The
    order is part of the config version: a negation cue inserted into a line
    that was already abbreviated reads differently from the reverse.

    Args:
        note: Clean rendered note with one span per present field.
        config: Frozen seed and per-class settings.

    Returns:
        The degraded note, carrying its manifest of every transform.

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
                span=field.span,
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

    manifest = DegradationManifest(
        document_id=note.document_id,
        language=note.language,
        seed=config.seed,
        config=config,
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
    material = f"{seed}:{document_id}:{language.value}:{text_class.value}"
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
