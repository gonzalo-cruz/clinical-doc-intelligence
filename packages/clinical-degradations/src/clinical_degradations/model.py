"""Degraded note, field labels and the transform manifest.

A degraded note is the renderer's text after the seeded text-class
degradations run, with three extra things the clean note does not need:

- **Fields carry their label.** A negation cue flips the field's presence to
  ``negated``; a contradictory stale copy sets ``conflict_present``. The value
  and its span stay on the authoritative occurrence.
- **Every transform is recorded.** A ``Transform`` says which class and kind
  changed the text, which field it targeted, the text it removed and the text
  it inserted, and where the inserted text sits **in the final note**. The
  manifest therefore describes the degraded document, not a patch to replay.
- **The config is reproduced.** The manifest carries the frozen config, so a
  split manifest can replay the degradation of a document exactly (FC-09).

Field spans keep the clean renderer's convention: half-open character offsets
into the note text, one span per present field. The span text is the degraded
surface (for example ``HTA``), while the ground-truth value stays the source
record's canonical value; closing that gap is the extractor's job.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clinical_degradations.config import DEGRADATION_VERSION, DegradationConfig
from clinical_degradations.types import (
    EvidenceSpan,
    FieldInstance,
    Language,
    Presence,
    ResourceType,
)


class DegradationError(RuntimeError):
    """A degradation edit would break a field span or the note structure."""


class TextClass(StrEnum):
    """The seven degradation classes of the evaluation design."""

    LEXICAL = "lexical"
    NEGATION = "negation"
    REDUNDANCY_CONFLICT = "redundancy_conflict"
    LAYOUT = "layout"
    CAPTURE = "capture"
    ENCODING = "encoding"
    STRUCTURAL_LOSS = "structural_loss"


class TransformKind(StrEnum):
    """The concrete rewrite a transform applies."""

    ABBREVIATION = "abbreviation"
    SHORTHAND = "shorthand"
    CODE_SWITCH = "code_switch"
    NEGATION_CUE = "negation_cue"
    UNCERTAINTY_CUE = "uncertainty_cue"
    SECTION_DUPLICATION = "section_duplication"
    CONFLICT = "conflict"
    TABLE_FLOW = "table_flow"
    COLUMN_BLEED = "column_bleed"
    FOOTNOTE_REORDER = "footnote_reorder"
    OCR_CONFUSION = "ocr_confusion"
    MOJIBAKE = "mojibake"
    ACCENT_LOSS = "accent_loss"
    SECTION_DROP = "section_drop"
    TRUNCATION = "truncation"
    SECTION_REORDER = "section_reorder"


class FieldTarget(BaseModel):
    """One field instance a transform applies to."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)

    @classmethod
    def from_key(cls, key: FieldInstance) -> FieldTarget:
        """Build a target from a field identity tuple."""
        resource_type, field_path, occurrence_index = key
        return cls(
            resource_type=resource_type,
            field_path=field_path,
            occurrence_index=occurrence_index,
        )

    @property
    def key(self) -> FieldInstance:
        """Return the field identity shared with rendered and extracted fields."""
        return (self.resource_type, self.field_path, self.occurrence_index)


class Transform(BaseModel):
    """One recorded change to the note.

    Attributes:
        text_class: The degradation class that made the change.
        kind: The concrete rewrite.
        target: Field instance the change was aimed at, when there is one.
            A section duplication has no single target.
        start: Start offset of ``replacement`` in the final degraded text.
        end: End offset of ``replacement`` in the final degraded text.
        original: Text removed by the change. Empty for an insertion.
        replacement: Text the change inserted at ``[start, end)``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text_class: TextClass
    kind: TransformKind
    target: FieldTarget | None = None
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    original: str = ""
    replacement: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check_edit(self) -> Transform:
        """Reject ranges that run backwards or an insertion that removes text."""
        if self.end < self.start:
            raise ValueError("transform end must not precede start")
        if self.end == self.start and self.original:
            raise ValueError("an insertion cannot remove text")
        return self

    @property
    def is_insertion(self) -> bool:
        """Return whether the transform only inserted text."""
        return self.original == ""


class DegradedField(BaseModel):
    """One rendered field as it stands after degradation.

    A field keeps its span while the note still states it. Structural loss
    removes the statement, so the field becomes ``absent`` with no span; a
    single-character OCR confusion stays legible and scored, while severe
    multi-character OCR damage keeps its span and sets ``unreadable``, which
    the evaluation design counts in the integrity report instead of scoring as
    accuracy.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)
    span: EvidenceSpan | None = None
    presence: Presence
    uncertain: bool = Field(
        default=False,
        description="An uncertainty cue ('posible', 'descartar') was inserted.",
    )
    conflict_present: bool = Field(
        default=False,
        description="A contradictory copy of this field's value is in the note.",
    )
    unreadable: bool = Field(
        default=False,
        description="Simulated OCR damage touched this field's value.",
    )

    @model_validator(mode="after")
    def _check_span(self) -> DegradedField:
        """Keep the span contract aligned with presence."""
        if self.presence is Presence.ABSENT:
            if self.span is not None:
                raise ValueError("an absent degraded field must not carry a span")
            if self.unreadable:
                raise ValueError("an absent degraded field cannot be unreadable")
        elif self.span is None:
            raise ValueError(f"a {self.presence} degraded field requires a span")
        return self

    @property
    def key(self) -> FieldInstance:
        """Return the field identity shared with rendered and extracted fields."""
        return (self.resource_type, self.field_path, self.occurrence_index)


class CaptureParameters(BaseModel):
    """The render parameters the capture class actually used.

    Attributes:
        engine: Identifier of the OCR model, so a manifest names its renderer.
        skew_degrees: Page rotation applied before the scan, in degrees.
        contrast: Scan contrast multiplier in the configured range.
        resolution_dpi: Scan resolution in dots per inch.
        damaged_characters: Characters the OCR model misread.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine: str = "seeded-ocr-v1"
    skew_degrees: float
    contrast: float
    resolution_dpi: int = Field(gt=0)
    damaged_characters: int = Field(ge=0)


class LayoutParameters(BaseModel):
    """Which layout operations ran on the note."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    table_flow: bool = False
    column_bleed: bool = False
    footnote_reorder: bool = False


class EncodingParameters(BaseModel):
    """How much encoding damage ran on the note."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mojibake_characters: int = Field(ge=0)
    lost_accents: int = Field(ge=0)


class StructuralLossParameters(BaseModel):
    """The structural operation chosen for the note, when one ran."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["drop", "truncate", "reorder"] | None = None
    truncation_fraction: float | None = Field(default=None, gt=0.0, lt=1.0)


class DegradationParameters(BaseModel):
    """Everything the physical classes sampled for one document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    layout: LayoutParameters | None = None
    capture: CaptureParameters | None = None
    encoding: EncodingParameters | None = None
    structural_loss: StructuralLossParameters | None = None


class DegradationManifest(BaseModel):
    """The seeds, parameters, config and every transform of one degraded note.

    Attributes:
        render_seed: Seed the clean note was rendered with, so the manifest
            names both halves of the pipeline. ``None`` is the canonical
            template.
        parameters: Render and degradation parameters sampled per document.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    language: Language
    seed: int
    render_seed: int | None = None
    version: str = DEGRADATION_VERSION
    config: DegradationConfig
    parameters: DegradationParameters = Field(default_factory=DegradationParameters)
    transforms: list[Transform] = Field(default_factory=list)

    def transforms_for(self, text_class: TextClass) -> list[Transform]:
        """Return the transforms one class applied, in execution order."""
        return [item for item in self.transforms if item.text_class is text_class]

    def count_by_class(self) -> dict[TextClass, int]:
        """Return the transform count per class, zero included."""
        counts = dict.fromkeys(TextClass, 0)
        for item in self.transforms:
            counts[item.text_class] += 1
        return counts


class DegradedNote(BaseModel):
    """A rendered note with text-class degradation applied."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    language: Language
    text: str = Field(min_length=1)
    fields: list[DegradedField] = Field(default_factory=list)
    manifest: DegradationManifest

    @model_validator(mode="after")
    def _check_note(self) -> DegradedNote:
        """Reject inconsistent spans, duplicate fields or a foreign manifest."""
        if self.manifest.document_id != self.document_id:
            raise ValueError("manifest belongs to another document")
        if self.manifest.language is not self.language:
            raise ValueError("manifest language does not match the note")

        seen: set[FieldInstance] = set()
        for field in self.fields:
            if field.key in seen:
                raise ValueError(f"duplicate degraded field: {field.key}")
            seen.add(field.key)
            if field.span is None:
                continue
            if self.text[field.span.start : field.span.end] != field.span.text:
                raise ValueError(f"span for {field.key} does not match the note")

        for item in self.manifest.transforms:
            if self.text[item.start : item.end] != item.replacement:
                raise ValueError(
                    f"{item.kind} transform does not sit at its recorded range"
                )
        return self

    def field_index(self) -> dict[FieldInstance, DegradedField]:
        """Index the degraded fields by identity."""
        return {field.key: field for field in self.fields}
