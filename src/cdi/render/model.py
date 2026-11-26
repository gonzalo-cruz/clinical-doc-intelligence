"""A rendered note and the evidence spans that support its fields.

The renderer turns the flattened ground truth of one record into a
discharge-summary note and records, for every present field, the character
span where the note states it. A span is what makes the text checkable: the
note alone cannot prove which occurrence of a repeated value belongs to which
resource instance.

Spans use half-open character offsets into the rendered text, the same
convention as ``cdi.extract.EvidenceSpan``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.extract import EvidenceSpan, Language, Presence, ResourceType
from cdi.ingest import GroundTruthDocument, GroundTruthField

FieldInstance = tuple[ResourceType, str, int]


class RenderError(RuntimeError):
    """A note does not carry the fields its ground truth states."""


class RenderedField(BaseModel):
    """One ground-truth field as it appears in a rendered note."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(ge=0)
    span: EvidenceSpan

    @property
    def key(self) -> FieldInstance:
        """Return the field identity shared with the flattened rows."""
        return (self.resource_type, self.field_path, self.occurrence_index)


class RenderedNote(BaseModel):
    """Note text plus one span per stated field."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    language: Language
    seed: int | None = Field(
        default=None,
        description=(
            "Variation seed the note was rendered with; None is the canonical "
            "template. Recorded so a split manifest can replay the note."
        ),
    )
    text: str = Field(min_length=1)
    fields: list[RenderedField] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_spans(self) -> RenderedNote:
        """Reject duplicate fields and spans that do not match the text."""
        seen: set[FieldInstance] = set()
        for field in self.fields:
            if field.key in seen:
                raise ValueError(f"duplicate rendered field: {field.key}")
            seen.add(field.key)
            if self.text[field.span.start : field.span.end] != field.span.text:
                raise ValueError(f"span for {field.key} does not match the text")
        return self

    def field_index(self) -> dict[FieldInstance, RenderedField]:
        """Index rendered fields by their identity."""
        return {field.key: field for field in self.fields}


def verify_render(note: RenderedNote, document: GroundTruthDocument) -> None:
    """Check the note states exactly the fields the ground truth presents.

    Args:
        note: The rendered note to check.
        document: The flattened rows the note was rendered from.

    Raises:
        RenderError: If the document ids differ, a present row has no span, an
            absent row has a span, a span is not in the ground truth, or a span
            no longer matches the note text.
    """
    if note.document_id != document.document_id:
        raise RenderError(
            f"note is for {note.document_id}, rows are for {document.document_id}"
        )

    source: dict[FieldInstance, GroundTruthField] = {
        (field.resource_type, field.field_path, field.occurrence_index): field
        for field in document.fields
    }
    rendered = note.field_index()

    for key, row in source.items():
        if row.presence is Presence.PRESENT:
            if key not in rendered:
                raise RenderError(f"present field {key} has no span")
        elif key in rendered:
            raise RenderError(f"absent field {key} must not have a span")

    for key, field in rendered.items():
        if key not in source:
            raise RenderError(f"rendered field {key} is not in the ground truth")
        if note.text[field.span.start : field.span.end] != field.span.text:
            raise RenderError(f"span for {key} does not match the note text")
