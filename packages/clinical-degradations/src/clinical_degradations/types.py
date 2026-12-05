"""Vocabulary shared by the degradation engine and its callers.

The package owns these small types instead of importing them from the clinical
document project it was extracted from, so it installs and tests on its own.
A note object from that project is structurally compatible with
:class:`RenderedNote`: the engine only reads ``document_id``, ``language``,
``seed``, ``text`` and ``fields``, and each field's ``resource_type``,
``field_path``, ``occurrence_index`` and ``span``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResourceType(StrEnum):
    """The FHIR resource types the degradation rules target."""

    PATIENT = "Patient"
    CONDITION = "Condition"
    MEDICATION_REQUEST = "MedicationRequest"
    ALLERGY_INTOLERANCE = "AllergyIntolerance"


class Language(StrEnum):
    """Document language."""

    ES = "es"
    EN = "en"


class Presence(StrEnum):
    """Whether and how the document states a field."""

    PRESENT = "present"
    ABSENT = "absent"
    NEGATED = "negated"


class FieldKey(NamedTuple):
    """Hashable field identity, ignoring occurrence."""

    resource_type: ResourceType
    field_path: str


FieldInstance = tuple[ResourceType, str, int]
"""One field instance: resource type, field path and occurrence index."""


class EvidenceSpan(BaseModel):
    """Half-open character span in the note that supports a field value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, description="Verbatim source text.")
    start: int = Field(ge=0, description="Inclusive character offset.")
    end: int = Field(gt=0, description="Exclusive character offset.")

    @model_validator(mode="after")
    def _check_bounds(self) -> EvidenceSpan:
        """Reject spans whose end does not follow their start."""
        if self.end <= self.start:
            raise ValueError("evidence end must be greater than start")
        return self


class RenderedField(BaseModel):
    """One stated field and the span where the clean note writes it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)
    span: EvidenceSpan

    @property
    def key(self) -> FieldInstance:
        """Return the field identity shared with flattened rows."""
        return (self.resource_type, self.field_path, self.occurrence_index)


class RenderedNote(BaseModel):
    """A clean note plus one span per stated field.

    This is the input the engine expects. Any object with the same attributes
    works; the model exists so callers of the package have a ready-made type.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    language: Language
    seed: int | None = Field(
        default=None,
        description=(
            "Seed the note was rendered with; None is the canonical template. "
            "It is copied into the degradation manifest."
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
        """Index the stated fields by identity."""
        return {field.key: field for field in self.fields}
