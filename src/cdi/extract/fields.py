"""Field-level extraction schema shared by the extractor, ground truth and eval.

The schema is deliberately independent of the FHIR resource graph: a field
instance is a flattened row, which is what the evaluator scores. Every field
carries a presence state, its normalised value, an optional conflict flag and —
for anything the document actually states — the evidence span it came from.

Presence is separate from correctness (see ``docs/08-evaluation-design.md``):
a field absent from the document is correct when the system reports absence,
and a negated finding is correct only when the negation is carried through.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.extract.criticality import (
    CriticalityStratum,
    FieldKey,
    HarmTier,
    ResourceType,
    WeightScheme,
    stratum_for,
    tier_for,
    weight_for,
)


class Language(StrEnum):
    """Document language. Both are first-class in the corpus."""

    ES = "es"
    EN = "en"


class Presence(StrEnum):
    """Whether and how the document states a field."""

    PRESENT = "present"
    ABSENT = "absent"
    NEGATED = "negated"


class EvidenceSpan(BaseModel):
    """Character span in the source document that supports a field value.

    Offsets are half-open, ``[start, end)``, and count characters in the
    extracted text, not bytes.
    """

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


class ExtractedField(BaseModel):
    """One scored field instance of one document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(
        default=0,
        ge=0,
        description=(
            "0-based index of the owning resource instance in the document. "
            "A field missing from one condition still keeps that condition's "
            "index, so indices do not shift when a sibling field is absent. "
            "Nested repeats (doseAndRate, reaction) score their first entry."
        ),
    )
    presence: Presence
    value: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Canonical value: dates ISO-8601, units canonical, codes upper-case. "
            "The per-path selector and canonicaliser live in flattening (FC-04)."
        ),
    )
    evidence: EvidenceSpan | None = None
    conflict_present: bool = Field(
        default=False,
        description="Set when degradation introduced a contradiction.",
    )

    @model_validator(mode="after")
    def _check_contract(self) -> ExtractedField:
        """Enforce catalogue membership and the presence/value/evidence rules."""
        try:
            tier_for(self.resource_type, self.field_path)
        except KeyError as exc:
            raise ValueError(exc.args[0]) from exc

        if self.presence is Presence.ABSENT:
            if self.value is not None:
                raise ValueError("an absent field must not carry a value")
            # Absence may cite the sentence that states it ("no known allergies");
            # only a value is forbidden.
            return self

        if self.value is None:
            raise ValueError(f"a {self.presence} field requires a value")
        if self.evidence is None:
            raise ValueError(f"a {self.presence} field requires an evidence span")
        return self

    @property
    def key(self) -> FieldKey:
        """Return the catalogue key of this field."""
        return FieldKey(self.resource_type, self.field_path)

    @property
    def tier(self) -> HarmTier:
        """Return the field's harm tier."""
        return tier_for(self.resource_type, self.field_path)

    @property
    def stratum(self) -> CriticalityStratum:
        """Return the binary criticality stratum used for coverage."""
        return stratum_for(self.tier)

    def weight(self, scheme: WeightScheme = WeightScheme.CLINICAL) -> int:
        """Return the field's harm weight under a weighting scheme."""
        return weight_for(self.resource_type, self.field_path, scheme)


class DocumentExtraction(BaseModel):
    """All field instances extracted from one document."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    language: Language
    fields: list[ExtractedField] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_instances(self) -> DocumentExtraction:
        """Reject duplicate field instances, which would double-count a field."""
        seen: set[tuple[ResourceType, str, int]] = set()
        for field in self.fields:
            instance = (field.resource_type, field.field_path, field.occurrence_index)
            if instance in seen:
                raise ValueError(f"duplicate field instance: {instance}")
            seen.add(instance)
        return self
