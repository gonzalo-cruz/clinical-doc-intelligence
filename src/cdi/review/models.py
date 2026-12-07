"""Artifacts of the human review queue (F3-03).

A queue is built from one document and one extraction under a fitted
calibration. Fields the calibration auto-accepts stay untouched; the rest are
escalated and each one receives exactly one reviewer verdict:

- **accept** — the extracted claim is correct as it stands;
- **edit** — the claim is wrong and the reviewer supplies the corrected field,
  including the evidence quote that supports it in the document;
- **reject** — the claim is wrong and the reviewer supplies no replacement, so
  the field stays unresolved.

The verdict is also the label the online loop needs: ``accept`` means the
original claim was correct, ``edit`` and ``reject`` mean it was wrong. F3-05
consumes those labels to update ACI; F3-03 only has to record them faithfully.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.conformal.calibration import MondrianCalibration
from cdi.conformal.quality import QualityBucket
from cdi.extract import (
    CriticalityStratum,
    EvidenceSpan,
    ExtractedField,
    HarmTier,
    Language,
    Presence,
    ResourceType,
)

FieldInstance = tuple[ResourceType, str, int]


class ReviewError(RuntimeError):
    """The review input, decisions or output cannot be processed as given."""


class ReviewAction(StrEnum):
    """The three verdicts a reviewer can give an escalated field."""

    ACCEPT = "accept"
    EDIT = "edit"
    REJECT = "reject"


def _instance_of(field: ExtractedField) -> FieldInstance:
    """Return a field's identity inside its document."""
    return (field.resource_type, field.field_path, field.occurrence_index)


class ReviewItem(BaseModel):
    """One extracted field with the evidence that put it in or out of review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: ExtractedField
    tier: HarmTier
    criticality: CriticalityStratum
    quality: QualityBucket
    score: float = Field(ge=0.0, le=1.0)
    threshold: float | None = Field(
        default=None,
        description=(
            "The stratum's calibrated threshold; ``None`` means the stratum "
            "is uncalibrated and every field escalates."
        ),
    )
    escalated: bool

    @property
    def instance(self) -> FieldInstance:
        """Return the field identity shared by the queue and its decisions."""
        return _instance_of(self.claim)

    @property
    def label(self) -> str:
        """Return the stable ``quality/criticality`` stratum name."""
        return f"{self.quality}/{self.criticality.value}"


class ReviewLabel(BaseModel):
    """A review verdict reduced to the label ACI consumes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)
    correct: bool = Field(
        description=(
            "Whether the original extracted claim was correct. Accept sets "
            "it; edit and reject clear it."
        )
    )


class ReviewQueue(BaseModel):
    """The escalated fields of one document under one calibration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    language: Language
    document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_characters: int = Field(ge=0)
    quality_score: float = Field(ge=0.0, le=1.0)
    quality_bucket: QualityBucket
    calibration: MondrianCalibration
    escalated: tuple[ReviewItem, ...] = ()
    auto_accepted: tuple[ReviewItem, ...] = ()

    @model_validator(mode="after")
    def _check_partition(self) -> ReviewQueue:
        """Require every escalated item flagged and every auto item unflagged."""
        if any(not item.escalated for item in self.escalated):
            raise ValueError("escalated items must carry escalated=True")
        if any(item.escalated for item in self.auto_accepted):
            raise ValueError("auto-accepted items must carry escalated=False")
        seen = [item.instance for item in self.escalated + self.auto_accepted]
        if len(seen) != len(set(seen)):
            raise ValueError("a field instance appears twice in the queue")
        return self

    @property
    def fields(self) -> int:
        """Return the number of claims the document produced."""
        return len(self.escalated) + len(self.auto_accepted)

    @property
    def review_volume(self) -> float | None:
        """Return the escalated share of fields, or ``None`` for an empty note."""
        if self.fields == 0:
            return None
        return len(self.escalated) / self.fields


class ReviewedItem(ReviewItem):
    """An escalated field paired with its reviewer verdict."""

    action: ReviewAction
    reviewer: str = Field(min_length=1)
    decided_at: datetime
    note: str | None = None
    corrected: ExtractedField | None = Field(
        default=None,
        description="The replacement field for an edit; ``None`` otherwise.",
    )

    @model_validator(mode="after")
    def _check_verdict(self) -> ReviewedItem:
        """Require a correction for an edit and none for the other verdicts."""
        if self.action is ReviewAction.EDIT:
            if self.corrected is None:
                raise ValueError("an edit requires a corrected field")
            if _instance_of(self.corrected) != self.instance:
                raise ValueError("the correction must keep the field's identity")
        elif self.corrected is not None:
            raise ValueError("only an edit carries a corrected field")
        return self

    @property
    def correct(self) -> bool:
        """Return whether the original claim was correct."""
        return self.action is ReviewAction.ACCEPT

    @property
    def final_field(self) -> ExtractedField | None:
        """Return the field the review leaves in the record.

        An accepted claim is kept as extracted, an edit replaces it, and a
        rejected claim is dropped so no unreviewed value survives.
        """
        if self.action is ReviewAction.ACCEPT:
            return self.claim
        if self.action is ReviewAction.EDIT:
            return self.corrected
        return None


class ReviewSummary(BaseModel):
    """Counts a reviewer and the online loop read at a glance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fields: int = Field(ge=0)
    escalated: int = Field(ge=0)
    auto_accepted: int = Field(ge=0)
    accepted: int = Field(ge=0)
    edited: int = Field(ge=0)
    rejected: int = Field(ge=0)
    critical_escalated: int = Field(ge=0)
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_counts(self) -> ReviewSummary:
        """Require the verdicts to partition the escalated fields."""
        if self.fields != self.escalated + self.auto_accepted:
            raise ValueError("fields must equal escalated plus auto-accepted")
        if self.escalated != self.accepted + self.edited + self.rejected:
            raise ValueError("every escalated field needs one verdict")
        return self


class ReviewedDocument(BaseModel):
    """The completed review artifact: queue, verdicts, final values and labels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    reviewer: str = Field(min_length=1)
    completed_at: datetime
    document_id: str = Field(min_length=1)
    language: Language
    document_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_characters: int = Field(ge=0)
    quality_score: float = Field(ge=0.0, le=1.0)
    quality_bucket: QualityBucket
    calibration: MondrianCalibration
    escalated: tuple[ReviewedItem, ...] = ()
    auto_accepted: tuple[ReviewItem, ...] = ()
    final_fields: tuple[ExtractedField, ...] = ()
    summary: ReviewSummary
    labels: tuple[ReviewLabel, ...] = ()

    @model_validator(mode="after")
    def _check_labels(self) -> ReviewedDocument:
        """Require one label per escalated field and no stray duplicates."""
        if self.summary.escalated != len(self.escalated):
            raise ValueError("summary.escalated must match the escalated fields")
        if self.summary.auto_accepted != len(self.auto_accepted):
            raise ValueError("summary.auto_accepted must match the accepted fields")
        if len(self.labels) != len(self.escalated):
            raise ValueError("every escalated field needs one label")
        expected = {(item.instance, item.correct) for item in self.escalated}
        actual = {
            (
                (label.resource_type, label.field_path, label.occurrence_index),
                label.correct,
            )
            for label in self.labels
        }
        if actual != expected:
            raise ValueError("labels must match the reviewed fields and verdicts")
        wanted = {item.instance for item in self.auto_accepted}
        wanted.update(
            item.instance for item in self.escalated if item.final_field is not None
        )
        kept = {
            (field.resource_type, field.field_path, field.occurrence_index)
            for field in self.final_fields
        }
        if kept != wanted:
            raise ValueError("final fields must be exactly the non-rejected fields")
        expected_count = len(self.auto_accepted) + sum(
            1 for item in self.escalated if item.final_field is not None
        )
        if len(self.final_fields) != expected_count:
            raise ValueError("final fields must not repeat an instance")
        return self


class DecisionInput(BaseModel):
    """One reviewer verdict as read from a decisions file.

    The CLI's interactive mode builds the same objects, so file-driven and
    interactive reviews share one validation path.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)
    action: ReviewAction
    presence: Presence | None = None
    value: str | None = Field(default=None, min_length=1)
    evidence: EvidenceSpan | str | None = None
    note: str | None = None

    @property
    def instance(self) -> FieldInstance:
        """Return the field identity this decision applies to."""
        return (self.resource_type, self.field_path, self.occurrence_index)

    @model_validator(mode="after")
    def _check_correction(self) -> DecisionInput:
        """Keep corrections on edits only and require a value when stated."""
        if self.action is not ReviewAction.EDIT:
            if any(
                value is not None
                for value in (self.presence, self.value, self.evidence)
            ):
                raise ValueError("only an edit supplies presence, value or evidence")
            return self
        if self.presence is None:
            raise ValueError("an edit requires a presence")
        if self.presence is Presence.ABSENT:
            if self.value is not None:
                raise ValueError("an absent correction must not carry a value")
            if self.evidence is not None:
                raise ValueError("an absent correction must not carry evidence")
        elif self.value is None:
            raise ValueError("a stated correction requires a value")
        return self


class DecisionFile(BaseModel):
    """Wrapper accepted for a decisions file, plus the bare-list form."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decisions: tuple[DecisionInput, ...] = Field(min_length=1)
