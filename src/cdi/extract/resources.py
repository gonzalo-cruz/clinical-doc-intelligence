"""The four in-scope FHIR resources and the record that carries them.

A discharge summary maps to one patient plus any number of conditions,
medication requests and allergy intolerances. Validation uses
``fhir.resources``' R4B models, which share the R4 shape for these four
resources (``medicationCodeableConcept``, not the R5 ``medication``) while
running on Pydantic v2 like the rest of the package.

The library enforces each resource's FHIR required fields and data types. This
module adds the one project-level requirement: a patient must be identifiable,
because a record with no name and no identifier cannot be scored or reviewed.
"""

from __future__ import annotations

from typing import Any

from fhir.resources.R4B.allergyintolerance import AllergyIntolerance
from fhir.resources.R4B.condition import Condition
from fhir.resources.R4B.medicationrequest import MedicationRequest
from fhir.resources.R4B.patient import Patient
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ClinicalRecord(BaseModel):
    """Validated FHIR resources extracted from one discharge summary."""

    model_config = ConfigDict(extra="forbid")

    patient: Patient
    conditions: list[Condition] = Field(default_factory=list)
    medication_requests: list[MedicationRequest] = Field(default_factory=list)
    allergy_intolerances: list[AllergyIntolerance] = Field(default_factory=list)

    @model_validator(mode="after")
    def _patient_identifiable(self) -> ClinicalRecord:
        """Reject a patient that carries neither a name nor an identifier."""
        if not self.patient.name and not self.patient.identifier:
            raise ValueError("patient must carry a name or an identifier")
        return self

    def to_fhir_dict(self) -> dict[str, Any]:
        """Serialise back to FHIR JSON, using FHIR field names and no nulls."""
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)
