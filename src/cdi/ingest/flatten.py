"""Flatten a validated FHIR record into one ground-truth row per field.

The evaluation scores fields, not resources (``docs/08-evaluation-design.md``).
This module turns a ``ClinicalRecord`` into the rows the corpus renders from
and the harness scores against. It reads only the four resource objects it is
given: ``subject``, ``patient``, ``encounter``, ``reasonReference`` and every
other reference are never followed, so the labels stay independent of the
generator's resource graph (D15, D23).

Rows carry no evidence span. A span only exists once a document is rendered
(FC-05); the source record is already structured ground truth. For the same
reason a row is never ``negated``: negation is a property of the rendered text,
not of the source record.

Values are canonical strings, so the same row matches an extractor's output
after the matching normalisation in ``docs/08-evaluation-design.md`` §3:

- names and text: whitespace-collapsed, as stated;
- dates: ISO-8601, date part only (``2015``, ``2026-11-20``);
- diagnosis codes: upper-case; other FHIR codes as stated (``active``);
- doses: ``<value> <unit>`` (``5 mg``);
- timing: ``<frequency>/<period> <periodUnit>`` (``1/1 d``).

A condition's human label is kept beside its code in ``display``, never in
``value``: the code is what the evaluation scores, and the label is what the
note prints.

The catalogue in ``cdi.extract.criticality`` is closed; every emitted row names
one of its paths, and a selector set that drifts from the catalogue raises
instead of leaving a silent gap.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import TypeVar

from fhir.resources.R4B.allergyintolerance import AllergyIntolerance
from fhir.resources.R4B.codeableconcept import CodeableConcept
from fhir.resources.R4B.coding import Coding
from fhir.resources.R4B.condition import Condition
from fhir.resources.R4B.humanname import HumanName
from fhir.resources.R4B.medicationrequest import MedicationRequest
from fhir.resources.R4B.patient import Patient
from fhir.resources.R4B.quantity import Quantity
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.extract.criticality import (
    FIELD_SPECS,
    CriticalityStratum,
    FieldKey,
    HarmTier,
    ResourceType,
    WeightScheme,
    stratum_for,
    tier_for,
    weight_for,
)
from cdi.extract.fields import Presence
from cdi.extract.resources import ClinicalRecord


class GroundTruthField(BaseModel):
    """One flattened field row read from the source record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(
        default=0,
        ge=0,
        description=(
            "0-based index of the owning resource instance. A field missing "
            "from one condition keeps that condition's index."
        ),
    )
    presence: Presence
    value: str | None = Field(
        default=None,
        min_length=1,
        description="Canonical value; absent rows carry none.",
    )
    display: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Human label the source states for a code, kept for rendering. "
            "Only Condition.code carries one today; it is never the scored "
            "value."
        ),
    )

    @model_validator(mode="after")
    def _check_contract(self) -> GroundTruthField:
        """Enforce catalogue membership and the ground-truth presence rules."""
        try:
            tier_for(self.resource_type, self.field_path)
        except KeyError as exc:
            raise ValueError(exc.args[0]) from exc

        if self.presence is Presence.NEGATED:
            raise ValueError(
                "FHIR ground truth cannot be negated; negation is a text finding"
            )
        if (self.presence is Presence.PRESENT) != (self.value is not None):
            raise ValueError("presence must be present exactly when a value is set")
        if self.display is not None and self.presence is not Presence.PRESENT:
            raise ValueError("display is only meaningful on a present row")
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


class GroundTruthDocument(BaseModel):
    """All flattened rows of one source record."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    fields: list[GroundTruthField] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_instances(self) -> GroundTruthDocument:
        """Reject duplicate field instances, which would double-count a field."""
        seen: set[tuple[ResourceType, str, int]] = set()
        for field in self.fields:
            instance = (field.resource_type, field.field_path, field.occurrence_index)
            if instance in seen:
                raise ValueError(f"duplicate field instance: {instance}")
            seen.add(instance)
        return self


def _clean(value: str | None) -> str | None:
    """Collapse whitespace and treat an empty string as missing."""
    if value is None:
        return None
    collapsed = " ".join(value.split())
    return collapsed or None


def _number(value: Decimal | int | float | None) -> str | None:
    """Render a numeric value without trailing zeros (``5.0`` -> ``5``)."""
    if value is None:
        return None
    decimal = Decimal(str(value))
    if not decimal.is_finite():
        return None
    return format(decimal.normalize(), "f")


def _date(value: str | date | datetime | None) -> str | None:
    """Keep the date part of a FHIR date or dateTime.

    A full timestamp is generator plumbing, not something a clinical note
    states; partial dates such as ``2015`` keep their precision.
    """
    if isinstance(value, (date, datetime)):
        return value.isoformat().split("T", 1)[0]
    cleaned = _clean(value)
    if cleaned is None:
        return None
    return cleaned.split("T", 1)[0]


def _human_name(names: Sequence[HumanName] | None) -> str | None:
    """Join the first name's given names and family name."""
    if not names:
        return None
    name = names[0]
    parts = [*(name.given or []), name.family]
    return _clean(" ".join(part for part in parts if part))


def _first_coding(concept: CodeableConcept | None) -> Coding | None:
    """Return the first coding of a concept, if any."""
    if concept is None or not concept.coding:
        return None
    return concept.coding[0]


def _concept_code(concept: CodeableConcept | None) -> str | None:
    """Return the first coding's code as stated, falling back to text."""
    if concept is None:
        return None
    coding = _first_coding(concept)
    if coding is not None and coding.code:
        return _clean(coding.code)
    return _clean(concept.text)


def _condition_code(concept: CodeableConcept | None) -> str | None:
    """Return a diagnosis code upper-cased, falling back to the stated text."""
    if concept is None:
        return None
    coding = _first_coding(concept)
    if coding is not None and coding.code:
        return _clean(coding.code.upper())
    return _clean(concept.text)


def _condition_display(concept: CodeableConcept | None) -> str | None:
    """Return a condition's human label: stated text, then coding display.

    The code is deliberately not a fallback: a label is what the note prints,
    and printing the code would turn coding into copying (D27). Whitespace-only
    text is missing text, so the coding display still gets a chance.
    """
    if concept is None:
        return None
    text = _clean(concept.text)
    if text is not None:
        return text
    coding = _first_coding(concept)
    if coding is not None and coding.display:
        return _clean(coding.display)
    return None


def _named_concept(concept: CodeableConcept | None) -> str | None:
    """Return the human name of a concept: text, then display, then code."""
    if concept is None:
        return None
    coding = _first_coding(concept)
    if concept.text:
        return _clean(concept.text)
    if coding is not None:
        if coding.display:
            return _clean(coding.display)
        if coding.code:
            return _clean(coding.code.upper())
    return None


def _quantity(quantity: Quantity | None) -> str | None:
    """Render a dose as ``<value> <unit>``, using the UCUM code as fallback."""
    if quantity is None or quantity.value is None:
        return None
    number = _number(quantity.value)
    if number is None:
        return None
    unit = _clean(quantity.unit) or _clean(quantity.code)
    return f"{number} {unit}" if unit else number


def _dose(medication: MedicationRequest) -> str | None:
    """Return the first dosage's first dose, as decided in D23."""
    dosages = medication.dosageInstruction or []
    if not dosages:
        return None
    rates = dosages[0].doseAndRate or []
    if not rates:
        return None
    return _quantity(rates[0].doseQuantity)


def _timing(medication: MedicationRequest) -> str | None:
    """Render the first dosage's repeat as ``<frequency>/<period> <unit>``."""
    dosages = medication.dosageInstruction or []
    if not dosages:
        return None
    timing = dosages[0].timing
    if timing is None:
        return None

    repeat = timing.repeat
    if repeat is not None:
        frequency = _number(repeat.frequency)
        period = _number(repeat.period)
        unit = _clean(repeat.periodUnit)
        if frequency is not None and unit is not None:
            if period is not None:
                return f"{frequency}/{period} {unit}"
            return f"{frequency} {unit}"

    return _named_concept(timing.code)


def _manifestation(allergy: AllergyIntolerance) -> str | None:
    """Return the first reaction's first manifestation, as decided in D23."""
    reactions = allergy.reaction or []
    if not reactions:
        return None
    manifestations = reactions[0].manifestation or []
    if not manifestations:
        return None
    return _named_concept(manifestations[0])


def _patient_rows(patient: Patient) -> Iterable[tuple[str, str | None, str | None]]:
    """Yield the catalogue paths of a Patient with their canonical values."""
    yield "name", _human_name(patient.name), None
    yield "birthDate", _date(patient.birthDate), None
    yield "gender", _clean(patient.gender), None


def _condition_rows(
    condition: Condition,
) -> Iterable[tuple[str, str | None, str | None]]:
    """Yield the catalogue paths of a Condition with their canonical values."""
    yield "code", _condition_code(condition.code), _condition_display(condition.code)
    yield "clinicalStatus", _concept_code(condition.clinicalStatus), None
    yield "onsetDateTime", _date(condition.onsetDateTime), None


def _medication_rows(
    medication: MedicationRequest,
) -> Iterable[tuple[str, str | None, str | None]]:
    """Yield the catalogue paths of a MedicationRequest."""
    yield (
        "medicationCodeableConcept",
        _named_concept(medication.medicationCodeableConcept),
        None,
    )
    yield "dosageInstruction.doseAndRate.doseQuantity", _dose(medication), None
    yield "dosageInstruction.timing", _timing(medication), None


def _allergy_rows(
    allergy: AllergyIntolerance,
) -> Iterable[tuple[str, str | None, str | None]]:
    """Yield the catalogue paths of an AllergyIntolerance."""
    yield "code", _named_concept(allergy.code), None
    yield "reaction.manifestation", _manifestation(allergy), None


ResourceT = TypeVar("ResourceT")


def _catalogue_paths(resource_type: ResourceType) -> tuple[str, ...]:
    """Return the catalogue paths of one resource, in catalogue order."""
    return tuple(
        spec.field_path for spec in FIELD_SPECS if spec.resource_type is resource_type
    )


def _rows(
    resource_type: ResourceType,
    resources: Sequence[ResourceT],
    select: Callable[[ResourceT], Iterable[tuple[str, str | None, str | None]]],
) -> list[GroundTruthField]:
    """Turn resource instances into one row per catalogue path and instance."""
    expected = _catalogue_paths(resource_type)
    rows: list[GroundTruthField] = []
    for index, resource in enumerate(resources):
        selected = tuple(select(resource))
        emitted = tuple(field_path for field_path, _, _ in selected)
        if emitted != expected:
            raise RuntimeError(
                f"{resource_type} selectors {emitted} do not match catalogue "
                f"paths {expected}"
            )
        for field_path, value, display in selected:
            rows.append(
                GroundTruthField(
                    resource_type=resource_type,
                    field_path=field_path,
                    occurrence_index=index,
                    presence=(
                        Presence.PRESENT if value is not None else Presence.ABSENT
                    ),
                    value=value,
                    display=display if value is not None else None,
                )
            )
    return rows


def flatten_record(record: ClinicalRecord, document_id: str) -> GroundTruthDocument:
    """Flatten a validated record into canonical field rows.

    Args:
        record: The four FHIR resources extracted from one discharge summary.
        document_id: Corpus document identifier for the rows.

    Returns:
        One row per catalogue path per resource instance, ordered patient,
        conditions, medication requests, allergy intolerances. Missing values
        become ``absent`` rows that keep their resource's occurrence index.
        A condition code row also carries the source's human label in
        ``display``; the code itself stays the scored value.
    """
    fields = _rows(ResourceType.PATIENT, [record.patient], _patient_rows)
    fields += _rows(ResourceType.CONDITION, record.conditions, _condition_rows)
    fields += _rows(
        ResourceType.MEDICATION_REQUEST,
        record.medication_requests,
        _medication_rows,
    )
    fields += _rows(
        ResourceType.ALLERGY_INTOLERANCE,
        record.allergy_intolerances,
        _allergy_rows,
    )
    return GroundTruthDocument(document_id=document_id, fields=fields)
