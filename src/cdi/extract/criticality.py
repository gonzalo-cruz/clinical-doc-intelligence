"""Field catalogue and criticality weights for the four FHIR resources in scope.

A field is identified by ``(resource_type, field_path)``. The catalogue is
closed on purpose: adding a field means giving it a tier, so no scored field
can silently fall back to weight 1. ``field_path`` follows the FHIR element
name (e.g. ``condition.code``) so the extraction schema and the flattening
layer can share one vocabulary.

The weights are a judgment, not a measurement. ``WeightScheme.CLINICAL`` is
the headline weighting; ``FLAT`` and ``CLINICAL_TEN`` exist so the evaluation
can report a sensitivity test instead of hand-waving one set of numbers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, NamedTuple


class ResourceType(StrEnum):
    """The four FHIR resource types the pipeline extracts."""

    PATIENT = "Patient"
    CONDITION = "Condition"
    MEDICATION_REQUEST = "MedicationRequest"
    ALLERGY_INTOLERANCE = "AllergyIntolerance"


class HarmTier(StrEnum):
    """How much a missed field hurts."""

    CRITICAL = "critical"
    IMPORTANT = "important"
    CONTEXTUAL = "contextual"


class CriticalityStratum(StrEnum):
    """Binary criticality used by the Mondrian conformal strata."""

    CRITICAL = "critical"
    NON_CRITICAL = "non_critical"


class WeightScheme(StrEnum):
    """Weighting variants reported side by side in the sensitivity test."""

    CLINICAL = "clinical"
    FLAT = "flat"
    CLINICAL_TEN = "clinical_ten"


class ValueForm(StrEnum):
    """How a field's canonical value relates to the text the note prints.

    Grounding needs the distinction. A ``PRINTED`` value *is* the surface the
    note states (a condition's display term), so evidence must contain it. A
    ``CANONICAL`` value may be a rendering of another surface (ISO ``1962-03-14``
    for ``14/03/1962``, ``female`` for ``mujer``), so requiring it in the span
    would reject correct quotes.
    """

    PRINTED = "printed"
    CANONICAL = "canonical"


WEIGHTS: Final[Mapping[WeightScheme, Mapping[HarmTier, int]]] = MappingProxyType(
    {
        WeightScheme.CLINICAL: MappingProxyType(
            {
                HarmTier.CRITICAL: 5,
                HarmTier.IMPORTANT: 3,
                HarmTier.CONTEXTUAL: 1,
            }
        ),
        WeightScheme.FLAT: MappingProxyType(
            {
                HarmTier.CRITICAL: 1,
                HarmTier.IMPORTANT: 1,
                HarmTier.CONTEXTUAL: 1,
            }
        ),
        WeightScheme.CLINICAL_TEN: MappingProxyType(
            {
                HarmTier.CRITICAL: 10,
                HarmTier.IMPORTANT: 3,
                HarmTier.CONTEXTUAL: 1,
            }
        ),
    }
)


class FieldKey(NamedTuple):
    """Hashable identity of a scored field, ignoring occurrence."""

    resource_type: ResourceType
    field_path: str


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One entry of the closed field catalogue."""

    resource_type: ResourceType
    field_path: str
    tier: HarmTier
    description: str
    value_form: ValueForm

    @property
    def key(self) -> FieldKey:
        """Return the ``(resource_type, field_path)`` pair."""
        return FieldKey(self.resource_type, self.field_path)


FIELD_SPECS: Final[tuple[FieldSpec, ...]] = (
    FieldSpec(
        ResourceType.PATIENT,
        "name",
        HarmTier.CONTEXTUAL,
        "Patient full name.",
        ValueForm.PRINTED,
    ),
    FieldSpec(
        ResourceType.PATIENT,
        "birthDate",
        HarmTier.IMPORTANT,
        "Date of birth; dosing and risk rules depend on it.",
        ValueForm.CANONICAL,
    ),
    FieldSpec(
        ResourceType.PATIENT,
        "gender",
        HarmTier.CONTEXTUAL,
        "Administrative sex.",
        ValueForm.CANONICAL,
    ),
    FieldSpec(
        ResourceType.CONDITION,
        "code",
        HarmTier.CRITICAL,
        "Active condition code (CIE-10-ES / ICD-10).",
        ValueForm.PRINTED,
    ),
    FieldSpec(
        ResourceType.CONDITION,
        "clinicalStatus",
        HarmTier.IMPORTANT,
        "Active / resolved status: whether the code is a current problem.",
        ValueForm.CANONICAL,
    ),
    FieldSpec(
        ResourceType.CONDITION,
        "onsetDateTime",
        HarmTier.IMPORTANT,
        "Condition onset date.",
        ValueForm.CANONICAL,
    ),
    FieldSpec(
        ResourceType.MEDICATION_REQUEST,
        "medicationCodeableConcept",
        HarmTier.IMPORTANT,
        "Medication name as ordered.",
        ValueForm.PRINTED,
    ),
    FieldSpec(
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
        HarmTier.CRITICAL,
        "Dose per administration.",
        ValueForm.CANONICAL,
    ),
    FieldSpec(
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.timing",
        HarmTier.CRITICAL,
        "Dosing frequency.",
        ValueForm.CANONICAL,
    ),
    FieldSpec(
        ResourceType.ALLERGY_INTOLERANCE,
        "code",
        HarmTier.CRITICAL,
        "Allergy substance.",
        ValueForm.PRINTED,
    ),
    FieldSpec(
        ResourceType.ALLERGY_INTOLERANCE,
        "reaction.manifestation",
        HarmTier.CRITICAL,
        "Allergic reaction manifestation.",
        ValueForm.PRINTED,
    ),
)

_FIELD_TIERS: Final[Mapping[FieldKey, HarmTier]] = MappingProxyType(
    {spec.key: spec.tier for spec in FIELD_SPECS}
)
_FIELD_VALUE_FORMS: Final[Mapping[FieldKey, ValueForm]] = MappingProxyType(
    {spec.key: spec.value_form for spec in FIELD_SPECS}
)


def _lookup(resource_type: ResourceType | str, field_path: str) -> HarmTier:
    try:
        key = FieldKey(ResourceType(resource_type), field_path)
        return _FIELD_TIERS[key]
    except (ValueError, KeyError):
        raise KeyError(
            f"{resource_type}.{field_path} is not in the field catalogue"
        ) from None


def value_form_for(resource_type: ResourceType | str, field_path: str) -> ValueForm:
    """Return whether a field's value is the printed surface or a rendering.

    Args:
        resource_type: One of the four in-scope resources.
        field_path: FHIR element name, as listed in ``FIELD_SPECS``.

    Returns:
        The field's value form.

    Raises:
        KeyError: If the field is not in the catalogue.
    """
    try:
        key = FieldKey(ResourceType(resource_type), field_path)
        return _FIELD_VALUE_FORMS[key]
    except (ValueError, KeyError):
        raise KeyError(
            f"{resource_type}.{field_path} is not in the field catalogue"
        ) from None


def tier_for(resource_type: ResourceType | str, field_path: str) -> HarmTier:
    """Return the harm tier of a catalogue field.

    Args:
        resource_type: One of the four in-scope resources.
        field_path: FHIR element name, as listed in ``FIELD_SPECS``.

    Returns:
        The field's harm tier.

    Raises:
        KeyError: If the field is not in the catalogue.
    """
    return _lookup(resource_type, field_path)


def weight_for(
    resource_type: ResourceType | str,
    field_path: str,
    scheme: WeightScheme = WeightScheme.CLINICAL,
) -> int:
    """Return the harm weight of a field under a weighting scheme.

    Args:
        resource_type: One of the four in-scope resources.
        field_path: FHIR element name, as listed in ``FIELD_SPECS``.
        scheme: Weighting variant; defaults to the headline clinical scheme.

    Returns:
        The integer weight used by the weighted-miss metric.

    Raises:
        KeyError: If the field is not in the catalogue.
    """
    return WEIGHTS[scheme][_lookup(resource_type, field_path)]


def is_critical(resource_type: ResourceType | str, field_path: str) -> bool:
    """Return whether a field carries the critical tier."""
    return _lookup(resource_type, field_path) is HarmTier.CRITICAL


def stratum_for(tier: HarmTier) -> CriticalityStratum:
    """Collapse a harm tier to the binary criticality stratum.

    The Mondrian design uses ``quality bucket (2) x criticality (2)``; keeping
    four strata means importance and context collapse into ``non_critical``.
    """
    if tier is HarmTier.CRITICAL:
        return CriticalityStratum.CRITICAL
    return CriticalityStratum.NON_CRITICAL
