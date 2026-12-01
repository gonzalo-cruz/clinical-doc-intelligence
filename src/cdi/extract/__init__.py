"""Extraction schemas, evidence spans and field criticality.

Public surface of ``cdi.extract``: the four-resource record, the field-level
extraction schema and the criticality catalogue. Import from here rather than
from the submodules.
"""

from cdi.extract.criticality import (
    FIELD_SPECS,
    WEIGHTS,
    CriticalityStratum,
    FieldKey,
    FieldSpec,
    HarmTier,
    ResourceType,
    ValueForm,
    WeightScheme,
    is_critical,
    stratum_for,
    tier_for,
    value_form_for,
    weight_for,
)
from cdi.extract.fields import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
)
from cdi.extract.resources import ClinicalRecord

__all__ = [
    "FIELD_SPECS",
    "WEIGHTS",
    "ClinicalRecord",
    "CriticalityStratum",
    "DocumentExtraction",
    "EvidenceSpan",
    "ExtractedField",
    "FieldKey",
    "FieldSpec",
    "HarmTier",
    "Language",
    "Presence",
    "ResourceType",
    "ValueForm",
    "WeightScheme",
    "is_critical",
    "stratum_for",
    "tier_for",
    "value_form_for",
    "weight_for",
]
