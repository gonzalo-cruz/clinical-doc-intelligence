"""Seeded degradation for clinical notes.

Public surface: apply the seven classes of the evaluation design -- lexical,
negation, redundancy/conflict, layout, capture, encoding and structural loss --
to a rendered note, and read the labels, parameters and manifest they produce.
"""

from clinical_degradations.config import (
    DEGRADATION_VERSION,
    CaptureConfig,
    ClassConfig,
    DegradationConfig,
    EncodingConfig,
    LayoutConfig,
    LexicalConfig,
    NegationConfig,
    RedundancyConfig,
    StructuralLossConfig,
)
from clinical_degradations.engine import degrade
from clinical_degradations.model import (
    CaptureParameters,
    DegradationError,
    DegradationManifest,
    DegradationParameters,
    DegradedField,
    DegradedNote,
    EncodingParameters,
    FieldTarget,
    LayoutParameters,
    StructuralLossParameters,
    TextClass,
    Transform,
    TransformKind,
)
from clinical_degradations.types import (
    EvidenceSpan,
    FieldInstance,
    FieldKey,
    Language,
    Presence,
    RenderedField,
    RenderedNote,
    ResourceType,
)

__all__ = [
    "DEGRADATION_VERSION",
    "CaptureConfig",
    "CaptureParameters",
    "ClassConfig",
    "DegradedField",
    "DegradedNote",
    "DegradationConfig",
    "DegradationError",
    "DegradationManifest",
    "DegradationParameters",
    "EncodingConfig",
    "EncodingParameters",
    "EvidenceSpan",
    "FieldInstance",
    "FieldKey",
    "FieldTarget",
    "Language",
    "LayoutConfig",
    "LayoutParameters",
    "LexicalConfig",
    "NegationConfig",
    "Presence",
    "RedundancyConfig",
    "RenderedField",
    "RenderedNote",
    "ResourceType",
    "StructuralLossConfig",
    "StructuralLossParameters",
    "TextClass",
    "Transform",
    "TransformKind",
    "degrade",
]
