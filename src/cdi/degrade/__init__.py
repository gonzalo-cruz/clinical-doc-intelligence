"""Seeded degradation for the synthetic corpus.

Public surface: apply the seven classes of the evaluation design -- lexical,
negation, redundancy/conflict, layout, capture, encoding and structural loss --
to a rendered note, and read the labels, parameters and manifest they produce.
"""

from cdi.degrade.config import (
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
from cdi.degrade.engine import degrade
from cdi.degrade.model import (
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
    "FieldTarget",
    "LayoutConfig",
    "LayoutParameters",
    "LexicalConfig",
    "NegationConfig",
    "RedundancyConfig",
    "StructuralLossConfig",
    "StructuralLossParameters",
    "TextClass",
    "Transform",
    "TransformKind",
    "degrade",
]
