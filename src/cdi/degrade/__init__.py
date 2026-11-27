"""Seeded text-class degradation for the synthetic corpus.

Public surface: apply the lexical, negation and redundancy/conflict classes to a
rendered note, and read the labels and manifest they produce. Layout, capture,
encoding and structural loss are FC-08.
"""

from cdi.degrade.config import (
    DEGRADATION_VERSION,
    ClassConfig,
    DegradationConfig,
    LexicalConfig,
    NegationConfig,
    RedundancyConfig,
)
from cdi.degrade.engine import degrade
from cdi.degrade.model import (
    DegradationError,
    DegradationManifest,
    DegradedField,
    DegradedNote,
    FieldTarget,
    TextClass,
    Transform,
    TransformKind,
)

__all__ = [
    "DEGRADATION_VERSION",
    "ClassConfig",
    "DegradedField",
    "DegradedNote",
    "DegradationConfig",
    "DegradationError",
    "DegradationManifest",
    "FieldTarget",
    "LexicalConfig",
    "NegationConfig",
    "RedundancyConfig",
    "TextClass",
    "Transform",
    "TransformKind",
    "degrade",
]
