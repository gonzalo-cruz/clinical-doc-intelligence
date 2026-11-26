"""Turn the generated FHIR corpus into the rows the evaluation scores.

Public surface: the ground-truth row schema and the FHIR flattener.
"""

from cdi.ingest.flatten import (
    GroundTruthDocument,
    GroundTruthField,
    flatten_record,
)

__all__ = [
    "GroundTruthDocument",
    "GroundTruthField",
    "flatten_record",
]
