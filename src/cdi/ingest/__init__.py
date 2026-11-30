"""Turn the generated FHIR corpus into the rows the evaluation scores.

Public surface: the discharge-episode selector, the ground-truth row schema,
the FHIR flattener, and the section segmenter for rendered notes.
"""

from cdi.ingest.episode import (
    DischargeEpisode,
    EpisodeError,
    record_from_bundle,
    select_episode,
)
from cdi.ingest.flatten import (
    GroundTruthDocument,
    GroundTruthField,
    flatten_record,
)
from cdi.ingest.segment import (
    CLINICAL_SECTION_KINDS,
    Section,
    SectionKind,
    SegmentationError,
    SegmentedDocument,
    segment_document,
)

__all__ = [
    "CLINICAL_SECTION_KINDS",
    "DischargeEpisode",
    "EpisodeError",
    "GroundTruthDocument",
    "GroundTruthField",
    "Section",
    "SectionKind",
    "SegmentedDocument",
    "SegmentationError",
    "flatten_record",
    "record_from_bundle",
    "select_episode",
    "segment_document",
]
