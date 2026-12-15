"""Turn the generated FHIR corpus into the rows the evaluation scores.

Public surface: the discharge-episode selector, the ground-truth row schema,
the FHIR flattener, and the section segmenter for rendered notes.
"""

from cdi.ingest.document import (
    IngestedDocument,
    IngestFormat,
    IngestionError,
    detect_language,
    ingest_document,
    ingest_path,
)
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
    "IngestFormat",
    "IngestedDocument",
    "IngestionError",
    "Section",
    "SectionKind",
    "SegmentedDocument",
    "SegmentationError",
    "detect_language",
    "flatten_record",
    "ingest_document",
    "ingest_path",
    "record_from_bundle",
    "select_episode",
    "segment_document",
]
