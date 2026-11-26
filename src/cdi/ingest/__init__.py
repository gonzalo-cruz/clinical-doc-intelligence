"""Turn the generated FHIR corpus into the rows the evaluation scores.

Public surface: the discharge-episode selector, the ground-truth row schema and
the FHIR flattener.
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

__all__ = [
    "DischargeEpisode",
    "EpisodeError",
    "GroundTruthDocument",
    "GroundTruthField",
    "flatten_record",
    "record_from_bundle",
    "select_episode",
]
