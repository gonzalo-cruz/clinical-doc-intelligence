"""CIE-10-ES coding: the official terminology table and lexical retrieval.

Public surface of ``cdi.code``: load the downloaded official table, build or
query a BM25 index, and validate that a code is assignable. Every candidate a
retriever returns comes from this table, so a code that does not exist in the
official classification cannot leave the coding stage.

``synthetic_targets`` is evaluation data, not a coding rule: it maps the
synthetic corpus's SNOMED vocabulary to CIE-10-ES gold codes (declared partial).
``rerank`` reorders retrieved candidates by how much specificity they add to
the mention; it never creates a candidate.
"""

from cdi.code.coder import (
    ClinicalCoder,
    CoderError,
    HybridCoder,
    MentionCoding,
    build_coder,
    load_coder,
)
from cdi.code.context_rerank import (
    ContextualReranker,
    FastEmbedCrossEncoder,
    OnnxCrossEncoder,
    build_rerank_query,
    sentence_context,
)
from cdi.code.crosswalk import (
    Crosswalk,
    CrosswalkError,
    load_crosswalk,
)
from cdi.code.dense import (
    DenseError,
    DenseIndex,
    FastEmbedEncoder,
)
from cdi.code.hybrid import HybridIndex, context_retrieval_query
from cdi.code.rerank import (
    QUALIFIERS,
    RERANK_POOL,
    CodeReranker,
)
from cdi.code.retrieval import (
    ABBREVIATIONS,
    DEFAULT_TOP_K,
    Candidate,
    CodeIndex,
    tokenize,
)
from cdi.code.synthetic_targets import (
    CAVEATS,
    SYNTHETIC_TARGETS,
    UNMAPPED_SYNTHETIC_CODES,
    SyntheticVocabularyError,
    target_for,
)
from cdi.code.terminology import (
    ARTIFACT_VERSION,
    DEFAULT_INDEX_PATH,
    DEFAULT_SHEET,
    CodeEntry,
    InvalidCodeError,
    TableSource,
    Terminology,
    TerminologyError,
    canonical_code,
    load_artifact,
    read_official_table,
    write_artifact,
)

__all__ = [
    "ABBREVIATIONS",
    "ARTIFACT_VERSION",
    "CAVEATS",
    "DEFAULT_INDEX_PATH",
    "DEFAULT_SHEET",
    "DEFAULT_TOP_K",
    "QUALIFIERS",
    "RERANK_POOL",
    "SYNTHETIC_TARGETS",
    "UNMAPPED_SYNTHETIC_CODES",
    "Candidate",
    "ClinicalCoder",
    "CodeEntry",
    "CodeIndex",
    "CodeReranker",
    "CoderError",
    "ContextualReranker",
    "Crosswalk",
    "CrosswalkError",
    "DenseError",
    "DenseIndex",
    "FastEmbedCrossEncoder",
    "FastEmbedEncoder",
    "HybridCoder",
    "HybridIndex",
    "InvalidCodeError",
    "MentionCoding",
    "OnnxCrossEncoder",
    "SyntheticVocabularyError",
    "TableSource",
    "Terminology",
    "TerminologyError",
    "build_coder",
    "build_rerank_query",
    "canonical_code",
    "load_coder",
    "context_retrieval_query",
    "load_artifact",
    "load_crosswalk",
    "read_official_table",
    "sentence_context",
    "target_for",
    "tokenize",
    "write_artifact",
]
