"""Hybrid BM25 + dense CIE-10-ES retrieval fused by reciprocal rank.

BM25 excels at exact Spanish clinical terms and rare anatomy words; dense
multilingual embeddings recover paraphrases and synonyms that share no surface
token with the official label. Neither dominates, so the hybrid keeps both
ranked lists and merges them with Reciprocal Rank Fusion (RRF, ``k = 60``):
each candidate earns ``weight / (k + rank)`` from every list it appears in.
RRF is scale-free, needs no per-corpus score calibration, and makes a candidate
awarded by both retrievers beat one awarded by only one.

The index still returns :class:`cdi.code.retrieval.Candidate` objects whose
codes come from the official table, so every downstream reranker and validator
keeps the existing contract. Exact-code queries bypass fusion and return just
that code, matching the lexical index's behaviour.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Final

from cdi.code.dense import DenseIndex
from cdi.code.retrieval import DEFAULT_TOP_K, Candidate, CodeIndex
from cdi.code.terminology import InvalidCodeError, Terminology, canonical_code

RRF_K: Final = 60.0
HYBRID_DEPTH: Final = 100
# Spanish CIE-10-ES descriptions are short controlled-vocabulary labels and
# BM25 is the stronger of the two retrievers; dense recall is added as the
# minority vote so paraphrase neighbours reach the pool without displacing
# exact-term candidates.
DEFAULT_LEXICAL_WEIGHT: Final = 0.8


@dataclass(frozen=True, slots=True)
class HybridIndex:
    """Fuse a lexical BM25 index and a dense index over the same table."""

    lexical: CodeIndex
    dense: DenseIndex
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT
    rrf_k: float = RRF_K
    depth: int = HYBRID_DEPTH

    def __post_init__(self) -> None:
        """Reject weights/k/depth that would make fusion degenerate."""
        if self.lexical_weight < 0 or self.lexical_weight > 1:
            raise ValueError("lexical_weight must be within [0, 1]")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if self.depth <= 0:
            raise ValueError("depth must be positive")
        if self.lexical.terminology.codes != self.dense.terminology.codes:
            raise ValueError("lexical and dense indexes use different tables")

    @property
    def terminology(self) -> Terminology:
        """Return the table every returned candidate belongs to."""
        return self.lexical.terminology

    @property
    def size(self) -> int:
        """Return the number of indexed codes."""
        return self.lexical.size

    def retrieve(self, mention: str, k: int = DEFAULT_TOP_K) -> list[Candidate]:
        """Return fused top-``k`` candidates for ``mention``.

        Args:
            mention: Condition text as written in the document.
            k: Maximum number of candidates.

        Returns:
            Candidates ordered by descending RRF score, ties by code.

        Raises:
            ValueError: If ``k`` is not positive.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        exact = self._exact_code(mention)
        if exact is not None:
            return [exact]
        search_depth = max(self.depth, k)
        lexical_hits = self.lexical.retrieve(mention, k=search_depth)
        dense_hits = self.dense.search(mention, k=search_depth)
        dense_weight = 1.0 - self.lexical_weight
        scores: dict[str, float] = defaultdict(float)
        for rank, candidate in enumerate(lexical_hits, start=1):
            scores[candidate.code] += self.lexical_weight / (self.rrf_k + rank)
        for rank, (code, _) in enumerate(dense_hits, start=1):
            scores[code] += dense_weight / (self.rrf_k + rank)
        terminology = self.lexical.terminology
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [
            Candidate(
                code=code,
                description=terminology.require(code).description,
                score=score,
            )
            for code, score in ranked[:k]
        ]

    def retrieve_codes(self, mention: str, k: int = DEFAULT_TOP_K) -> list[str]:
        """Return only the codes of :meth:`retrieve`, in the same order."""
        return [candidate.code for candidate in self.retrieve(mention, k=k)]

    def _exact_code(self, mention: str) -> Candidate | None:
        """Return the mention as a candidate when it is an active code."""
        try:
            code = canonical_code(mention)
        except InvalidCodeError:
            return None
        if code not in self.lexical.terminology:
            return None
        entry = self.lexical.terminology.require(code)
        return Candidate(code=entry.code, description=entry.description, score=1.0)


__all__ = [
    "DEFAULT_LEXICAL_WEIGHT",
    "HYBRID_DEPTH",
    "RRF_K",
    "HybridIndex",
]
