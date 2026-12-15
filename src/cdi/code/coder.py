"""Document-level CIE-10-ES coding built on the V2-01 hybrid retriever.

The extraction stage emits printed Condition display terms, never CIE-10-ES
codes (D30). This module turns those mentions into ranked official codes:

1. present ``Condition.code`` mentions are read from the validated extraction;
2. each mention is retrieved with the hybrid BM25 + dense index (or the lexical
   index when the optional dense artifacts are unavailable), using the
   surrounding sentence as context through ``retrieve_contextual``;
3. the pool is reranked by the configured reranker (lexical, contextual
   cross-encoder, or an injected test double) and the top-``k`` candidates are
   returned beside the mention.

Every candidate still comes from the official :class:`Terminology` table. The
coder never invents a code and never needs a provider call, so it works in
both live and offline replay serving modes.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from cdi.code.context_rerank import sentence_context
from cdi.code.dense import DEFAULT_DENSE_MODEL, DenseError, DenseIndex, EmbeddingEncoder
from cdi.code.hybrid import DEFAULT_LEXICAL_WEIGHT, HybridIndex
from cdi.code.rerank import CodeReranker
from cdi.code.retrieval import DEFAULT_TOP_K, Candidate, CodeIndex
from cdi.code.terminology import (
    DEFAULT_INDEX_PATH,
    Terminology,
    load_artifact,
)
from cdi.extract import DocumentExtraction, Presence, ResourceType

logger = logging.getLogger("cdi.code.coder")

DEFAULT_POOL_SIZE: Final = 20
DEFAULT_MAX_CANDIDATES: Final = 40
DEFAULT_DENSE_CACHE_DIR: Final = Path("data/cache/coding-dense")
CODING_DENSE_ENV: Final = "CDI_CODING_DENSE"


class CoderError(RuntimeError):
    """The coding stage could not be built or executed."""


class ClinicalCoder(Protocol):
    """Contract the serving and evaluation layers use for one document."""

    @property
    def name(self) -> str:
        """Return a stable identifier for the retriever/reranker setup."""

    def code_extraction(
        self,
        text: str,
        extraction: DocumentExtraction,
    ) -> tuple[MentionCoding, ...]:
        """Return ranked CIE-10-ES candidates for each present mention."""


@dataclass(frozen=True, slots=True)
class MentionCoding:
    """Ranked CIE-10-ES candidates for one extracted Condition mention."""

    occurrence_index: int
    mention: str
    context: str | None
    candidates: tuple[Candidate, ...] = ()

    @property
    def codes(self) -> tuple[str, ...]:
        """Return the candidate codes in rank order."""
        return tuple(candidate.code for candidate in self.candidates)

    @property
    def top_code(self) -> str | None:
        """Return the highest-ranked code, or ``None`` when nothing matched."""
        return self.candidates[0].code if self.candidates else None


class HybridCoder:
    """Retrieve, optionally rerank and return ranked codes per mention."""

    def __init__(
        self,
        retriever: Any,
        *,
        reranker: Any | None = None,
        top_k: int = DEFAULT_TOP_K,
        pool_size: int = DEFAULT_POOL_SIZE,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
    ) -> None:
        """Configure a coder over a lexical or hybrid retriever.

        Args:
            retriever: ``HybridIndex`` or ``CodeIndex`` (or a test double with
                ``retrieve_contextual``/``retrieve``).
            reranker: Reranker with ``rerank(mention, candidates, context=...)``;
                defaults to the lexical :class:`CodeReranker` over the retriever.
            top_k: Number of ranked candidates returned per mention.
            pool_size: Per-query retrieval depth for mention and context.
            max_candidates: Cap on the deduplicated contextual union pool.

        Raises:
            ValueError: If a numeric setting is not positive.
        """
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if pool_size < 1:
            raise ValueError(f"pool_size must be positive, got {pool_size}")
        if max_candidates < 1:
            raise ValueError(f"max_candidates must be positive, got {max_candidates}")
        self.retriever = retriever
        self.top_k = top_k
        self.pool_size = max(pool_size, top_k)
        self.max_candidates = max(max_candidates, self.pool_size)
        if reranker is None:
            lexical = getattr(retriever, "lexical", retriever)
            reranker = CodeReranker(lexical)
        self.reranker = reranker

    @property
    def name(self) -> str:
        """Return whether retrieval is hybrid or lexical."""
        if getattr(self.retriever, "dense", None) is not None:
            return "hybrid-bm25-dense"
        return "lexical-bm25"

    def code_mention(
        self,
        mention: str,
        context: str | None = None,
    ) -> list[Candidate]:
        """Return ranked official candidates for one mention and its sentence."""
        clean = " ".join(mention.split())
        if not clean:
            return []
        pool = self._retrieve_pool(clean, context)
        if not pool:
            return []
        ranked = self._rerank(clean, pool, context)
        return list(ranked[: self.top_k])

    def code_extraction(
        self,
        text: str,
        extraction: DocumentExtraction,
    ) -> tuple[MentionCoding, ...]:
        """Code every present ``Condition.code`` mention in the extraction."""
        fields = sorted(
            (
                field
                for field in extraction.fields
                if field.resource_type is ResourceType.CONDITION
                and field.field_path == "code"
                and field.presence is Presence.PRESENT
                and field.value
            ),
            key=lambda field: field.occurrence_index,
        )
        results: list[MentionCoding] = []
        for field in fields:
            mention = field.value or ""
            if field.evidence is not None:
                context = sentence_context(
                    text,
                    field.evidence.start,
                    field.evidence.end,
                )
            else:
                context = sentence_context(text, None, None)
            results.append(
                MentionCoding(
                    occurrence_index=field.occurrence_index,
                    mention=mention,
                    context=context or None,
                    candidates=tuple(self.code_mention(mention, context or None)),
                )
            )
        return tuple(results)

    def code(
        self,
        text: str,
        extraction: DocumentExtraction,
    ) -> tuple[MentionCoding, ...]:
        """Alias for :meth:`code_extraction`."""
        return self.code_extraction(text, extraction)

    def _retrieve_pool(self, mention: str, context: str | None) -> list[Candidate]:
        """Retrieve the candidate pool, using contextual union when available."""
        contextual = getattr(self.retriever, "retrieve_contextual", None)
        if callable(contextual):
            return list(
                contextual(
                    mention,
                    context,
                    per_query_k=self.pool_size,
                    max_candidates=self.max_candidates,
                )
            )
        return list(self.retriever.retrieve(mention, k=self.pool_size))

    def _rerank(
        self,
        mention: str,
        pool: Sequence[Candidate],
        context: str | None,
    ) -> list[Candidate]:
        """Rerank a pool, tolerating rerankers that do not take context."""
        try:
            return list(self.reranker.rerank(mention, pool, context=context))
        except TypeError:
            return list(self.reranker.rerank(mention, pool))


def _should_try_dense(
    *,
    encoder: EmbeddingEncoder | None,
    dense_cache_dir: Path | None,
    force: bool,
) -> bool:
    """Decide whether dense retrieval is configured and cheap enough to load."""
    if encoder is not None:
        return True
    if force:
        return True
    if dense_cache_dir is None or not dense_cache_dir.is_dir():
        return False
    return next(dense_cache_dir.glob("*.npz"), None) is not None


def build_coder(
    terminology: Terminology | Path = DEFAULT_INDEX_PATH,
    *,
    retriever: Any | None = None,
    reranker: Any | None = None,
    encoder: EmbeddingEncoder | None = None,
    dense_cache_dir: Path | None = DEFAULT_DENSE_CACHE_DIR,
    model_cache_dir: Path | None = None,
    dense_model: str = DEFAULT_DENSE_MODEL,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
    top_k: int = DEFAULT_TOP_K,
    pool_size: int = DEFAULT_POOL_SIZE,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    use_dense: bool = True,
) -> HybridCoder:
    """Build a coder from an index artifact, falling back to lexical retrieval.

    Dense retrieval is attempted when an encoder is supplied, when
    ``CDI_CODING_DENSE=1`` forces it, or when a cached embedding matrix exists
    under ``dense_cache_dir``. A missing ``fastembed`` extra or a malformed
    dense cache logs a warning and keeps the lexical BM25 + reranker path, so
    serving never fails just because the optional dense stack is not installed.
    """
    if isinstance(terminology, Path):
        terminology = load_artifact(terminology)
    if not isinstance(terminology, Terminology):
        raise CoderError("build_coder needs a Terminology or index artifact path")
    if retriever is None:
        lexical = CodeIndex(terminology)
        force_dense = os.environ.get(CODING_DENSE_ENV, "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        dense: DenseIndex | None = None
        if use_dense and _should_try_dense(
            encoder=encoder,
            dense_cache_dir=dense_cache_dir,
            force=force_dense,
        ):
            try:
                if encoder is None:
                    from cdi.code.dense import FastEmbedEncoder

                    encoder = FastEmbedEncoder(
                        dense_model,
                        cache_dir=model_cache_dir,
                    )
                dense = DenseIndex.build(
                    terminology,
                    encoder,
                    cache_dir=dense_cache_dir,
                )
            except (DenseError, ImportError, OSError, ValueError) as exc:
                logger.warning(
                    "dense CIE-10-ES retrieval unavailable (%s); using BM25 only",
                    exc,
                )
                dense = None
        retriever = (
            HybridIndex(lexical, dense, lexical_weight=lexical_weight)
            if dense is not None
            else lexical
        )
    return HybridCoder(
        retriever,
        reranker=reranker,
        top_k=top_k,
        pool_size=pool_size,
        max_candidates=max_candidates,
    )


def load_coder(
    index_path: Path = DEFAULT_INDEX_PATH,
    *,
    top_k: int = DEFAULT_TOP_K,
    **kwargs: Any,
) -> HybridCoder:
    """Load the terminology artifact and return a ready :class:`HybridCoder`."""
    return build_coder(index_path, top_k=top_k, **kwargs)


__all__ = [
    "CODING_DENSE_ENV",
    "DEFAULT_DENSE_CACHE_DIR",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_POOL_SIZE",
    "CoderError",
    "ClinicalCoder",
    "HybridCoder",
    "MentionCoding",
    "build_coder",
    "load_coder",
]
