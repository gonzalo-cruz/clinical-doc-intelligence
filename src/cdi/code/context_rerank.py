"""Contextual cross-encoder reranking of top-20 CIE-10-ES candidates.

A condition mention extracted from prose is ambiguous in isolation: ``dolor
torácico`` could point to several cardiac or musculoskeletal codes, while the
sentence around it states the laterality, chronicity or precipitating event.
The lexical reranker (:mod:`cdi.code.rerank`) uses the mention tokens only. This
module feeds the mention **and its surrounding sentence** to a multilingual
cross-encoder that scores every candidate description jointly with that
context.

Two local ONNX backends are provided:

- :class:`OnnxCrossEncoder` (default
  ``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1``) downloads a compact
  multilingual cross-encoder from Hugging Face once and runs it with
  ``onnxruntime`` + ``tokenizers``. It scores ~150 pairs/s on CPU, so a full
  CodiEsp dev rerank takes minutes rather than an hour.
- :class:`FastEmbedCrossEncoder` wraps ``fastembed``'s built-in reranker list
  (for example ``BAAI/bge-reranker-v2-m3-int8``) for users who prefer that
  model.

Pair scores are cached in a small SQLite file so reruns and ablations over the
same mentions are cheap. Nothing here can add a candidate: it reorders the
retrieved pool exactly like the lexical reranker.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from cdi.code.rerank import CodeReranker
from cdi.code.retrieval import Candidate, tokenize

DEFAULT_CROSS_ENCODER_MODEL: Final = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_ONNX_MODEL_FILE: Final = "onnx/model_quint8_avx2.onnx"
FASTEMBED_CROSS_ENCODER_MODEL: Final = "BAAI/bge-reranker-v2-m3-int8"
CONTEXT_MAX_CHARS: Final = 320
QUERY_MAX_CHARS: Final = 448
MAX_SEQUENCE_LENGTH: Final = 512
_SENTENCE_BREAKS: Final = ".!?;\n"
_WHITESPACE: Final = re.compile(r"\s+")


class RerankError(RuntimeError):
    """The cross-encoder model or its score cache is unavailable."""


class CrossEncoderScorer(Protocol):
    """Score query-document pairs with a cross-encoder."""

    @property
    def name(self) -> str:
        """Return a stable model identifier."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return one relevance score per document."""


def sentence_context(
    text: str,
    start: int | None,
    end: int | None,
    *,
    max_chars: int = CONTEXT_MAX_CHARS,
) -> str:
    """Return the sentence containing a character span, bounded in length.

    Sentence boundaries are ``.``, ``!``, ``?``, ``;`` and newlines. When the
    span is near a boundary the containing sentence is returned; if the result
    is empty or the offsets are absent, a bounded window around the span is
    used instead. Whitespace is collapsed so the query is stable.

    Args:
        text: Full document text.
        start: Inclusive span start, or ``None``.
        end: Exclusive span end, or ``None``.
        max_chars: Maximum characters returned.

    Returns:
        The surrounding sentence, or an empty string for blank text.
    """
    if not text.strip():
        return ""
    length = len(text)
    if start is None or end is None or start < 0 or end <= start:
        return _WHITESPACE.sub(" ", text[:max_chars]).strip()
    bounded_start = min(max(start, 0), length)
    bounded_end = min(max(end, bounded_start), length)
    left = bounded_start
    while left > 0 and text[left - 1] not in _SENTENCE_BREAKS:
        left -= 1
    right = bounded_end
    while right < length and text[right] not in _SENTENCE_BREAKS:
        right += 1
    if right < length and text[right] in _SENTENCE_BREAKS:
        right += 1
    window = _WHITESPACE.sub(" ", text[left:right]).strip()
    if not window:
        window = _WHITESPACE.sub(
            " ",
            text[max(0, bounded_start - max_chars // 2) : bounded_end + max_chars // 2],
        ).strip()
    return window[:max_chars].strip()


def build_rerank_query(
    mention: str,
    context: str | None = None,
    *,
    max_chars: int = QUERY_MAX_CHARS,
) -> str:
    """Combine a mention with its sentence context for cross-encoder pairing."""
    clean_mention = _WHITESPACE.sub(" ", mention).strip()
    clean_context = _WHITESPACE.sub(" ", context or "").strip()
    if not clean_context:
        return clean_mention[:max_chars]
    if clean_mention.casefold() in clean_context.casefold():
        query = clean_context
    else:
        query = f"{clean_mention}. Contexto clínico: {clean_context}"
    return query[:max_chars].strip()


class _CachedCrossEncoder:
    """Shared SQLite pair-score cache and batching wrapper."""

    __slots__ = (
        "_batch_size",
        "_cache_dir",
        "_cache_path",
        "_connection",
        "_model_name",
        "_threads",
    )

    def __init__(
        self,
        model_name: str,
        *,
        cache_path: Path | None = None,
        cache_dir: Path | None = None,
        threads: int = 4,
        batch_size: int = 64,
    ) -> None:
        """Configure the scorer without loading the model yet."""
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._cache_path = cache_path
        self._connection: sqlite3.Connection | None = None
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(cache_path)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS scores ("
                "key TEXT PRIMARY KEY, score REAL NOT NULL)"
            )
            connection.commit()
            self._connection = connection
        self._threads = threads
        self._batch_size = batch_size

    @property
    def name(self) -> str:
        """Return the model identifier."""
        return self._model_name

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score ``documents`` against one query, using the cache first.

        Raises:
            RerankError: If the backend is unavailable or inference fails.
        """
        if not documents:
            return []
        keys = [_pair_key(self._model_name, query, document) for document in documents]
        cached = self._lookup(keys)
        missing = [index for index, key in enumerate(keys) if key not in cached]
        if missing:
            fresh = self._infer(query, [documents[index] for index in missing])
            if len(fresh) != len(missing):
                raise RerankError(
                    f"cross-encoder returned {len(fresh)} scores for "
                    f"{len(missing)} documents"
                )
            self._store(
                {
                    keys[index]: value
                    for index, value in zip(missing, fresh, strict=True)
                }
            )
            for index, value in zip(missing, fresh, strict=True):
                cached[keys[index]] = value
        return [cached[key] for key in keys]

    def _infer(self, query: str, documents: Sequence[str]) -> list[float]:
        raise NotImplementedError

    def _lookup(self, keys: Sequence[str]) -> dict[str, float]:
        if self._connection is None or not keys:
            return {}
        found: dict[str, float] = {}
        for start in range(0, len(keys), 400):
            chunk = keys[start : start + 400]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._connection.execute(
                f"SELECT key, score FROM scores WHERE key IN ({placeholders})",
                chunk,
            ).fetchall()
            found.update({str(key): float(score) for key, score in rows})
        return found

    def _store(self, values: dict[str, float]) -> None:
        if self._connection is None or not values:
            return
        self._connection.executemany(
            "INSERT OR REPLACE INTO scores (key, score) VALUES (?, ?)",
            list(values.items()),
        )
        self._connection.commit()

    def close(self) -> None:
        """Close the optional SQLite cache connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None


class OnnxCrossEncoder(_CachedCrossEncoder):
    """Hugging Face ONNX cross-encoder with a tokenizer and quantized model."""

    __slots__ = (
        "_initialized",
        "_max_length",
        "_model_file",
        "_session",
        "_tokenizer",
    )

    def __init__(
        self,
        model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
        *,
        model_file: str | None = None,
        cache_path: Path | None = None,
        cache_dir: Path | None = None,
        threads: int = 4,
        batch_size: int = 64,
        max_length: int = MAX_SEQUENCE_LENGTH,
    ) -> None:
        """Configure the ONNX scorer without downloading files yet."""
        super().__init__(
            model_name,
            cache_path=cache_path,
            cache_dir=cache_dir,
            threads=threads,
            batch_size=batch_size,
        )
        self._model_file = model_file or (
            DEFAULT_ONNX_MODEL_FILE
            if model_name == DEFAULT_CROSS_ENCODER_MODEL
            else "onnx/model.onnx"
        )
        self._session: Any = None
        self._tokenizer: Any = None
        self._initialized = False
        self._max_length = max_length

    def _infer(self, query: str, documents: Sequence[str]) -> list[float]:
        self._ensure_loaded()
        scores: list[float] = []
        for start in range(0, len(documents), self._batch_size):
            batch = list(documents[start : start + self._batch_size])
            encodings = self._tokenizer.encode_batch(
                [(query, document) for document in batch]
            )
            input_ids = np.asarray(
                [encoding.ids for encoding in encodings], dtype=np.int64
            )
            attention_mask = np.asarray(
                [encoding.attention_mask for encoding in encodings], dtype=np.int64
            )
            feed: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            input_names = {item.name for item in self._session.get_inputs()}
            if "token_type_ids" in input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids)
            try:
                output = self._session.run(None, feed)[0]
            except Exception as error:  # noqa: BLE001 - surface ONNX failure
                raise RerankError(
                    f"could not score with {self._model_name}: {error}"
                ) from error
            values = np.asarray(output, dtype=np.float32).reshape(-1)
            scores.extend(float(value) for value in values)
        return scores

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RerankError(
                "contextual cross-encoder needs the dense dependencies: run "
                "`uv pip install -r requirements-dense.txt`"
            ) from error
        try:
            tokenizer_path = hf_hub_download(
                repo_id=self._model_name,
                filename="tokenizer.json",
                cache_dir=(
                    str(self._cache_dir) if self._cache_dir is not None else None
                ),
            )
            model_path = hf_hub_download(
                repo_id=self._model_name,
                filename=self._model_file,
                cache_dir=(
                    str(self._cache_dir) if self._cache_dir is not None else None
                ),
            )
            tokenizer = Tokenizer.from_file(tokenizer_path)
            tokenizer.enable_truncation(max_length=self._max_length)
            tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
            options = ort.SessionOptions()
            options.intra_op_num_threads = self._threads
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(
                model_path,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as error:  # noqa: BLE001 - surface download/load errors
            raise RerankError(f"could not load {self._model_name}: {error}") from error
        self._tokenizer = tokenizer
        self._session = session
        self._initialized = True


class FastEmbedCrossEncoder(_CachedCrossEncoder):
    """Lazy fastembed cross-encoder with an optional SQLite score cache."""

    __slots__ = ("_model",)

    def __init__(
        self,
        model_name: str = FASTEMBED_CROSS_ENCODER_MODEL,
        *,
        cache_path: Path | None = None,
        cache_dir: Path | None = None,
        threads: int = 4,
        batch_size: int = 64,
    ) -> None:
        """Configure the fastembed scorer without loading the model yet."""
        super().__init__(
            model_name,
            cache_path=cache_path,
            cache_dir=cache_dir,
            threads=threads,
            batch_size=batch_size,
        )
        self._model: Any = None

    def _infer(self, query: str, documents: Sequence[str]) -> list[float]:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RerankError(
                "contextual cross-encoder needs the dense dependencies: run "
                "`uv pip install -r requirements-dense.txt`"
            ) from error
        try:
            if self._model is None:
                kwargs: dict[str, Any] = {"threads": self._threads}
                if self._cache_dir is not None:
                    kwargs["cache_dir"] = str(self._cache_dir)
                self._model = TextCrossEncoder(
                    model_name=self._model_name,
                    **kwargs,
                )
            values = list(
                self._model.rerank(
                    query,
                    list(documents),
                    batch_size=self._batch_size,
                )
            )
        except RerankError:
            raise
        except Exception as error:  # noqa: BLE001 - surface model errors
            raise RerankError(
                f"could not score with {self._model_name}: {error}"
            ) from error
        return [float(value) for value in values]


def _pair_key(model_name: str, query: str, document: str) -> str:
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(query.encode("utf-8"))
    digest.update(b"\0")
    digest.update(document.encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ContextualReranker:
    """Reorder top-``pool`` candidates with a context-aware cross-encoder.

    The default additive mode keeps the lexical reranker score as the base and
    adds a z-scored cross-encoder signal plus an IDF-weighted overlap bonus
    between the candidate description and the surrounding sentence. A full
    sentence in the cross-encoder query was measured to hurt (it pulls the
    ranker toward other entities named in the sentence), so the pair itself is
    mention-vs-description and the sentence enters through the context bonus.

    ``base_weight`` selects an alternative RRF rank-fusion mode: when positive,
    cross-encoder order and lexical order are fused and the score returned is
    the reciprocal-rank fusion. ``additive_weight``/``context_weight`` take
    precedence when either is positive.
    """

    scorer: CrossEncoderScorer
    base: CodeReranker | None = None
    base_weight: float = 0.0
    additive_weight: float = 0.0
    context_weight: float = 0.0
    rrf_k: float = 60.0

    def __post_init__(self) -> None:
        """Validate fusion settings."""
        if not 0 <= self.base_weight <= 1:
            raise ValueError("base_weight must be within [0, 1]")
        if self.additive_weight < 0 or self.context_weight < 0:
            raise ValueError("additive and context weights must be non-negative")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if (
            self.base_weight > 0 or self.additive_weight > 0 or self.context_weight > 0
        ) and self.base is None:
            raise ValueError("weighted rerank modes require a base lexical reranker")

    def rerank(
        self,
        mention: str,
        candidates: Sequence[Candidate],
        *,
        context: str | None = None,
    ) -> list[Candidate]:
        """Return candidates ordered by contextual relevance.

        Args:
            mention: Condition text as written in the document.
            candidates: Retrieved candidate pool.
            context: Surrounding sentence or window, if available.

        Returns:
            The same candidates reordered, with the cross-encoder (or fused)
            score attached.
        """
        if not candidates:
            return []
        if len(candidates) == 1:
            return list(candidates)
        additive = self.additive_weight > 0 or self.context_weight > 0
        query = mention if additive else build_rerank_query(mention, context)
        scores = self.scorer.score(
            query, [candidate.description for candidate in candidates]
        )
        if len(scores) != len(candidates):
            raise RerankError(
                f"scorer returned {len(scores)} scores for {len(candidates)} candidates"
            )
        if additive:
            assert self.base is not None
            return self._rerank_additive(
                mention,
                candidates,
                scores,
                context=context,
            )
        if self.base_weight <= 0 or self.base is None:
            rescored = [
                Candidate(
                    code=candidate.code,
                    description=candidate.description,
                    score=score,
                )
                for candidate, score in zip(candidates, scores, strict=True)
            ]
            return sorted(rescored, key=lambda item: (-item.score, item.code))
        ce_order = sorted(
            zip(candidates, scores, strict=True),
            key=lambda item: (-item[1], item[0].code),
        )
        ce_rank = {
            candidate.code: rank for rank, (candidate, _) in enumerate(ce_order, 1)
        }
        base_order = self.base.rerank(mention, candidates)
        base_rank = {
            candidate.code: rank for rank, candidate in enumerate(base_order, 1)
        }
        lexical_weight = self.base_weight
        cross_weight = 1.0 - lexical_weight
        fused = [
            Candidate(
                code=candidate.code,
                description=candidate.description,
                score=(
                    cross_weight / (self.rrf_k + ce_rank[candidate.code])
                    + lexical_weight / (self.rrf_k + base_rank[candidate.code])
                ),
            )
            for candidate in candidates
        ]
        return sorted(fused, key=lambda item: (-item.score, item.code))

    def _rerank_additive(
        self,
        mention: str,
        candidates: Sequence[Candidate],
        ce_scores: Sequence[float],
        *,
        context: str | None,
    ) -> list[Candidate]:
        """Combine lexical base score with CE z-score and context overlap."""
        assert self.base is not None
        base_scores = {
            candidate.code: candidate.score
            for candidate in self.base.rerank(mention, candidates)
        }
        z_scores = _zscore(ce_scores)
        bonuses = self._context_bonus(mention, candidates, context)
        rescored = [
            Candidate(
                code=candidate.code,
                description=candidate.description,
                score=(
                    base_scores.get(candidate.code, candidate.score)
                    + self.additive_weight * z_score
                    + self.context_weight * bonus
                ),
            )
            for candidate, z_score, bonus in zip(
                candidates, z_scores, bonuses, strict=True
            )
        ]
        return sorted(rescored, key=lambda item: (-item.score, item.code))

    def _context_bonus(
        self,
        mention: str,
        candidates: Sequence[Candidate],
        context: str | None,
    ) -> list[float]:
        """Return IDF-weighted description coverage by context-only tokens."""
        if not context or self.context_weight <= 0:
            return [0.0 for _ in candidates]
        assert self.base is not None
        mention_tokens = set(tokenize(mention))
        context_tokens = set(tokenize(context)) - mention_tokens
        if not context_tokens:
            return [0.0 for _ in candidates]
        idf = self.base.index.idf
        bonuses: list[float] = []
        for candidate in candidates:
            description_tokens = set(tokenize(candidate.description))
            total = sum(idf(token) for token in sorted(description_tokens))
            if total <= 0:
                bonuses.append(0.0)
                continue
            hit = sum(
                idf(token) for token in sorted(context_tokens & description_tokens)
            )
            bonuses.append(hit / total)
        return bonuses


def _zscore(values: Sequence[float]) -> list[float]:
    """Return zero-mean unit-variance scores (zeros when constant)."""
    array = np.asarray(list(values), dtype=np.float32)
    if array.size == 0:
        return []
    std = float(array.std())
    if std <= 1e-8:
        return [0.0 for _ in values]
    mean = float(array.mean())
    return [float((value - mean) / std) for value in array]


__all__ = [
    "CONTEXT_MAX_CHARS",
    "DEFAULT_CROSS_ENCODER_MODEL",
    "DEFAULT_ONNX_MODEL_FILE",
    "FASTEMBED_CROSS_ENCODER_MODEL",
    "QUERY_MAX_CHARS",
    "ContextualReranker",
    "CrossEncoderScorer",
    "FastEmbedCrossEncoder",
    "OnnxCrossEncoder",
    "RerankError",
    "build_rerank_query",
    "sentence_context",
]
