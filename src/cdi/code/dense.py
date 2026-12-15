"""Dense retrieval over the CIE-10-ES table with pluggable sentence encoders.

The lexical :class:`cdi.code.retrieval.CodeIndex` is strong on exact terms but
cannot bridge paraphrases: a note that writes ``cefalea`` should still reach
``Cefalea, no especificada``, and a verbose clinical sentence should match the
short official label even when few tokens are shared. This module adds the
vector side of the hybrid retriever:

- :class:`EmbeddingEncoder` is the small protocol an encoder must satisfy.
- :class:`FastEmbedEncoder` wraps a local ONNX multilingual sentence model
  (default ``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2``)
  through the optional ``fastembed`` dependency. Nothing is downloaded at import
  time; the model loads lazily on first use.
- :class:`DenseIndex` stores L2-normalised vectors aligned with the
  terminology's iteration order and caches them on disk keyed by model name and
  table digest. A missing cache is recomputed once and written atomically;
  retrieval itself is a single matrix-vector product.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from cdi.code.terminology import Terminology

DEFAULT_DENSE_MODEL: Final = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
DENSE_CHUNK_SIZE: Final = 2048


class DenseError(RuntimeError):
    """The dense encoder or its cached matrix is unavailable or malformed."""


class EmbeddingEncoder(Protocol):
    """Anything that can embed a batch of texts into fixed-size vectors."""

    @property
    def name(self) -> str:
        """Return the stable model identifier used in cache keys."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a ``(len(texts), dim)`` float matrix of embeddings."""


class FastEmbedEncoder:
    """Lazy wrapper around a ``fastembed`` multilingual text embedding model."""

    __slots__ = ("_batch_size", "_cache_dir", "_model", "_model_name", "_threads")

    def __init__(
        self,
        model_name: str = DEFAULT_DENSE_MODEL,
        *,
        cache_dir: Path | None = None,
        threads: int = 4,
        batch_size: int = 64,
    ) -> None:
        """Configure the encoder without downloading the model yet."""
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._threads = threads
        self._batch_size = batch_size
        self._model: Any = None

    @property
    def name(self) -> str:
        """Return the model identifier recorded in the index cache."""
        return self._model_name

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` with the cached ONNX sentence model.

        Raises:
            DenseError: If the optional ``fastembed`` extra is not installed or
                the model cannot be loaded.
        """
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        try:
            from fastembed import TextEmbedding
        except ImportError as error:  # pragma: no cover - optional dependency
            raise DenseError(
                "dense retrieval needs fastembed: run "
                "`uv pip install -r requirements-dense.txt`"
            ) from error
        try:
            model = self._load_model(TextEmbedding)
            vectors = list(model.embed(list(texts), batch_size=self._batch_size))
        except DenseError:
            raise
        except Exception as error:  # noqa: BLE001 - surface model load errors
            raise DenseError(
                f"could not embed with {self._model_name}: {error}"
            ) from error
        return np.asarray(vectors, dtype=np.float32)

    def _load_model(self, factory: Any) -> Any:
        """Build the fastembed model once per encoder instance."""
        if self._model is not None:
            return self._model
        kwargs: dict[str, Any] = {"threads": self._threads}
        if self._cache_dir is not None:
            kwargs["cache_dir"] = str(self._cache_dir)
        self._model = factory(model_name=self._model_name, **kwargs)
        return self._model


def terminology_digest(terminology: Terminology) -> str:
    """Return a stable SHA-256 over the table's ordered codes and descriptions."""
    digest = hashlib.sha256()
    for entry in terminology:
        digest.update(entry.code.encode("utf-8"))
        digest.update(b"\0")
        digest.update(entry.description.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


class DenseIndex:
    """An L2-normalised embedding matrix aligned with a terminology table."""

    __slots__ = (
        "_cache_path",
        "_codes",
        "_encoder",
        "_index_by_code",
        "_matrix",
        "_model_name",
        "_query_cache",
        "_terminology",
        "_terminology_sha",
    )

    def __init__(
        self,
        terminology: Terminology,
        matrix: np.ndarray,
        *,
        model_name: str,
        terminology_sha: str | None = None,
        encoder: EmbeddingEncoder | None = None,
    ) -> None:
        """Wrap a precomputed matrix, validating shape and normalising rows."""
        entries = tuple(terminology)
        if matrix.ndim != 2 or matrix.shape[0] != len(entries):
            raise DenseError(
                "dense matrix shape does not match the terminology table: "
                f"{matrix.shape} vs {len(entries)} entries"
            )
        if matrix.shape[1] == 0:
            raise DenseError("dense matrix has zero dimension")
        values = np.asarray(matrix, dtype=np.float32)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._terminology = terminology
        self._codes = tuple(entry.code for entry in entries)
        self._index_by_code = {code: index for index, code in enumerate(self._codes)}
        self._matrix = values / norms
        self._terminology_sha = (
            terminology_sha
            if terminology_sha is not None
            else terminology_digest(terminology)
        )
        self._model_name = model_name
        self._query_cache: dict[str, np.ndarray] = {}
        self._cache_path: Path | None = None
        self._encoder = encoder

    @classmethod
    def build(
        cls,
        terminology: Terminology,
        encoder: EmbeddingEncoder,
        *,
        cache_dir: Path | None = None,
        cache_path: Path | None = None,
    ) -> DenseIndex:
        """Load a cached matrix or embed the table and persist it atomically.

        Args:
            terminology: Table whose descriptions are embedded.
            encoder: Embedding backend implementing :class:`EmbeddingEncoder`.
            cache_dir: Directory for the default cache filename; ignored when
                ``cache_path`` is provided.
            cache_path: Explicit ``.npz`` cache path.

        Returns:
            A ready dense index.

        Raises:
            DenseError: If the cached file is corrupt or the encoder returns a
                matrix of the wrong shape.
        """
        digest = terminology_digest(terminology)
        path = cache_path
        if path is None and cache_dir is not None:
            slug = "".join(
                character if character.isalnum() else "-" for character in encoder.name
            ).strip("-")
            path = cache_dir / f"{slug}-{digest[:12]}.npz"
        if path is not None and path.is_file():
            loaded = _read_cache(path, terminology, encoder.name, digest)
            if loaded is not None:
                index = cls(
                    terminology,
                    loaded,
                    model_name=encoder.name,
                    terminology_sha=digest,
                    encoder=encoder,
                )
                index._cache_path = path
                return index
        descriptions = [entry.description for entry in terminology]
        chunks: list[np.ndarray] = []
        for start in range(0, len(descriptions), DENSE_CHUNK_SIZE):
            chunk = descriptions[start : start + DENSE_CHUNK_SIZE]
            vectors = np.asarray(encoder.embed(chunk), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(chunk):
                raise DenseError(
                    f"encoder {encoder.name!r} returned shape {vectors.shape} "
                    f"for {len(chunk)} texts"
                )
            chunks.append(vectors)
        matrix = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0))
        index = cls(
            terminology,
            matrix,
            model_name=encoder.name,
            terminology_sha=digest,
            encoder=encoder,
        )
        if path is not None:
            _write_cache(
                path,
                index._matrix,
                model_name=encoder.name,
                terminology_sha=digest,
            )
            index._cache_path = path
        return index

    @property
    def terminology(self) -> Terminology:
        """Return the table every position maps to."""
        return self._terminology

    @property
    def model_name(self) -> str:
        """Return the encoder model recorded for this matrix."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return int(self._matrix.shape[1])

    @property
    def size(self) -> int:
        """Return the number of indexed descriptions."""
        return len(self._codes)

    def set_encoder(self, encoder: EmbeddingEncoder) -> None:
        """Attach the encoder used for query texts not yet cached."""
        self._encoder = encoder

    def prepare_queries(self, texts: Sequence[str]) -> None:
        """Batch-embed query texts with the attached encoder and cache them.

        Raises:
            DenseError: If no encoder is attached or the encoder returns a
                malformed matrix.
        """
        if self._encoder is None:
            raise DenseError(
                "no query encoder attached; pass one to `DenseIndex.build` "
                "or call `set_encoder` before preparing queries"
            )
        self.vectorize_queries(self._encoder, texts)

    def vectorize_queries(
        self, encoder: EmbeddingEncoder, texts: Sequence[str]
    ) -> None:
        """Pre-embed query texts through the encoder and cache their vectors."""
        missing = [
            text for text in dict.fromkeys(texts) if text not in self._query_cache
        ]
        if not missing:
            return
        vectors = np.asarray(encoder.embed(missing), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(missing):
            raise DenseError(
                f"encoder {encoder.name!r} returned shape {vectors.shape} "
                f"for {len(missing)} queries"
            )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalised = vectors / norms
        for text, vector in zip(missing, normalised, strict=True):
            self._query_cache[text] = vector

    def similarity(self, text: str, codes: Sequence[str]) -> list[float]:
        """Return cosine similarity of ``text`` to each given code's label."""
        vector = self._query_vector(text)
        positions = [
            self._index_by_code[code] for code in codes if code in self._index_by_code
        ]
        if len(positions) != len(codes):
            raise DenseError("asked similarity for a code outside the table")
        if not positions:
            return []
        return [float(score) for score in self._matrix[positions] @ vector]

    def search(self, text: str, k: int = 20) -> list[tuple[str, float]]:
        """Return the best ``(code, cosine)`` pairs for a query text.

        Args:
            text: Query text as written.
            k: Maximum number of candidates.

        Returns:
            Codes ordered by descending similarity, ties by code.

        Raises:
            ValueError: If ``k`` is not positive.
            DenseError: If the query is not cached and no encoder is attached.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        vector = self._query_vector(text)
        scores = self._matrix @ vector
        limit = min(k, len(scores))
        order = np.argsort(-scores, kind="stable")[:limit]
        ranked = sorted(
            (
                (self._codes[int(position)], float(scores[int(position)]))
                for position in order
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:k]

    def _query_vector(self, text: str) -> np.ndarray:
        vector = self._query_cache.get(text)
        if vector is not None:
            return vector
        if self._encoder is None:
            raise DenseError(
                "no query encoder attached; pass one to `DenseIndex.build` "
                "or call `set_encoder` before searching"
            )
        vectors = np.asarray(self._encoder.embed([text]), dtype=np.float32)
        if vectors.shape != (1, self.dimension):
            raise DenseError(
                f"query encoder returned shape {vectors.shape}, "
                f"expected (1, {self.dimension})"
            )
        norm = float(np.linalg.norm(vectors[0]))
        vector = vectors[0] / (norm if norm > 0 else 1.0)
        self._query_cache[text] = vector
        return vector


def _read_cache(
    path: Path,
    terminology: Terminology,
    model_name: str,
    digest: str,
) -> np.ndarray | None:
    try:
        with np.load(path, allow_pickle=False) as payload:
            stored_model = str(payload["model"].item())
            stored_digest = str(payload["terminology_sha"].item())
            matrix = np.asarray(payload["embeddings"], dtype=np.float32)
    except (OSError, KeyError, ValueError, EOFError):
        return None
    if stored_model != model_name or stored_digest != digest:
        return None
    if matrix.ndim != 2 or matrix.shape[0] != len(tuple(terminology)):
        return None
    return matrix


def _write_cache(
    path: Path,
    matrix: np.ndarray,
    *,
    model_name: str,
    terminology_sha: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.npz")
    np.savez(
        temporary,
        embeddings=matrix.astype(np.float32),
        model=np.asarray(model_name),
        terminology_sha=np.asarray(terminology_sha),
    )
    temporary.replace(path)


__all__ = [
    "DEFAULT_DENSE_MODEL",
    "DENSE_CHUNK_SIZE",
    "DenseError",
    "DenseIndex",
    "EmbeddingEncoder",
    "FastEmbedEncoder",
    "terminology_digest",
]
