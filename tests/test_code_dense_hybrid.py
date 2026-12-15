"""Tests for dense retrieval and BM25+dense RRF fusion."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from cdi.code import (
    Candidate,
    CodeEntry,
    CodeIndex,
    DenseError,
    DenseIndex,
    HybridIndex,
    TableSource,
    Terminology,
)
from cdi.code.dense import terminology_digest

SOURCE = TableSource(
    name="test table",
    edition="test",
    url="https://example.test/table.xlsx",
    sha256="0" * 64,
    sheet="test",
    license="test fixture",
)

ENTRIES = [
    CodeEntry("I10", "Hipertensión esencial (primaria)"),
    CodeEntry("R51.9", "Cefalea, no especificada"),
    CodeEntry("J45.909", "Asma no especificada"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2"),
]


class _KeywordEncoder:
    """Deterministic encoder with orthogonal axes for clinical concepts."""

    name = "fake-keyword-v1"

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        rows = []
        for text in texts:
            folded = text.casefold()
            rows.append(
                [
                    1.0 if "hipertens" in folded else 0.0,
                    1.0 if ("cefal" in folded or "dolor de cabeza" in folded) else 0.0,
                    1.0 if "asma" in folded else 0.0,
                    1.0 if ("diabetes" in folded or "glucosa" in folded) else 0.0,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


def _terminology() -> Terminology:
    return Terminology(ENTRIES, SOURCE)


def test_dense_index_builds_and_caches(tmp_path: Path) -> None:
    """Building twice reuses the cached matrix without re-embedding."""
    terminology = _terminology()
    encoder = _KeywordEncoder()
    cache = tmp_path / "dense.npz"
    first = DenseIndex.build(terminology, encoder, cache_path=cache)
    assert cache.is_file()
    assert first.size == 4
    assert first.dimension == 4
    calls = encoder.calls
    second = DenseIndex.build(terminology, encoder, cache_path=cache)
    assert encoder.calls == calls
    assert second.search("cefalea", k=1)[0][0] == "R51.9"


def test_dense_index_handles_paraphrase_query() -> None:
    """A synonym with no BM25 token overlap still retrieves the code."""
    index = DenseIndex.build(_terminology(), _KeywordEncoder())
    hits = index.search("dolor de cabeza", k=2)
    assert hits[0][0] == "R51.9"
    assert hits[0][1] == pytest.approx(1.0)
    assert index.similarity("dolor de cabeza", ["R51.9", "I10"]) == pytest.approx(
        [1.0, 0.0]
    )
    with pytest.raises(DenseError, match="outside the table"):
        index.similarity("asma", ["ZZZ.9"])


def test_dense_index_validates_shape_and_k() -> None:
    """Wrong matrix shape, non-positive k and missing encoder are errors."""
    terminology = _terminology()
    with pytest.raises(DenseError, match="shape"):
        DenseIndex(terminology, np.zeros((2, 4)), model_name="fake")
    with pytest.raises(DenseError, match="zero dimension"):
        DenseIndex(terminology, np.zeros((4, 0)), model_name="fake")
    index = DenseIndex.build(terminology, _KeywordEncoder())
    with pytest.raises(ValueError, match="positive"):
        index.search("asma", k=0)
    detached = DenseIndex(terminology, np.eye(4), model_name="fake")
    with pytest.raises(DenseError, match="no query encoder"):
        detached.search("cefalea")


def test_dense_index_ignores_cache_with_other_model(tmp_path: Path) -> None:
    """A model change invalidates the cache instead of mixing vectors."""
    terminology = _terminology()
    cache = tmp_path / "dense.npz"
    DenseIndex.build(terminology, _KeywordEncoder(), cache_path=cache)

    class _OtherEncoder(_KeywordEncoder):
        name = "other-model"

    encoder = _OtherEncoder()
    DenseIndex.build(terminology, encoder, cache_path=cache)
    assert encoder.calls == 1


def test_terminology_digest_changes_with_descriptions() -> None:
    """The cache key tracks table contents, not only the filename."""
    first = terminology_digest(_terminology())
    changed = Terminology(
        [ENTRIES[0], CodeEntry("R51.9", "Cefalea")] + ENTRIES[2:],
        SOURCE,
    )
    assert terminology_digest(changed) != first


def test_hybrid_fusion_lifts_dense_paraphrase_into_pool() -> None:
    """A paraphrase BM25 misses is retrieved by the dense half of RRF."""
    terminology = _terminology()
    lexical = CodeIndex(terminology)
    dense = DenseIndex.build(terminology, _KeywordEncoder())
    hybrid = HybridIndex(lexical, dense)
    codes = hybrid.retrieve_codes("dolor de cabeza", k=2)
    assert codes[0] == "R51.9"
    assert [candidate.code for candidate in hybrid.retrieve("asma", k=2)][
        0
    ] == "J45.909"


def test_hybrid_exact_code_query_bypasses_fusion() -> None:
    """An explicit active code still returns just that code."""
    terminology = _terminology()
    hybrid = HybridIndex(
        CodeIndex(terminology),
        DenseIndex.build(terminology, _KeywordEncoder()),
    )
    result = hybrid.retrieve("R51.9", k=5)
    assert [candidate.code for candidate in result] == ["R51.9"]
    assert result[0].score == 1.0


def test_hybrid_ties_break_by_code() -> None:
    """Equal fused scores are deterministic."""
    terminology = _terminology()

    class _ZeroEncoder(_KeywordEncoder):
        def embed(self, texts: Sequence[str]) -> np.ndarray:
            return np.zeros((len(texts), 4), dtype=np.float32)

    hybrid = HybridIndex(
        CodeIndex(terminology),
        DenseIndex.build(terminology, _ZeroEncoder()),
        lexical_weight=0.0,
    )
    result = hybrid.retrieve("zzzz", k=4)
    assert [candidate.code for candidate in result] == sorted(
        entry.code for entry in terminology
    )


def test_hybrid_rejects_bad_settings_and_mismatched_tables() -> None:
    """Invalid weights/depth and different tables are refused."""
    terminology = _terminology()
    lexical = CodeIndex(terminology)
    dense = DenseIndex.build(terminology, _KeywordEncoder())
    with pytest.raises(ValueError, match="lexical_weight"):
        HybridIndex(lexical, dense, lexical_weight=1.5)
    with pytest.raises(ValueError, match="rrf_k"):
        HybridIndex(lexical, dense, rrf_k=0)
    with pytest.raises(ValueError, match="depth"):
        HybridIndex(lexical, dense, depth=0)
    other = CodeIndex(Terminology(ENTRIES[:2], SOURCE))
    with pytest.raises(ValueError, match="different tables"):
        HybridIndex(other, dense)
    with pytest.raises(ValueError, match="positive"):
        HybridIndex(lexical, dense).retrieve("asma", k=0)


def test_hybrid_returns_candidate_descriptions_from_official_table() -> None:
    """Every fused candidate keeps its official description."""
    terminology = _terminology()
    hybrid = HybridIndex(
        CodeIndex(terminology),
        DenseIndex.build(terminology, _KeywordEncoder()),
    )
    for candidate in hybrid.retrieve("asma", k=3):
        assert isinstance(candidate, Candidate)
        assert candidate.description == terminology.description(candidate.code)


def test_contextual_retrieval_unions_mention_and_context_rankings() -> None:
    """Sentence context adds candidates, deduplicates and honours the cap."""
    terminology = _terminology()
    hybrid = HybridIndex(
        CodeIndex(terminology),
        DenseIndex.build(terminology, _KeywordEncoder()),
    )
    from cdi.code.hybrid import context_retrieval_query

    assert context_retrieval_query("cefalea", "  cefalea   intensa ") == (
        "cefalea. cefalea intensa"
    )
    assert context_retrieval_query("cefalea", None) == "cefalea"
    mention_hits = [c.code for c in hybrid.retrieve("asma", k=2)]
    context_hits = [c.code for c in hybrid.retrieve("asma. asma diabetes glucosa", k=2)]
    union = hybrid.retrieve_contextual(
        "asma", "asma diabetes glucosa", per_query_k=2, max_candidates=4
    )
    union_codes = [candidate.code for candidate in union]
    assert union_codes == list(dict.fromkeys([*mention_hits, *context_hits]))
    assert len(union_codes) == len(set(union_codes))
    assert len(union_codes) <= 4
    capped = hybrid.retrieve_contextual(
        "asma", "asma diabetes glucosa", per_query_k=4, max_candidates=1
    )
    assert len(capped) == 1
    with pytest.raises(ValueError, match="positive"):
        hybrid.retrieve_contextual("asma", None, per_query_k=0)
    with pytest.raises(ValueError, match="positive"):
        hybrid.retrieve_contextual("asma", None, max_candidates=0)
