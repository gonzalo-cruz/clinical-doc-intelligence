"""Tests for contextual sentence extraction and cross-encoder reranking."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from cdi.code import (
    Candidate,
    CodeEntry,
    CodeIndex,
    ContextualReranker,
    FastEmbedCrossEncoder,
    TableSource,
    Terminology,
    build_rerank_query,
    sentence_context,
)
from cdi.code.rerank import CodeReranker

SOURCE = TableSource(
    name="test table",
    edition="test",
    url="https://example.test/table.xlsx",
    sha256="0" * 64,
    sheet="test",
    license="test fixture",
)

ENTRIES = [
    CodeEntry("G89.29", "Otro dolor crónico"),
    CodeEntry("G89.22", "Dolor crónico postoracotomía"),
    CodeEntry("R51.9", "Cefalea, no especificada"),
]

TERMINOLOGY = Terminology(ENTRIES, SOURCE)


class _FakeScorer:
    """Score documents by a keyword the test controls."""

    name = "fake-cross-encoder"

    def __init__(self, preferred: str) -> None:
        self.preferred = preferred
        self.queries: list[str] = []

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        self.queries.append(query)
        return [1.0 if self.preferred in document else 0.0 for document in documents]


def _candidates(*codes: str) -> list[Candidate]:
    return [
        Candidate(
            code=code,
            description=TERMINOLOGY.description(code),
            score=1.0,
        )
        for code in codes
    ]


def test_sentence_context_extracts_the_containing_sentence() -> None:
    """The context is the sentence around the evidence span, not the document."""
    text = "Antecedentes sin interés. El paciente presenta cefalea intensa desde ayer. Sin fiebre."
    start = text.index("cefalea")
    end = start + len("cefalea")
    assert sentence_context(text, start, end) == (
        "El paciente presenta cefalea intensa desde ayer."
    )


def test_sentence_context_handles_missing_offsets_and_whitespace() -> None:
    """Missing spans fall back to a collapsed bounded prefix."""
    assert sentence_context("   ", None, None) == ""
    assert (
        sentence_context("Primera línea.\n  Segunda   línea.", None, None)
        == ("Primera línea. Segunda línea.")[:320]
    )


def test_sentence_context_respects_max_chars() -> None:
    """Long sentences are truncated deterministically."""
    text = "a" * 500 + "."
    context = sentence_context(text, 0, 10, max_chars=50)
    assert len(context) == 50


def test_build_rerank_query_adds_context_without_duplicating_mention() -> None:
    """A mention already present in the sentence is not repeated."""
    query = build_rerank_query("cefalea", "El paciente presenta cefalea intensa.")
    assert query == "El paciente presenta cefalea intensa."
    combined = build_rerank_query("cefalea", "Consulta de urgencias.")
    assert "cefalea" in combined
    assert "Consulta de urgencias." in combined


def test_contextual_reranker_uses_context_in_query() -> None:
    """The sentence context reaches the cross-encoder and reorders candidates."""
    scorer = _FakeScorer("postoracotomía")
    reranker = ContextualReranker(scorer=scorer)
    reranked = reranker.rerank(
        "dolor crónico",
        _candidates("G89.29", "G89.22"),
        context="Dolor crónico tras toracotomía previa.",
    )
    assert reranked[0].code == "G89.22"
    assert "toracotomía" in scorer.queries[0]


def test_contextual_reranker_ties_and_single_candidate() -> None:
    """Ties break by code and one candidate is unchanged."""
    scorer = _FakeScorer("nada")
    reranker = ContextualReranker(scorer=scorer)
    reranked = reranker.rerank("dolor", _candidates("G89.22", "G89.29"))
    assert [candidate.code for candidate in reranked] == ["G89.22", "G89.29"]
    one = _candidates("G89.29")
    assert reranker.rerank("dolor", one) == one
    assert reranker.rerank("dolor", []) == []


def test_contextual_reranker_can_blend_with_lexical_order() -> None:
    """Positive base_weight combines lexical and cross-encoder ranks."""
    index = CodeIndex(TERMINOLOGY)
    reranker = ContextualReranker(
        scorer=_FakeScorer("postoracotomía"),
        base=CodeReranker(index),
        base_weight=0.5,
    )
    reranked = reranker.rerank("dolor crónico", _candidates("G89.22", "G89.29"))
    assert len(reranked) == 2
    with pytest.raises(ValueError, match="base lexical reranker"):
        ContextualReranker(scorer=_FakeScorer("x"), base_weight=0.5)
    with pytest.raises(ValueError, match="base_weight"):
        ContextualReranker(scorer=_FakeScorer("x"), base_weight=2.0)


def test_additive_mode_uses_mention_query_and_adds_z_score() -> None:
    """Additive mode keeps lexical base, uses mention-only CE query and z-score."""
    index = CodeIndex(TERMINOLOGY)
    scorer = _FakeScorer("postoracotomía")
    reranker = ContextualReranker(
        scorer=scorer,
        base=CodeReranker(index),
        additive_weight=0.5,
    )
    reranked = reranker.rerank(
        "dolor crónico",
        _candidates("G89.29", "G89.22"),
        context="Dolor crónico tras toracotomía previa.",
    )
    assert reranked[0].code == "G89.22"
    assert scorer.queries == ["dolor crónico"]


def test_additive_context_bonus_rewards_context_only_tokens() -> None:
    """Context tokens absent from the mention boost matching descriptions."""
    index = CodeIndex(TERMINOLOGY)
    reranker = ContextualReranker(
        scorer=_FakeScorer("nada"),
        base=CodeReranker(index),
        additive_weight=0.0,
        context_weight=1.0,
    )
    reranked = reranker.rerank(
        "dolor crónico",
        _candidates("G89.22", "G89.29"),
        context="Dolor crónico postoracotomía.",
    )
    assert reranked[0].code == "G89.22"


def test_contextual_reranker_validates_additive_weights() -> None:
    """Negative additive/context weights and missing base are refused."""
    with pytest.raises(ValueError, match="non-negative"):
        ContextualReranker(scorer=_FakeScorer("x"), additive_weight=-0.1)
    with pytest.raises(ValueError, match="non-negative"):
        ContextualReranker(scorer=_FakeScorer("x"), context_weight=-0.1)
    with pytest.raises(ValueError, match="base lexical reranker"):
        ContextualReranker(scorer=_FakeScorer("x"), additive_weight=0.1)


def test_cross_encoder_cache_avoids_repeated_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated query-document pairs are served from the SQLite score cache."""
    calls: list[tuple[str, list[str]]] = []

    def fake_infer(
        self: FastEmbedCrossEncoder, query: str, documents: Sequence[str]
    ) -> list[float]:
        calls.append((query, list(documents)))
        return [float(len(document)) for document in documents]

    monkeypatch.setattr(FastEmbedCrossEncoder, "_infer", fake_infer)
    cache = tmp_path / "scores.sqlite"
    scorer = FastEmbedCrossEncoder(cache_path=cache)
    scores = scorer.score("q", ["short", "longer"])
    assert scores == [5.0, 6.0]
    assert len(calls) == 1
    assert scorer.score("q", ["short", "longer"]) == [5.0, 6.0]
    assert len(calls) == 1
    assert scorer.score("q", ["short", "new"]) == [5.0, 3.0]
    assert len(calls) == 2
    scorer.close()
    reopened = FastEmbedCrossEncoder(cache_path=cache)
    assert reopened.score("q", ["short", "longer"]) == [5.0, 6.0]
    assert len(calls) == 2
    reopened.close()
