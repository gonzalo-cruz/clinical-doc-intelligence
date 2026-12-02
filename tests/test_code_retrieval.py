"""Tests for BM25 CIE-10-ES retrieval.

The contract is narrow and testable without the official download: retrieve
ranks the right code first for canonical Spanish mentions, every candidate is a
code from the table, abbreviations expand on the query side, and ties are
deterministic. A local-only test runs the same checks against the built index.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cdi.code import (
    DEFAULT_INDEX_PATH,
    CodeEntry,
    CodeIndex,
    TableSource,
    Terminology,
    canonical_code,
    load_artifact,
    tokenize,
)
from cdi.code.retrieval import DEFAULT_TOP_K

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
    CodeEntry("I11.9", "Enfermedad cardíaca hipertensiva sin insuficiencia cardíaca"),
    CodeEntry("I50.9", "Insuficiencia cardíaca, no especificada"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2, sin complicaciones"),
    CodeEntry("J44.9", "Enfermedad pulmonar obstructiva crónica, no especificada"),
    CodeEntry("J45.909", "Asma no especificada"),
    CodeEntry("J82.83", "Asma eosinofílica"),
    CodeEntry("K21.9", "Enfermedad por reflujo gastroesofágico sin esofagitis"),
    CodeEntry("N18.9", "Enfermedad renal crónica, no especificada"),
]


def _index() -> CodeIndex:
    """Return an index over the fixture table."""
    return CodeIndex(Terminology(ENTRIES, SOURCE))


@pytest.mark.parametrize(
    ("mention", "expected"),
    [
        ("hipertensión arterial esencial", "I10"),
        ("hipertensión esencial", "I10"),
        ("HTA", "I10"),
        ("insuficiencia cardíaca", "I50.9"),
        ("diabetes mellitus tipo 2", "E11.9"),
        ("DM2", "E11.9"),
        ("EPOC", "J44.9"),
        ("enfermedad pulmonar obstructiva crónica", "J44.9"),
        ("asma", "J45.909"),
        ("reflujo gastroesofágico", "K21.9"),
        ("enfermedad renal crónica", "N18.9"),
        ("IRC", "N18.9"),
    ],
)
def test_top_one_is_the_expected_code(mention: str, expected: str) -> None:
    """Canonical Spanish mentions and their shorthand retrieve the right code."""
    candidates = _index().retrieve(mention, k=3)
    assert candidates
    assert candidates[0].code == expected


def test_every_candidate_comes_from_the_table() -> None:
    """The acceptance rule: retrieval cannot return a code the table lacks."""
    index = _index()
    for mention in ("hipertensión", "diabetes", "dolor torácico", "algo raro"):
        candidates = index.retrieve(mention, k=DEFAULT_TOP_K)
        assert all(candidate.code in index.terminology for candidate in candidates)


def test_candidate_fields_are_the_official_ones() -> None:
    """Code, description and score travel together; the description is official."""
    index = _index()
    top = index.retrieve("asma", k=1)[0]
    assert top.code == "J45.909"
    assert top.description == "Asma no especificada"
    assert top.score > 0


def test_k_limits_and_orders_candidates() -> None:
    """The list is at most k, ordered by descending score."""
    index = _index()
    candidates = index.retrieve("insuficiencia cardíaca hipertensiva", k=3)
    assert 0 < len(candidates) <= 3
    scores = [candidate.score for candidate in candidates]
    assert scores == sorted(scores, reverse=True)


def test_k_must_be_positive() -> None:
    """A zero or negative k is a caller bug, not an empty answer."""
    with pytest.raises(ValueError, match="k must be positive"):
        _index().retrieve("asma", k=0)


def test_blank_mention_returns_nothing() -> None:
    """Nothing to retrieve is an empty list, leaving abstention to the caller."""
    index = _index()
    assert index.retrieve("", k=3) == []
    assert index.retrieve("de la y", k=3) == []


def test_exact_code_returns_itself() -> None:
    """A code passed as the mention resolves directly, without BM25 noise."""
    index = _index()
    candidates = index.retrieve("e11.9", k=5)
    assert [candidate.code for candidate in candidates] == ["E11.9"]
    assert candidates[0].description == "Diabetes mellitus tipo 2, sin complicaciones"


def test_non_assignable_code_returns_nothing() -> None:
    """A category or unknown code is not a valid coding answer."""
    index = _index()
    assert index.retrieve("A00", k=3) == []
    assert index.retrieve("Z99.99", k=3) == []


def test_retrieval_is_deterministic() -> None:
    """The same mention yields the same order across calls and instances."""
    first = _index().retrieve("enfermedad crónica", k=5)
    second = CodeIndex(Terminology(ENTRIES, SOURCE)).retrieve("enfermedad crónica", k=5)
    assert first == second


def test_ties_break_by_code() -> None:
    """Identical descriptions rank by code, not by insertion or hash order."""
    entries = [
        CodeEntry("B02.9", "Diagnóstico sin especificar"),
        CodeEntry("A01.9", "Diagnóstico sin especificar"),
    ]
    index = CodeIndex(Terminology(entries, SOURCE))
    codes = index.retrieve_codes("diagnóstico sin especificar", k=2)
    assert codes == ["A01.9", "B02.9"]


def test_generic_mention_prefers_the_unspecified_code() -> None:
    """``no especificada`` is a qualifier, so the generic code wins over a variant."""
    index = _index()
    assert index.retrieve_codes("asma", k=1) == ["J45.909"]
    assert index.retrieve_codes("insuficiencia cardíaca", k=1) == ["I50.9"]


def test_tokenize_folds_accents_and_expands_shorthand() -> None:
    """Query terms are accent-free, lowercase and expanded from the table."""
    assert tokenize("Hipertensión ARTERIAL") == ["hipertension", "arterial"]
    assert tokenize("DM2") == ["diabetes", "mellitus", "tipo", "2"]
    assert tokenize("EPOC") == [
        "enfermedad",
        "pulmonar",
        "obstructiva",
        "cronica",
    ]
    assert tokenize("de la") == []


def test_index_size_matches_the_table() -> None:
    """Every table entry is indexed exactly once."""
    index = _index()
    assert index.size == len(ENTRIES)


@pytest.mark.skipif(not DEFAULT_INDEX_PATH.is_file(), reason="coding index not built")
def test_built_index_retrieves_valid_codes() -> None:
    """On the real table, canonical mentions return non-empty, valid lists."""
    index = CodeIndex(load_artifact(DEFAULT_INDEX_PATH))
    for mention in (
        "hipertensión arterial esencial",
        "diabetes mellitus tipo 2",
        "insuficiencia cardíaca",
        "enfermedad pulmonar obstructiva crónica",
        "asma",
        "enfermedad renal crónica",
    ):
        candidates = index.retrieve(mention, k=DEFAULT_TOP_K)
        assert candidates, mention
        for candidate in candidates:
            assert canonical_code(candidate.code) == candidate.code
            assert candidate.code in index.terminology
        assert candidates[0].score > 0


@pytest.mark.skipif(not DEFAULT_INDEX_PATH.is_file(), reason="coding index not built")
def test_built_index_recalls_the_generic_code_in_top_five() -> None:
    """The unspecified code is a candidate for its generic mention.

    Top-1 is the reranker's job (FE-07). Retrieval v0 has to put the right code
    in the candidate list; several specific variants can outscore the generic
    one on BM25, which is exactly the ranking gap FE-07 measures.
    """
    index = CodeIndex(load_artifact(DEFAULT_INDEX_PATH))
    expected = {
        "hipertensión arterial esencial": "I10",
        "diabetes mellitus tipo 2": "E11.9",
        "asma": "J45.909",
        "enfermedad pulmonar obstructiva crónica": "J44.9",
        "insuficiencia cardíaca": "I50.9",
        "enfermedad renal crónica": "N18.9",
    }
    for mention, code in expected.items():
        assert code in index.retrieve_codes(mention, k=5), mention


@pytest.mark.skipif(not DEFAULT_INDEX_PATH.is_file(), reason="coding index not built")
def test_built_index_top_one_on_unambiguous_mentions() -> None:
    """A fully specified label retrieves its direct code first."""
    index = CodeIndex(load_artifact(DEFAULT_INDEX_PATH))
    expected = {
        "hipertensión arterial esencial": "I10",
        "diabetes mellitus tipo 2": "E11.9",
        "asma": "J45.909",
        "enfermedad pulmonar obstructiva crónica": "J44.9",
    }
    for mention, code in expected.items():
        assert index.retrieve_codes(mention, k=1) == [code], mention


def test_index_rejects_impossible_bm25_parameters() -> None:
    """k1 and b have valid ranges; an invalid pair is a configuration error."""
    with pytest.raises(ValueError, match="k1"):
        CodeIndex(Terminology(ENTRIES, SOURCE), k1=0)
    with pytest.raises(ValueError, match="k1"):
        CodeIndex(Terminology(ENTRIES, SOURCE), b=1.5)


def test_paths_are_relative_to_the_repository() -> None:
    """The default artifact path is the documented project location."""
    assert Path("data/external/cie10es/cie10es-2026-index.json") == DEFAULT_INDEX_PATH
