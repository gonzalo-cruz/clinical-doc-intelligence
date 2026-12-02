"""Tests for the lexical reranker over retrieved CIE-10-ES candidates.

The reranker is tested on fixed candidate lists with equal BM25 scores, so a
passing assertion proves the rerank signal and not the retrieval order. A
local-only test measures the gain on the real coding fixture.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cdi.code import (
    DEFAULT_INDEX_PATH,
    Candidate,
    CodeEntry,
    CodeIndex,
    CodeReranker,
    TableSource,
    Terminology,
    load_artifact,
    tokenize,
)
from cdi.code.rerank import _negated_tokens
from cdi.code.retrieval import DEFAULT_TOP_K
from cdi.code.synthetic_targets import target_for
from cdi.eval.coding import build_coding_cases, evaluate_coding
from cdi.eval.harness import load_split_ground_truth
from cdi.render.terms import SPANISH_CONDITION_TERMS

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
    CodeEntry("G89.4", "Síndrome de dolor crónico"),
    CodeEntry("G43.909", "Migraña, no especificada, no intratable, sin estatus"),
    CodeEntry("G43.919", "Migraña, no especificada, intratable, sin estatus"),
    CodeEntry("G43.009", "Migraña sin aura, no intratable, sin estatus"),
    CodeEntry("J45.909", "Asma no especificada, sin complicaciones"),
    CodeEntry("J82.83", "Asma eosinofílica"),
    CodeEntry("N18.1", "Enfermedad renal crónica, estadio 1"),
    CodeEntry("N18.2", "Enfermedad renal crónica, estadio 2 (leve)"),
    CodeEntry("I10", "Hipertensión esencial (primaria)"),
    CodeEntry("E11.21", "Diabetes mellitus tipo 2 con nefropatía diabética"),
    CodeEntry("E10.21", "Diabetes mellitus tipo 1 con nefropatía diabética"),
    # Common "otro/otra" labels so the fixture's IDF reflects that a generic
    # word adds less than a specific one ("postoracotomía").
    CodeEntry("F41.8", "Otro trastorno de ansiedad especificado"),
    CodeEntry("F51.8", "Otro trastorno del sueño no debido a una sustancia"),
    CodeEntry("Z60.8", "Otros problemas relacionados con el entorno social"),
    CodeEntry("E13.9", "Otra diabetes mellitus especificada sin complicaciones"),
]


def _reranker() -> CodeReranker:
    """Return a reranker over the fixture table."""
    return CodeReranker(CodeIndex(Terminology(ENTRIES, SOURCE)))


def _candidates(*codes: str, score: float = 1.0) -> list[Candidate]:
    """Return candidates from the fixture table with an equal retrieval score."""
    terminology = Terminology(ENTRIES, SOURCE)
    return [
        Candidate(
            code=code, description=terminology.require(code).description, score=score
        )
        for code in codes
    ]


def test_specificity_penalty_prefers_the_generic_pain_code() -> None:
    """A post-thoracotomy code adds a qualifier the mention never stated."""
    candidates = _candidates("G89.22", "G89.29", "G89.4")
    reranked = _reranker().rerank("dolor crónico", candidates)
    assert reranked[0].code == "G89.29"


def test_bare_mention_prefers_the_unspecified_form() -> None:
    """``migraña`` with no aura stated must not pick a named subtype."""
    candidates = _candidates("G43.009", "G43.909")
    reranked = _reranker().rerank("migraña", candidates)
    assert reranked[0].code == "G43.909"


def test_negated_qualifier_does_not_count_as_specificity() -> None:
    """``no intratable`` is an absent qualifier, so the generic code wins."""
    candidates = _candidates("G43.919", "G43.909")
    reranked = _reranker().rerank("migraña", candidates)
    assert reranked[0].code == "G43.909"


def test_parenthetical_gloss_is_not_a_qualifier() -> None:
    """``(leve)`` explains a code; it is not detail the mention forgot."""
    candidate = _candidates("N18.2")[0]
    assert (
        _reranker().extra_qualifiers("enfermedad renal crónica estadio 2", candidate)
        == 0
    )


def test_parenthetical_gloss_does_not_change_the_score() -> None:
    """Stripping the gloss must apply to the denominator too, not only the extras."""
    reranker = _reranker()
    query = set(tokenize("enfermedad renal crónica estadio 2"))
    plain = "Enfermedad renal crónica, estadio 2"
    glossed = "Enfermedad renal crónica, estadio 2 (leve)"
    assert reranker.unmatched_share(query, glossed) == pytest.approx(
        reranker.unmatched_share(query, plain)
    )


def test_stated_qualifiers_are_not_penalised() -> None:
    """A qualifier the mention states is not an addition."""
    candidate = _candidates("G43.919")[0]
    assert _reranker().extra_qualifiers("migraña intratable", candidate) == 0


def test_negation_word_is_not_an_added_token() -> None:
    """The bare ``no`` in ``no intratable`` is syntax, not missing content."""
    reranker = _reranker()
    description = "Migraña, no especificada, no intratable, sin estatus"
    assert reranker.unmatched_share({"migrana"}, description) == 0.0


def test_multi_word_negation_is_not_an_added_token() -> None:
    """``sin otra especificación`` negates the phrase, not just its first word."""
    reranker = _reranker()
    assert (
        reranker.unmatched_share({"migrana"}, "Migraña sin otra especificación") == 0.0
    )


def test_negation_scope_covers_continuation_words() -> None:
    """``no debido a una`` is one phrase; a one-token rule would miss ``a una``."""
    raw = ["trastorno", "no", "debido", "a", "una", "sustancia"]
    assert _negated_tokens(raw) == {"debido", "a", "una"}


def test_negation_scope_stops_at_content_words() -> None:
    """A negated phrase must not hide the anatomy that follows it."""
    raw = ["fractura", "sin", "desplazamiento", "de", "apofisis", "posterior"]
    assert _negated_tokens(raw) == {"desplazamiento", "de"}


def test_generic_form_requires_a_bare_mention() -> None:
    """A multi-token mention states qualifiers, so the generic bonus is off."""
    reranker = _reranker()
    candidate = _candidates("J45.909")[0]
    assert reranker.generic_form({"asma"}, candidate) == 1.0
    assert reranker.generic_form({"asma", "bronquial"}, candidate) == 0.0


def test_rerank_keeps_every_candidate() -> None:
    """Reranking reorders; it never adds or drops a code."""
    candidates = _candidates("G89.22", "G89.29", "G89.4")
    reranked = _reranker().rerank("dolor crónico", candidates)
    assert {candidate.code for candidate in reranked} == {c.code for c in candidates}
    assert len(reranked) == len(candidates)


def test_empty_candidates_stay_empty() -> None:
    """Nothing retrieved is nothing to rerank."""
    assert _reranker().rerank("asma", []) == []


def test_single_candidate_is_returned_unchanged() -> None:
    """One candidate needs no rescoring and keeps its original score."""
    candidates = _candidates("J45.909")
    assert _reranker().rerank("asma", candidates) == candidates


def test_ties_break_by_code() -> None:
    """Equal rerank scores order deterministically, not by input order."""
    first = _reranker().rerank("dolor crónico", _candidates("G89.22", "G89.29"))
    second = _reranker().rerank("dolor crónico", _candidates("G89.29", "G89.22"))
    assert [candidate.code for candidate in first] == [
        candidate.code for candidate in second
    ]


def test_unknown_mention_does_not_crash() -> None:
    """A mention with no known token still reorders the given candidates."""
    reranked = _reranker().rerank("zzzz", _candidates("I10", "J45.909"))
    assert len(reranked) == 2


def test_negative_weights_are_rejected() -> None:
    """A negative penalty would reward missing detail."""
    with pytest.raises(ValueError, match="non-negative"):
        CodeReranker(CodeIndex(Terminology(ENTRIES, SOURCE)), qualifier_penalty=-1)
    with pytest.raises(ValueError, match="non-negative"):
        CodeReranker(CodeIndex(Terminology(ENTRIES, SOURCE)), generic_bonus=-1)


def test_idf_is_zero_for_an_unknown_token() -> None:
    """An unindexed token has no weight, never a guessed default."""
    index = CodeIndex(Terminology(ENTRIES, SOURCE))
    assert index.idf("noexiste") == 0.0
    assert index.idf("postoracotomia") > 0
    assert index.idf("otro") < index.idf("postoracotomia")


@pytest.mark.skipif(
    not DEFAULT_INDEX_PATH.is_file() or not Path("data/splits/dev").is_dir(),
    reason="coding index or dev split not built",
)
def test_reranker_improves_top_one_on_the_coding_fixture() -> None:
    """The acceptance criterion: reranked top-1 beats retrieval top-1.

    Measured on the dev split, never golden. Recall is the ceiling, so the
    reranked top-1 can never exceed the number of golds retrieval found.
    """
    index = CodeIndex(load_artifact(DEFAULT_INDEX_PATH))
    split = load_split_ground_truth(Path("data/splits/dev"))
    fixture = build_coding_cases(split.documents)
    result = evaluate_coding(index, fixture)
    assert 40 <= result.cases <= len(SPANISH_CONDITION_TERMS) - 5
    assert result.retrieved_in_pool >= result.rerank_top1
    assert result.rerank_top1 > result.retrieval_top1
    assert result.top1_gain >= 1
    assert not any(miss.retrieved == miss.gold for miss in result.misses)


@pytest.mark.skipif(
    not DEFAULT_INDEX_PATH.is_file() or not Path("data/splits/dev").is_dir(),
    reason="coding index or dev split not built",
)
def test_fixture_gold_codes_are_retrievable_for_half_the_vocabulary() -> None:
    """The pool must cover more than half the mapped mentions to be useful."""
    index = CodeIndex(load_artifact(DEFAULT_INDEX_PATH))
    split = load_split_ground_truth(Path("data/splits/dev"))
    fixture = build_coding_cases(split.documents)
    result = evaluate_coding(index, fixture, pool_size=DEFAULT_TOP_K * 4)
    assert result.recall >= 0.5


def test_fixture_mentions_and_targets_are_consistent() -> None:
    """Every case is a real display mention with the mapped official gold."""
    assert target_for("59621000") == "I10"
    assert SPANISH_CONDITION_TERMS["59621000"] == "hipertensión arterial esencial"
