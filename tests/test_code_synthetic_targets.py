"""Tests for the SNOMED-to-CIE-10-ES map of the synthetic vocabulary.

The map is declared partial, so the contract is: every one of the 50 SNOMED
concepts the notes can print is either mapped or declared unmapped with a
reason, every target is a well-formed code in the official table, and the
awkward targets carry a caveat. Nothing silently falls out of the fixture.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cdi.code import (
    CAVEATS,
    DEFAULT_INDEX_PATH,
    SYNTHETIC_TARGETS,
    UNMAPPED_SYNTHETIC_CODES,
    SyntheticVocabularyError,
    canonical_code,
    load_artifact,
    target_for,
)
from cdi.render.terms import SPANISH_CONDITION_TERMS


def test_every_corpus_concept_is_mapped_or_declared_unmapped() -> None:
    """A new display term cannot enter the corpus without a coding decision."""
    covered = set(SYNTHETIC_TARGETS) | set(UNMAPPED_SYNTHETIC_CODES)
    assert covered == set(SPANISH_CONDITION_TERMS)
    assert len(covered) == 50


def test_mapped_and_unmapped_sets_are_disjoint() -> None:
    """A concept cannot be both a gold code and an exclusion."""
    assert not set(SYNTHETIC_TARGETS) & set(UNMAPPED_SYNTHETIC_CODES)


def test_most_of_the_vocabulary_is_coded() -> None:
    """The map is useful, not a token gesture: 40+ of 50 concepts have a code."""
    assert len(SYNTHETIC_TARGETS) >= 40
    assert len(UNMAPPED_SYNTHETIC_CODES) <= 10


@pytest.mark.parametrize("snomed", sorted(SYNTHETIC_TARGETS))
def test_targets_are_canonical_cie10es_codes(snomed: str) -> None:
    """A target is a canonical CIE-10-ES code, never an echoed SNOMED code."""
    code = SYNTHETIC_TARGETS[snomed]
    assert canonical_code(code) == code
    assert not code.isdigit()


def test_unmapped_entries_explain_the_gap() -> None:
    """An exclusion is a documented decision, not an empty placeholder."""
    for snomed, reason in UNMAPPED_SYNTHETIC_CODES.items():
        assert snomed.isdigit(), snomed
        assert len(reason) > 40, snomed
        assert reason == reason.strip()


def test_caveats_belong_to_mapped_targets() -> None:
    """A caveat for an excluded or unknown concept would be dead documentation."""
    assert set(CAVEATS) <= set(SYNTHETIC_TARGETS)
    for snomed, caveat in CAVEATS.items():
        assert len(caveat) > 20, snomed


def test_approximate_targets_are_declared() -> None:
    """A shorthand mapping must be visible, not counted as an exact target."""
    assert {"127013003", "225444004", "370143000"} <= set(CAVEATS)


def test_mapped_labels_are_unique() -> None:
    """Two concepts sharing one Spanish label cannot be told apart by a coder."""
    labels = [SPANISH_CONDITION_TERMS[snomed] for snomed in SYNTHETIC_TARGETS]
    assert len(labels) == len(set(labels))


def test_target_for_returns_the_gold_or_none() -> None:
    """Lookup distinguishes mapped, unmapped and unknown concepts."""
    assert target_for("59621000") == "I10"
    assert target_for("314529007") is None
    with pytest.raises(SyntheticVocabularyError, match="not in the synthetic"):
        target_for("999999999")


@pytest.mark.skipif(not DEFAULT_INDEX_PATH.is_file(), reason="coding index not built")
def test_every_target_exists_in_the_official_table() -> None:
    """The map cannot point at a code the official classification lacks."""
    terminology = load_artifact(DEFAULT_INDEX_PATH)
    for snomed, code in SYNTHETIC_TARGETS.items():
        assert code in terminology, f"{snomed} -> {code} is not official"
        assert terminology.description(code)


@pytest.mark.skipif(not DEFAULT_INDEX_PATH.is_file(), reason="coding index not built")
def test_no_target_is_a_category_or_block() -> None:
    """A target is an assignable code; categories are not valid gold labels."""
    terminology = load_artifact(DEFAULT_INDEX_PATH)
    for code in SYNTHETIC_TARGETS.values():
        assert "." in code or len(code) == 3, code
        assert code in terminology


def test_default_artifact_path_is_the_documented_location() -> None:
    """The fixture and the index agree on where the table lives."""
    assert Path("data/external/cie10es/cie10es-2026-index.json") == DEFAULT_INDEX_PATH
