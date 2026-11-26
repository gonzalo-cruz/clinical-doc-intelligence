"""Tests for the curated Spanish condition labels.

The table is declared partial, so the contract is: every entry is a readable
Spanish label, lookup prefers it for Spanish, the source display covers the
long tail, and the bare code is never a candidate.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from cdi.extract import Language
from cdi.ingest import select_episode
from cdi.render.model import RenderError
from cdi.render.terms import SPANISH_CONDITION_TERMS, condition_display

CORPUS = Path("data/synthetic/fhir")


def test_table_covers_the_declared_top_n_band() -> None:
    """The table is curated for the top 30–50 codes, not the whole corpus."""
    assert 30 <= len(SPANISH_CONDITION_TERMS) <= 50


def test_table_keys_are_snomed_codes_and_values_are_labels() -> None:
    """A key is a bare numeric code; a value is prose, not a code."""
    english_qualifier = re.compile(
        r"\b(?:disorder|finding|situation|procedure|person|history of)\b",
        re.IGNORECASE,
    )
    for code, label in SPANISH_CONDITION_TERMS.items():
        assert code.isdigit(), code
        assert label and label == label.strip(), code
        assert not english_qualifier.search(label), label


def test_labels_may_contain_clinical_words_but_not_codes() -> None:
    """Labels stay clinically faithful; the code itself never appears."""
    for label in SPANISH_CONDITION_TERMS.values():
        assert re.search(r"\b\d{6,}\b", label) is None, label


def test_bare_code_as_a_display_is_rejected() -> None:
    """A source that echoes the code in display must not leak it into the note."""
    with pytest.raises(RenderError, match="refusing to print a code"):
        condition_display("999999999", "999999999", Language.ES)
    with pytest.raises(RenderError, match="refusing to print a code"):
        condition_display("999999999", "123456789", Language.EN)
    with pytest.raises(RenderError, match="refusing to print a code"):
        condition_display("999999999", "   ", Language.ES)
    with pytest.raises(RenderError, match="refusing to print a code"):
        condition_display("123456", "123456 (disorder)", Language.ES)
    with pytest.raises(RenderError, match="refusing to print a code"):
        condition_display("123456", "Proceso 123456 (disorder)", Language.EN)


@pytest.mark.skipif(not CORPUS.is_dir(), reason="generated corpus is not present")
def test_table_covers_the_top_50_codes_of_the_seeded_corpus() -> None:
    """The curated table actually covers the corpus's most frequent codes."""
    counts: Counter[str] = Counter()
    for path in sorted(CORPUS.glob("*.json")):
        episode = select_episode(json.loads(path.read_text(encoding="utf-8")))
        for condition in episode.conditions:
            codings = (condition.get("code") or {}).get("coding") or []
            if codings and codings[0].get("code"):
                counts[str(codings[0]["code"])] += 1

    top = {code for code, _ in counts.most_common(50)}
    covered = sum(count for code, count in counts.items() if code in top)
    assert top <= set(SPANISH_CONDITION_TERMS)
    assert covered / sum(counts.values()) >= 0.88


def test_spanish_prefers_the_curated_term_over_the_source_display() -> None:
    """A top-corpus code reads in Spanish even though Synthea is English."""
    assert condition_display(
        "44054006", "Diabetes mellitus type 2 (disorder)", Language.ES
    ) == ("diabetes mellitus tipo 2")


def test_spanish_long_tail_falls_back_to_the_source_display() -> None:
    """An uncurated code keeps the generator's label instead of the code."""
    assert condition_display("123456789", "Rare finding (finding)", Language.ES) == (
        "Rare finding (finding)"
    )


def test_english_prefers_the_source_display() -> None:
    """An English note uses the stated English label, not the Spanish table."""
    assert condition_display(
        "44054006", "Diabetes mellitus type 2 (disorder)", Language.EN
    ) == ("Diabetes mellitus type 2 (disorder)")


def test_english_does_not_fall_back_to_the_spanish_table() -> None:
    """A missing English display raises instead of printing Spanish prose."""
    with pytest.raises(RenderError, match="refusing to print a code"):
        condition_display("44054006", None, Language.EN)
    assert (
        condition_display("44054006", None, Language.ES) == "diabetes mellitus tipo 2"
    )


def test_missing_label_raises_instead_of_printing_the_code() -> None:
    """No label means no line, not a bare numeric code."""
    with pytest.raises(RenderError, match="refusing to print a code"):
        condition_display("999999999", None, Language.ES)
