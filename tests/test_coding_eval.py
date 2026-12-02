"""Tests for the synthetic coding fixture and the retrieval-vs-rerank split.

The fixture is built from hand-made ground-truth rows, so the coverage rules
are exercised without a corpus: mapped, unmapped, outside the Spanish
vocabulary, deduplicated mentions and the caveat exclusion. The local-only test
runs the real dev fixture against the built index.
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
    load_artifact,
)
from cdi.eval.coding import (
    build_coding_cases,
    evaluate_coding,
    hierarchy_credit,
    render_coding_report,
)
from cdi.eval.harness import load_split_ground_truth
from cdi.extract.criticality import ResourceType
from cdi.extract.fields import Presence
from cdi.ingest.flatten import GroundTruthDocument, GroundTruthField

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
    CodeEntry("E11.21", "Diabetes mellitus tipo 2 con nefropatía diabética"),
    CodeEntry("E10.21", "Diabetes mellitus tipo 1 con nefropatía diabética"),
]


def _code_field(code: str, index: int = 0) -> GroundTruthField:
    """Return a present Condition.code row."""
    return GroundTruthField(
        resource_type=ResourceType.CONDITION,
        field_path="code",
        occurrence_index=index,
        presence=Presence.PRESENT,
        value=code,
    )


def _document(document_id: str, *codes: str) -> GroundTruthDocument:
    """Return one record with a condition per code."""
    return GroundTruthDocument(
        document_id=document_id,
        fields=[_code_field(code, index) for index, code in enumerate(codes)],
    )


def test_mapped_rows_become_cases() -> None:
    """A mapped concept yields its Spanish mention and official gold code."""
    fixture = build_coding_cases({"doc": _document("doc", "59621000")})
    assert [case.mention for case in fixture.cases] == [
        "hipertensión arterial esencial"
    ]
    assert fixture.cases[0].gold == "I10"
    assert fixture.cases[0].occurrences == 1
    assert fixture.coverage.mapped_rows == 1


def test_unmapped_concepts_are_counted_not_scored() -> None:
    """Medication review is a situation, so it is declared, not coded."""
    fixture = build_coding_cases({"doc": _document("doc", "314529007")})
    assert fixture.cases == ()
    assert fixture.coverage.unmapped_rows == 1
    assert fixture.coverage.mapped_rows == 0


def test_rows_outside_the_spanish_vocabulary_are_reported() -> None:
    """The English fallback label is outside the Spanish coding fixture."""
    fixture = build_coding_cases({"doc": _document("doc", "999999999")})
    assert fixture.cases == ()
    assert fixture.coverage.outside_vocabulary_rows == 1
    assert fixture.coverage.in_vocabulary_rows == 0


def test_duplicate_mentions_collapse_with_an_occurrence_count() -> None:
    """A frequent label is one case, so it cannot dominate the accuracy."""
    documents = {
        "one": _document("one", "59621000"),
        "two": _document("two", "59621000", "59621000"),
    }
    fixture = build_coding_cases(documents)
    assert len(fixture.cases) == 1
    assert fixture.cases[0].occurrences == 3
    assert fixture.coverage.mapped_rows == 3


def test_two_concepts_sharing_a_label_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fixture is keyed by mention, so an ambiguous label must be loud."""
    monkeypatch.setattr(
        "cdi.eval.coding.SPANISH_CONDITION_TERMS",
        {"59621000": "misma etiqueta", "414545008": "misma etiqueta"},
    )
    with pytest.raises(ValueError, match="shared by SNOMED"):
        build_coding_cases({"doc": _document("doc", "59621000", "414545008")})


def test_type_one_nephropathy_record_is_excluded() -> None:
    """The map assumes type 2, so a type-1 record contradicts the default."""
    fixture = build_coding_cases({"doc": _document("doc", "127013003", "46635009")})
    assert fixture.cases == ()
    assert fixture.coverage.excluded_rows == 1


def test_type_two_nephropathy_record_is_coded_with_a_caveat() -> None:
    """Without type 1 in the record the declared default applies."""
    fixture = build_coding_cases({"doc": _document("doc", "127013003", "44054006")})
    nephropathy = next(case for case in fixture.cases if case.gold == "E11.21")
    assert nephropathy.mention == "nefropatía diabética"
    assert nephropathy.approximate is True


def test_coverage_shares_are_derived_from_the_counts() -> None:
    """The report's percentages come from the rows, never from a constant."""
    documents = {"doc": _document("doc", "59621000", "314529007", "999999999")}
    coverage = build_coding_cases(documents).coverage
    assert coverage.condition_rows == 3
    assert coverage.in_vocabulary_rows == 2
    assert coverage.vocabulary_share == pytest.approx(2 / 3)
    assert coverage.mapped_rows == 1
    assert coverage.mapped_share == pytest.approx(1 / 2)


def test_exact_and_approximate_subsets_sum_to_the_totals() -> None:
    """The report never hides approximate targets inside the headline."""
    index = CodeIndex(Terminology(ENTRIES, SOURCE))
    fixture = build_coding_cases(
        {
            "one": _document("one", "59621000"),
            "two": _document("two", "127013003"),
        }
    )
    result = evaluate_coding(index, fixture)
    assert result.exact.cases + result.approximate.cases == result.cases
    assert (
        result.exact.retrieval_top1 + result.approximate.retrieval_top1
        == result.retrieval_top1
    )
    assert (
        result.exact.rerank_top1 + result.approximate.rerank_top1 == result.rerank_top1
    )
    assert result.approximate.cases == 1


def test_hierarchy_credit_is_exact_parent_or_nothing() -> None:
    """Only a true ancestor earns half credit; a sibling is a different code."""
    assert hierarchy_credit("E11.21", "E11.21") == 1.0
    assert hierarchy_credit("E11.21", "E11.2") == 0.5
    assert hierarchy_credit("E11.2", "E11.21") == 0.5
    assert hierarchy_credit("E11.21", "E11.29") == 0.0
    assert hierarchy_credit("E11.21", None) == 0.0


def test_eval_measures_retrieval_and_rerank_on_the_same_cases() -> None:
    """A correct mention with the wrong top-1 is a ranking miss, not a recall miss."""
    index = CodeIndex(Terminology(ENTRIES, SOURCE))
    fixture = build_coding_cases({"one": _document("one", "59621000")})
    result = evaluate_coding(index, fixture)
    assert result.cases == 1
    assert result.retrieved_in_pool == 1
    assert result.retrieval_top1 == 1
    assert result.rerank_top1 == 1
    assert result.top1_gain == 0
    assert result.misses == ()


def test_empty_fixture_reports_zero_without_dividing() -> None:
    """No mapped rows is a coverage result, not a crash."""
    result = evaluate_coding(
        CodeIndex(Terminology(ENTRIES, SOURCE)),
        build_coding_cases({}),
    )
    assert result.cases == 0
    assert result.recall == 0.0
    assert result.retrieval_accuracy == 0.0
    assert result.rerank_accuracy == 0.0


def test_pool_size_must_be_positive() -> None:
    """A zero pool retrieves nothing and would make recall meaningless."""
    with pytest.raises(ValueError, match="positive"):
        evaluate_coding(
            CodeIndex(Terminology(ENTRIES, SOURCE)),
            build_coding_cases({}),
            pool_size=0,
        )


@pytest.mark.skipif(
    not DEFAULT_INDEX_PATH.is_file() or not Path("data/splits/dev").is_dir(),
    reason="coding index or dev split not built",
)
def test_dev_fixture_reports_coverage_and_a_positive_gain() -> None:
    """The report states coverage and a separate retrieval/rerank measurement."""
    index = CodeIndex(load_artifact(DEFAULT_INDEX_PATH))
    split = load_split_ground_truth(Path("data/splits/dev"))
    result = evaluate_coding(index, build_coding_cases(split.documents))
    report = render_coding_report(result)
    assert result.coverage.mapped_share > 0.5
    assert "recall@20" in report
    assert "top-1 gain" in report
    assert result.rerank_top1 > result.retrieval_top1
