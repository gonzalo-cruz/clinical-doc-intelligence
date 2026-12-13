"""Tests for CodiEsp out-of-distribution coding.

The real corpus and the official table are external downloads, so the protocol
is exercised on a hand-built table and tiny corpora: lexical evidencing with
source spans, the IDF floor, the annotated -> covered -> evidenced waterfall,
top-1/top-5 and hierarchy credit, the synthetic control, and the report. A
local-only test runs the real dev split when the archive has been downloaded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from cdi.code import (
    DEFAULT_INDEX_PATH,
    CodeEntry,
    CodeIndex,
    TableSource,
    Terminology,
    load_artifact,
)
from cdi.eval.codesp_coding import (
    CodingScores,
    RealCodingResult,
    evaluate_codesp_coding,
    evaluate_synthetic_coding,
    find_mention,
    label_tokens,
    longest_overlap,
    note_tokens,
    render_codesp_report,
    write_codesp_report,
)
from cdi.eval.codiesp import (
    DEFAULT_ARCHIVE,
    DEFAULT_CHECKSUM_FILE,
    CodiEspArchive,
    CodiEspCase,
    CodiEspCorpus,
    CodiEspError,
    CodiEspSplit,
)
from cdi.eval.predictions import Variant
from cdi.extract import Language, Presence, ResourceType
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
    CodeEntry("I50.9", "Insuficiencia cardíaca, no especificada"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2, sin complicaciones"),
    CodeEntry("N18.9", "Enfermedad renal crónica, no especificada"),
    CodeEntry("J44.9", "Enfermedad pulmonar obstructiva crónica, no especificada"),
]

GENERIC_ENTRIES = [
    CodeEntry("A00", "Enfermedad de prueba"),
    CodeEntry("A01", "Enfermedad de prueba dos"),
    CodeEntry("A02", "Enfermedad de prueba tres"),
    CodeEntry("A03", "Enfermedad de prueba cuatro"),
    CodeEntry("A04", "Enfermedad de prueba cinco"),
]

ARCHIVE: Final = CodiEspArchive(
    path=Path("codiesp.zip"),
    sha256="0" * 64,
    md5="0" * 32,
    doi="10.5281/zenodo.3837305",
    license="CC-BY-4.0",
    citation="CodiEsp fixture",
)


def _index(entries: list[CodeEntry] = ENTRIES) -> CodeIndex:
    """Return an index over a fixture table."""
    return CodeIndex(Terminology(entries, SOURCE))


def _corpus(
    *cases: tuple[str, str, tuple[str, ...]],
    split: CodiEspSplit = CodiEspSplit.DEV,
) -> CodiEspCorpus:
    """Return a corpus from ``(article_id, text, codes)`` triples."""
    return CodiEspCorpus(
        cases=tuple(
            CodiEspCase(
                article_id=article_id,
                split=split,
                text=text,
                codes=codes,
            )
            for article_id, text, codes in cases
        ),
        archive=ARCHIVE,
    )


def test_note_tokens_expand_abbreviations_with_source_spans() -> None:
    """An abbreviation expands but its span stays the original token."""
    text = "Mujer con HTA y dislipemia."
    tokens = note_tokens(text)
    expanded = [token for token, _, _ in tokens if token == "hipertension"]
    assert expanded == ["hipertension"]
    token, start, end = next(item for item in tokens if item[0] == "hipertension")
    assert text[start:end] == "HTA"


def test_note_tokens_keep_accented_source_spans() -> None:
    """Folding does not move the offsets of accented Spanish text."""
    text = "Fibrosis quística y hipertensión."
    token, start, end = next(
        item for item in note_tokens(text) if item[0] == "quistica"
    )
    assert text[start:end] == "quística"


def test_label_tokens_drop_the_negated_tail() -> None:
    """The description's ``sin`` tail is not evidence for the code."""
    tokens = label_tokens("Enfermedad cardíaca hipertensiva sin insuficiencia cardíaca")
    assert "insuficiencia" not in tokens
    assert tokens[0] == "enfermedad"


def test_longest_overlap_prefers_the_longest_earliest_run() -> None:
    """The run is the longest shared sequence, ties broken by text order."""
    note = ["a", "b", "c", "d"]
    assert longest_overlap(note, ["b", "c"]) == (1, 3, 2)
    assert longest_overlap(note, ["c", "d", "a"]) == (2, 4, 2)
    assert longest_overlap(note, ["z"]) == (0, 0, 0)


def test_find_mention_returns_the_note_text() -> None:
    """The mention is a slice of the note, not the official description."""
    index = _index()
    text = "Antecedentes de hipertensión arterial en tratamiento."
    found = find_mention(index, text, note_tokens(text), "I10", idf_floor=0.0)
    assert found is not None
    assert found.mention == "hipertensión"
    assert found.tokens == 1


def test_find_mention_rejects_a_negated_description() -> None:
    """A note that mentions the excluded condition does not evidence the code."""
    index = _index()
    text = "Ingresa por insuficiencia cardíaca."
    assert find_mention(index, text, note_tokens(text), "I11.9") is None


def test_idf_floor_rejects_a_generic_token() -> None:
    """A token present in every description cannot localise a code."""
    index = _index(GENERIC_ENTRIES)
    text = "Enfermedad sin filiar."
    assert find_mention(index, text, note_tokens(text), "A00", idf_floor=0.5) is None
    assert (
        find_mention(index, text, note_tokens(text), "A00", idf_floor=0.0) is not None
    )


def test_evaluation_reports_the_waterfall() -> None:
    """Annotated, covered and evidenced are separate denominators."""
    index = _index()
    corpus = _corpus(
        ("A-1", "Hipertensión esencial conocida.", ("I10", "Z99")),
        ("A-2", "Sin datos.", ("I50.9",)),
    )
    result = evaluate_codesp_coding(index, corpus, "dev", idf_floor=0.0)
    assert result.documents == 2
    assert result.annotated == 3
    assert result.covered == 2
    assert result.evidenced == 1
    assert result.distinct_annotated == 3
    assert result.distinct_evidenced == 1
    assert result.covered_share == pytest.approx(2 / 3)
    assert result.evidenced_share == 0.5
    assert result.end_to_end == pytest.approx(1 / 3)


def test_retrieval_and_rerank_scores_are_counted_separately() -> None:
    """Top-1, top-5 and hierarchy credit come from the same candidate list."""
    index = _index()
    corpus = _corpus(
        ("A-1", "Hipertensión esencial.", ("I10",)),
        ("A-2", "Insuficiencia cardíaca.", ("I50.9",)),
    )
    result = evaluate_codesp_coding(index, corpus, "dev", idf_floor=0.0)
    assert result.retrieval.instances == 2
    assert result.retrieval.top1 == 2
    assert result.retrieval.top5 == 2
    assert result.retrieval.credit == 1.0
    assert result.rerank.top1 == 2
    assert result.rerank.top5 == 2
    assert result.rerank.credit == 1.0


def test_hierarchy_credit_counts_a_parent_answer() -> None:
    """A parent answer earns half credit and still fails exact top-1."""
    index = _index(
        [
            CodeEntry("N18", "Enfermedad renal crónica"),
            CodeEntry("N18.9", "Enfermedad renal crónica terminal"),
        ]
    )
    corpus = _corpus(("A-1", "Enfermedad renal crónica avanzada.", ("N18.9",)))
    result = evaluate_codesp_coding(index, corpus, "dev", idf_floor=0.0)
    assert result.evidenced == 1
    assert result.retrieval.top1 == 0
    assert result.retrieval.top5 == 1
    assert result.retrieval.credit == pytest.approx(0.5)
    assert result.rerank.credit == pytest.approx(0.5)


def test_empty_fixture_reports_zero_without_dividing() -> None:
    """A split with no covered codes renders cleanly."""
    index = _index()
    corpus = _corpus(("A-1", "Sin diagnóstico codificable.", ("Z99",)))
    result = evaluate_codesp_coding(index, corpus, "dev", idf_floor=0.0)
    assert result.annotated == 1
    assert result.covered == 0
    assert result.evidenced == 0
    assert result.retrieval.top1_share == 0.0
    assert result.rerank.credit == 0.0
    assert result.end_to_end == 0.0
    assert "CodiEsp dev" in render_codesp_report([result])


def test_unknown_split_is_an_error() -> None:
    """The loader's split validation is not bypassed by the evaluator."""
    index = _index()
    corpus = _corpus(("A-1", "Hipertensión esencial.", ("I10",)))
    with pytest.raises(CodiEspError):
        evaluate_codesp_coding(index, corpus, "background")


def test_pool_and_floor_are_validated() -> None:
    """A pool that cannot answer top-5, or a negative floor, is refused."""
    index = _index()
    corpus = _corpus(("A-1", "Hipertensión esencial.", ("I10",)))
    with pytest.raises(ValueError):
        evaluate_codesp_coding(index, corpus, "dev", pool_size=4)
    with pytest.raises(ValueError):
        evaluate_codesp_coding(index, corpus, "dev", idf_floor=-1.0)


@dataclass(frozen=True)
class _FakeSplit:
    """The slice of :class:`SplitGroundTruth` the synthetic control reads."""

    documents: dict[str, GroundTruthDocument]
    texts: dict[str, dict[Variant, str]]
    languages: dict[str, Language]

    def language_of(self, document_id: str) -> Language:
        """Return the document's language."""
        return self.languages[document_id]


def _condition(code: str) -> GroundTruthField:
    """Return a present Condition.code row."""
    return GroundTruthField(
        resource_type=ResourceType.CONDITION,
        field_path="code",
        occurrence_index=0,
        presence=Presence.PRESENT,
        value=code,
    )


def _synthetic_split() -> _FakeSplit:
    """Return one ES document and one EN twin with the same concept."""
    document = GroundTruthDocument(
        document_id="syn-es-1",
        fields=[_condition("59621000")],
    )
    english = GroundTruthDocument(
        document_id="syn-en-1",
        fields=[_condition("59621000")],
    )
    text = "Antecedentes de hipertensión arterial esencial."
    return _FakeSplit(
        documents={"syn-es-1": document, "syn-en-1": english},
        texts={
            "syn-es-1": {Variant.CLEAN: text},
            "syn-en-1": {Variant.CLEAN: text},
        },
        languages={"syn-es-1": Language.ES, "syn-en-1": Language.EN},
    )


def test_synthetic_control_reads_spanish_notes_only() -> None:
    """The control runs the same procedure and skips English documents."""
    index = _index()
    result = evaluate_synthetic_coding(index, _synthetic_split(), idf_floor=0.0)
    assert result.documents == 1
    assert result.annotated == 1
    assert result.covered == 1
    assert result.evidenced == 1
    assert result.retrieval.top1 == 1


def test_synthetic_control_skips_unmapped_concepts() -> None:
    """A care-management concept is not a diagnosis and stays out (D46)."""
    index = _index()
    split = _synthetic_split()
    document = GroundTruthDocument(
        document_id="syn-es-2",
        fields=[_condition("314529007")],
    )
    split.documents["syn-es-2"] = document
    split.texts["syn-es-2"] = split.texts["syn-es-1"]
    split.languages["syn-es-2"] = Language.ES
    result = evaluate_synthetic_coding(index, split, idf_floor=0.0)
    assert result.documents == 2
    assert result.annotated == 1


def _result(label: str, top1: int, top5: int, credit: float) -> RealCodingResult:
    """Return a compact result for the renderer tests."""
    scores = CodingScores(instances=10, top1=top1, top5=top5, credit=credit)
    return RealCodingResult(
        label=label,
        documents=5,
        annotated=20,
        covered=15,
        evidenced=10,
        multi_token=3,
        distinct_annotated=8,
        distinct_evidenced=6,
        pool_size=20,
        retrieval=scores,
        rerank=scores,
    )


def test_report_states_the_delta_when_two_results_are_given() -> None:
    """The renderer prints both blocks and the synthetic-to-real delta."""
    text = render_codesp_report(
        [_result("CodiEsp dev", 5, 8, 0.5), _result("synthetic dev", 6, 7, 0.6)]
    )
    assert "CodiEsp dev" in text
    assert "synthetic dev" in text
    assert "synthetic -> real delta" in text
    assert "rerank top-1: 60.0% -> 50.0% (-10.0 pts)" in text
    assert "hierarchy credit: 0.600 -> 0.500 (-0.100)" in text


def test_json_report_round_trips(tmp_path: Path) -> None:
    """The JSON artifact carries the settings and both results."""
    path = write_codesp_report(
        [_result("CodiEsp dev", 5, 8, 0.5)],
        tmp_path / "report.json",
        split="dev",
        pool_size=20,
        idf_floor=3.0,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["codiesp_split"] == "dev"
    assert payload["pool_size"] == 20
    assert payload["idf_floor"] == 3.0
    assert payload["results"][0]["label"] == "CodiEsp dev"
    assert payload["results"][0]["retrieval"]["top1"] == 5


@pytest.mark.skipif(
    not DEFAULT_ARCHIVE.is_file() or not DEFAULT_INDEX_PATH.is_file(),
    reason="CodiEsp archive or CIE-10-ES index not downloaded",
)
def test_real_dev_split_is_measurable() -> None:
    """The downloaded corpus produces a bounded measurement on dev."""
    from cdi.eval.codiesp import load_codiesp_corpus

    index = CodeIndex(load_artifact(DEFAULT_INDEX_PATH))
    corpus = load_codiesp_corpus(
        DEFAULT_ARCHIVE, DEFAULT_CHECKSUM_FILE, splits=("dev",)
    )
    result = evaluate_codesp_coding(index, corpus, "dev")
    assert result.documents == 250
    assert 0.85 <= result.covered_share <= 1.0
    assert 0.5 <= result.evidenced_share <= 1.0
    assert 0.3 <= result.retrieval.top1_share <= 0.7
    assert result.retrieval.top5 >= result.retrieval.top1
    assert result.end_to_end > 0.0
