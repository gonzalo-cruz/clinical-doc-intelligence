"""Tests for the hybrid CodiEsp coding ablation and paired bootstrap."""

from __future__ import annotations

from pathlib import Path

import pytest

from cdi.code import (
    CodeEntry,
    CodeIndex,
    Crosswalk,
    TableSource,
    Terminology,
)
from cdi.code.crosswalk import CrosswalkSource
from cdi.eval.codiesp import CodiEspArchive, CodiEspCase, CodiEspSplit
from cdi.eval.codiesp_llm import evaluate_codiesp_end_to_end_coding
from cdi.eval.hybrid_coding import (
    run_hybrid_coding_ablation,
    write_hybrid_coding_report,
)
from cdi.extract import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
)

SOURCE = TableSource(
    name="test table",
    edition="test",
    url="https://example.test/table.xlsx",
    sha256="0" * 64,
    sheet="test",
    license="test fixture",
)

CROSSWALK_SOURCE = CrosswalkSource(
    name="test conversion",
    edition="test",
    url="https://example.test/conversion.xlsx",
    sha256="1" * 64,
    license="test fixture",
)

ARCHIVE = CodiEspArchive(
    path=Path("codiesp.zip"),
    sha256="0" * 64,
    md5="0" * 32,
    doi="10.5281/zenodo.3837305",
    license="CC-BY-4.0",
    citation="CodiEsp fixture",
)

ENTRIES = [
    CodeEntry("I10", "Hipertensión esencial (primaria)"),
    CodeEntry("R51.0", "Cefalea"),
    CodeEntry("R51.9", "Cefalea, no especificada"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2"),
    CodeEntry("J45.909", "Asma no especificada"),
    CodeEntry("N18.9", "Enfermedad renal crónica, no especificada"),
]


def _index() -> CodeIndex:
    return CodeIndex(Terminology(ENTRIES, SOURCE))


def _crosswalk(index: CodeIndex) -> Crosswalk:
    return Crosswalk(
        {"R51": ["R51.0", "R51.9"]},
        CROSSWALK_SOURCE,
        index.terminology.codes,
    )


def _field(
    doc_text: str,
    mention: str,
    index: int,
    *,
    presence: Presence = Presence.PRESENT,
) -> ExtractedField:
    start = doc_text.index(mention)
    span = EvidenceSpan(text=mention, start=start, end=start + len(mention))
    return ExtractedField(
        resource_type=ResourceType.CONDITION,
        field_path="code",
        occurrence_index=index,
        presence=presence,
        value=mention,
        evidence=span,
    )


def _case(article_id: str, text: str, codes: tuple[str, ...]) -> CodiEspCase:
    return CodiEspCase(
        article_id=article_id,
        split=CodiEspSplit.DEV,
        text=text,
        codes=codes,
    )


def _extraction(document_id: str, text: str, mentions: list[str]) -> DocumentExtraction:
    return DocumentExtraction(
        document_id=document_id,
        language=Language.ES,
        fields=[
            _field(text, mention, occurrence)
            for occurrence, mention in enumerate(mentions)
        ],
    )


def test_crosswalk_scoring_recovers_a_retired_gold_and_keeps_exact_pure() -> None:
    """Crosswalk equivalence matches an active successor only in exact mode."""
    index = _index()
    cases = [
        _case("doc-1", "Paciente con cefalea intensa.", ("R51",)),
        _case("doc-2", "Paciente con cefalea y enfermedad renal.", ("R51", "N18.9")),
    ]
    extractions = {
        "doc-1": _extraction("doc-1", cases[0].text, ["cefalea intensa"]),
        "doc-2": _extraction("doc-2", cases[1].text, ["cefalea", "enfermedad renal"]),
    }
    baseline, _ = evaluate_codiesp_end_to_end_coding(cases, extractions, index)
    improved, _ = evaluate_codiesp_end_to_end_coding(
        cases,
        extractions,
        index,
        crosswalk=_crosswalk(index),
    )
    base_exact = next(
        row
        for row in baseline.metrics
        if row.gold_scope == "all" and row.match_mode == "exact"
    )
    improved_exact = next(
        row
        for row in improved.metrics
        if row.gold_scope == "all" and row.match_mode == "exact"
    )
    assert base_exact.micro_f1 < 1.0
    assert improved_exact.micro_f1 > base_exact.micro_f1
    assert improved_exact.micro_recall == pytest.approx(1.0)
    # Exact mode must not grant 0.5 ancestor credit for N18 vs N18.9.
    assert improved_exact.total_matched_credit == pytest.approx(3.0)


def test_ablation_reports_stages_and_paired_bootstrap(tmp_path: Path) -> None:
    """The four-stage ablation runs offline and writes JSON/Markdown."""
    index = _index()
    cases = [
        _case("doc-1", "Hipertensión y cefalea intensa.", ("I10", "R51")),
        _case("doc-2", "Diabetes mellitus tipo 2.", ("E11.9",)),
        _case("doc-3", "Asma no especificada.", ("J45.909",)),
    ]
    extractions = {
        "doc-1": _extraction(
            "doc-1", cases[0].text, ["Hipertensión", "cefalea intensa"]
        ),
        "doc-2": _extraction("doc-2", cases[1].text, ["Diabetes mellitus tipo 2"]),
        "doc-3": _extraction("doc-3", cases[2].text, ["Asma"]),
    }
    report = run_hybrid_coding_ablation(
        cases,
        extractions,
        index,
        split="dev",
        hybrid_retriever=index,
        crosswalk=_crosswalk(index),
        resamples=50,
    )
    assert [stage.name for stage in report.stages] == [
        "baseline",
        "baseline_crosswalk",
        "hybrid_retrieval",
        "hybrid_retrieval_crosswalk",
        "full",
    ]
    # No dense/contextual override: the last stage falls back to lexical.
    assert report.stages[-1].reranker == "lexical"
    assert report.crosswalk.retired_instances == 1
    assert report.crosswalk.resolved_retired_instances == 1
    assert report.crosswalk.vintage_gap_recovered_share == pytest.approx(1.0)
    assert report.candidate_recall.mentions == 4
    assert report.candidate_recall.union_recall_at_20 >= (
        report.candidate_recall.mention_recall_at_20
    )
    assert report.llm_rerank is None
    assert len(report.paired_bootstrap) == 4 * 4
    for row in report.paired_bootstrap:
        assert row.stage_micro_f1 >= 0.0
        assert row.delta_micro_f1 == pytest.approx(
            row.stage_micro_f1 - row.baseline_micro_f1
        )
        assert row.delta_micro_f1_ci_low <= row.delta_micro_f1_ci_high
    full_row = next(
        row
        for row in report.paired_bootstrap
        if row.stage == "full" and row.gold_scope == "all" and row.match_mode == "exact"
    )
    assert full_row.delta_micro_f1 > 0.0
    json_path, md_path = write_hybrid_coding_report(report, tmp_path)
    assert json_path.is_file()
    assert "Paired document bootstrap" in md_path.read_text(encoding="utf-8")


def test_ablation_rejects_bad_settings() -> None:
    """Bootstrap settings and a missing crosswalk are validated."""
    index = _index()
    case = _case("doc-1", "Hipertensión esencial.", ("I10",))
    extractions = {"doc-1": _extraction("doc-1", case.text, ["Hipertensión esencial"])}
    with pytest.raises(ValueError, match="crosswalk"):
        run_hybrid_coding_ablation([case], extractions, index, split="dev")
    with pytest.raises(ValueError, match="resamples"):
        run_hybrid_coding_ablation(
            [case],
            extractions,
            index,
            split="dev",
            crosswalk=_crosswalk(index),
            resamples=0,
        )
    with pytest.raises(ValueError, match="confidence"):
        run_hybrid_coding_ablation(
            [case],
            extractions,
            index,
            split="dev",
            crosswalk=_crosswalk(index),
            confidence=1.0,
        )


def test_cli_codiesp_hybrid_rejects_bad_flags() -> None:
    """The CLI validates numeric flags before loading any external data."""
    from cdi.eval.cli import build_parser, main

    parsed = build_parser().parse_args(["codiesp-hybrid"])
    assert parsed.split == "dev"
    assert parsed.pool == 20
    assert parsed.resamples == 2000
    assert parsed.llm_model == "deepseek/deepseek-flash"
    assert parsed.llm_reasoning == "off"
    assert parsed.llm_workers == 24
    assert parsed.llm_pool_per_query == 20
    assert parsed.llm_max_candidates == 40
    assert parsed.llm_rerank is False
    assert parsed.replay_only is False
    assert parsed.from_run == Path("data/runs/codiesp-dev-deepseek-flash-v1-replay")
    assert main(["codiesp-hybrid", "--pool", "0"]) == 2
    assert main(["codiesp-hybrid", "--confidence", "1.5"]) == 2
    assert main(["codiesp-hybrid", "--llm-workers", "0"]) == 2
    assert main(["codiesp-hybrid", "--llm-max-tokens", "0"]) == 2
    assert main(["codiesp-hybrid", "--llm-pool-per-query", "0"]) == 2
