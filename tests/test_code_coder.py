"""Tests for the document-level CIE-10-ES coder used by serving (V2-07)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cdi.code import (
    CodeEntry,
    HybridCoder,
    MentionCoding,
    TableSource,
    Terminology,
    build_coder,
)
from cdi.degrade import DegradationConfig
from cdi.eval.extraction import write_llm_run
from cdi.eval.harness import SplitGroundTruth
from cdi.eval.predictions import Variant
from cdi.eval.splits import SplitDocument, SplitManifest, SplitName
from cdi.extract import DocumentExtraction, Language, Presence, ResourceType
from cdi.extract.llm import ProviderField, ProviderPayload
from cdi.ingest import GroundTruthDocument
from cdi.observe.cost import CallLedger, CallUsage

FIXTURES = Path(__file__).parent / "fixtures"
TEXT = (FIXTURES / "discharge_summary_es.txt").read_text(encoding="utf-8")
EXTRACTION = DocumentExtraction.model_validate(
    json.loads((FIXTURES / "extraction_es.json").read_text(encoding="utf-8"))
)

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
    CodeEntry("E11.9", "Diabetes mellitus tipo 2, sin complicaciones"),
    CodeEntry("J45.909", "Asma no especificada"),
]


def _terminology() -> Terminology:
    return Terminology(ENTRIES, SOURCE)


def _payload() -> str:
    fields = [
        ProviderField(
            resource_type=row.resource_type,
            field_path=row.field_path,
            occurrence_index=row.occurrence_index,
            presence=row.presence,
            value=row.value,
            evidence_text=None if row.evidence is None else row.evidence.text,
        )
        for row in EXTRACTION.fields
    ]
    return ProviderPayload(fields=fields).model_dump_json()


class _FakeClient:
    model = "scripted/test-model"

    def __init__(self) -> None:
        self.ledger = CallLedger()

    def complete(self, *, messages, response_schema, schema_name) -> str:
        self.ledger.record(CallUsage(model=self.model, milliseconds=1.0))
        return _payload()


def _ground_truth() -> SplitGroundTruth:
    document_id = "syn-es-test"
    digest = "0" * 64
    manifest = SplitManifest(
        split=SplitName.DEV,
        generator="test",
        generator_version="1",
        seed=1,
        split_seed=1,
        render_seed=1,
        degradation_seed=1,
        languages=(Language.ES,),
        degradation=DegradationConfig(seed=1),
        patient_ids=["patient-1"],
        documents=[
            SplitDocument(
                document_id=document_id,
                patient_id="patient-1",
                language=Language.ES,
                render_seed=1,
                clean_sha256=digest,
                degraded_sha256=digest,
                ground_truth_sha256=digest,
                clean_fields_sha256=digest,
                degraded_fields_sha256=digest,
                artifact="documents/syn-es-test.json",
            )
        ],
    )
    return SplitGroundTruth(
        manifest=manifest,
        documents={document_id: GroundTruthDocument(document_id=document_id)},
        texts={document_id: {Variant.CLEAN: TEXT, Variant.DEGRADED: TEXT}},
        labels={document_id: {Variant.CLEAN: (), Variant.DEGRADED: ()}},
        languages={document_id: Language.ES},
    )


def test_coder_returns_ranked_official_candidates_beside_each_mention() -> None:
    """Present Condition mentions are coded in occurrence order."""
    coder = build_coder(_terminology(), top_k=2, use_dense=False)
    text = "Juicio: hipertensión arterial esencial (I10). Asma."
    extraction = DocumentExtraction(
        document_id="doc-1",
        language=Language.ES,
        fields=[
            {
                "resource_type": ResourceType.CONDITION,
                "field_path": "code",
                "occurrence_index": 0,
                "presence": Presence.PRESENT,
                "value": "hipertensión arterial esencial",
                "evidence": {
                    "text": "hipertensión arterial esencial (I10)",
                    "start": 8,
                    "end": 46,
                },
            },
            {
                "resource_type": ResourceType.CONDITION,
                "field_path": "code",
                "occurrence_index": 1,
                "presence": Presence.PRESENT,
                "value": "asma",
                "evidence": {"text": "Asma.", "start": 47, "end": 52},
            },
            {
                "resource_type": ResourceType.CONDITION,
                "field_path": "code",
                "occurrence_index": 2,
                "presence": Presence.NEGATED,
                "value": "diabetes mellitus tipo 2",
                "evidence": {"text": "no diabetes", "start": 53, "end": 64},
            },
        ],
    )

    results = coder.code_extraction(text, extraction)

    assert len(results) == 2
    assert all(isinstance(item, MentionCoding) for item in results)
    assert [item.top_code for item in results] == ["I10", "J45.909"]
    assert all(
        item.candidates[i].score >= item.candidates[i + 1].score
        for item in results
        for i in range(len(item.candidates) - 1)
    )
    assert results[0].codes == tuple(
        candidate.code for candidate in results[0].candidates
    )


def test_coder_falls_back_when_dense_is_unavailable() -> None:
    """Optional dense stack cannot stop lexical coding from working."""
    coder = build_coder(_terminology(), top_k=1)
    assert coder.name == "lexical-bm25"
    assert coder.code_mention("asma")[0].code == "J45.909"


def test_coder_rejects_bad_settings() -> None:
    """Numeric settings must be positive."""
    coder = build_coder(_terminology(), use_dense=False)
    with pytest.raises(ValueError, match="top_k"):
        HybridCoder(coder.retriever, top_k=0)
    with pytest.raises(ValueError, match="pool_size"):
        HybridCoder(coder.retriever, pool_size=0)
    with pytest.raises(ValueError, match="max_candidates"):
        HybridCoder(coder.retriever, max_candidates=0)


def test_eval_trace_with_coder_has_code_span_and_reconciles(tmp_path: Path) -> None:
    """write_llm_run records segment -> extract -> validate -> code."""
    coder = build_coder(_terminology(), top_k=1, use_dense=False)
    run_dir = tmp_path / "run"
    write_llm_run(
        _ground_truth(),
        run_dir,
        _FakeClient(),
        variants=(Variant.CLEAN,),
        coder=coder,
    )
    traces = json.loads((run_dir / "traces.json").read_text(encoding="utf-8"))
    assert traces["reconciliation"]["ok"] is True
    kinds = [span["kind"] for span in traces["traces"][0]["spans"]]
    assert kinds == ["document", "segment", "extract", "llm_call", "validate", "code"]
    code_span = traces["traces"][0]["spans"][-1]
    assert code_span["parent_id"] == traces["traces"][0]["spans"][0]["span_id"]
    assert code_span["attributes"]["mentions"] == 2
