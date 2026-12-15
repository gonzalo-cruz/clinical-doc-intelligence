"""Unit and offline integration tests for CodiEsp diagnosis-only LLM + OOD CRC + ACI (FR-14)."""

from __future__ import annotations

import json
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from cdi.code import CodeEntry, CodeIndex, TableSource, Terminology
from cdi.conformal.quality import QUALITY_PROXY_VERSION
from cdi.degrade import DegradationConfig
from cdi.eval.cli import main
from cdi.eval.codiesp import (
    CodiEspArchive,
    CodiEspCase,
    CodiEspSplit,
)
from cdi.eval.codiesp_extract import (
    DIAGNOSIS_SCHEMA_NAME,
    ReplayOnlyClient,
    build_diagnosis_extraction,
    diagnosis_json_schema,
    extract_diagnosis_with_correction,
    resolve_diagnosis_evidence,
    run_diagnosis_extraction,
    validate_diagnosis_extraction,
)
from cdi.eval.codiesp_llm import (
    evaluate_codiesp_aci,
    evaluate_codiesp_end_to_end_coding,
    evaluate_codiesp_ood_conformal,
    write_codesp_llm_report,
)
from cdi.eval.harness import VariantField
from cdi.eval.predictions import PredictionRun, Regime, Variant
from cdi.eval.splits import (
    SplitDocument,
    SplitManifest,
    SplitName,
    canonical_digest,
    field_log_digest,
    sha256_text,
)
from cdi.extract import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
)
from cdi.extract.cache import CachedClient, ReplayCache
from cdi.extract.llm import ExtractionError, parse_payload
from cdi.ingest.flatten import GroundTruthDocument, GroundTruthField
from cdi.observe.cost import CallLedger, CallUsage
from cdi.observe.drift import REFERENCE_FORMAT, DriftReference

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
    CodeEntry("E11", "Diabetes mellitus tipo 2"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2, sin complicaciones"),
    CodeEntry("E11.21", "Diabetes mellitus tipo 2 con nefropatía diabética"),
    CodeEntry("K26.9", "Úlcera duodenal, no especificada"),
    CodeEntry("N20.0", "Cálculo del riñón"),
    CodeEntry("J18.9", "Neumonía, no especificada"),
]

ARCHIVE = CodiEspArchive(
    path=Path("codiesp.zip"),
    sha256="0" * 64,
    md5="0" * 32,
    doi="10.5281/zenodo.3837305",
    license="CC-BY-4.0",
    citation="CodiEsp fixture",
)


@dataclass
class _ScriptedClient:
    """Deterministic scripted CompletionClient for offline extraction tests."""

    responses: dict[str, list[str]]
    model: str = "deepseek/deepseek-flash"
    temperature: float = 0.0
    reasoning: str | None = "off"
    ledger: CallLedger = field(default_factory=CallLedger)
    calls: int = 0

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        assert schema_name == DIAGNOSIS_SCHEMA_NAME
        assert "Condition" in str(response_schema)
        self.calls += 1
        user_content = messages[1]["content"]
        for key, queue in self.responses.items():
            if key in user_content:
                reply = queue.pop(0) if len(queue) > 1 else queue[0]
                self.ledger.record(
                    CallUsage(
                        model=self.model,
                        milliseconds=12.5,
                        prompt_tokens=100,
                        completion_tokens=40,
                        total_tokens=140,
                        cost_usd=0.001,
                    )
                )
                return reply
        raise AssertionError("unmatched prompt in scripted client")

    def with_ledger(self, ledger: CallLedger) -> _ScriptedClient:
        return _ScriptedClient(
            responses=self.responses,
            model=self.model,
            temperature=self.temperature,
            reasoning=self.reasoning,
            ledger=ledger,
        )


def _index() -> CodeIndex:
    return CodeIndex(Terminology(ENTRIES, SOURCE))


def _case(article_id: str, text: str, *codes: str) -> CodiEspCase:
    return CodiEspCase(
        article_id=article_id,
        split=CodiEspSplit.DEV,
        text=text,
        codes=tuple(sorted(set(codes))),
    )


def test_diagnosis_schema_is_scoped_to_condition_code() -> None:
    """Diagnosis-only schema restricts output to Condition.code fields."""
    schema = diagnosis_json_schema()
    item_props = schema["properties"]["fields"]["items"]["properties"]
    assert item_props["resource_type"]["enum"] == ["Condition"]
    assert item_props["field_path"]["enum"] == ["code"]
    assert set(item_props["presence"]["enum"]) == {"present", "negated", "absent"}


def test_build_diagnosis_extraction_skips_patient_and_grounds_verbatim() -> None:
    """Diagnosis-only extraction skips Patient assembly and grounds Spanish prose."""
    text = (
        "Varón de 55 años con hipertensión arterial y diabetes mellitus tipo 2. "
        "No antecedentes de nefrolitiasis ni fiebre."
    )
    payload = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "hipertensión arterial",
                        "evidence_text": "con hipertensión arterial",
                    },
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 1,
                        "presence": "negated",
                        "value": "nefrolitiasis",
                        "evidence_text": "No antecedentes de nefrolitiasis",
                    },
                ]
            }
        )
    )
    ext = build_diagnosis_extraction("case-1", text, payload)
    assert len(ext.fields) == 2
    assert ext.fields[0].evidence is not None
    assert (
        text[ext.fields[0].evidence.start : ext.fields[0].evidence.end]
        == ext.fields[0].evidence.text
    )
    assert ext.fields[1].presence is Presence.NEGATED
    assert ext.fields[1].evidence is not None
    assert "No antecedentes de nefrolitiasis" in ext.fields[1].evidence.text


def test_build_diagnosis_extraction_rejects_ungrounded_or_non_code_fields() -> None:
    """Ungrounded spans, missing negation cues, and non-code paths are rejected."""
    text = "Paciente con neumonía bilateral."
    ungrounded = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "insuficiencia cardíaca",
                        "evidence_text": "insuficiencia cardíaca grave",
                    }
                ]
            }
        )
    )
    with pytest.raises(ExtractionError, match="no verbatim supporting evidence"):
        build_diagnosis_extraction("case-1", text, ungrounded)

    # Negated without any negation cue in the clause fails grounding.
    assert (
        resolve_diagnosis_evidence(
            text,
            "neumonía bilateral",
            "neumonía bilateral",
            presence=Presence.NEGATED,
        )
        is None
    )

    wrong_path = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "Condition",
                        "field_path": "clinicalStatus",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "active",
                        "evidence_text": "neumonía bilateral",
                    }
                ]
            }
        )
    )
    with pytest.raises(ExtractionError, match="must be Condition.code"):
        build_diagnosis_extraction("case-1", text, wrong_path)


def test_partial_grounding_drops_only_the_ungrounded_mention() -> None:
    """A mixed payload keeps grounded mentions and reports the dropped one."""
    text = (
        "Paciente con neumonía bilateral y diabetes mellitus tipo 2. "
        "No antecedentes de nefrolitiasis."
    )
    payload = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "neumonía bilateral",
                        "evidence_text": "neumonía bilateral",
                    },
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 1,
                        "presence": "present",
                        "value": "insuficiencia cardíaca",
                        "evidence_text": "insuficiencia cardíaca grave",
                    },
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 2,
                        "presence": "present",
                        "value": "diabetes mellitus tipo 2",
                        "evidence_text": "diabetes mellitus tipo 2",
                    },
                ]
            }
        )
    )
    draft = validate_diagnosis_extraction("case-partial", text, payload)
    assert [field.value for field in draft.extraction.fields] == [
        "neumonía bilateral",
        "diabetes mellitus tipo 2",
    ]
    assert len(draft.dropped_mentions) == 1
    assert draft.dropped_mentions[0].value == "insuficiencia cardíaca"
    assert draft.dropped_mentions[0].reason == "no verbatim supporting evidence"
    # Every accepted claim remains 100 % verbatim grounded.
    for claim in draft.extraction.fields:
        assert claim.evidence is not None
        span = claim.evidence
        assert text[span.start : span.end] == span.text


def test_partial_grounding_counts_dropped_mentions_and_recovers_document() -> None:
    """A document with one bad mention stays valid; the bad mention is counted."""
    text = "Varón con neumonía bilateral y fiebre."
    case = _case("case-recover", text, "J18.9")
    reply = json.dumps(
        {
            "fields": [
                {
                    "resource_type": "Condition",
                    "field_path": "code",
                    "occurrence_index": 0,
                    "presence": "present",
                    "value": "neumonía bilateral",
                    "evidence_text": "neumonía bilateral",
                },
                {
                    "resource_type": "Condition",
                    "field_path": "code",
                    "occurrence_index": 1,
                    "presence": "present",
                    "value": "derrame pleural",
                    "evidence_text": "derrame pleural",
                },
            ]
        }
    )

    @dataclass
    class _OneShotClient:
        model: str = "deepseek/deepseek-flash"
        temperature: float = 0.0
        reasoning: str | None = "off"
        ledger: CallLedger = field(default_factory=CallLedger)
        calls: int = 0

        def complete(
            self,
            *,
            messages: Sequence[Mapping[str, str]],
            response_schema: Mapping[str, Any],
            schema_name: str,
        ) -> str:
            self.calls += 1
            self.ledger.record(
                CallUsage(
                    model=self.model,
                    milliseconds=1.0,
                    prompt_tokens=10,
                    completion_tokens=10,
                    total_tokens=20,
                )
            )
            return reply

    client = _OneShotClient()
    live = run_diagnosis_extraction(
        [case],
        client,
        run_id="partial",
        split="dev",
        max_retries=2,
    )
    assert live.validity.valid == 1
    assert live.grounding.valid_first_attempt == 1
    assert live.grounding.dropped_ungrounded_mentions == 1
    assert live.grounding.documents_with_dropped_mentions == 1
    assert live.grounding.final_groundedness == pytest.approx(1.0)
    assert live.grounding.final_grounded_claims == 1
    assert live.extractions["case-recover"].fields[0].value == "neumonía bilateral"


def test_retry_recovers_unsupported_claim_and_offline_replay_is_byte_identical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded retry recovers attempt-0 ungrounded claims and replays identically."""
    text = "Mujer con diabetes mellitus tipo 2 e hipertensión arterial."
    case = _case("case-001", text, "E11.9", "I10")
    bad_reply = json.dumps(
        {
            "fields": [
                {
                    "resource_type": "Condition",
                    "field_path": "code",
                    "occurrence_index": 0,
                    "presence": "present",
                    "value": "epoc",
                    "evidence_text": "epoc grave",
                }
            ]
        }
    )
    good_reply = json.dumps(
        {
            "fields": [
                {
                    "resource_type": "Condition",
                    "field_path": "code",
                    "occurrence_index": 0,
                    "presence": "present",
                    "value": "diabetes mellitus tipo 2",
                    "evidence_text": "diabetes mellitus tipo 2",
                },
                {
                    "resource_type": "Condition",
                    "field_path": "code",
                    "occurrence_index": 1,
                    "presence": "present",
                    "value": "hipertensión arterial",
                    "evidence_text": "hipertensión arterial",
                },
            ]
        }
    )

    cache = ReplayCache(tmp_path / "cache")
    live_client = CachedClient(
        _ScriptedClient(responses={"Mujer con diabetes": [bad_reply, good_reply]}),
        cache,
    )
    live_dir = tmp_path / "run-live"
    live_res = run_diagnosis_extraction(
        [case],
        live_client,
        run_id="codiesp-live",
        split="dev",
        run_dir=live_dir,
        max_retries=2,
        workers=1,
    )
    assert live_res.validity.valid == 1
    assert live_res.grounding.valid_first_attempt == 0
    assert live_res.grounding.recovered_by_retry == 1
    assert live_res.grounding.raw_claims_attempt0 == 1
    assert live_res.grounding.raw_unsupported_attempt0 == 1
    assert live_res.grounding.final_groundedness == pytest.approx(1.0)
    assert live_client.misses == 2

    # Block sockets completely to prove offline replay performs 0 network calls.
    def _deny_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network access forbidden during offline replay")

    monkeypatch.setattr(socket, "socket", _deny_network)
    monkeypatch.setattr(socket, "create_connection", _deny_network)

    replay_client = CachedClient(
        ReplayOnlyClient(model="deepseek/deepseek-flash", reasoning="off"),
        cache,
    )
    replay_dir = tmp_path / "run-replay"
    replay_res = run_diagnosis_extraction(
        [case],
        replay_client,
        run_id="codiesp-live",
        split="dev",
        run_dir=replay_dir,
        max_retries=2,
        workers=2,
        cache_hit=True,
    )
    assert replay_client.misses == 0
    assert replay_client.hits == 2
    assert replay_res.costs_payload["totals"]["live_calls"] == 0
    assert replay_res.costs_payload["totals"]["cache_hit_calls"] == 2
    assert (live_dir / "extractions" / "case-001.json").read_bytes() == (
        replay_dir / "extractions" / "case-001.json"
    ).read_bytes()
    assert (live_dir / "grounding.json").read_bytes() == (
        replay_dir / "grounding.json"
    ).read_bytes()


def test_replay_only_miss_fails_loudly_with_reconciled_ledger(tmp_path: Path) -> None:
    """A replay-only miss records a failed ledger row and fails without retrying."""
    case = _case("case-miss", "Paciente con neumonía.", "J18.9")
    client = CachedClient(
        ReplayOnlyClient(model="deepseek/deepseek-flash"),
        ReplayCache(tmp_path / "empty-cache"),
    )
    outcome = extract_diagnosis_with_correction(
        case.article_id, case.text, client=client, max_retries=2
    )
    assert not outcome.succeeded
    assert len(outcome.attempts) == 1
    assert outcome.attempts[0].transport_failure is True
    assert len(client.ledger.calls) == 1


def test_end_to_end_coding_exact_ancestor_block3_and_covered_scope() -> None:
    """Coding pipes present mentions only and scores exact/hierarchy/covered scopes."""
    index = _index()
    cases = [
        # Gold includes an uncovered 2020 code Z99.X and E11.21 (covered).
        _case("doc-1", "Paciente con diabetes mellitus tipo 2.", "E11.21", "Z99.99"),
        _case("doc-2", "Paciente con neumonía sin hipertensión.", "J18.9"),
    ]
    extractions = {
        "doc-1": DocumentExtraction(
            document_id="doc-1",
            language=Language.ES,
            fields=[
                ExtractedField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=0,
                    presence=Presence.PRESENT,
                    value="diabetes mellitus tipo 2",
                    evidence=EvidenceSpan(
                        text="diabetes mellitus tipo 2", start=13, end=37
                    ),
                ),
            ],
        ),
        "doc-2": DocumentExtraction(
            document_id="doc-2",
            language=Language.ES,
            fields=[
                ExtractedField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=0,
                    presence=Presence.PRESENT,
                    value="neumonía",
                    evidence=EvidenceSpan(text="neumonía", start=13, end=21),
                ),
                ExtractedField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=1,
                    presence=Presence.NEGATED,
                    value="hipertensión",
                    evidence=EvidenceSpan(text="sin hipertensión", start=22, end=38),
                ),
            ],
        ),
    }
    coding, coded_mentions = evaluate_codiesp_end_to_end_coding(
        cases, extractions, index
    )
    # Negated mention in doc-2 is excluded from coding.
    assert coding.present_mentions_coded == 2
    assert len(coded_mentions) == 2
    assert coded_mentions[0].rerank_top1 == "E11"
    # E11 vs E11.21: exact=False, ancestor=True (E11.21 startswith E11), block3=True
    assert coded_mentions[0].exact_correct is False
    assert coded_mentions[0].ancestor_correct is True
    assert coded_mentions[0].block3_correct is True
    assert coded_mentions[1].rerank_top1 == "J18.9"
    assert coded_mentions[1].exact_correct is True

    by_key = {(m.gold_scope, m.match_mode): m for m in coding.metrics}
    # All gold codes (E11.21, Z99.99, J18.9 = 3): exact TP=1, P=1/2, R=1/3
    assert by_key[("all", "exact")].micro_precision == pytest.approx(0.5)
    assert by_key[("all", "exact")].micro_recall == pytest.approx(1 / 3)
    # Ancestor on all gold: 1.0 (J18.9) + 0.5 (E11~E11.21) = 1.5
    assert by_key[("all", "hierarchy_ancestor")].total_matched_credit == pytest.approx(
        1.5
    )
    # Covered gold codes (E11.21, J18.9 = 2): exact R = 1/2
    assert by_key[("es2026_covered", "exact")].micro_recall == pytest.approx(0.5)


def _write_synthetic_calibration_fixture(
    split_dir: Path,
    run_dir: Path,
) -> DriftReference:
    """Create a tiny valid synthetic calibration split + predictions for OOD tests."""
    split_dir.mkdir(parents=True, exist_ok=True)
    docs_dir = split_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "clean").mkdir(parents=True, exist_ok=True)
    (run_dir / "degraded").mkdir(parents=True, exist_ok=True)

    # Build 20 calibration documents (4 patients x 5? No, 20 distinct patients so 5 folds work!)
    manifest_docs: list[SplitDocument] = []
    ref_quality: list[float] = []
    ref_low: list[float] = []
    ref_len: list[float] = []
    ref_ocr: list[float] = []
    ref_char: list[float] = []
    ref_perp: list[float] = []
    ref_es: list[float] = []

    for idx in range(20):
        doc_id = f"syn-es-{idx:04d}"
        patient_id = f"pat-{idx:04d}"
        clean_text = (
            "Informe de alta hospitalaria\n"
            f"Paciente: Nombre {idx}\n"
            "Diagnósticos:\n"
            "- hipertensión arterial esencial\n"
            "Alergias:\n"
            "- penicilina\n"
            "Tratamiento al alta:\n"
            "- ramipril\n"
        )
        # Half clean-structured degraded, half missing headers (low quality)
        if idx % 2 == 0:
            degraded_text = clean_text
            ref_quality.append(1.0)
            ref_low.append(0.0)
            ref_ocr.append(0.0)
            ref_char.append(0.0)
            ref_perp.append(0.0)
        else:
            degraded_text = "hipertensión arterial esencial\n"
            ref_quality.append(0.2)
            ref_low.append(1.0)
            ref_ocr.append(0.5)
            ref_char.append(0.4)
            ref_perp.append(0.3)
        ref_len.append(float(len(degraded_text.split())))
        ref_es.append(1.0)

        gt_doc = GroundTruthDocument(
            document_id=doc_id,
            fields=[
                GroundTruthField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=0,
                    presence=Presence.PRESENT,
                    value="59621000",
                    display="Essential hypertension (disorder)",
                )
            ],
        )
        clean_span = EvidenceSpan(
            text="hipertensión arterial esencial",
            start=clean_text.index("hipertensión arterial esencial"),
            end=clean_text.index("hipertensión arterial esencial")
            + len("hipertensión arterial esencial"),
        )
        deg_span = EvidenceSpan(
            text="hipertensión arterial esencial",
            start=degraded_text.index("hipertensión arterial esencial"),
            end=degraded_text.index("hipertensión arterial esencial")
            + len("hipertensión arterial esencial"),
        )
        clean_vf = [
            VariantField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                occurrence_index=0,
                presence=Presence.PRESENT,
                span=clean_span,
            )
        ]
        deg_vf = [
            VariantField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                occurrence_index=0,
                presence=Presence.PRESENT,
                span=deg_span,
            )
        ]
        gt_payload = gt_doc.model_dump(mode="json")
        clean_vf_payload = [item.model_dump(mode="json") for item in clean_vf]
        deg_vf_payload = [item.model_dump(mode="json") for item in deg_vf]
        artifact_payload = {
            "document_id": doc_id,
            "patient_id": patient_id,
            "language": "es",
            "clean_text": clean_text,
            "degraded_text": degraded_text,
            "ground_truth": gt_payload,
            "clean_fields": clean_vf_payload,
            "degraded_fields": deg_vf_payload,
        }
        rel_artifact = f"docs/{doc_id}.json"
        (split_dir / rel_artifact).write_text(
            json.dumps(artifact_payload, sort_keys=True), encoding="utf-8"
        )
        manifest_docs.append(
            SplitDocument(
                document_id=doc_id,
                patient_id=patient_id,
                language=Language.ES,
                render_seed=1,
                artifact=rel_artifact,
                clean_sha256=sha256_text(clean_text),
                degraded_sha256=sha256_text(degraded_text),
                ground_truth_sha256=canonical_digest(gt_payload),
                clean_fields_sha256=field_log_digest(clean_vf_payload),
                degraded_fields_sha256=field_log_digest(deg_vf_payload),
            )
        )

        # Make most synthetic predictions correct, and a couple of low-quality ones wrong
        pred_val = (
            "diagnóstico incorrecto"
            if idx in {1, 3, 5}
            else "hipertensión arterial esencial"
        )
        clean_pred = DocumentExtraction(
            document_id=doc_id,
            language=Language.ES,
            fields=[
                ExtractedField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=0,
                    presence=Presence.PRESENT,
                    value="hipertensión arterial esencial",
                    evidence=clean_span,
                )
            ],
        )
        deg_pred = DocumentExtraction(
            document_id=doc_id,
            language=Language.ES,
            fields=[
                ExtractedField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=0,
                    presence=Presence.PRESENT,
                    value=pred_val,
                    evidence=deg_span,
                )
            ],
        )
        (run_dir / "clean" / f"{doc_id}.json").write_text(
            json.dumps(clean_pred.model_dump(mode="json")), encoding="utf-8"
        )
        (run_dir / "degraded" / f"{doc_id}.json").write_text(
            json.dumps(deg_pred.model_dump(mode="json")), encoding="utf-8"
        )

    manifest = SplitManifest(
        split=SplitName.CALIBRATION,
        corpus_sha256="a" * 64,
        generator="tietai-synthea",
        generator_version="1.5.0",
        seed=1,
        split_seed=1,
        render_seed=1,
        degradation_seed=1,
        degradation=DegradationConfig(seed=1),
        languages=(Language.ES,),
        patient_ids=[f"pat-{idx:04d}" for idx in range(20)],
        documents=manifest_docs,
    )
    (split_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json")), encoding="utf-8"
    )
    run_manifest = PredictionRun(
        run_id="cal-fixture",
        split="calibration",
        regime=Regime.SAMPLING,
        predictor="litellm:deepseek/deepseek-flash",
        variants=(Variant.CLEAN, Variant.DEGRADED),
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(run_manifest.model_dump(mode="json")), encoding="utf-8"
    )
    return DriftReference(
        format=REFERENCE_FORMAT,
        source_split="calibration",
        variant="degraded",
        corpus_sha256="a" * 64,
        quality_proxy=QUALITY_PROXY_VERSION,
        quality_threshold=0.6,
        documents=20,
        features={
            "quality_score": tuple(ref_quality),
            "low_bucket": tuple(ref_low),
            "token_length": tuple(ref_len),
            "ocr_noise": tuple(ref_ocr),
            "character_noise": tuple(ref_char),
            "perplexity": tuple(ref_perp),
            "es_share": tuple(ref_es),
        },
    )


def test_ood_conformal_drift_and_aci_end_to_end(tmp_path: Path) -> None:
    """Zero-shot synthetic CRC, drift detection, and ACI run cleanly on OOD prose."""
    cal_split = tmp_path / "cal_split"
    cal_run = tmp_path / "cal_run"
    drift_ref = _write_synthetic_calibration_fixture(cal_split, cal_run)

    index = _index()
    cases = [
        _case(
            f"case-{i:03d}",
            f"Varón de 60 años ingresado por hipertensión arterial y diabetes mellitus tipo 2 (caso {i}).",
            "I10",
            "E11.9",
        )
        for i in range(40)
    ]
    extractions = {}
    for case in cases:
        extractions[case.article_id] = DocumentExtraction(
            document_id=case.article_id,
            language=Language.ES,
            fields=[
                ExtractedField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=0,
                    presence=Presence.PRESENT,
                    value="hipertensión arterial",
                    evidence=EvidenceSpan(
                        text="hipertensión arterial",
                        start=case.text.index("hipertensión arterial"),
                        end=case.text.index("hipertensión arterial")
                        + len("hipertensión arterial"),
                    ),
                ),
                ExtractedField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=1,
                    presence=Presence.PRESENT,
                    value="diabetes mellitus tipo 2",
                    evidence=EvidenceSpan(
                        text="diabetes mellitus tipo 2",
                        start=case.text.index("diabetes mellitus tipo 2"),
                        end=case.text.index("diabetes mellitus tipo 2")
                        + len("diabetes mellitus tipo 2"),
                    ),
                ),
            ],
        )

    coding, coded_mentions = evaluate_codiesp_end_to_end_coding(
        cases, extractions, index
    )
    assert coding.present_mentions_coded == 80

    conformal, stream_docs, cal_samples, cal_lr_uniform = (
        evaluate_codiesp_ood_conformal(
            cases,
            coded_mentions,
            calibration_split_dir=cal_split,
            calibration_predictions=cal_run,
            alpha=0.10,
            decoupled_alpha=0.0075,
            drift_reference=drift_ref,
        )
    )
    # Free Spanish prose without Synthea headings is clean under the
    # template-free proxy; the fixture reference carries older low-quality
    # notes, so the quality-score distribution still drifts from it.
    assert conformal.drift.low_bucket_docs == 0
    assert conformal.drift.high_bucket_docs == 40
    assert conformal.drift.mean_ocr_noise == pytest.approx(0.0)
    assert conformal.drift.mean_character_noise == pytest.approx(0.0)
    assert conformal.drift.mean_perplexity == pytest.approx(0.0)
    ks_by_feat = {row.feature: row for row in conformal.drift.features}
    assert ks_by_feat["quality_score"].ks > 0.25
    assert ks_by_feat["quality_score"].alert_triggered is True
    assert len(conformal.policies) == 9

    aci_rows = evaluate_codiesp_aci(
        stream_docs,
        cal_samples,
        cal_lr_uniform,
        split="dev",
        run_id="codiesp-fixture",
        alpha=0.10,
        gamma=0.05,
        audit_rate=1.0,
        window_documents=10,
    )
    assert len(aci_rows) == 5
    exact_epoch1 = aci_rows[0]
    assert exact_epoch1.correctness_mode == "exact"
    assert exact_epoch1.epochs == 1
    # Out-of-domain E11 != E11.9 errors drive alpha_t down from 0.10
    assert exact_epoch1.final_alpha < 0.10

    # Report writer determinism check
    from cdi.eval.codiesp_extract import GroundingSummary
    from cdi.eval.codiesp_llm import CodiEspLLMReport, ExtractionLatencyCostSummary

    report = CodiEspLLMReport(
        split="dev",
        run_id="codiesp-fixture",
        documents=40,
        corpus_digest="b" * 64,
        grounding=GroundingSummary(
            documents=40,
            valid_documents=40,
            valid_rate=1.0,
            valid_first_attempt=40,
            recovered_by_retry=0,
            failed_documents=0,
            raw_claims_attempt0=80,
            raw_grounded_attempt0=80,
            raw_unsupported_attempt0=0,
            attempt0_groundedness=1.0,
            attempt0_unsupported_rate=0.0,
            extracted_mentions=80,
            present_mentions=80,
            negated_mentions=0,
            absent_rows=0,
            mentions_per_doc=2.0,
            present_per_doc=2.0,
            final_grounded_claims=80,
            final_unsupported_claims=0,
            final_groundedness=1.0,
            final_unsupported_rate=0.0,
        ),
        usage=ExtractionLatencyCostSummary(
            model="deepseek/deepseek-flash",
            calls=40,
            live_calls=0,
            cache_hit_calls=40,
            failed_calls=0,
        ),
        coding=coding,
        conformal=conformal,
        aci=aci_rows,
    )
    j1, m1 = write_codesp_llm_report(report, tmp_path / "rep1")
    j2, m2 = write_codesp_llm_report(report, tmp_path / "rep2")
    assert j1.read_bytes() == j2.read_bytes()
    assert m1.read_bytes() == m2.read_bytes()
    assert "End-to-end CIE-10-ES coding" in m1.read_text(encoding="utf-8")


def test_cli_codiesp_llm_rejects_conflicting_flags() -> None:
    """Invalid flag combinations exit 2."""
    assert (
        main(
            [
                "codiesp-llm",
                "--from-run",
                "data/runs/nonexistent",
                "--replay-only",
            ]
        )
        == 2
    )
    assert main(["codiesp-llm", "--replay-only", "--no-cache"]) == 2
