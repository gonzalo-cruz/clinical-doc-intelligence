"""Tests for the batched contextual LLM reranker and replay cache."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from cdi.code import (
    Candidate,
    CodeEntry,
    CodeIndex,
    Crosswalk,
    TableSource,
    Terminology,
)
from cdi.code.crosswalk import CrosswalkSource
from cdi.eval.codiesp import CodiEspCase, CodiEspSplit
from cdi.eval.codiesp_extract import ReplayOnlyClient
from cdi.eval.codiesp_llm_rerank import (
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_POOL_PER_QUERY,
    LLM_RERANK_SCHEMA_NAME,
    LLMRerankError,
    RerankResponseError,
    parse_rerank_response,
    run_llm_rerank,
)
from cdi.eval.hybrid_coding import run_hybrid_coding_ablation
from cdi.extract import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
)
from cdi.extract.cache import CachedClient, ReplayCache
from cdi.observe.cost import CallLedger, CallUsage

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

ENTRIES = [
    CodeEntry("I10", "Hipertensión esencial (primaria)"),
    CodeEntry("R51.0", "Cefalea"),
    CodeEntry("R51.9", "Cefalea, no especificada"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2"),
    CodeEntry("J45.909", "Asma no especificada"),
]


def _terminology() -> Terminology:
    return Terminology(ENTRIES, SOURCE)


def _index() -> CodeIndex:
    return CodeIndex(_terminology())


def _crosswalk(index: CodeIndex) -> Crosswalk:
    return Crosswalk(
        {"R51": ["R51.0", "R51.9"]},
        CROSSWALK_SOURCE,
        index.terminology.codes,
    )


def _case(article_id: str, text: str, codes: tuple[str, ...]) -> CodiEspCase:
    return CodiEspCase(
        article_id=article_id,
        split=CodiEspSplit.DEV,
        text=text,
        codes=codes,
    )


def _extraction(
    document_id: str, text: str, mentions: Sequence[str]
) -> DocumentExtraction:
    fields = []
    for occurrence, mention in enumerate(mentions):
        start = text.index(mention)
        fields.append(
            ExtractedField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                occurrence_index=occurrence,
                presence=Presence.PRESENT,
                value=mention,
                evidence=EvidenceSpan(
                    text=mention, start=start, end=start + len(mention)
                ),
            )
        )
    return DocumentExtraction(
        document_id=document_id,
        language=Language.ES,
        fields=fields,
    )


class _FakeRetriever:
    """Small duck-typed hybrid retriever for rerank tests."""

    def __init__(self, terminology: Terminology) -> None:
        self.terminology = terminology

    def retrieve(self, mention: str, k: int = 20) -> list[Candidate]:
        if mention == "Hipertensión":
            codes = ["I10", "J45.909"]
        elif mention == "cefalea intensa":
            codes = ["R51.9", "R51.0"]
        else:
            codes = ["E11.9", "I10"]
        return [
            Candidate(
                code=code,
                description=self.terminology.require(code).description,
                score=1.0 - index * 0.1,
            )
            for index, code in enumerate(codes[:k])
        ]

    def retrieve_codes(self, mention: str, k: int = 20) -> list[str]:
        return [candidate.code for candidate in self.retrieve(mention, k=k)]

    def retrieve_contextual(
        self,
        mention: str,
        context: str | None,
        *,
        per_query_k: int = 20,
        max_candidates: int = 40,
    ) -> list[Candidate]:
        return self.retrieve(mention, k=min(per_query_k, max_candidates))


@dataclass
class _ScriptedLlm:
    """CompletionClient double returning scripted JSON per document."""

    responder: Callable[[list[dict[str, str]]], str]
    model: str = "fake/rerank"
    temperature: float = 0.0
    reasoning: str | None = "off"
    ledger: CallLedger = field(default_factory=CallLedger, compare=False, repr=False)
    requests: list[list[dict[str, str]]] = field(default_factory=list)

    def with_ledger(self, ledger: CallLedger) -> _ScriptedLlm:
        return _ScriptedLlm(
            responder=self.responder,
            model=self.model,
            temperature=self.temperature,
            reasoning=self.reasoning,
            ledger=ledger,
            requests=self.requests,
        )

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        assert schema_name == LLM_RERANK_SCHEMA_NAME
        self.requests.append([dict(message) for message in messages])
        self.ledger.record(
            CallUsage(
                model=self.model,
                milliseconds=2.0,
                prompt_tokens=120,
                completion_tokens=15,
                total_tokens=135,
                cost_usd=0.001,
            )
        )
        return self.responder([dict(message) for message in messages])


def _mentions_from_messages(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    payload = json.loads(messages[1]["content"].split("\n", 1)[1])
    return payload["mentions"]


def _selections_for(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    entries = _mentions_from_messages(messages)
    choice = {
        "Hipertensión": "I10",
        "cefalea intensa": "R51.9",
        "asma": None,
    }
    return [
        {
            "occurrence_index": entry["occurrence_index"],
            "code": choice.get(entry["mention"]),
        }
        for entry in entries
    ]


def _fixture() -> tuple[list[CodiEspCase], dict[str, DocumentExtraction]]:
    cases = [
        _case("doc-1", "Hipertensión y cefalea intensa.", ("I10", "R51")),
        _case("doc-2", "Asma no especificada.", ("J45.909",)),
        _case("doc-3", "Sin extracción disponible.", ("E11.9",)),
    ]
    extractions = {
        "doc-1": _extraction(
            "doc-1", cases[0].text, ["Hipertensión", "cefalea intensa"]
        ),
        "doc-2": _extraction("doc-2", cases[1].text, ["asma".capitalize()]),
    }
    return cases, extractions


def _cached(
    responder: Callable[[list[dict[str, str]]], str],
    cache_dir: Path,
) -> CachedClient:
    return CachedClient(_ScriptedLlm(responder=responder), ReplayCache(cache_dir))


def test_one_call_per_document_validates_choices_and_replays_identically(
    tmp_path: Path,
) -> None:
    """Two workers make one deterministic call per doc; replay is byte-identical."""
    cases, extractions = _fixture()
    retriever = _FakeRetriever(_terminology())
    cache = tmp_path / "cache"
    live_client = _cached(
        lambda messages: json.dumps({"selections": _selections_for(messages)}),
        cache,
    )
    live_dir = tmp_path / "live"
    live = run_llm_rerank(
        cases,
        extractions,
        retriever,  # type: ignore[arg-type]
        live_client,
        run_id="rerank-test",
        split="dev",
        pool_per_query=DEFAULT_POOL_PER_QUERY,
        max_candidates=DEFAULT_MAX_CANDIDATES,
        workers=2,
        run_dir=live_dir,
    )
    assert live.artifact.calls == len(cases)
    assert live.calls == len(cases)
    assert live.misses == len(cases)
    assert live.artifact.mentions == 3
    assert live.artifact.selected_mentions == 2
    assert live.artifact.null_selections == 1
    assert live.artifact.invalid_choices == 0
    assert live.artifact.failed_documents == 0
    assert live.costs_payload["totals"]["live_calls"] == len(cases)

    replay_cache = ReplayCache(cache)
    replay_client = CachedClient(
        ReplayOnlyClient(model="fake/rerank", reasoning="off"),
        replay_cache,
    )
    replay_dir = tmp_path / "replay"
    replay = run_llm_rerank(
        cases,
        extractions,
        retriever,  # type: ignore[arg-type]
        replay_client,
        run_id="rerank-test",
        split="dev",
        workers=2,
        replay_only=True,
        run_dir=replay_dir,
    )
    assert replay.hits == len(cases)
    assert replay.misses == 0
    assert replay.costs_payload["totals"]["live_calls"] == 0
    assert replay.costs_payload["totals"]["cache_hit_calls"] == len(cases)
    assert (live_dir / "rerank.json").read_bytes() == (
        replay_dir / "rerank.json"
    ).read_bytes()
    assert (live_dir / "manifest.json").read_bytes() == (
        replay_dir / "manifest.json"
    ).read_bytes()
    assert live.artifact == replay.artifact


def test_out_of_list_choice_and_missing_choice_are_rejected(tmp_path: Path) -> None:
    """A non-candidate code is rejected and a missing index is recorded."""
    cases, extractions = _fixture()

    def responder(messages: list[dict[str, str]]) -> str:
        entries = _mentions_from_messages(messages)
        if entries and entries[0]["mention"] == "Hipertensión":
            return json.dumps(
                {
                    "selections": [
                        {
                            "occurrence_index": entries[0]["occurrence_index"],
                            "code": "Z99.9",
                        }
                    ]
                }
            )
        if entries:
            return json.dumps(
                {
                    "selections": [
                        {
                            "occurrence_index": entries[0]["occurrence_index"],
                            "code": "NONE",
                        }
                    ]
                }
            )
        return json.dumps({"selections": []})

    result = run_llm_rerank(
        cases,
        extractions,
        _FakeRetriever(_terminology()),  # type: ignore[arg-type]
        _cached(responder, tmp_path / "cache"),
        run_id="invalid-test",
        split="dev",
        workers=1,
    )
    assert result.artifact.invalid_choices == 1
    assert result.artifact.missing_selections == 1
    assert result.artifact.selected_mentions == 0
    first = result.artifact.documents[0]
    statuses = {selection.status for selection in first.selections}
    assert statuses == {"invalid_choice", "missing"}
    assert all(selection.selected_code is None for selection in first.selections)


def test_replay_only_miss_fails_loudly(tmp_path: Path) -> None:
    """A cache miss in replay-only mode raises instead of calling live."""
    cases, extractions = _fixture()
    replay_client = CachedClient(
        ReplayOnlyClient(model="fake/rerank", reasoning="off"),
        ReplayCache(tmp_path / "empty"),
    )
    with pytest.raises(LLMRerankError, match="replay-only miss"):
        run_llm_rerank(
            cases,
            extractions,
            _FakeRetriever(_terminology()),  # type: ignore[arg-type]
            replay_client,
            run_id="miss",
            split="dev",
            workers=1,
            replay_only=True,
        )


def test_rerank_parser_accepts_fenced_json_and_rejects_bad_schema() -> None:
    """Response parsing is strict about the object schema."""
    payload = parse_rerank_response(
        '```json\n{"selections":[{"occurrence_index":0,"code":"I10"}]}\n```'
    )
    assert payload.selections[0].code == "I10"
    with pytest.raises(RerankResponseError):
        parse_rerank_response("not json")
    with pytest.raises(RerankResponseError):
        parse_rerank_response('{"selections":[{"occurrence_index":"x"}]}')


def test_llm_rerank_stage_appears_in_ablation_report(tmp_path: Path) -> None:
    """The LLM artifact plugs into the paired bootstrap report as a final row."""
    cases, extractions = _fixture()
    index = _index()
    llm_result = run_llm_rerank(
        cases,
        extractions,
        _FakeRetriever(_terminology()),  # type: ignore[arg-type]
        _cached(
            lambda messages: json.dumps({"selections": _selections_for(messages)}),
            tmp_path / "cache",
        ),
        run_id="ablation-test",
        split="dev",
        workers=1,
    )
    report = run_hybrid_coding_ablation(
        cases,
        extractions,
        index,
        split="dev",
        hybrid_retriever=_FakeRetriever(_terminology()),
        crosswalk=_crosswalk(index),
        llm_rerank_result=llm_result,
        resamples=20,
    )
    assert report.stages[-1].name == "full_llm_rerank"
    assert report.llm_rerank is not None
    assert report.llm_rerank.calls == len(cases)
    assert report.llm_rerank.selected_mentions == 2
    assert report.candidate_recall.mentions == 3
    assert any(
        row.stage == "full_llm_rerank"
        and row.gold_scope == "all"
        and row.match_mode == "exact"
        for row in report.paired_bootstrap
    )
    json_path, md_path = __import__(
        "cdi.eval.hybrid_coding", fromlist=["write_hybrid_coding_report"]
    ).write_hybrid_coding_report(report, tmp_path / "report")
    assert "Batched contextual LLM rerank" in md_path.read_text(encoding="utf-8")
    assert "full_llm_rerank" in json_path.read_text(encoding="utf-8")
