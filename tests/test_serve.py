"""Integration tests for the serving API (FO-04).

The tests use FastAPI's httpx-based TestClient and inject three fakes: a static
bundle, a scripted completion client and a temporary review/state directory. No
MLflow registry, provider key or network call is involved. The acceptance path
is one note through ``POST /v1/extract``, its escalated fields through
``POST /v1/review`` with an audit that moves ``alpha_t``, and the health probes
around them. A replay test seeds the recording cache and proves offline mode
serves without ever constructing a provider client.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cdi.code import (
    CodeEntry,
    TableSource,
    Terminology,
    build_coder,
    write_artifact,
)
from cdi.conformal.quality import QUALITY_PROXY_VERSION, QualityBucket
from cdi.conformal.scores import SCORE_VERSION
from cdi.extract import CriticalityStratum, DocumentExtraction, Language
from cdi.extract.cache import ReplayCache, cache_key
from cdi.extract.llm import (
    SCHEMA_NAME,
    ExtractionError,
    ProviderField,
    ProviderPayload,
    build_messages,
    extraction_json_schema,
)
from cdi.observe.cost import CallLedger, CallUsage
from cdi.observe.registry import (
    BundleArtifact,
    BundleError,
    LoadedBundle,
    MondrianQuantiles,
    PipelineBundle,
    PromptHashes,
    QualityProxyConfig,
    StratumQuantile,
    bundle_digest,
)
from cdi.review import (
    DecisionInput,
    ReviewError,
    ReviewLabel,
    apply_decisions,
    build_queue,
)
from cdi.serve.app import create_app
from cdi.serve.logging import JsonFormatter
from cdi.serve.settings import ServiceSettings
from cdi.serve.state import OnlineACI, ReviewStore, calibration_from_bundle

FIXTURES = Path(__file__).parent / "fixtures"
TEXT = (FIXTURES / "discharge_summary_es.txt").read_text(encoding="utf-8")
EXTRACTION = DocumentExtraction.model_validate(
    json.loads((FIXTURES / "extraction_es.json").read_text(encoding="utf-8"))
)
MODEL_ID = "scripted/test-model"
BUNDLE_VERSION = "7"
ALPHA = 0.1
THRESHOLD = 0.05
TEST_API_KEY = "test-api-key-not-a-secret"
_DEFAULT_CLIENT = object()


def _provider_payload(extraction: DocumentExtraction) -> str:
    """Render an extraction as the flat provider payload the client returns."""
    fields = [
        ProviderField(
            resource_type=row.resource_type,
            field_path=row.field_path,
            occurrence_index=row.occurrence_index,
            presence=row.presence,
            value=row.value,
            evidence_text=None if row.evidence is None else row.evidence.text,
        )
        for row in extraction.fields
    ]
    return ProviderPayload(fields=fields).model_dump_json()


PAYLOAD = _provider_payload(EXTRACTION)


def _quantiles(threshold: float) -> MondrianQuantiles:
    """Return four calibrated quantiles at one threshold."""
    return MondrianQuantiles(
        quality_threshold=0.5,
        score_version=SCORE_VERSION,
        strata=tuple(
            StratumQuantile(
                quality=quality,
                criticality=criticality,
                threshold=threshold,
                fields=10,
            )
            for quality in QualityBucket
            for criticality in CriticalityStratum
        ),
    )


def _bundle(
    *, threshold: float = THRESHOLD, model_id: str = MODEL_ID
) -> PipelineBundle:
    """Build a valid pipeline bundle for the scripted policy."""
    return PipelineBundle(
        model_id=model_id,
        prompt_hashes=PromptHashes(system="a" * 64, repair="b" * 64),
        schema_version="clinical_document_extraction@test",
        terminology_sha="c" * 64,
        mondrian_quantiles=_quantiles(threshold),
        conformal_alpha=ALPHA,
        non_critical_alpha=None,
        quality_proxy_config=QualityProxyConfig(
            version=QUALITY_PROXY_VERSION,
            threshold=0.5,
            ocr_weight=0.35,
            character_weight=0.35,
            perplexity_weight=0.30,
            duplicate_section_penalty=0.05,
            ocr_scale=15.0,
            character_scale=50.0,
            perplexity_base_bits=3.5,
            perplexity_span_bits=3.0,
            perplexity_min_chars=400,
        ),
        package_version="0.1.0",
        calibration_run="test-run",
        calibration_split="calibration",
    )


def _loaded(bundle: PipelineBundle) -> LoadedBundle:
    """Wrap a bundle in the registry identity the service stamps."""
    return LoadedBundle(
        artifact=BundleArtifact(bundle=bundle, bundle_sha256=bundle_digest(bundle)),
        version=BUNDLE_VERSION,
        alias="production",
        source="tests",
        run_id="run-test",
    )


class StaticLoader:
    """A bundle source that returns one prebuilt bundle."""

    def __init__(self, loaded: LoadedBundle) -> None:
        """Remember the bundle to serve."""
        self.loaded = loaded

    def load(self, *, refresh: bool = False) -> LoadedBundle:
        """Return the static bundle."""
        return self.loaded


class FailingLoader:
    """A bundle source whose alias does not resolve."""

    def load(self, *, refresh: bool = False) -> LoadedBundle:
        """Raise the registry error readiness must translate to 503."""
        raise BundleError("no @production bundle is registered")


@dataclass
class ScriptedClient:
    """A completion client that returns one recorded payload."""

    payload: str = PAYLOAD
    model: str = MODEL_ID
    ledger: CallLedger = field(default_factory=CallLedger)
    calls: int = 0

    def complete(
        self,
        *,
        messages: Any,
        response_schema: Any,
        schema_name: str,
    ) -> str:
        """Return the payload and meter the call."""
        self.calls += 1
        self.ledger.record(CallUsage(model=self.model, milliseconds=1.0))
        return self.payload


@dataclass
class FailingProviderClient(ScriptedClient):
    """A completion client whose provider call always fails."""

    payload: str = PAYLOAD
    model: str = MODEL_ID

    def complete(
        self,
        *,
        messages: Any,
        response_schema: Any,
        schema_name: str,
    ) -> str:
        """Raise the adapter's transport error."""
        raise ExtractionError("provider is down")


@dataclass
class SlowClient(ScriptedClient):
    """A completion client slower than the request budget."""

    delay: float = 0.2

    def complete(
        self,
        *,
        messages: Any,
        response_schema: Any,
        schema_name: str,
    ) -> str:
        """Sleep before returning, so the request timeout fires."""
        time.sleep(self.delay)
        return super().complete(
            messages=messages,
            response_schema=response_schema,
            schema_name=schema_name,
        )


@dataclass
class CostedClient(ScriptedClient):
    """A client that records one priced live call per completion."""

    cost_usd: float = 1.0

    def complete(
        self,
        *,
        messages: Any,
        response_schema: Any,
        schema_name: str,
    ) -> str:
        """Return the payload and meter a known USD cost."""
        self.calls += 1
        self.ledger.record(
            CallUsage(
                model=self.model,
                milliseconds=1.0,
                cost_usd=self.cost_usd,
            )
        )
        return self.payload


def _settings(tmp_path: Path, **overrides: Any) -> ServiceSettings:
    """Build deterministic settings rooted in the test's temporary directory."""
    values: dict[str, Any] = {
        "demo_mode": "live",
        "bundle_alias": "production",
        "cache_dir": tmp_path / "cache",
        "review_dir": tmp_path / "reviews",
        "state_dir": tmp_path / "state",
        "request_timeout": 5.0,
        "llm_timeout": 1.0,
        "max_document_chars": 200_000,
        "log_level": "WARNING",
        "log_json": False,
        "api_keys": (),
    }
    values.update(overrides)
    return ServiceSettings(**values)


def _app(
    tmp_path: Path,
    *,
    client: Any = _DEFAULT_CLIENT,
    loader: Any = None,
    coder: Any = None,
    trace_sink: Any = None,
    threshold: float = THRESHOLD,
    model_id: str = MODEL_ID,
    send_api_key: bool = True,
    **settings: Any,
) -> TestClient:
    """Build an app whose dependencies are all fakes.

    ``client=None`` means "let the app build its own client", which is how the
    missing-key readiness case is exercised. Unless a test overrides them, the
    app gets one API key and the client sends it by default so the existing
    serving tests exercise the guarded live path.
    """
    if "api_keys" not in settings:
        settings["api_keys"] = (TEST_API_KEY,)
    injected = ScriptedClient() if client is _DEFAULT_CLIENT else client
    app = create_app(
        settings=_settings(tmp_path, **settings),
        loader=loader
        or StaticLoader(_loaded(_bundle(threshold=threshold, model_id=model_id))),
        client=injected,
        coder=coder,
        trace_sink=trace_sink,
    )
    headers: dict[str, str] = {}
    keys = settings["api_keys"]
    if send_api_key and keys:
        headers["X-API-Key"] = keys[0]
    return TestClient(app, headers=headers)


def _extract(
    client: TestClient,
    *,
    text: str = TEXT,
    document_id: str = "syn-es-000123",
    headers: dict[str, str] | None = None,
):
    """Run the fixture note through the extraction endpoint."""
    return client.post(
        "/v1/extract",
        json={"document_id": document_id, "language": "es", "text": text},
        headers=headers,
    )


def _instance(item: dict[str, Any]) -> dict[str, Any]:
    """Return the decision identity of a JSON queue item."""
    claim = item["claim"]
    return {
        "resource_type": claim["resource_type"],
        "field_path": claim["field_path"],
        "occurrence_index": claim["occurrence_index"],
    }


def _review_payload(
    review_id: str,
    queue: dict[str, Any],
    *,
    audits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Accept every escalated field, with one edit, one reject and audits."""
    escalated = queue["escalated"]
    auto = queue["auto_accepted"]
    decisions: list[dict[str, Any]] = []
    for index, item in enumerate(escalated):
        decision = {**_instance(item), "action": "accept"}
        if index == 1:
            decision = {**_instance(item), "action": "reject"}
        elif index == 2 and item["claim"]["evidence"] is not None:
            decision = {
                **_instance(item),
                "action": "edit",
                "presence": item["claim"]["presence"],
                "value": item["claim"]["value"],
                "evidence": item["claim"]["evidence"]["text"],
            }
        decisions.append(decision)
    selected = audits
    if selected is None:
        selected = [{**_instance(item), "correct": True} for item in auto[:1]] + [
            {**_instance(item), "correct": False} for item in auto[1:2]
        ]
    return {
        "review_id": review_id,
        "reviewer": "test-reviewer",
        "decisions": decisions,
        "audits": selected,
    }


def test_extract_returns_fhir_and_opens_a_review_ticket(tmp_path: Path) -> None:
    """A note yields a validated record, an envelope and a pending ticket."""
    with _app(tmp_path) as client:
        response = _extract(client)

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["bundle_version"] == BUNDLE_VERSION
        assert body["alpha_t"] == pytest.approx(ALPHA)
        assert body["extraction"]["document_id"] == "syn-es-000123"
        assert body["fhir"]["patient"]["name"]
        assert body["review"]["required"] is True
        assert body["review"]["escalated"] > 0
        assert body["review"]["review_id"]

        listing = client.get("/v1/review").json()
        assert listing["count"] == 1
        ticket = listing["tickets"][0]
        assert ticket["review_id"] == body["review"]["review_id"]
        assert ticket["status"] == "pending"

        detail = client.get(f"/v1/review/{ticket['review_id']}")
        assert detail.status_code == 200
        assert len(detail.json()["queue"]["escalated"]) == body["review"]["escalated"]


def test_review_persists_verdicts_and_updates_alpha(tmp_path: Path) -> None:
    """Accept/edit/reject are persisted and an audit moves the ACI budget."""
    with _app(tmp_path) as client:
        extracted = _extract(client).json()
        review_id = extracted["review"]["review_id"]
        queue = client.get(f"/v1/review/{review_id}").json()["queue"]

        response = client.post(
            "/v1/review",
            json=_review_payload(review_id, queue),
        )

        assert response.status_code == 200, response.text
        body = response.json()
        summary = body["review"]["summary"]
        assert summary["edited"] == 1
        assert summary["rejected"] == 1
        assert summary["accepted"] == summary["escalated"] - 2
        assert body["aci"]["audited"] == 2
        assert body["aci"]["audited_wrong"] == 1
        assert body["aci"]["updated"] is True
        assert body["aci"]["alpha_after"] < body["aci"]["alpha_before"]
        assert body["review"]["labels"]

        artifact = tmp_path / "reviews" / review_id / "review.json"
        assert artifact.exists()
        persisted = json.loads(artifact.read_text(encoding="utf-8"))
        assert persisted["summary"]["edited"] == 1

        assert client.get("/v1/review").json()["count"] == 0
        assert client.get("/v1/review?status=all").json()["count"] == 1
        assert client.get("/v1/review?status=completed").json()["count"] == 1
        assert (
            client.get(f"/v1/review/{review_id}").json()["ticket"]["status"]
            == "completed"
        )

        again = client.post("/v1/review", json=_review_payload(review_id, queue))
        assert again.status_code == 409


def test_review_without_audits_holds_alpha(tmp_path: Path) -> None:
    """A review with no audited accepted field records a window but holds alpha."""
    with _app(tmp_path) as client:
        extracted = _extract(client).json()
        review_id = extracted["review"]["review_id"]
        queue = client.get(f"/v1/review/{review_id}").json()["queue"]

        response = client.post(
            "/v1/review",
            json=_review_payload(review_id, queue, audits=[]),
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["aci"]["audited"] == 0
        assert body["aci"]["observed_loss"] is None
        assert body["aci"]["updated"] is False
        assert body["aci"]["alpha_after"] == body["aci"]["alpha_before"]


def test_metrics_expose_sre_llm_and_contract_signals(tmp_path: Path) -> None:
    """One extract and review populate every dashboard family, and not scrapes."""
    with _app(tmp_path) as client:
        extracted = _extract(client).json()
        review_id = extracted["review"]["review_id"]
        queue = client.get(f"/v1/review/{review_id}").json()["queue"]
        assert (
            client.post(
                "/v1/review", json=_review_payload(review_id, queue)
            ).status_code
            == 200
        )

        response = client.get("/metrics")

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        text = response.text
        assert 'route="/v1/extract",status="200"' in text
        assert 'route="/v1/review",status="200"' in text
        assert 'route="/metrics"' not in text
        assert 'cdi_documents_total{language="es",outcome="extracted"} 1.0' in text
        assert 'cdi_schema_valid_total{valid="true"} 1.0' in text
        assert 'cdi_llm_calls_total{cached="false",model="scripted/test-model"}' in text
        assert 'cdi_review_tickets_total{status="opened"} 1.0' in text
        assert 'cdi_review_tickets_total{status="completed"} 1.0' in text
        assert 'cdi_review_verdicts_total{action="accept"' in text
        assert "cdi_coverage_fields_total{stratum=" in text
        assert 'cdi_aci_updates_total{updated="true"} 1.0' in text
        assert (
            'cdi_policy_info{bundle_version="7",model="scripted/test-model"} 1.0'
            in text
        )
        assert "cdi_aci_alpha_t " in text
        assert "cdi_review_pending 0.0" in text
        assert "cdi_drift_observations 1.0" in text
        assert "cdi_drift_reference_documents 600.0" in text


def test_health_probes_do_not_enter_the_sre_metrics(tmp_path: Path) -> None:
    """A probe is not workload; a frequent healthcheck must not skew p50/p99."""
    with _app(tmp_path) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200

        text = client.get("/metrics").text

    assert 'route="/health' not in text
    assert "cdi_http_requests_total{" not in text
    assert "cdi_http_request_duration_seconds_count{" not in text
    # Readiness still publishes the queue depth, which is a gauge, not traffic.
    assert "cdi_review_pending 0.0" in text


def test_metrics_count_a_failed_extraction_without_a_document(tmp_path: Path) -> None:
    """A provider outage still appears in the error and document counters."""
    with _app(tmp_path, client=FailingProviderClient()) as client:
        assert _extract(client).status_code == 502

        text = client.get("/metrics").text

        assert 'route="/v1/extract",status="502"' in text
        assert 'cdi_documents_total{language="es",outcome="failed"} 1.0' in text
        assert 'cdi_schema_valid_total{valid="false"} 1.0' in text


def test_extract_without_escalation_opens_no_ticket(tmp_path: Path) -> None:
    """A permissive calibration auto-accepts everything and opens no queue."""
    with _app(tmp_path, threshold=1.0) as client:
        body = _extract(client).json()

        assert body["review"]["required"] is False
        assert body["review"]["review_id"] is None
        assert body["review"]["escalated"] == 0
        assert client.get("/v1/review").json()["count"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"document_id": "doc-1", "language": "fr", "text": "nota"},
        {"document_id": "doc-1", "language": "es", "text": ""},
        {"document_id": "", "language": "es", "text": "nota"},
        {"language": "es", "text": "nota"},
    ],
)
def test_extract_rejects_invalid_bodies_with_422(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    """A malformed request is a validation error, never a provider call."""
    with _app(tmp_path) as client:
        response = client.post("/v1/extract", json=payload)
        assert response.status_code == 422


def test_extract_rejects_an_unparseable_document_with_422(tmp_path: Path) -> None:
    """A response that cannot become an extraction is the document's problem."""
    with _app(tmp_path, client=ScriptedClient(payload="{}")) as client:
        response = _extract(client)
        assert response.status_code == 422
        assert "no fields" in response.json()["detail"]


def test_extract_reports_a_provider_outage_as_502(tmp_path: Path) -> None:
    """A transport failure is an outage, not a malformed document."""
    with _app(tmp_path, client=FailingProviderClient()) as client:
        response = _extract(client)
        assert response.status_code == 502
        assert "provider is down" in response.json()["detail"]


def test_extract_rejects_a_document_over_the_size_limit(tmp_path: Path) -> None:
    """The configured document cap is enforced before a provider call."""
    with _app(tmp_path, max_document_chars=5) as client:
        response = _extract(client)
        assert response.status_code == 413


def test_review_rejects_unknown_field_with_422(tmp_path: Path) -> None:
    """A verdict for an auto-accepted field is not silently applied."""
    with _app(tmp_path) as client:
        extracted = _extract(client).json()
        review_id = extracted["review"]["review_id"]
        queue = client.get(f"/v1/review/{review_id}").json()["queue"]
        auto = queue["auto_accepted"][0]
        payload = {
            "review_id": review_id,
            "reviewer": "test-reviewer",
            "decisions": [
                {
                    "resource_type": auto["claim"]["resource_type"],
                    "field_path": auto["claim"]["field_path"],
                    "occurrence_index": auto["claim"]["occurrence_index"],
                    "action": "accept",
                }
            ],
        }
        response = client.post("/v1/review", json=payload)
        assert response.status_code == 422
        assert "not escalated" in response.json()["detail"]


def test_review_rejects_audit_for_escalated_field_with_422(tmp_path: Path) -> None:
    """An audit must name an auto-accepted field, not a reviewed one."""
    with _app(tmp_path) as client:
        extracted = _extract(client).json()
        review_id = extracted["review"]["review_id"]
        queue = client.get(f"/v1/review/{review_id}").json()["queue"]
        escalated = queue["escalated"][0]
        payload = _review_payload(
            review_id,
            queue,
            audits=[
                {
                    "resource_type": escalated["claim"]["resource_type"],
                    "field_path": escalated["claim"]["field_path"],
                    "occurrence_index": escalated["claim"]["occurrence_index"],
                    "correct": True,
                }
            ],
        )
        response = client.post("/v1/review", json=payload)
        assert response.status_code == 422
        assert "not auto-accepted" in response.json()["detail"]


def test_review_unknown_id_is_404(tmp_path: Path) -> None:
    """An unknown ticket is a not-found, not a validation error."""
    with _app(tmp_path) as client:
        assert client.get("/v1/review/rev-missing").status_code == 404
        response = client.post(
            "/v1/review",
            json={"review_id": "rev-missing", "reviewer": "x", "decisions": []},
        )
        assert response.status_code == 404


def test_review_write_failure_is_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk failure is not reported as a client conflict."""
    with _app(tmp_path) as client:
        extracted = _extract(client).json()
        review_id = extracted["review"]["review_id"]
        queue = client.get(f"/v1/review/{review_id}").json()["queue"]

        def fail(*args: Any, **kwargs: Any) -> None:
            raise ReviewError("disk full")

        monkeypatch.setattr(client.app.state.cdi.review_store, "complete", fail)
        response = client.post("/v1/review", json=_review_payload(review_id, queue))
        assert response.status_code == 503
        assert "disk full" in response.json()["detail"]


def test_health_probes_report_liveness_and_readiness(tmp_path: Path) -> None:
    """Liveness is unconditional; readiness carries the active policy."""
    with _app(tmp_path) as client:
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "ok"

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        body = ready.json()
        assert body["status"] == "ready"
        assert body["bundle_version"] == BUNDLE_VERSION
        assert body["alpha_t"] == pytest.approx(ALPHA)
        assert body["pending_reviews"] == 0


def test_health_ready_is_503_when_the_bundle_is_missing(tmp_path: Path) -> None:
    """An unresolvable alias fails readiness and every serving endpoint."""
    with _app(tmp_path, loader=FailingLoader()) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "not_ready"
        assert "unavailable" in ready.json()["error"]
        assert _extract(client).status_code == 503


def test_health_ready_is_503_when_live_mode_has_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live mode without the provider key reports not-ready instead of crashing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with _app(
        tmp_path,
        client=None,
        model_id="gemini/gemini-2.5-flash",
    ) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "not_ready"


def test_extract_timeout_returns_504(tmp_path: Path) -> None:
    """A provider slower than the request budget is a gateway timeout."""
    slow = SlowClient(delay=0.2)
    with _app(tmp_path, client=slow, request_timeout=0.01) as client:
        response = _extract(client)
        assert response.status_code == 504
        text = client.get("/metrics").text

    # The abandoned thread never returned, but the request did spend an
    # attempt; zero would contradict the call ledger.
    assert "cdi_extraction_attempts_total 1.0" in text
    assert 'cdi_schema_valid_total{valid="false"} 1.0' in text


def test_health_ready_rejects_an_empty_replay_cache(tmp_path: Path) -> None:
    """An empty replay mount fails readiness instead of every note."""
    app = create_app(
        settings=_settings(
            tmp_path,
            demo_mode="replay",
            cache_dir=tmp_path / "cache",
        ),
        loader=StaticLoader(_loaded(_bundle())),
    )
    with TestClient(app) as client:
        ready = client.get("/health/ready")

    assert ready.status_code == 503
    assert "no recorded responses" in ready.json()["error"]


def test_replay_mode_serves_the_recording_without_a_provider(tmp_path: Path) -> None:
    """Replay mode reads the cache and a miss is a 503, never a live call."""
    cache_dir = tmp_path / "cache"
    key = cache_key(
        model=MODEL_ID,
        messages=build_messages(TEXT, Language.ES),
        response_schema=extraction_json_schema(),
        schema_name=SCHEMA_NAME,
        temperature=0.0,
    )
    ReplayCache(directory=cache_dir).write(key, PAYLOAD)

    app = create_app(
        settings=_settings(tmp_path, demo_mode="replay", cache_dir=cache_dir),
        loader=StaticLoader(_loaded(_bundle())),
    )
    with TestClient(app) as client:
        response = _extract(client)
        assert response.status_code == 200, response.text
        assert response.json()["demo_mode"] == "replay"
        assert response.json()["extraction"]["document_id"] == "syn-es-000123"

        miss = _extract(client, text="Una nota que no está grabada.")
        assert miss.status_code == 503
        assert "replay mode" in miss.json()["detail"]


def test_aci_state_survives_a_restart_and_resets_on_a_new_bundle(
    tmp_path: Path,
) -> None:
    """The persisted alpha_t belongs to one bundle version, not to the process."""
    queue = build_queue(TEXT, EXTRACTION, calibration_from_bundle(_bundle()))
    auto = queue.auto_accepted[0].claim
    audit = ReviewLabel(
        resource_type=auto.resource_type,
        field_path=auto.field_path,
        occurrence_index=auto.occurrence_index,
        correct=False,
    )
    controller = OnlineACI.open(
        bundle_version=BUNDLE_VERSION,
        target_alpha=ALPHA,
        state_dir=tmp_path / "state",
    )
    update = controller.observe(
        review_id="rev-persist",
        document_id=queue.document_id,
        queue=queue,
        audits=[audit],
    )
    assert update.updated is True
    assert controller.alpha < ALPHA

    reopened = OnlineACI.open(
        bundle_version=BUNDLE_VERSION,
        target_alpha=ALPHA,
        state_dir=tmp_path / "state",
    )
    assert reopened.alpha == pytest.approx(controller.alpha)
    assert len(reopened.windows) == 1

    promoted = OnlineACI.open(
        bundle_version="8",
        target_alpha=ALPHA,
        state_dir=tmp_path / "state",
    )
    assert promoted.alpha == pytest.approx(ALPHA)
    assert promoted.windows == []


def test_json_formatter_keeps_request_fields_at_the_top_level() -> None:
    """The access line is queryable JSON, not a formatted sentence."""
    record = logging.LogRecord(
        "cdi.serve.access",
        logging.INFO,
        __file__,
        1,
        "request",
        (),
        None,
    )
    record.request_id = "abc123"
    record.method = "POST"
    record.status = 422

    payload = json.loads(JsonFormatter().format(record))

    assert payload["logger"] == "cdi.serve.access"
    assert payload["message"] == "request"
    assert payload["request_id"] == "abc123"
    assert payload["status"] == 422
    assert payload["timestamp"]


def test_demo_index_serves_static_workbench_html(tmp_path: Path) -> None:
    """GET / serves the self-contained interactive demo UI without 404."""
    with _app(tmp_path) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert "Clinical Document Intelligence" in html
    assert "Synthetic data only" in html
    assert "/v1/variants" in html
    assert "/v1/demo-notes" in html
    assert "/v1/extract" in html
    assert "/v1/extract/file" in html
    assert "/v1/review" in html
    assert "40.8%" in html
    assert "0.895 AUC" in html
    assert "CIE-10-ES" in html
    assert "trace_id" in html


def test_demo_notes_loads_v2_prose_fixture_with_aemps_names(tmp_path: Path) -> None:
    """load_demo_notes surfaces an optional V2-08 Spanish prose fixture."""
    from cdi.serve.variants import load_demo_notes

    prose_text = (
        "Epicrisis de alta\n\nPaciente: Ana Ruiz. Sexo: mujer. "
        "Fecha de nacimiento: 01/04/1970.\n\n"
        "Tratamiento al alta: se prescribe fenoximetilpenicilina; amlodipino.\n"
    )
    prose_fixture = tmp_path / "prose_fixture.json"
    prose_fixture.write_text(
        json.dumps(
            {
                "format": 1,
                "model_id": MODEL_ID,
                "documents": [
                    {
                        "document_id": "syn-es-prose-demo",
                        "language": "es",
                        "text": prose_text,
                        "truth": [],
                        "prediction": {"fields": []},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"
    key = cache_key(
        model=MODEL_ID,
        messages=build_messages(prose_text, Language.ES),
        response_schema=extraction_json_schema(),
        schema_name=SCHEMA_NAME,
        temperature=0.0,
    )
    ReplayCache(directory=cache_dir).write(key, PAYLOAD)

    resp = load_demo_notes(
        _settings(tmp_path, demo_mode="replay", cache_dir=cache_dir),
        model_id=MODEL_ID,
        prose_fixture_override=prose_fixture,
    )
    prose_notes = [n for n in resp.notes if n.split_variant == "prose"]
    assert len(prose_notes) == 1
    assert prose_notes[0].document_id == "syn-es-prose-demo"
    assert prose_notes[0].label == "ES · Prose (AEMPS)"
    assert prose_notes[0].cached is True
    assert "fenoximetilpenicilina" in prose_notes[0].text


def test_demo_notes_returns_preloaded_degraded_and_clean_replay_fixtures(
    tmp_path: Path,
) -> None:
    """GET /v1/demo-notes surfaces synthetic (degraded/clean/prose) + CodiEsp deploy fixtures."""
    deploy_cache = (
        Path(__file__).resolve().parents[1] / "evals" / "deploy" / "cache" / "llm"
    )
    with _app(
        tmp_path,
        demo_mode="replay",
        cache_dir=deploy_cache,
        model_id="deepseek/deepseek-flash",
    ) as client:
        response = client.get("/v1/demo-notes")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["demo_mode"] == "replay"
    assert body["real_available"] is True
    notes = body["notes"]
    syn_notes = [n for n in notes if n["domain"] == "synthetic"]
    real_notes = [n for n in notes if n["domain"] == "real"]
    assert [(n["language"], n["split_variant"]) for n in syn_notes] == [
        ("es", "degraded"),
        ("en", "degraded"),
        ("es", "clean"),
        ("en", "clean"),
        ("es", "prose"),
    ]
    assert len(real_notes) == 5
    assert all(n["extraction_mode"] == "diagnosis_only" for n in real_notes)
    assert all(note["cached"] is True for note in notes)
    assert all(note["text"].strip() for note in notes)


def test_demo_notes_falls_back_to_smoke_note_when_only_smoke_cache_present(
    tmp_path: Path,
) -> None:
    """Default Compose mounts only the smoke cache, so it should appear as cached."""
    smoke_cache = (
        Path(__file__).resolve().parents[1] / "evals" / "smoke" / "cache" / "llm"
    )
    with _app(
        tmp_path,
        demo_mode="replay",
        cache_dir=smoke_cache,
        model_id="deepseek/deepseek-flash",
    ) as client:
        response = client.get("/v1/demo-notes")

    assert response.status_code == 200, response.text
    notes = response.json()["notes"]
    assert notes[0]["document_id"] == "smoke-degraded-note"
    assert notes[0]["cached"] is True


def test_variants_endpoint_lists_all_seven_with_decoupled_calibrated_default(
    tmp_path: Path,
) -> None:
    """GET /v1/variants advertises all 7 variants and defaults to the best policy."""
    with _app(tmp_path) as client:
        response = client.get("/v1/variants")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["default_variant"] == "calibrated-mondrian-decoupled"
    assert body["calibrated_auc"] > 0.90
    ids = [row["id"] for row in body["variants"]]
    assert ids == [
        "calibrated-mondrian-decoupled",
        "calibrated-mondrian",
        "calibrated-global",
        "heuristic-mondrian",
        "b2-raw",
        "b1-zeroshot",
        "b0-regex",
    ]
    assert all(row["available"] is True for row in body["variants"])


@pytest.mark.parametrize(
    ("variant", "expected_scorer", "expect_zero_escalations"),
    [
        ("calibrated-mondrian-decoupled", "calibrated-lr-v1", False),
        ("calibrated-mondrian", "calibrated-lr-v1", False),
        ("calibrated-global", "calibrated-lr-v1", False),
        ("heuristic-mondrian", "heuristic-v1", False),
        ("b2-raw", "heuristic-v1", True),
        ("b1-zeroshot", "heuristic-v1", True),
    ],
)
def test_extract_supports_all_llm_variants(
    tmp_path: Path,
    variant: str,
    expected_scorer: str,
    expect_zero_escalations: bool,
) -> None:
    """Every LLM + conformal variant runs through POST /v1/extract cleanly."""
    with _app(tmp_path) as client:
        response = client.post(
            "/v1/extract",
            json={
                "document_id": "syn-es-000123",
                "language": "es",
                "text": TEXT,
                "variant": variant,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["variant"] == variant
    assert body["scorer"] == expected_scorer
    assert len(body["items"]) == body["review"]["fields"]
    if expect_zero_escalations:
        assert body["review"]["escalated"] == 0
        assert body["review"]["review_id"] is None


def test_b0_regex_variant_runs_without_calling_the_llm_client(tmp_path: Path) -> None:
    """B0 extracts deterministically with zero provider/cache calls."""
    scripted = ScriptedClient()
    with _app(tmp_path, client=scripted) as client:
        response = client.post(
            "/v1/extract",
            json={
                "document_id": "syn-es-b0",
                "language": "es",
                "text": TEXT,
                "variant": "b0-regex",
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["variant"] == "b0-regex"
    assert body["extraction"]["fields"]
    assert scripted.calls == 0


def test_real_codiesp_fixture_loads_and_extracts_in_diagnosis_only_mode(
    tmp_path: Path,
) -> None:
    """A mounted local CodiEsp manifest surfaces real prose and runs OOD conformal."""
    real_text = (
        "Varón de 64 años con antecedente de hipertensión arterial que acude por "
        "neumonía adquirida en la comunidad."
    )
    span_text = "neumonía adquirida en la comunidad"
    span_start = real_text.index(span_text)
    real_fixture = tmp_path / "codiesp_fixture.json"
    real_fixture.write_text(
        json.dumps(
            {
                "format": 1,
                "documents": [
                    {
                        "document_id": "S0004-06142005000900014-1",
                        "language": "es",
                        "label": "CodiEsp · S0004-0614",
                        "extraction_mode": "diagnosis_only",
                        "text": real_text,
                        "gold_codes": ["J18.9", "I10"],
                        "prediction": {
                            "document_id": "S0004-06142005000900014-1",
                            "language": "es",
                            "fields": [
                                {
                                    "resource_type": "Condition",
                                    "field_path": "code",
                                    "occurrence_index": 0,
                                    "presence": "present",
                                    "value": span_text,
                                    "evidence": {
                                        "text": span_text,
                                        "start": span_start,
                                        "end": span_start + len(span_text),
                                    },
                                }
                            ],
                        },
                        "coding": [
                            {
                                "occurrence_index": 0,
                                "mention": span_text,
                                "context": real_text,
                                "candidates": [
                                    {
                                        "rank": 1,
                                        "code": "J18.9",
                                        "description": "Neumonía, microorganismo no especificado",
                                        "score": 1.0,
                                    }
                                ],
                                "codes": ["J18.9"],
                                "top_code": "J18.9",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with _app(tmp_path, real_fixture_path=real_fixture) as client:
        notes_resp = client.get("/v1/demo-notes")
        assert notes_resp.status_code == 200
        notes_body = notes_resp.json()
        assert notes_body["real_available"] is True
        real_notes = [n for n in notes_body["notes"] if n["domain"] == "real"]
        assert len(real_notes) == 1
        assert real_notes[0]["extraction_mode"] == "diagnosis_only"
        assert real_notes[0]["gold_codes"] == ["J18.9", "I10"]

        ext_resp = client.post(
            "/v1/extract",
            json={
                "document_id": "S0004-06142005000900014-1",
                "language": "es",
                "text": real_text,
                "variant": "calibrated-mondrian-decoupled",
                "extraction_mode": "diagnosis_only",
            },
        )
        assert ext_resp.status_code == 200, ext_resp.text
        ext_body = ext_resp.json()
        assert ext_body["extraction_mode"] == "diagnosis_only"
        assert ext_body["variant"] == "calibrated-mondrian-decoupled"
        assert ext_body["scorer"] == "calibrated-lr-v1"
        assert ext_body["fhir"] == {}
        assert len(ext_body["items"]) == 1
        assert ext_body["items"][0]["claim"]["resource_type"] == "Condition"
        assert ext_body["coding"][0]["top_code"] == "J18.9"


def test_extract_response_includes_per_field_items_when_all_auto_accepted(
    tmp_path: Path,
) -> None:
    """Even with zero escalations, POST /v1/extract carries per-field items."""
    with _app(tmp_path, threshold=1.0) as client:
        body = _extract(client).json()

    assert body["review"]["review_id"] is None
    assert len(body["items"]) == body["review"]["fields"]
    assert all(item["escalated"] is False for item in body["items"])
    assert all(
        "score" in item and "quality" in item and "criticality" in item
        for item in body["items"]
    )


def test_file_upload_pdf_runs_end_to_end_extract_review_fhir(
    tmp_path: Path,
) -> None:
    """The offline scanned PDF fixture runs extract -> review -> FHIR."""
    pdf = FIXTURES / "scanned_discharge_summary_es.pdf"
    with _app(tmp_path) as client:
        response = client.post(
            "/v1/extract/file",
            files={
                "file": (
                    "scanned_discharge_summary_es.pdf",
                    pdf.read_bytes(),
                    "application/pdf",
                )
            },
            data={"document_id": "syn-es-000123", "language": "es"},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["ingestion"]["source_format"] == "pdf"
        assert body["ingestion"]["engine"] == "stdlib-pdf"
        assert body["ingestion"]["scanned"] is True
        assert body["ingestion"]["ocr_confidence"] == pytest.approx(0.93)
        assert body["source_text"].strip() == TEXT.strip()
        # OCR confidence 0.93 lowers the clean note's score from 1.0 to ~0.9755.
        assert 0.97 < body["review"]["quality_score"] < 0.98
        assert body["extraction"]["document_id"] == "syn-es-000123"
        assert body["fhir"]["patient"]["name"]
        assert body["review"]["required"] is True
        review_id = body["review"]["review_id"]
        assert review_id

        queue = client.get(f"/v1/review/{review_id}").json()["queue"]
        reviewed = client.post(
            "/v1/review",
            json=_review_payload(review_id, queue),
        )
        assert reviewed.status_code == 200, reviewed.text
        assert reviewed.json()["review"]["summary"]["fields"] == len(
            queue["escalated"]
        ) + len(queue["auto_accepted"])
        assert (tmp_path / "reviews" / review_id / "review.json").is_file()


def test_file_upload_rejects_corrupt_pdf(tmp_path: Path) -> None:
    """A non-PDF masquerading as a PDF is a 422, not a 500."""
    with _app(tmp_path) as client:
        response = client.post(
            "/v1/extract/file",
            files={"file": ("broken.pdf", b"not a pdf", "application/pdf")},
            data={"document_id": "broken"},
        )

    assert response.status_code == 422
    assert "PDF" in response.json()["detail"]


def test_pending_review_survives_restart_and_completes(tmp_path: Path) -> None:
    """Pending tickets and completed state live in the shared store, not RAM."""
    settings = _settings(tmp_path, api_keys=(TEST_API_KEY,))
    bundle = _loaded(_bundle())
    auth = {"X-API-Key": TEST_API_KEY}

    with TestClient(
        create_app(
            settings=settings,
            loader=StaticLoader(bundle),
            client=ScriptedClient(),
        ),
        headers=auth,
    ) as first:
        extracted = _extract(first).json()
        review_id = extracted["review"]["review_id"]
        assert review_id is not None
        queue = first.get(f"/v1/review/{review_id}").json()["queue"]

    with TestClient(
        create_app(
            settings=settings,
            loader=StaticLoader(bundle),
            client=ScriptedClient(),
        ),
        headers=auth,
    ) as second:
        listing = second.get("/v1/review").json()
        assert listing["count"] == 1
        assert listing["tickets"][0]["review_id"] == review_id
        detail = second.get(f"/v1/review/{review_id}")
        assert detail.status_code == 200
        assert len(detail.json()["queue"]["escalated"]) == len(queue["escalated"])

        response = second.post(
            "/v1/review",
            json=_review_payload(review_id, queue, audits=[]),
        )
        assert response.status_code == 200, response.text

    with TestClient(
        create_app(
            settings=settings,
            loader=StaticLoader(bundle),
            client=ScriptedClient(),
        ),
        headers=auth,
    ) as third:
        assert third.get("/v1/review").json()["count"] == 0
        completed = third.get("/v1/review?status=completed").json()
        assert completed["count"] == 1
        detail = third.get(f"/v1/review/{review_id}").json()
        assert detail["ticket"]["status"] == "completed"
        assert detail["review"]["reviewer"] == "test-reviewer"


def test_concurrent_review_submissions_have_one_winner(tmp_path: Path) -> None:
    """Two replicas racing to complete one ticket yield one 200 and one 409."""
    settings = _settings(tmp_path, api_keys=(TEST_API_KEY,))
    bundle = _loaded(_bundle())
    auth = {"X-API-Key": TEST_API_KEY}
    first_app = create_app(
        settings=settings,
        loader=StaticLoader(bundle),
        client=ScriptedClient(),
    )
    second_app = create_app(
        settings=settings,
        loader=StaticLoader(bundle),
        client=ScriptedClient(),
    )
    with (
        TestClient(first_app, headers=auth) as first,
        TestClient(second_app, headers=auth) as second,
    ):
        extracted = _extract(first).json()
        review_id = extracted["review"]["review_id"]
        queue = first.get(f"/v1/review/{review_id}").json()["queue"]
        payload = _review_payload(review_id, queue, audits=[])
        barrier = threading.Barrier(2)

        def submit(client: TestClient) -> Any:
            barrier.wait()
            return client.post("/v1/review", json=payload)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(submit, (first, second)))

        assert sorted(response.status_code for response in responses) == [200, 409]
        assert first.get("/v1/review").json()["count"] == 0
        assert first.get("/v1/review?status=completed").json()["count"] == 1
        artifact = tmp_path / "reviews" / review_id / "review.json"
        assert artifact.is_file()


def test_concurrent_aci_updates_do_not_lose_windows(tmp_path: Path) -> None:
    """Two workers observing reviews serialize on alpha_t and keep both windows."""
    queue = build_queue(TEXT, EXTRACTION, calibration_from_bundle(_bundle()))
    auto = queue.auto_accepted[0].claim
    audit = ReviewLabel(
        resource_type=auto.resource_type,
        field_path=auto.field_path,
        occurrence_index=auto.occurrence_index,
        correct=False,
    )
    controllers = [
        OnlineACI.open(
            bundle_version=BUNDLE_VERSION,
            target_alpha=ALPHA,
            state_dir=tmp_path / "state",
        )
        for _ in range(2)
    ]
    barrier = threading.Barrier(2)

    def observe(controller: OnlineACI, review_id: str) -> Any:
        barrier.wait()
        return controller.observe(
            review_id=review_id,
            document_id=queue.document_id,
            queue=queue,
            audits=[audit],
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda pair: observe(*pair),
                zip(controllers, ("rev-a", "rev-b"), strict=True),
            )
        )

    reopened = OnlineACI.open(
        bundle_version=BUNDLE_VERSION,
        target_alpha=ALPHA,
        state_dir=tmp_path / "state",
    )
    assert len(reopened.windows) == 2
    assert {window.review_id for window in reopened.windows} == {"rev-a", "rev-b"}
    assert reopened.alpha == pytest.approx(
        min(result.alpha_after for result in results)
    )
    assert max(result.alpha_after for result in results) < ALPHA
    assert {result.alpha_before for result in results} == {
        ALPHA,
        max(result.alpha_after for result in results),
    }


_ACI_WORKER = """
import sys
from pathlib import Path
from time import sleep

from cdi.review import ReviewLabel, ReviewQueue
from cdi.serve.state import OnlineACI

url, queue_path, audit_path, version, target, review_id, go = sys.argv[1:8]
while not Path(go).exists():
    sleep(0.01)
queue = ReviewQueue.model_validate_json(Path(queue_path).read_text(encoding="utf-8"))
audit = ReviewLabel.model_validate_json(
    Path(audit_path).read_text(encoding="utf-8")
)
controller = OnlineACI.open(
    bundle_version=version,
    target_alpha=float(target),
    database_url=url,
)
controller.observe(
    review_id=review_id,
    document_id=queue.document_id,
    queue=queue,
    audits=[audit],
)
"""


_REVIEW_WORKER = """
import sys
from pathlib import Path
from time import sleep

from cdi.review import ReviewedDocument
from cdi.serve.state import ReviewConflictError, ReviewStore

url, review_dir, review_id, review_path, go = sys.argv[1:6]
while not Path(go).exists():
    sleep(0.01)
store = ReviewStore(Path(review_dir), database_url=url)
ticket = store.get(review_id)
review = ReviewedDocument.model_validate_json(
    Path(review_path).read_text(encoding="utf-8")
)
try:
    store.complete(ticket, review)
except ReviewConflictError:
    print("conflict")
else:
    print("ok")
"""


def test_multiple_processes_share_queue_and_aci_transactions(
    tmp_path: Path,
) -> None:
    """Separate OS processes see one queue and serialize ACI updates."""
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(root / "src"), env.get("PYTHONPATH")) if part
    )
    url = f"sqlite:///{tmp_path / 'shared.sqlite3'}"
    review_dir = tmp_path / "reviews"
    queue = build_queue(TEXT, EXTRACTION, calibration_from_bundle(_bundle()))
    decisions = tuple(
        DecisionInput(
            resource_type=item.claim.resource_type,
            field_path=item.claim.field_path,
            occurrence_index=item.claim.occurrence_index,
            action="accept",
        )
        for item in queue.escalated
    )
    review = apply_decisions(
        queue,
        decisions,
        TEXT,
        reviewer="process-reviewer",
        review_id="rev-process",
    )
    queue_path = tmp_path / "queue.json"
    queue_path.write_text(queue.model_dump_json(), encoding="utf-8")
    audit_path = tmp_path / "audit.json"
    auto = queue.auto_accepted[0].claim
    audit = ReviewLabel(
        resource_type=auto.resource_type,
        field_path=auto.field_path,
        occurrence_index=auto.occurrence_index,
        correct=False,
    )
    audit_path.write_text(audit.model_dump_json(), encoding="utf-8")
    review_path = tmp_path / "review.json"
    review_path.write_text(review.model_dump_json(), encoding="utf-8")

    # Seed the schema with a pending ticket that two processes will race on.
    store = ReviewStore(review_dir, database_url=url)
    ticket = store.add(queue=queue, text=TEXT)
    go = tmp_path / "go"
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _ACI_WORKER,
                url,
                str(queue_path),
                str(audit_path),
                BUNDLE_VERSION,
                str(ALPHA),
                f"rev-proc-{index}",
                str(go),
            ],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(3)
    ]
    reviews = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _REVIEW_WORKER,
                url,
                str(review_dir),
                ticket.review_id,
                str(review_path),
                str(go),
            ],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    go.write_text("go\n", encoding="utf-8")
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=60)
        assert proc.returncode == 0, stderr
    outcomes = []
    for proc in reviews:
        stdout, stderr = proc.communicate(timeout=60)
        assert proc.returncode == 0, stderr
        outcomes.append(stdout.strip())
    assert sorted(outcomes) == ["conflict", "ok"]

    reopened_store = ReviewStore(review_dir, database_url=url)
    completed = reopened_store.get(ticket.review_id)
    assert completed.status == "completed"
    assert completed.review is not None
    assert (review_dir / ticket.review_id / "review.json").is_file()
    controller = OnlineACI.open(
        bundle_version=BUNDLE_VERSION,
        target_alpha=ALPHA,
        database_url=url,
    )
    assert len(controller.windows) == 3
    assert {window.review_id for window in controller.windows} == {
        "rev-proc-0",
        "rev-proc-1",
        "rev-proc-2",
    }

    # A fresh app instance against the same database sees the completed ticket.
    settings = _settings(tmp_path, database_url=url, api_keys=(TEST_API_KEY,))
    with TestClient(
        create_app(
            settings=settings,
            loader=StaticLoader(_loaded(_bundle())),
            client=ScriptedClient(),
        ),
        headers={"X-API-Key": TEST_API_KEY},
    ) as client:
        listing = client.get("/v1/review?status=all").json()
        assert listing["count"] == 1
        assert listing["tickets"][0]["review_id"] == ticket.review_id
        assert listing["tickets"][0]["status"] == "completed"


def test_protected_endpoints_require_a_missing_key_and_reject_a_wrong_one(
    tmp_path: Path,
) -> None:
    """Auth is 401 without a key and 403 for a wrong key, on both workload routes."""
    secret = "secret-key-never-in-a-response"
    with _app(tmp_path, api_keys=(secret,), send_api_key=False) as client:
        missing = _extract(client)
        assert missing.status_code == 401
        assert missing.headers["www-authenticate"] == "ApiKey"
        assert secret not in missing.text
        assert client.get("/v1/review").status_code == 401

        wrong = _extract(client, headers={"X-API-Key": "wrong-key"})
        assert wrong.status_code == 403
        assert "wrong-key" not in wrong.text
        assert secret not in wrong.text
        assert (
            client.get("/v1/review", headers={"X-API-Key": "wrong-key"}).status_code
            == 403
        )

        accepted = client.get("/v1/review", headers={"X-API-Key": secret})
        assert accepted.status_code == 200
        assert secret not in accepted.text


def test_bearer_auth_is_accepted_and_health_stays_open(tmp_path: Path) -> None:
    """A Bearer key works, while liveness/readiness need no client key."""
    secret = "bearer-secret-key"
    with _app(tmp_path, api_keys=(secret,), send_api_key=False) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        response = client.get(
            "/v1/review",
            headers={"Authorization": f"Bearer {secret}"},
        )
        assert response.status_code == 200


def test_live_mode_without_configured_api_keys_fails_closed(tmp_path: Path) -> None:
    """A live process without API keys is not ready and refuses workload."""
    with _app(tmp_path, api_keys=(), send_api_key=False) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "not_ready"
        assert "CDI_API_KEYS" in ready.json()["error"]

        response = _extract(client)
        assert response.status_code == 503
        assert "CDI_API_KEYS" in response.json()["detail"]


def test_rate_limit_is_429_per_client_without_leaking_the_key(tmp_path: Path) -> None:
    """One client's burst is throttled with 429 and another key is unaffected."""
    key_a = "rate-limit-key-a-secret"
    key_b = "rate-limit-key-b-secret"
    with _app(
        tmp_path,
        api_keys=(key_a, key_b),
        rate_limit_requests=2,
        rate_limit_window_seconds=60.0,
    ) as client:
        assert client.get("/v1/review").status_code == 200
        assert client.get("/v1/review").status_code == 200
        limited = client.get("/v1/review")
        assert limited.status_code == 429
        assert int(limited.headers["retry-after"]) >= 1
        assert key_a not in limited.text
        assert key_b not in limited.text

        other = client.get("/v1/review", headers={"X-API-Key": key_b})
        assert other.status_code == 200
        assert key_a not in other.text
        assert key_b not in other.text


def test_daily_spend_cap_trips_to_503_without_calling_the_provider(
    tmp_path: Path,
) -> None:
    """The first paid extraction succeeds; the next one is refused before a call."""
    secret = "spend-cap-api-key-secret"
    paid = CostedClient(cost_usd=1.0, ledger=CallLedger(eur_per_usd=1.0))
    with _app(
        tmp_path,
        client=paid,
        api_keys=(secret,),
        daily_spend_cap_eur=0.5,
    ) as client:
        first = _extract(client)
        assert first.status_code == 200, first.text
        assert paid.calls == 1

        tripped = _extract(client)
        assert tripped.status_code == 503
        assert "daily spend cap" in tripped.json()["detail"]
        assert "replay" in tripped.json()["detail"]
        assert secret not in tripped.text
        assert paid.calls == 1


def test_zero_spend_cap_refuses_the_first_live_call(tmp_path: Path) -> None:
    """A zero cap is a hard stop: no provider call is made at all."""
    paid = CostedClient(cost_usd=1.0, ledger=CallLedger(eur_per_usd=1.0))
    with _app(tmp_path, client=paid, daily_spend_cap_eur=0.0) as client:
        response = _extract(client)
        assert response.status_code == 503
        assert paid.calls == 0


def test_replay_mode_is_not_blocked_by_the_live_spend_cap(tmp_path: Path) -> None:
    """Replay is cache-only and stays available when live spend is capped."""
    cache_dir = tmp_path / "cache"
    key = cache_key(
        model=MODEL_ID,
        messages=build_messages(TEXT, Language.ES),
        response_schema=extraction_json_schema(),
        schema_name=SCHEMA_NAME,
        temperature=0.0,
    )
    ReplayCache(directory=cache_dir).write(key, PAYLOAD)
    with _app(
        tmp_path,
        client=None,
        demo_mode="replay",
        cache_dir=cache_dir,
        daily_spend_cap_eur=0.0,
    ) as client:
        response = _extract(client)
        assert response.status_code == 200, response.text


_CODING_SOURCE = TableSource(
    name="test table",
    edition="test",
    url="https://example.test/table.xlsx",
    sha256="0" * 64,
    sheet="test",
    license="test fixture",
)
_CODING_ENTRIES = [
    CodeEntry("I10", "Hipertensión esencial (primaria)"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2, sin complicaciones"),
]


def _coding_index(tmp_path: Path) -> Path:
    """Write the fixture CIE-10-ES index for serving coding tests."""
    path = tmp_path / "cie10es-index.json"
    write_artifact(Terminology(_CODING_ENTRIES, _CODING_SOURCE), path)
    return path


class _RetryThenValidClient(ScriptedClient):
    """Reject the first attempt, then return the valid fixture payload."""

    def __init__(self) -> None:
        super().__init__()
        self.responses = 0

    def complete(
        self,
        *,
        messages: Any,
        response_schema: Any,
        schema_name: str,
    ) -> str:
        self.responses += 1
        self.calls += 1
        self.ledger.record(CallUsage(model=self.model, milliseconds=1.0))
        if self.responses == 1:
            return "{}"
        return self.payload


def test_extract_returns_ranked_cie10es_codes_and_reconciled_trace(
    tmp_path: Path,
) -> None:
    """Live /v1/extract codes mentions, traces code stage and reconciles."""
    with _app(
        tmp_path,
        coding_index_path=_coding_index(tmp_path),
    ) as client:
        response = _extract(client)

        assert response.status_code == 200, response.text
        body = response.json()
        coding = body["coding"]
        assert [row["mention"] for row in coding] == [
            "hipertensión arterial esencial",
            "diabetes mellitus tipo 2",
        ]
        assert [row["top_code"] for row in coding] == ["I10", "E11.9"]
        assert coding[0]["candidates"][0]["code"] == "I10"
        assert coding[0]["codes"] == [
            candidate["code"] for candidate in coding[0]["candidates"]
        ]
        assert coding[0]["candidates"][0]["description"] == (
            "Hipertensión esencial (primaria)"
        )
        assert body["trace_id"]

        traces = json.loads(
            (tmp_path / "state" / "traces.json").read_text(encoding="utf-8")
        )
        assert traces["reconciliation"]["ok"] is True
        trace = traces["traces"][0]
        kinds = [span["kind"] for span in trace["spans"]]
        assert kinds == [
            "document",
            "segment",
            "extract",
            "llm_call",
            "validate",
            "code",
        ]
        root = trace["spans"][0]
        code_span = trace["spans"][-1]
        assert code_span["parent_id"] == root["span_id"]
        assert code_span["status"] == "ok"
        assert code_span["attributes"]["mentions"] == 2
        assert code_span["attributes"]["candidates"] == 2


def test_extract_retry_trace_keeps_complete_hierarchy(tmp_path: Path) -> None:
    """A recovered document shows retry -> validate -> code in one trace."""
    with _app(
        tmp_path,
        client=_RetryThenValidClient(),
        coding_index_path=_coding_index(tmp_path),
    ) as client:
        response = _extract(client)

        assert response.status_code == 200, response.text
        assert response.json()["extraction_attempts"] == 2
        traces = json.loads(
            (tmp_path / "state" / "traces.json").read_text(encoding="utf-8")
        )
        assert traces["reconciliation"]["ok"] is True
        kinds = [span["kind"] for span in traces["traces"][0]["spans"]]
        assert kinds == [
            "document",
            "segment",
            "extract",
            "llm_call",
            "validate",
            "retry",
            "llm_call",
            "validate",
            "code",
        ]


def test_replay_extract_codes_the_same_and_marks_the_trace_cache_hit(
    tmp_path: Path,
) -> None:
    """Replay serves ranked codes with zero live calls and a cached trace."""
    cache_dir = tmp_path / "cache"
    key = cache_key(
        model=MODEL_ID,
        messages=build_messages(TEXT, Language.ES),
        response_schema=extraction_json_schema(),
        schema_name=SCHEMA_NAME,
        temperature=0.0,
    )
    ReplayCache(directory=cache_dir).write(key, PAYLOAD)
    app = create_app(
        settings=_settings(
            tmp_path,
            demo_mode="replay",
            cache_dir=cache_dir,
            coding_index_path=_coding_index(tmp_path),
        ),
        loader=StaticLoader(_loaded(_bundle())),
    )
    with TestClient(app) as client:
        response = _extract(client)

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["demo_mode"] == "replay"
        assert [row["top_code"] for row in body["coding"]] == ["I10", "E11.9"]

    traces = json.loads(
        (tmp_path / "state" / "traces.json").read_text(encoding="utf-8")
    )
    assert traces["reconciliation"]["ok"] is True
    assert traces["totals"]["live_calls"] == 0
    assert traces["totals"]["cache_hit_calls"] == 1
    trace = traces["traces"][0]
    assert trace["cache_hit"] is True
    assert all(span["cache_hit"] for span in trace["spans"])
    assert "code" in [span["kind"] for span in trace["spans"]]


def test_extract_mirrors_segment_extract_validate_code_to_langfuse(
    tmp_path: Path,
) -> None:
    """The injected trace sink receives every pipeline stage including code."""
    calls: list[dict[str, Any]] = []

    class Sink:
        enabled = True

        def open(self, span: Any) -> Any:
            calls.append({"name": span.name, "kind": span.kind.value})
            from contextlib import nullcontext

            return nullcontext()

        def flush(self) -> None:
            pass

    with _app(
        tmp_path,
        coder=build_coder(_coding_index(tmp_path)),
        trace_sink=Sink(),
    ) as client:
        response = _extract(client)

    assert response.status_code == 200, response.text
    kinds = [row["kind"] for row in calls]
    assert kinds[0] == "document"
    assert "segment" in kinds
    assert "extract" in kinds
    assert "validate" in kinds
    assert kinds[-1] == "code"


def test_daily_spend_cap_survives_a_restart(tmp_path: Path) -> None:
    """The persisted daily aggregate trips a fresh process before it can call."""
    paid = CostedClient(cost_usd=1.0, ledger=CallLedger(eur_per_usd=1.0))
    with _app(
        tmp_path,
        client=paid,
        daily_spend_cap_eur=5.0,
    ) as client:
        first = _extract(client)
        assert first.status_code == 200
        assert paid.calls == 1

    fresh = CostedClient(cost_usd=1.0, ledger=CallLedger(eur_per_usd=1.0))
    with _app(
        tmp_path,
        client=fresh,
        daily_spend_cap_eur=0.5,
    ) as client:
        tripped = _extract(client)
        assert tripped.status_code == 503
        assert "daily spend cap" in tripped.json()["detail"]
        assert fresh.calls == 0
