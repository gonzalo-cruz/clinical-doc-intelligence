"""Production FastAPI service for extraction and the review queue (FO-04).

Four endpoints make up the serving contract:

- ``POST /v1/extract`` turns one note into a validated extraction and FHIR
  record, opens a review ticket when the conformal policy escalates a field, and
  reports the active ``alpha_t``.
- ``POST /v1/extract/file`` is the same pipeline for an uploaded text, PDF or
  scanned-image file, feeding its OCR confidence into the quality proxy.
- ``GET /v1/review`` lists the pending queue; ``GET /v1/review/{id}`` returns
  one ticket with its escalated fields.
- ``POST /v1/review`` applies accept/edit/reject verdicts, writes the review
  artifact and feeds the optional audit labels into the online ACI controller.
- ``GET /health/live`` and ``GET /health/ready`` separate process liveness from
  the ability to serve (bundle resolved, calibration compatible, client ready).

The app is built by :func:`create_app`, which takes its dependencies explicitly.
Tests inject a static bundle and a scripted completion client, so no registry,
provider key or network is needed. The module-level ``app`` is what
``uvicorn cdi.serve.app:app`` serves.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, nullcontext, suppress
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any, Literal
from uuid import uuid4

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from cdi.code.coder import ClinicalCoder, MentionCoding
from cdi.conformal.quality import QualityBucket, QualitySignals
from cdi.extract import DocumentExtraction, Language
from cdi.extract.cache import CacheError
from cdi.extract.llm import CompletionClient
from cdi.ingest import (
    IngestFormat,
    IngestionError,
    SegmentationError,
    detect_language,
    ingest_document,
    segment_document,
)
from cdi.observe.cost import CallLedger
from cdi.observe.drift import observable_features
from cdi.observe.metrics import CONTENT_TYPE_LATEST, Metrics
from cdi.observe.trace import (
    LangfuseSink,
    SpanKind,
    TraceRecorder,
    TraceSink,
    current_recorder,
    document_trace,
    stage_span,
)
from cdi.review import (
    DecisionInput,
    ReviewedDocument,
    ReviewError,
    ReviewItem,
    ReviewLabel,
    ReviewQueue,
    apply_decisions,
)
from cdi.serve.bundle import BundleLoader
from cdi.serve.logging import configure_logging
from cdi.serve.security import (
    SPEND_STATE_FILE,
    RateLimiter,
    SpendCapError,
    SpendCircuitBreaker,
    SpendGuardedClient,
    client_identity,
    extract_api_key,
    key_is_valid,
    protected_path,
)
from cdi.serve.settings import ServiceSettings
from cdi.serve.state import (
    ACIUpdate,
    AuditError,
    BundleSource,
    ReplayMissError,
    ReviewConflictError,
    ReviewTicket,
    ServiceState,
    ServiceUnavailableError,
)
from cdi.serve.variants import (
    DEFAULT_DEMO_MODEL_ID,
    DemoNotesResponse,
    DemoNoteView,
    ExtractionMode,
    PipelineVariantId,
    PolicyPack,
    ResolvedVariant,
    VariantsResponse,
    VariantView,
    build_variant_queue,
    list_variants,
    load_demo_notes,
    load_policy_pack,
    lookup_precomputed_real_coding,
    resolve_variant,
    run_variant_extraction,
)
from cdi.validate.repair import CorrectionOutcome

logger = logging.getLogger("cdi.serve.api")
access_logger = logging.getLogger("cdi.serve.access")

SERVICE_NAME = "clinical-doc-intelligence"
SERVICE_VERSION = "0.1.0"
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"
DEPLOY_FIXTURE_ENV = "CDI_DEPLOY_FIXTURE"
MAX_UPLOAD_BYTES = 10_000_000
_DOCUMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Routes that are not workload: a scrape or a probe must not enter the SRE
# counters or the latency histogram, because the quantiles aggregate across
# routes and a frequent Docker healthcheck would otherwise move p50/p99.
NON_WORKLOAD_ROUTES = frozenset({"/metrics", "/health/live", "/health/ready"})


class ExtractRequest(BaseModel):
    """One document submitted for extraction."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    language: Language
    text: str = Field(min_length=1, description="The clinical note, verbatim.")
    variant: PipelineVariantId | None = Field(
        default=None,
        description=(
            "Optional pipeline variant override. When omitted, serves the "
            "active @production bundle policy unchanged."
        ),
    )
    extraction_mode: ExtractionMode = Field(
        default="full",
        description=(
            "``full`` runs 4-resource FHIR validation; ``diagnosis_only`` "
            "extracts grounded Condition claims for real prose (CodiEsp)."
        ),
    )


class ReviewOfferView(BaseModel):
    """The review outcome of one extraction, without the full queue."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str | None = Field(
        default=None,
        description="Pending ticket id; ``None`` when nothing was escalated.",
    )
    required: bool
    fields: int = Field(ge=0)
    escalated: int = Field(ge=0)
    auto_accepted: int = Field(ge=0)
    critical_escalated: int = Field(ge=0)
    quality_score: float = Field(ge=0.0, le=1.0)
    quality_bucket: QualityBucket
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)


class IngestionView(BaseModel):
    """Provenance of one uploaded file after PDF/image ingestion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_format: IngestFormat
    engine: str
    filename: str | None = None
    pages: int = Field(ge=1)
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    scanned: bool = False


class CodingCandidateView(BaseModel):
    """One ranked CIE-10-ES candidate for an extracted Condition mention."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int = Field(ge=1)
    code: str
    description: str
    score: float


class CodingMentionView(BaseModel):
    """A Condition mention paired with its ranked CIE-10-ES codes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    occurrence_index: int = Field(ge=0)
    mention: str
    context: str | None = None
    candidates: tuple[CodingCandidateView, ...] = ()
    codes: tuple[str, ...] = ()
    top_code: str | None = None


class ExtractResponse(BaseModel):
    """A validated extraction, its FHIR record and the queue it opened."""

    document_id: str
    language: Language
    bundle_version: str
    demo_mode: str
    variant: str = "bundle-default"
    scorer: str = "heuristic-v1"
    extraction_mode: ExtractionMode = "full"
    alpha_t: float = Field(gt=0.0, lt=1.0)
    target_alpha: float = Field(gt=0.0, lt=1.0)
    extraction_attempts: int = Field(ge=1)
    extraction: DocumentExtraction
    fhir: dict[str, Any]
    review: ReviewOfferView
    items: tuple[ReviewItem, ...] = ()
    coding: tuple[CodingMentionView, ...] = ()
    ingestion: IngestionView | None = None
    source_text: str | None = None
    trace_id: str | None = None


class ReviewTicketView(BaseModel):
    """One queue entry as the reviewer list and detail endpoints show it."""

    review_id: str
    document_id: str
    language: Language
    status: Literal["pending", "completed"]
    created_at: datetime
    completed_at: datetime | None = None
    fields: int = Field(ge=0)
    escalated: int = Field(ge=0)
    auto_accepted: int = Field(ge=0)
    critical_escalated: int = Field(ge=0)
    quality_score: float = Field(ge=0.0, le=1.0)
    quality_bucket: QualityBucket
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    accepted: int | None = Field(default=None, ge=0)
    edited: int | None = Field(default=None, ge=0)
    rejected: int | None = Field(default=None, ge=0)


class ReviewListResponse(BaseModel):
    """The review queue and the budget it currently feeds."""

    count: int = Field(ge=0)
    status: str
    bundle_version: str
    demo_mode: str
    alpha_t: float = Field(gt=0.0, lt=1.0)
    tickets: tuple[ReviewTicketView, ...] = ()


class ReviewDetailResponse(BaseModel):
    """One ticket with its full conformal queue and, if resolved, the artifact."""

    ticket: ReviewTicketView
    queue: ReviewQueue
    review: ReviewedDocument | None = None


class ReviewRequest(BaseModel):
    """Reviewer verdicts for one pending ticket.

    ``decisions`` resolve the escalated fields exactly once each.
    ``audits`` are optional labels for auto-accepted fields: the service cannot
    observe their correctness any other way, and only an audited field carries
    a loss signal into the online ACI update.
    """

    model_config = ConfigDict(extra="forbid")

    review_id: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)
    decisions: tuple[DecisionInput, ...] = ()
    audits: tuple[ReviewLabel, ...] = ()


class ReviewResponse(BaseModel):
    """The persisted review and what it did to the accepted-error budget."""

    review: ReviewedDocument
    aci: ACIUpdate
    bundle_version: str


class LivenessResponse(BaseModel):
    """A liveness probe: the process is up and the event loop answers."""

    status: Literal["ok"]
    service: str = SERVICE_NAME
    version: str = SERVICE_VERSION


class ReadinessResponse(BaseModel):
    """A readiness probe, including the policy the service would serve."""

    status: Literal["ready", "not_ready"]
    service: str = SERVICE_NAME
    version: str = SERVICE_VERSION
    demo_mode: str
    bundle_version: str | None = None
    alpha_t: float | None = None
    pending_reviews: int | None = None
    error: str | None = None


class _DocumentRejectedError(RuntimeError):
    """The repair loop could not turn a document into a valid extraction."""

    def __init__(self, detail: str, *, provider: bool) -> None:
        super().__init__(detail)
        self.provider = provider


def _document_rejection(outcome: CorrectionOutcome) -> _DocumentRejectedError:
    """Classify one failed correction outcome as a provider or document error.

    The repair loop types a transport failure, so an outage is 502 and a note
    the model could not turn into a valid record is 422; neither depends on
    the wording of a provider message.
    """
    detail = outcome.failure or "no attempt produced a valid extraction"
    return _DocumentRejectedError(detail, provider=outcome.provider_failure)


def _extract(
    client: CompletionClient,
    document_id: str,
    language: Language,
    text: str,
    *,
    resolved_variant: ResolvedVariant,
    extraction_mode: ExtractionMode,
    settings: ServiceSettings,
) -> CorrectionOutcome:
    """Run the selected extractor variant in a worker thread."""
    return run_variant_extraction(
        resolved_variant=resolved_variant,
        extraction_mode=extraction_mode,
        document_id=document_id,
        language=language,
        text=text,
        client=client,
        settings=settings,
    )


def _ticket_view(ticket: ReviewTicket) -> ReviewTicketView:
    """Render one ticket for the queue endpoints."""
    queue = ticket.queue
    summary = None if ticket.review is None else ticket.review.summary
    return ReviewTicketView(
        review_id=ticket.review_id,
        document_id=ticket.document_id,
        language=ticket.language,
        status=ticket.status,
        created_at=ticket.created_at,
        completed_at=None if ticket.review is None else ticket.review.completed_at,
        fields=queue.fields,
        escalated=len(queue.escalated),
        auto_accepted=len(queue.auto_accepted),
        critical_escalated=sum(
            1 for item in queue.escalated if item.criticality.value == "critical"
        ),
        quality_score=queue.quality_score,
        quality_bucket=queue.quality_bucket,
        review_volume=queue.review_volume,
        accepted=None if summary is None else summary.accepted,
        edited=None if summary is None else summary.edited,
        rejected=None if summary is None else summary.rejected,
    )


def _review_offer(ticket: ReviewTicket | None, queue: ReviewQueue) -> ReviewOfferView:
    """Render the review section of an extraction response."""
    return ReviewOfferView(
        review_id=None if ticket is None else ticket.review_id,
        required=bool(queue.escalated),
        fields=queue.fields,
        escalated=len(queue.escalated),
        auto_accepted=len(queue.auto_accepted),
        critical_escalated=sum(
            1 for item in queue.escalated if item.criticality.value == "critical"
        ),
        quality_score=queue.quality_score,
        quality_bucket=queue.quality_bucket,
        review_volume=queue.review_volume,
    )


def _record_segment_span(text: str, language: Language) -> None:
    """Measure the segment stage without letting it fail the request."""
    with stage_span("segment", SpanKind.SEGMENT) as span:
        try:
            segmented = segment_document(text, language)
        except SegmentationError as exc:
            if span is not None:
                span.set_error(str(exc))
        else:
            if span is not None:
                span.set_attribute("sections", len(segmented.sections))
                span.set_attribute("language", segmented.language.value)


def _coding_candidates(raw: Any) -> tuple[CodingCandidateView, ...]:
    """Normalise candidate objects/dicts into API views."""
    views: list[CodingCandidateView] = []
    for rank, item in enumerate(raw, start=1):
        if isinstance(item, str):
            views.append(
                CodingCandidateView(rank=rank, code=item, description="", score=0.0)
            )
        elif isinstance(item, dict):
            views.append(
                CodingCandidateView(
                    rank=int(item.get("rank", rank)),
                    code=str(item["code"]),
                    description=str(item.get("description", "")),
                    score=float(item.get("score", 0.0)),
                )
            )
        else:
            views.append(
                CodingCandidateView(
                    rank=rank,
                    code=str(item.code),
                    description=str(getattr(item, "description", "")),
                    score=float(getattr(item, "score", 0.0)),
                )
            )
    return tuple(views)


def _normalise_coding(results: Sequence[Any]) -> tuple[CodingMentionView, ...]:
    """Normalise coder results into response views."""
    views: list[CodingMentionView] = []
    for item in results:
        if isinstance(item, MentionCoding):
            occurrence = item.occurrence_index
            mention = item.mention
            context = item.context
            raw_candidates = item.candidates
        elif isinstance(item, dict):
            occurrence = int(item.get("occurrence_index", 0))
            mention = str(item.get("mention", ""))
            context = item.get("context")
            raw_candidates = item.get("candidates", item.get("codes", ()))
        else:
            occurrence = int(getattr(item, "occurrence_index", 0))
            mention = str(getattr(item, "mention", ""))
            context = getattr(item, "context", None)
            raw_candidates = getattr(item, "candidates", getattr(item, "codes", ()))
        candidates = _coding_candidates(raw_candidates)
        views.append(
            CodingMentionView(
                occurrence_index=occurrence,
                mention=mention,
                context=context,
                candidates=candidates,
                codes=tuple(candidate.code for candidate in candidates),
                top_code=candidates[0].code if candidates else None,
            )
        )
    return tuple(views)


def _run_coding(
    coder: ClinicalCoder | None,
    text: str,
    extraction: DocumentExtraction,
) -> tuple[CodingMentionView, ...]:
    """Run coding inside its trace span, never failing the extraction on error."""
    with stage_span(
        "code",
        SpanKind.CODE,
        available=coder is not None,
        coder=None if coder is None else getattr(coder, "name", type(coder).__name__),
    ) as span:
        if coder is None:
            if span is not None:
                span.set_attribute("mentions", 0)
                span.set_attribute("candidates", 0)
            return ()
        try:
            if hasattr(coder, "code_extraction"):
                results = coder.code_extraction(text, extraction)
            elif hasattr(coder, "code"):
                results = coder.code(text, extraction)
            else:
                results = coder(text, extraction)  # type: ignore[operator]
            views = _normalise_coding(tuple(results))
        except Exception as exc:  # noqa: BLE001 - coding must not drop an extraction
            if span is not None:
                span.set_error(str(exc))
            logger.warning(
                "CIE-10-ES coding failed for %s: %s",
                extraction.document_id,
                exc,
            )
            return ()
        if span is not None:
            span.set_attribute("mentions", len(views))
            span.set_attribute(
                "candidates",
                sum(len(view.candidates) for view in views),
            )
            if views:
                span.set_attribute(
                    "top_code",
                    next(
                        (view.top_code for view in views if view.top_code),
                        None,
                    ),
                )
        return views


def _merge_totals(payloads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Combine per-request trace totals using the ledger's known-only rule."""
    if not payloads:
        return {}

    def known_sum(key: str) -> Any:
        values = [
            payload["totals"].get(key)
            for payload in payloads
            if payload["totals"].get(key) is not None
        ]
        if not values:
            return None
        total = sum(values)
        if isinstance(total, float):
            return round(total, 6)
        return total

    first = payloads[-1]["totals"]
    totals: dict[str, Any] = {
        "llm_calls": known_sum("llm_calls") or 0,
        "failed_calls": known_sum("failed_calls") or 0,
        "calls_with_tokens": known_sum("calls_with_tokens") or 0,
        "tokens_complete": all(
            payload["totals"]["tokens_complete"] for payload in payloads
        ),
        "prompt_tokens": known_sum("prompt_tokens"),
        "completion_tokens": known_sum("completion_tokens"),
        "total_tokens": known_sum("total_tokens"),
        "unpriced_calls": known_sum("unpriced_calls") or 0,
        "cost_complete": all(
            payload["totals"]["cost_complete"] for payload in payloads
        ),
        "cost_usd": known_sum("cost_usd"),
        "cost_eur": known_sum("cost_eur"),
        "live_calls": known_sum("live_calls") or 0,
        "cache_hit_calls": known_sum("cache_hit_calls") or 0,
        "live_cost_eur": known_sum("live_cost_eur"),
        "replay_cost_eur": known_sum("replay_cost_eur"),
        "milliseconds": known_sum("milliseconds") or 0.0,
        "traces": sum(int(payload["totals"].get("traces", 0)) for payload in payloads),
        "spans": sum(int(payload["totals"].get("spans", 0)) for payload in payloads),
    }
    totals.setdefault("tokens_complete", first.get("tokens_complete", True))
    return totals


def _persist_trace(
    service: ServiceState,
    payload: dict[str, Any],
    reconciliation: dict[str, Any],
) -> None:
    """Append one request trace to the service ledger atomically."""
    path = service.trace_path
    with service.trace_lock:
        combined_traces: list[dict[str, Any]] = []
        payloads: list[dict[str, Any]] = []
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
            if (
                isinstance(existing, dict)
                and existing.get("run_id") == payload.get("run_id")
                and isinstance(existing.get("traces"), list)
            ):
                combined_traces.extend(existing["traces"])
                for trace in existing["traces"]:
                    if isinstance(trace, dict) and isinstance(
                        trace.get("totals"), dict
                    ):
                        payloads.append({"totals": trace["totals"]})
        combined_traces.extend(payload.get("traces", ()))
        payloads.append({"totals": payload.get("totals", {})})
        merged = {
            **payload,
            "traces": combined_traces,
            "totals": _merge_totals(payloads),
            "reconciliation": reconciliation,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f"{path.name}.tmp")
            temporary.write_text(
                json.dumps(merged, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            temporary.replace(path)
        except OSError as exc:
            logger.warning("could not persist trace ledger %s: %s", path, exc)


def _service(request: Request) -> ServiceState:
    """Return the app's serving state."""
    return request.app.state.cdi


def _metrics(request: Request) -> Metrics:
    """Return the app's Prometheus collectors."""
    return request.app.state.metrics


def _route_template(request: Request) -> str:
    """Return the matched route template, or a stable label for no match."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return path or "unmatched"


def _record_request(
    metrics: Metrics,
    method: str,
    route: str,
    status: int,
    duration_seconds: float,
) -> None:
    """Record one workload request, excluding scrapes and health probes."""
    if route in NON_WORKLOAD_ROUTES:
        return
    metrics.observe_request(method, route, status, duration_seconds)


def _coverage_rows(
    queue: ReviewQueue,
    audits: Sequence[ReviewLabel],
) -> list[tuple[str, bool]]:
    """Return ``(stratum, covered)`` for every field with a known outcome.

    An escalated field is covered once the reviewer resolves it, whatever the
    verdict: the policy did send it to a human. An auto-accepted field is known
    only when an audit labels it, and covered only when that label says the
    claim was correct. An unaudited accepted field stays out of the ratio
    instead of counting as free coverage.
    """
    audited = {
        (label.resource_type, label.field_path, label.occurrence_index): label.correct
        for label in audits
    }
    rows: list[tuple[str, bool]] = []
    for item in queue.escalated:
        rows.append((item.label, True))
    for item in queue.auto_accepted:
        instance = (
            item.claim.resource_type,
            item.claim.field_path,
            item.claim.occurrence_index,
        )
        if instance in audited:
            rows.append((item.label, audited[instance]))
    return rows


def _build_queue(
    text: str,
    extraction: DocumentExtraction,
    resolved_variant: ResolvedVariant,
    *,
    ocr_confidence: float | None = None,
) -> tuple[ReviewQueue, QualitySignals]:
    """Build the review queue and the signals it measured, reporting 422."""
    try:
        return build_variant_queue(
            resolved_variant=resolved_variant,
            text=text,
            extraction=extraction,
            ocr_confidence=ocr_confidence,
        )
    except ReviewError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _document_id_from_filename(filename: str) -> str:
    """Derive a valid document id from an upload filename stem."""
    stem = Path(filename).stem or "document"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("._-")
    if not cleaned:
        return "document"
    if not cleaned[0].isalnum():
        cleaned = f"doc-{cleaned}"
    return cleaned[:128]


def _deploy_fixture_override() -> Path | None:
    """Return an explicit ``CDI_DEPLOY_FIXTURE`` path when set."""
    raw = os.environ.get(DEPLOY_FIXTURE_ENV, "").strip()
    return Path(raw) if raw else None


def create_app(
    *,
    settings: ServiceSettings | None = None,
    loader: BundleSource | None = None,
    client: CompletionClient | None = None,
    coder: ClinicalCoder | None = None,
    trace_sink: TraceSink | None = None,
) -> FastAPI:
    """Build the service.

    Args:
        settings: Runtime settings; defaults to the environment.
        loader: Bundle source; defaults to the ``@production`` registry loader.
        client: Completion client; tests inject a scripted one. When omitted,
            the lifespan builds the live or replay client from the bundle.
        coder: Optional CIE-10-ES coder; defaults to loading the configured or
            default terminology artifact lazily, if one exists.
        trace_sink: Optional live trace sink (Langfuse); defaults to the
            env-configured :class:`LangfuseSink`, which is a no-op when keys or
            the optional package are absent.

    Returns:
        The FastAPI application.
    """
    resolved = settings or ServiceSettings()
    source = loader or BundleLoader(alias=resolved.bundle_alias)
    sink = trace_sink if trace_sink is not None else LangfuseSink.from_env()
    state = ServiceState(
        settings=resolved,
        loader=source,
        client=client,
        coder=coder,
        trace_sink=sink,
    )
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Configure logs and warm the service, without failing liveness."""
        configure_logging(resolved.log_level, json_output=resolved.log_json)
        try:
            state.ready()
        except ServiceUnavailableError as exc:
            logger.warning("service started not ready: %s", exc)
        logger.info(
            "service started",
            extra={
                "demo_mode": resolved.demo_mode,
                "bundle_alias": resolved.bundle_alias,
            },
        )
        try:
            yield
        finally:
            state.close()
            logger.info("service stopped")

    app = FastAPI(
        title="Clinical document intelligence",
        version=SERVICE_VERSION,
        description=(
            "Discharge summaries to validated FHIR resources with a Mondrian "
            "conformal review policy and an online ACI budget."
        ),
        lifespan=lifespan,
    )
    limiter = RateLimiter(
        requests=resolved.rate_limit_requests,
        window_seconds=resolved.rate_limit_window_seconds,
    )
    breaker = SpendCircuitBreaker(
        cap_eur=resolved.daily_spend_cap_eur,
        state_path=resolved.state_dir / SPEND_STATE_FILE,
    )
    app.state.cdi = state
    app.state.metrics = metrics
    app.state.rate_limiter = limiter
    app.state.spend_breaker = breaker
    app.state.policies_loaded = False
    app.state.policies = None

    def _policies() -> PolicyPack | None:
        """Lazily load and cache the calibrated demo policy pack once."""
        if not app.state.policies_loaded:
            app.state.policies = load_policy_pack(resolved.policies_path)
            app.state.policies_loaded = True
        return app.state.policies

    @app.exception_handler(ServiceUnavailableError)
    async def unavailable_handler(
        request: Request,
        exc: ServiceUnavailableError,
    ) -> JSONResponse:
        """Report dependency failures as 503, not as an unhandled 500."""
        logger.warning(
            "request unavailable",
            extra={"path": request.url.path, "error": str(exc)},
        )
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    def _guard_request(request: Request) -> Response | None:
        """Enforce API-key auth and per-client rate limiting on workload routes."""
        if not protected_path(request.url.path):
            return None
        supplied = extract_api_key(request.headers)
        if not resolved.api_keys:
            if not resolved.replay:
                return JSONResponse(
                    status_code=503,
                    content={
                        "detail": (
                            "API key authentication is not configured for live "
                            "mode; set CDI_API_KEYS"
                        )
                    },
                )
            limit_key = None
        else:
            if supplied is None:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "missing API key"},
                    headers={"WWW-Authenticate": "ApiKey"},
                )
            if not key_is_valid(resolved.api_keys, supplied):
                return JSONResponse(
                    status_code=403,
                    content={"detail": "invalid API key"},
                )
            limit_key = supplied
        host = request.client.host if request.client is not None else "unknown"
        decision = limiter.check(client_identity(limit_key, host))
        if not decision.allowed:
            retry_after = max(1, int(math.ceil(decision.retry_after)))
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (f"rate limit exceeded; retry in {retry_after} seconds")
                },
                headers={"Retry-After": str(retry_after)},
            )
        return None

    @app.middleware("http")
    async def access_log(request: Request, call_next: Any) -> Any:
        """Stamp a request id, enforce access guards and time the route."""
        request_id = request.headers.get("x-request-id", "").strip() or uuid4().hex
        started = perf_counter()
        response = _guard_request(request)
        if response is None:
            try:
                response = await call_next(request)
            except Exception:
                route = _route_template(request)
                duration = perf_counter() - started
                _record_request(metrics, request.method, route, 500, duration)
                access_logger.exception(
                    "request failed",
                    extra={
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status": 500,
                        "duration_ms": round(duration * 1000.0, 3),
                    },
                )
                raise
        duration = perf_counter() - started
        route = _route_template(request)
        _record_request(
            metrics,
            request.method,
            route,
            response.status_code,
            duration,
        )
        response.headers["X-Request-ID"] = request_id
        access_logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round(duration * 1000.0, 3),
            },
        )
        return response

    async def _serve_extraction(
        *,
        service: ServiceState,
        document_id: str,
        language: Language,
        text: str,
        variant: PipelineVariantId | None,
        extraction_mode: ExtractionMode,
        ocr_confidence: float | None = None,
        ingestion: IngestionView | None = None,
    ) -> ExtractResponse:
        """Run extraction, review queueing and FHIR validation for one note."""
        if len(text) > resolved.max_document_chars:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"document carries {len(text)} characters; the limit "
                    f"is {resolved.max_document_chars}"
                ),
            )
        ready = service.ready()
        if not resolved.replay:
            try:
                breaker.check(ready.client.ledger)
            except SpendCapError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        policies = _policies() if variant is not None else None
        resolved_variant = resolve_variant(
            variant,
            bundle_calibration=ready.calibration,
            policies=policies,
        )
        metrics.set_policy(
            bundle_version=ready.bundle.version,
            model=ready.bundle.bundle.model_id,
            alpha=ready.aci.alpha,
            target=ready.aci.target_alpha,
        )
        ledger = ready.client.ledger
        calls_before = len(ledger.calls)
        outcome: CorrectionOutcome | None = None
        guarded_client = (
            ready.client
            if resolved.replay
            else SpendGuardedClient(ready.client, breaker)
        )
        external = current_recorder()
        recorder = (
            None
            if external is not None
            else TraceRecorder(
                run_id=f"serve-{resolved.demo_mode}",
                eur_per_usd=ledger.eur_per_usd,
                sink=service.trace_sink,
            )
        )
        activation = recorder.activate() if recorder is not None else nullcontext()
        with activation:
            try:
                with document_trace(
                    document_id,
                    resolved_variant.variant_id,
                    language=language.value,
                    text_chars=len(text),
                ) as root:
                    _record_segment_span(text, language)
                    try:
                        outcome = await asyncio.wait_for(
                            anyio.to_thread.run_sync(
                                lambda: _extract(
                                    guarded_client,
                                    document_id,
                                    language,
                                    text,
                                    resolved_variant=resolved_variant,
                                    extraction_mode=extraction_mode,
                                    settings=resolved,
                                ),
                                abandon_on_cancel=True,
                            ),
                            timeout=resolved.request_timeout,
                        )
                    except SpendCapError as exc:
                        raise HTTPException(status_code=503, detail=str(exc)) from exc
                    except TimeoutError as exc:
                        raise HTTPException(
                            status_code=504,
                            detail=(
                                f"extraction exceeded the "
                                f"{resolved.request_timeout:g}s request budget"
                            ),
                        ) from exc
                    except ReplayMissError as exc:
                        raise HTTPException(status_code=503, detail=str(exc)) from exc
                    except CacheError as exc:
                        raise HTTPException(
                            status_code=503,
                            detail=f"replay cache is corrupt: {exc}",
                        ) from exc
                    finally:
                        # A timeout, replay miss or corrupt cache leaves no
                        # outcome, but the request still spent at least one
                        # provider attempt; counting zero would make
                        # cdi_extraction_attempts_total disagree with the
                        # ledger calls recorded below. Calls already in the
                        # slice set the floor.
                        calls = list(ledger.calls[calls_before:])
                        attempts = (
                            len(outcome.attempts)
                            if outcome is not None
                            else max(len(calls), 1)
                        )
                        metrics.observe_extraction(
                            language=language.value,
                            succeeded=outcome is not None and outcome.succeeded,
                            attempts=attempts,
                            calls=calls,
                            eur_per_usd=ledger.eur_per_usd,
                        )
                        if not resolved.replay:
                            breaker.spent_eur(ledger)

                    if not outcome.succeeded or outcome.extraction is None:
                        rejection = _document_rejection(outcome)
                        raise HTTPException(
                            status_code=502 if rejection.provider else 422,
                            detail=str(rejection),
                        )

                    calls = list(ledger.calls[calls_before:])
                    active_recorder = current_recorder()
                    if (
                        root is not None
                        and active_recorder is not None
                        and calls
                        and all(call.cache_hit for call in calls)
                    ):
                        active_recorder.mark_cache_hit(root.trace_id)

                    if ready.coder is not None:
                        coding = _run_coding(
                            ready.coder,
                            text,
                            outcome.extraction,
                        )
                    elif extraction_mode == "diagnosis_only":
                        precomputed_coding = lookup_precomputed_real_coding(
                            resolved,
                            document_id=document_id,
                            text=text,
                        )
                        if precomputed_coding:
                            with stage_span(
                                "code",
                                SpanKind.CODE,
                                available=True,
                                coder="codiesp-precomputed",
                            ) as code_span:
                                coding = _normalise_coding(precomputed_coding)
                                if code_span is not None:
                                    code_span.set_attribute("mentions", len(coding))
                                    code_span.set_attribute(
                                        "candidates",
                                        sum(len(view.candidates) for view in coding),
                                    )
                        else:
                            coding = _run_coding(None, text, outcome.extraction)
                    else:
                        coding = _run_coding(
                            ready.coder,
                            text,
                            outcome.extraction,
                        )

                    queue, signals = _build_queue(
                        text,
                        outcome.extraction,
                        resolved_variant,
                        ocr_confidence=ocr_confidence,
                    )
                    store = service.store
                    ticket = (
                        store.add(queue=queue, text=text) if queue.escalated else None
                    )
                    metrics.observe_queue(
                        (item.label, item.escalated)
                        for item in queue.escalated + queue.auto_accepted
                    )
                    # The queue measured the quality signals while scoring the
                    # fields, so the drift window reuses them instead of
                    # segmenting twice.
                    metrics.observe_inference(
                        observable_features(
                            text=text,
                            language=language.value,
                            quality_score=signals.score,
                            ocr_noise=signals.ocr_noise,
                            character_noise=signals.character_noise,
                            perplexity=signals.perplexity,
                            quality_threshold=(
                                resolved_variant.calibration.quality_threshold
                            ),
                        )
                    )
                    if ticket is not None:
                        metrics.observe_ticket("opened")
                    metrics.review_pending.set(len(store.pending()))
                    record = outcome.record
                    fhir = {} if record is None else record.to_fhir_dict()
                    return ExtractResponse(
                        document_id=document_id,
                        language=language,
                        bundle_version=ready.bundle.version,
                        demo_mode=resolved.demo_mode,
                        variant=resolved_variant.variant_id,
                        scorer=resolved_variant.scorer_name,
                        extraction_mode=extraction_mode,
                        alpha_t=ready.aci.alpha,
                        target_alpha=ready.aci.target_alpha,
                        extraction_attempts=len(outcome.attempts),
                        extraction=outcome.extraction,
                        fhir=fhir,
                        review=_review_offer(ticket, queue),
                        items=queue.escalated + queue.auto_accepted,
                        coding=coding,
                        ingestion=ingestion,
                        source_text=text if ingestion is not None else None,
                        trace_id=None if root is None else root.trace_id,
                    )
            finally:
                if recorder is not None:
                    run_ledger = CallLedger(
                        eur_per_usd=ledger.eur_per_usd,
                        calls=list(ledger.calls[calls_before:]),
                    )
                    costs_payload = run_ledger.as_payload()
                    reconciliation = recorder.reconcile(costs_payload)
                    _persist_trace(
                        service,
                        recorder.as_payload(),
                        reconciliation.as_payload(),
                    )

    @app.post("/v1/extract", response_model=ExtractResponse)
    async def extract(
        payload: ExtractRequest,
        request: Request,
    ) -> ExtractResponse:
        """Extract one note, validate FHIR and open a review ticket."""
        return await _serve_extraction(
            service=_service(request),
            document_id=payload.document_id,
            language=payload.language,
            text=payload.text,
            variant=payload.variant,
            extraction_mode=payload.extraction_mode,
        )

    @app.post("/v1/extract/file", response_model=ExtractResponse)
    async def extract_file(
        request: Request,
        file: Annotated[UploadFile, File()],
        document_id: Annotated[str | None, Form()] = None,
        language: Annotated[Language | None, Form()] = None,
        variant: Annotated[PipelineVariantId | None, Form()] = None,
        extraction_mode: Annotated[ExtractionMode, Form()] = "full",
    ) -> ExtractResponse:
        """Ingest an uploaded text/PDF/image and run the full pipeline."""
        service = _service(request)
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(f"upload exceeds the {MAX_UPLOAD_BYTES} byte limit"),
            )
        filename = file.filename or "upload"
        try:
            ingested = await anyio.to_thread.run_sync(
                lambda: ingest_document(
                    data,
                    filename=filename,
                    content_type=file.content_type,
                )
            )
        except IngestionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        resolved_document_id = document_id or _document_id_from_filename(filename)
        if not _DOCUMENT_ID_RE.fullmatch(resolved_document_id):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"invalid document_id {resolved_document_id!r}; use "
                    "[A-Za-z0-9][A-Za-z0-9._-]*"
                ),
            )
        resolved_language = language or detect_language(ingested.text)
        return await _serve_extraction(
            service=service,
            document_id=resolved_document_id,
            language=resolved_language,
            text=ingested.text,
            variant=variant,
            extraction_mode=extraction_mode,
            ocr_confidence=ingested.ocr_confidence,
            ingestion=IngestionView(
                source_format=ingested.source_format,
                engine=ingested.engine,
                filename=ingested.filename,
                pages=ingested.pages,
                ocr_confidence=ingested.ocr_confidence,
                scanned=ingested.scanned,
            ),
        )

    @app.get("/", include_in_schema=False)
    async def demo_index() -> FileResponse:
        """Serve the single-page interactive clinical document demo."""
        if not INDEX_HTML.is_file():
            raise HTTPException(status_code=404, detail="demo UI not found")
        return FileResponse(INDEX_HTML, media_type="text/html; charset=utf-8")

    @app.get("/v1/variants", response_model=VariantsResponse)
    async def get_variants() -> VariantsResponse:
        """Return all selectable extraction and conformal routing variants."""
        return list_variants(_policies())

    @app.get("/v1/demo-notes", response_model=DemoNotesResponse)
    async def list_demo_notes(request: Request) -> DemoNotesResponse:
        """Return preloaded synthetic and mounted real discharge notes."""
        service = _service(request)
        model_id = DEFAULT_DEMO_MODEL_ID
        with suppress(ServiceUnavailableError):
            model_id = service.ready().bundle.bundle.model_id
        return load_demo_notes(
            resolved,
            model_id=model_id,
            deploy_fixture_override=_deploy_fixture_override(),
        )

    @app.get("/v1/review", response_model=ReviewListResponse)
    async def list_reviews(
        request: Request,
        status: Literal["pending", "completed", "all"] = Query(default="pending"),
    ) -> ReviewListResponse:
        """List review tickets, pending by default."""
        service = _service(request)
        ready = service.ready()
        store = service.store
        tickets = store.pending() if status == "pending" else store.all()
        if status == "completed":
            tickets = [ticket for ticket in tickets if ticket.status == "completed"]
        return ReviewListResponse(
            count=len(tickets),
            status=status,
            bundle_version=ready.bundle.version,
            demo_mode=resolved.demo_mode,
            alpha_t=ready.aci.alpha,
            tickets=tuple(_ticket_view(ticket) for ticket in tickets),
        )

    @app.get("/v1/review/{review_id}", response_model=ReviewDetailResponse)
    async def get_review(review_id: str, request: Request) -> ReviewDetailResponse:
        """Return one ticket with its escalated fields."""
        service = _service(request)
        service.ready()
        store = service.store
        try:
            ticket = store.get(review_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail=f"review {review_id!r} not found"
            ) from exc
        return ReviewDetailResponse(
            ticket=_ticket_view(ticket),
            queue=ticket.queue,
            review=ticket.review,
        )

    @app.post("/v1/review", response_model=ReviewResponse)
    async def submit_review(
        payload: ReviewRequest,
        request: Request,
    ) -> ReviewResponse:
        """Resolve a ticket, persist its artifact and update ``alpha_t``."""
        service = _service(request)
        ready = service.ready()
        metrics = _metrics(request)
        metrics.set_policy(
            bundle_version=ready.bundle.version,
            model=ready.bundle.bundle.model_id,
            alpha=ready.aci.alpha,
            target=ready.aci.target_alpha,
        )
        store = service.store
        try:
            ticket = store.get(payload.review_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=404, detail=f"review {payload.review_id!r} not found"
            ) from exc
        if ticket.status == "completed":
            raise HTTPException(
                status_code=409,
                detail=f"review {payload.review_id!r} is already completed",
            )

        try:
            ready.aci.validate_audits(ticket.queue, payload.audits)
            review = _apply_review(ticket, payload, now=datetime.now(UTC))
        except AuditError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ReviewError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            store.complete(ticket, review)
        except ReviewConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ReviewError as exc:
            raise HTTPException(
                status_code=503, detail=f"could not persist the review: {exc}"
            ) from exc

        update = ready.aci.observe(
            review_id=ticket.review_id,
            document_id=ticket.document_id,
            queue=ticket.queue,
            audits=payload.audits,
        )
        metrics.observe_ticket("completed")
        metrics.observe_review(
            actions={
                "accept": review.summary.accepted,
                "edit": review.summary.edited,
                "reject": review.summary.rejected,
            },
            coverage=_coverage_rows(ticket.queue, payload.audits),
            updated=update.updated,
            alpha=update.alpha_after,
            target=ready.aci.target_alpha,
            pending=len(store.pending()),
        )
        logger.info(
            "review completed",
            extra={
                "review_id": ticket.review_id,
                "document_id": ticket.document_id,
                "escalated": review.summary.escalated,
                "accepted": review.summary.accepted,
                "edited": review.summary.edited,
                "rejected": review.summary.rejected,
                "audited": update.audited,
                "audited_wrong": update.audited_wrong,
                "alpha_before": update.alpha_before,
                "alpha_after": update.alpha_after,
            },
        )
        return ReviewResponse(
            review=review,
            aci=update,
            bundle_version=ready.bundle.version,
        )

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics(request: Request) -> Response:
        """Serve the Prometheus text exposition for this process."""
        return Response(
            content=_metrics(request).render(),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.get("/health/live", response_model=LivenessResponse)
    async def live() -> LivenessResponse:
        """Report that the process is alive."""
        return LivenessResponse(status="ok")

    @app.get(
        "/health/ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse}},
    )
    async def ready_probe(request: Request) -> JSONResponse:
        """Report whether the service can serve requests right now."""
        service = _service(request)
        if not resolved.replay and not resolved.api_keys:
            return JSONResponse(
                status_code=503,
                content=ReadinessResponse(
                    status="not_ready",
                    demo_mode=resolved.demo_mode,
                    error=(
                        "live mode requires CDI_API_KEYS to protect "
                        "/v1/extract and /v1/review"
                    ),
                ).model_dump(mode="json"),
            )
        try:
            ready = service.ready()
        except ServiceUnavailableError as exc:
            return JSONResponse(
                status_code=503,
                content=ReadinessResponse(
                    status="not_ready",
                    demo_mode=resolved.demo_mode,
                    error=str(exc),
                ).model_dump(mode="json"),
            )
        store = service.review_store
        pending = 0 if store is None else len(store.pending())
        metrics = _metrics(request)
        metrics.review_pending.set(pending)
        metrics.set_policy(
            bundle_version=ready.bundle.version,
            model=ready.bundle.bundle.model_id,
            alpha=ready.aci.alpha,
            target=ready.aci.target_alpha,
        )
        return JSONResponse(
            status_code=200,
            content=ReadinessResponse(
                status="ready",
                demo_mode=resolved.demo_mode,
                bundle_version=ready.bundle.version,
                alpha_t=ready.aci.alpha,
                pending_reviews=pending,
            ).model_dump(mode="json"),
        )

    return app


def _apply_review(
    ticket: ReviewTicket,
    payload: ReviewRequest,
    *,
    now: datetime,
) -> ReviewedDocument:
    """Apply the verdicts, translating a review contract failure to 422."""
    return apply_decisions(
        ticket.queue,
        payload.decisions,
        ticket.text,
        reviewer=payload.reviewer,
        review_id=ticket.review_id,
        now=now,
    )


app = create_app()


__all__ = [
    "DemoNoteView",
    "DemoNotesResponse",
    "ExtractRequest",
    "ExtractResponse",
    "IngestionView",
    "ReadinessResponse",
    "ReviewDetailResponse",
    "ReviewListResponse",
    "ReviewRequest",
    "ReviewResponse",
    "ReviewTicketView",
    "VariantView",
    "VariantsResponse",
    "app",
    "create_app",
]
