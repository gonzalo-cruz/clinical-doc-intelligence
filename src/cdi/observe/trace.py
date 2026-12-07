"""Hierarchical per-document execution traces (FO-02).

One trace per document variant, with a span tree that follows the pipeline:
``segment`` -> ``extract`` -> ``validate``, one ``retry`` span per correction
round, and one ``llm_call`` span per provider call. ``code`` is part of the
taxonomy so the coding stage can attach to the same trace when it runs inside
the per-document pipeline; today coding is scored by its own fixture eval and
does not emit a span here.

Two sinks, one source of truth:

- **The local JSON ledger is always written.** ``write_llm_run`` writes
  ``traces.json`` beside ``costs.json``; it needs no package, no key and no
  network, so an offline evaluation still has an auditable execution ledger.
- **Langfuse is opt-in.** :class:`LangfuseSink` uses the SDK when the
  ``langfuse`` extra is installed and ``LANGFUSE_PUBLIC_KEY`` /
  ``LANGFUSE_SECRET_KEY`` are set. Every SDK call is guarded: a tracing outage
  never fails an extraction, and the local ledger still records what happened.

The numbers come from the FE-08 ledger, not from a second measurement. Each
``llm_call`` span is built from the exact :class:`~cdi.observe.cost.CallUsage`
row the adapter recorded, so its tokens and euros are the same object's values
and :meth:`TraceRecorder.reconcile` can prove the trace agrees with
``costs.json``. ``write_llm_run`` refuses to write a run whose trace does not
reconcile, the same way it already refuses a ledger that lost a call.

Cache hits are a first-class flag, not a comment. A replay trace is opened with
``cache_hit=True``; the flag is inherited by every child span, and the totals
split live cost from replay cost so an eval replay cannot inflate the live
number. A replay row recorded by the cache also carries the flag on its
``llm_call`` span, and :meth:`TraceRecorder.mark_cache_hit` tags a whole trace
once its calls turn out to be replays, so a replay run is visible even when the
caller did not know it would hit. :data:`SpanKind.CODE` and the flag exist for
the stages that follow; nothing in this module guesses a value that was not
measured.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from cdi.observe.cost import CURRENCY, CallLedger, CallUsage

LANGFUSE_PUBLIC_KEY_ENV = "LANGFUSE_PUBLIC_KEY"
LANGFUSE_SECRET_KEY_ENV = "LANGFUSE_SECRET_KEY"

# Costs are rounded the same way ``costs.json`` rounds them, so reconciliation
# compares two figures that were serialised, not two float artefacts.
_COST_PLACES = 6
_MILLISECOND_PLACES = 3


class SpanKind(StrEnum):
    """What one span of a document trace represents."""

    DOCUMENT = "document"
    SEGMENT = "segment"
    EXTRACT = "extract"
    VALIDATE = "validate"
    RETRY = "retry"
    CODE = "code"
    LLM_CALL = "llm_call"


def _error_text(exc: BaseException) -> str:
    """Return a one-line, bounded description of a failure."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= 200 else text[:197] + "..."


def _rounded(value: float | None, places: int) -> float | None:
    """Round a known value, preserving ``None``."""
    if value is None:
        return None
    return float(round(value, places))


def _sum_known_int(values: Sequence[int | None]) -> int | None:
    """Sum the known integer values, or ``None`` when none is known."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def _sum_known_float(values: Sequence[float | None]) -> float:
    """Sum the known float values of a sequence, ignoring ``None``."""
    return float(sum(value for value in values if value is not None))


def _now() -> datetime:
    """Return the current UTC time with millisecond precision."""
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    """Return an ISO-8601 timestamp with milliseconds."""
    return moment.isoformat(timespec="milliseconds")


@dataclass(slots=True)
class Span:
    """One measured step of a document trace.

    Attributes:
        trace_id: Trace the span belongs to; one trace is one document variant.
        span_id: Stable id, unique inside the trace.
        parent_id: Enclosing span, or ``None`` for the document root.
        name: Human-readable name shown by a trace viewer.
        kind: Pipeline stage the span measures.
        document_id: Document the trace belongs to.
        variant: Clean or degraded variant.
        cache_hit: Whether the span came from a replay instead of a live call.
        attempt: Correction attempt for extract/retry spans, else ``None``.
        started_at: Wall-clock start, ISO-8601 with milliseconds.
        duration_ms: Measured duration; for an LLM call it is the provider
            request time recorded by FE-08, not the caller's wall clock.
        status: ``ok`` or ``error``.
        error: One-line failure text when ``status`` is ``error``.
        prompt_tokens: Input tokens, or ``None`` when unknown.
        completion_tokens: Output tokens, or ``None`` when unknown.
        total_tokens: Provider total, or ``None`` when unknown.
        cost_usd: LiteLLM USD cost, or ``None`` when the call is unpriced.
        cost_eur: USD cost at the ledger's pinned rate, or ``None``.
        attributes: Stage-specific values such as section count or attempt cap.
    """

    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    kind: SpanKind
    document_id: str
    variant: str
    cache_hit: bool = False
    attempt: int | None = None
    started_at: str = ""
    duration_ms: float = 0.0
    status: str = "ok"
    error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    cost_eur: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def owns_usage(self) -> bool:
        """Return whether this span is the row a provider call produced."""
        return self.kind is SpanKind.LLM_CALL

    def set_attribute(self, name: str, value: Any) -> None:
        """Record one stage-specific value."""
        self.attributes[name] = value

    def set_error(self, error: str) -> None:
        """Mark the span failed and keep the bounded reason."""
        self.status = "error"
        self.error = error if len(error) <= 200 else error[:197] + "..."

    def as_payload(self) -> dict[str, Any]:
        """Return the deterministic JSON row of this span."""
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "kind": self.kind.value,
            "document_id": self.document_id,
            "variant": self.variant,
            "cache_hit": self.cache_hit,
            "attempt": self.attempt,
            "started_at": self.started_at,
            "duration_ms": round(self.duration_ms, _MILLISECOND_PLACES),
            "status": self.status,
            "error": self.error,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": _rounded(self.cost_usd, _COST_PLACES),
            "cost_eur": _rounded(self.cost_eur, _COST_PLACES),
            "attributes": dict(self.attributes),
        }


class TraceSink(Protocol):
    """A destination that can mirror spans as they are recorded."""

    @property
    def enabled(self) -> bool:
        """Return whether the sink can receive spans."""

    def open(self, span: Span) -> AbstractContextManager[Any]:
        """Open the remote observation that mirrors ``span``."""

    def flush(self) -> None:
        """Send anything buffered by the sink's client."""


@dataclass(frozen=True, slots=True)
class TraceReconciliation:
    """The result of comparing a trace ledger with ``costs.json``.

    Attributes:
        ok: Whether every compared figure agrees.
        mismatches: Human-readable differences, empty when ``ok``.
        trace_totals: The trace-side totals the comparison used.
        cost_totals: The ``costs.json`` totals the comparison used.
    """

    ok: bool
    mismatches: tuple[str, ...]
    trace_totals: Mapping[str, Any]
    cost_totals: Mapping[str, Any]

    def as_payload(self) -> dict[str, Any]:
        """Return the reconciliation block written beside the trace ledger."""
        return {
            "ok": self.ok,
            "mismatches": list(self.mismatches),
            "trace_totals": dict(self.trace_totals),
            "cost_totals": dict(self.cost_totals),
        }


def _usage_totals(spans: Sequence[Span], eur_per_usd: float) -> dict[str, Any]:
    """Summarise the provider calls of a span list with FE-08's known-only rule.

    ``cost_usd`` and ``cost_eur`` sum only priced calls and stay ``None`` when
    no call is priced; ``*_complete`` say whether every call contributed. Live
    and replay costs are split so a cached replay is visible without being
    counted as a live charge.
    """
    calls = [span for span in spans if span.owns_usage]
    live = [span for span in calls if not span.cache_hit]
    replay = [span for span in calls if span.cache_hit]
    with_tokens = sum(1 for span in calls if span.total_tokens is not None)
    unpriced = sum(1 for span in live if span.cost_usd is None)
    priced_live = len(live) - unpriced
    known_usd = _sum_known_float(span.cost_usd for span in calls)
    return {
        "llm_calls": len(calls),
        "failed_calls": sum(1 for span in calls if span.error is not None),
        "calls_with_tokens": with_tokens,
        "tokens_complete": with_tokens == len(calls),
        "prompt_tokens": _sum_known_int(span.prompt_tokens for span in calls),
        "completion_tokens": _sum_known_int(span.completion_tokens for span in calls),
        "total_tokens": _sum_known_int(span.total_tokens for span in calls),
        "unpriced_calls": unpriced,
        "cost_complete": unpriced == 0,
        "cost_usd": _rounded(known_usd, _COST_PLACES) if priced_live else None,
        "cost_eur": (
            _rounded(known_usd * eur_per_usd, _COST_PLACES) if priced_live else None
        ),
        "live_calls": len(live),
        "cache_hit_calls": len(replay),
        "live_cost_eur": (
            _rounded(_sum_known_float(span.cost_eur for span in live), _COST_PLACES)
            if any(span.cost_usd is not None for span in live)
            else None
        ),
        "replay_cost_eur": (
            _rounded(_sum_known_float(span.cost_eur for span in replay), _COST_PLACES)
            if any(span.cost_usd is not None for span in replay)
            else None
        ),
        "milliseconds": round(
            sum(span.duration_ms for span in calls), _MILLISECOND_PLACES
        ),
    }


class TraceRecorder:
    """Collects one run's document traces and mirrors them to an optional sink.

    A recorder is activated for the duration of a run. While active, the
    module-level :func:`document_trace`, :func:`stage_span` and
    :func:`record_calls` helpers reach it through a :class:`ContextVar`, so
    the pipeline does not have to thread a recorder through every signature.
    Running without an active recorder is a no-op: unit tests and callers that
    only need the cost ledger keep working unchanged.

    The recorder is single-threaded by design: ``uv run eval`` extracts one
    document at a time, and a background exporter belongs to the sink.
    """

    def __init__(
        self,
        *,
        run_id: str,
        eur_per_usd: float,
        sink: TraceSink | None = None,
    ) -> None:
        """Start an empty ledger for one run.

        Args:
            run_id: Prediction-run id the traces belong to.
            eur_per_usd: USD→EUR rate of the run's :class:`CallLedger`, so a
                span's euro figure is priced exactly like ``costs.json``.
            sink: Optional live sink (Langfuse). ``None`` keeps the ledger
                local, which is the offline default.
        """
        # A rerun reuses the same prediction-run id; the suffix keeps its
        # traces from merging with an earlier run's in a remote viewer.
        self.run_id = run_id
        self.eur_per_usd = eur_per_usd
        self.sink = sink
        self.trace_namespace = f"{run_id}-{uuid4().hex[:12]}"
        self._spans: list[Span] = []
        self._stack: list[Span] = []
        self._next_span = 0

    def __len__(self) -> int:
        """Return the number of recorded spans."""
        return len(self._spans)

    def activate(self) -> AbstractContextManager[TraceRecorder]:
        """Make the recorder current for the duration of the block."""

        @contextmanager
        def _active() -> Iterator[TraceRecorder]:
            token = _CURRENT_RECORDER.set(self)
            try:
                yield self
            finally:
                _CURRENT_RECORDER.reset(token)
                self.flush()

        return _active()

    def document(
        self,
        *,
        document_id: str,
        variant: str,
        language: str | None = None,
        text_chars: int | None = None,
        cache_hit: bool = False,
    ) -> AbstractContextManager[Span]:
        """Open the root span of one document variant.

        Args:
            document_id: Document id from the split manifest.
            variant: Clean or degraded variant.
            language: Note language, recorded when known.
            text_chars: Number of characters the extractor received.
            cache_hit: Whether this trace is a replay of cached responses.

        Returns:
            A context manager yielding the root span.
        """
        trace_id = self._trace_id(document_id, variant)
        attributes: dict[str, Any] = {}
        if language is not None:
            attributes["language"] = language
        if text_chars is not None:
            attributes["text_chars"] = text_chars
        return self._open(
            Span(
                trace_id=trace_id,
                span_id=self._next_id(trace_id),
                parent_id=None,
                name=f"document:{document_id}",
                kind=SpanKind.DOCUMENT,
                document_id=document_id,
                variant=variant,
                cache_hit=cache_hit,
                started_at=_iso(_now()),
                attributes=attributes,
            )
        )

    def span(
        self,
        name: str,
        kind: SpanKind,
        *,
        attempt: int | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[Span]:
        """Open a child span under the innermost open span.

        Args:
            name: Viewer-facing name, unique enough to read in a timeline.
            kind: Pipeline stage the span measures.
            attempt: Correction attempt for extract/retry spans.
            attributes: Stage-specific values recorded at open time.

        Returns:
            A context manager yielding the span.

        Raises:
            RuntimeError: If no document trace is open.
        """
        if not self._stack:
            raise RuntimeError("a stage span needs an open document trace")
        parent = self._stack[-1]
        return self._open(
            Span(
                trace_id=parent.trace_id,
                span_id=self._next_id(parent.trace_id),
                parent_id=parent.span_id,
                name=name,
                kind=kind,
                document_id=parent.document_id,
                variant=parent.variant,
                cache_hit=parent.cache_hit,
                attempt=attempt,
                started_at=_iso(_now()),
                attributes=dict(attributes or {}),
            )
        )

    def record_call(self, usage: CallUsage, *, model: str | None = None) -> None:
        """Append the span of one provider call measured by FE-08.

        The span copies the ledger row's tokens, cost and provider latency, so
        the trace cannot disagree with ``costs.json`` about a call it saw.

        Args:
            usage: The row the adapter recorded.
            model: Model override; defaults to the row's model.
        """
        parent = self._stack[-1] if self._stack else None
        if parent is None:
            # A call outside a document trace is still recorded, but it has no
            # document to attach to; the run layer always opens one first.
            return
        cost_eur = None
        if usage.cost_usd is not None:
            cost_eur = usage.cost_usd * self.eur_per_usd
        span = Span(
            trace_id=parent.trace_id,
            span_id=self._next_id(parent.trace_id),
            parent_id=parent.span_id,
            name=f"llm_call:{model or usage.model}",
            kind=SpanKind.LLM_CALL,
            document_id=parent.document_id,
            variant=parent.variant,
            cache_hit=usage.cache_hit or parent.cache_hit,
            started_at=_iso(_now() - timedelta(milliseconds=usage.milliseconds)),
            duration_ms=usage.milliseconds,
            status="error" if usage.error else "ok",
            error=usage.error,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            cost_usd=usage.cost_usd,
            cost_eur=cost_eur,
        )
        self._spans.append(span)
        if self.sink is not None and self.sink.enabled:
            with self.sink.open(span):
                pass

    def mark_cache_hit(self, trace_id: str) -> None:
        """Tag every span of one document trace as a replay.

        A run does not know whether a document will be answered from the cache
        until it has asked, so the root span opens before the answer is known.
        The run layer calls this once all of a document's calls turned out to be
        replay rows; the local ledger then agrees with the per-call flags. A
        remote sink has already mirrored the spans by then, so the JSON ledger
        remains the source of truth (D49).
        """
        for span in self._spans:
            if span.trace_id == trace_id:
                span.cache_hit = True

    def merge(self, other: TraceRecorder) -> None:
        """Append all spans collected by a worker recorder."""
        self._spans.extend(other._spans)

    def totals(self) -> dict[str, Any]:
        """Return the run-level totals over every document trace."""
        totals = _usage_totals(self._spans, self.eur_per_usd)
        totals.update(
            {
                "traces": len({span.trace_id for span in self._spans}),
                "spans": len(self._spans),
            }
        )
        return totals

    def as_payload(self) -> dict[str, Any]:
        """Return the local ``traces.json`` payload."""
        traces: dict[str, dict[str, Any]] = {}
        for span in self._spans:
            row = traces.setdefault(
                span.trace_id,
                {
                    "trace_id": span.trace_id,
                    "document_id": span.document_id,
                    "variant": span.variant,
                    "cache_hit": span.cache_hit,
                    "spans": [],
                },
            )
            row["spans"].append(span.as_payload())
        for row in traces.values():
            # A trace's own summary makes the single-document acceptance check
            # readable without re-summing its spans by hand.
            row["totals"] = _usage_totals(
                [span for span in self._spans if span.trace_id == row["trace_id"]],
                self.eur_per_usd,
            )
        return {
            "currency": CURRENCY,
            "eur_per_usd": self.eur_per_usd,
            "run_id": self.run_id,
            "totals": self.totals(),
            "traces": list(traces.values()),
        }

    def reconcile(self, costs_payload: Mapping[str, Any]) -> TraceReconciliation:
        """Compare the trace's call rows with the run's ``costs.json`` totals.

        Args:
            costs_payload: The payload written by
                :meth:`~cdi.observe.cost.CallLedger.as_payload`.

        Returns:
            Whether every shared figure agrees, with the differences when it
            does not.
        """
        totals = self.totals()
        raw_costs = costs_payload.get("totals")
        cost_totals: Mapping[str, Any] = (
            raw_costs if isinstance(raw_costs, Mapping) else {}
        )
        mismatches: list[str] = []

        def check(
            name: str, expected: Any, actual: Any, tolerance: float = 0.0
        ) -> None:
            if expected is None and actual is None:
                return
            if (
                tolerance
                and isinstance(expected, (int, float))
                and isinstance(actual, (int, float))
                and abs(expected - actual) <= tolerance
            ):
                return
            if expected != actual:
                mismatches.append(
                    f"{name}: costs.json {expected!r} != traces {actual!r}"
                )

        check("uses_eur_per_usd", costs_payload.get("eur_per_usd"), self.eur_per_usd)
        check("calls", cost_totals.get("calls"), totals["llm_calls"])
        check("live_calls", cost_totals.get("live_calls"), totals["live_calls"])
        check(
            "cache_hit_calls",
            cost_totals.get("cache_hit_calls"),
            totals["cache_hit_calls"],
        )
        check(
            "prompt_tokens", cost_totals.get("prompt_tokens"), totals["prompt_tokens"]
        )
        check(
            "completion_tokens",
            cost_totals.get("completion_tokens"),
            totals["completion_tokens"],
        )
        check("total_tokens", cost_totals.get("total_tokens"), totals["total_tokens"])
        check(
            "tokens_complete",
            cost_totals.get("tokens_complete"),
            totals["tokens_complete"],
        )
        check(
            "unpriced_calls",
            cost_totals.get("unpriced_calls"),
            totals["unpriced_calls"],
        )
        check(
            "cost_complete", cost_totals.get("cost_complete"), totals["cost_complete"]
        )
        check(
            "cost_usd",
            cost_totals.get("cost_usd"),
            totals["cost_usd"],
            1e-6,
        )
        check("cost_eur", cost_totals.get("cost_eur"), totals["cost_eur"], 1e-6)
        check(
            "milliseconds",
            cost_totals.get("milliseconds"),
            totals["milliseconds"],
            1e-3,
        )
        return TraceReconciliation(
            ok=not mismatches,
            mismatches=tuple(mismatches),
            trace_totals=totals,
            cost_totals=dict(cost_totals),
        )

    def flush(self) -> None:
        """Flush the optional remote sink; never raises."""
        if self.sink is not None:
            try:
                self.sink.flush()
            except Exception:  # noqa: BLE001 - tracing must not fail a run
                return

    def _trace_id(self, document_id: str, variant: str) -> str:
        """Return the trace id of one document variant inside this run."""
        return f"tr-{self.trace_namespace}-{document_id}-{variant}"

    def _next_id(self, trace_id: str) -> str:
        """Return the next span id inside a trace."""
        span_id = f"{trace_id}:{self._next_span:04d}"
        self._next_span += 1
        return span_id

    @contextmanager
    def _open(self, span: Span) -> Iterator[Span]:
        """Append ``span``, mirror it, and measure the block it encloses."""
        self._spans.append(span)
        self._stack.append(span)
        started = perf_counter()
        context = (
            self.sink.open(span)
            if self.sink is not None and self.sink.enabled
            else nullcontext(None)
        )
        try:
            with context:
                try:
                    yield span
                except BaseException as exc:
                    # Set the status before the sink closes: its __exit__ copies
                    # the finished span (level/status_message) to Langfuse.
                    span.set_error(_error_text(exc))
                    raise
        finally:
            span.duration_ms = (perf_counter() - started) * 1000.0
            self._stack.pop()


_CURRENT_RECORDER: ContextVar[TraceRecorder | None] = ContextVar(
    "cdi_trace_recorder", default=None
)


def current_recorder() -> TraceRecorder | None:
    """Return the recorder of the active run, or ``None`` outside a run."""
    return _CURRENT_RECORDER.get()


def document_trace(
    document_id: str,
    variant: str,
    *,
    language: str | None = None,
    text_chars: int | None = None,
    cache_hit: bool = False,
) -> AbstractContextManager[Span | None]:
    """Open the document trace if a recorder is active, else do nothing."""
    recorder = _CURRENT_RECORDER.get()
    if recorder is None:
        return nullcontext(None)
    return recorder.document(
        document_id=document_id,
        variant=variant,
        language=language,
        text_chars=text_chars,
        cache_hit=cache_hit,
    )


def stage_span(
    name: str,
    kind: SpanKind,
    *,
    attempt: int | None = None,
    **attributes: Any,
) -> AbstractContextManager[Span | None]:
    """Open a stage span if a recorder is active, else do nothing."""
    recorder = _CURRENT_RECORDER.get()
    if recorder is None:
        return nullcontext(None)
    return recorder.span(
        name,
        kind,
        attempt=attempt,
        attributes=attributes,
    )


def record_calls(ledger: CallLedger, start: int) -> None:
    """Record every provider call a caller appended to ``ledger`` since ``start``.

    This is how a trace gets its ``llm_call`` spans without changing the
    :class:`~cdi.extract.llm.CompletionClient` contract: the adapter already
    owns the measurement, and the pipeline copies the exact rows it produced.

    Args:
        ledger: The client's per-call ledger.
        start: Index of the first call made by the current stage.
    """
    recorder = _CURRENT_RECORDER.get()
    if recorder is None:
        return
    for usage in ledger.calls[start:]:
        recorder.record_call(usage)


@dataclass
class LangfuseSink:
    """Optional mirror of the local trace ledger into Langfuse.

    Args:
        client: A Langfuse client (v4/v5) or ``None`` when disabled.
        disabled_reason: Why the sink is off, shown by the CLI.
        errors: SDK failures swallowed while tracing; a tracing error must not
            fail an extraction.
    """

    client: Any | None = None
    disabled_reason: str | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def enabled(self) -> bool:
        """Return whether a Langfuse client is attached."""
        return self.client is not None

    @classmethod
    def from_env(cls) -> LangfuseSink:
        """Build the sink from the environment, or explain why it is off.

        The local ledger is the fallback: missing keys or a missing package
        disables the sink and leaves tracing fully functional offline.
        """
        if not (
            os.environ.get(LANGFUSE_PUBLIC_KEY_ENV)
            and os.environ.get(LANGFUSE_SECRET_KEY_ENV)
        ):
            return cls(
                disabled_reason=(
                    f"{LANGFUSE_PUBLIC_KEY_ENV} / {LANGFUSE_SECRET_KEY_ENV} "
                    "not set; writing the local trace ledger only"
                )
            )
        try:
            from langfuse import get_client
        except Exception as exc:  # noqa: BLE001 - optional dependency
            return cls(
                disabled_reason=(
                    f"langfuse is not installed ({_error_text(exc)}); install "
                    "the tracing extra with `uv sync --extra tracing`"
                )
            )
        try:
            return cls(client=get_client())
        except Exception as exc:  # noqa: BLE001 - never fail a run over tracing
            return cls(
                disabled_reason=f"langfuse client unavailable: {_error_text(exc)}"
            )

    def flush(self) -> None:
        """Flush Langfuse's background exporter, swallowing SDK failures."""
        if not self.enabled:
            return
        try:
            self.client.flush()
        except Exception as exc:  # noqa: BLE001 - tracing is best effort
            self._record(exc)

    def open(self, span: Span) -> AbstractContextManager[Any]:
        """Open the Langfuse observation that mirrors ``span``."""
        if not self.enabled:
            return nullcontext(None)
        try:
            context = self._start(span)
        except Exception as exc:  # noqa: BLE001 - tracing is best effort
            self._record(exc)
            return nullcontext(None)
        return _ObservationContext(context, span, self)

    def _start(self, span: Span) -> AbstractContextManager[Any]:
        """Start an observation with the API the installed SDK exposes."""
        kind = "generation" if span.kind is SpanKind.LLM_CALL else "span"
        metadata = {
            "document_id": span.document_id,
            "variant": span.variant,
            "cache_hit": span.cache_hit,
            **span.attributes,
        }
        starter = getattr(self.client, "start_as_current_observation", None)
        kwargs: dict[str, Any] = {"name": span.name, "metadata": metadata}
        if starter is not None:
            kwargs["as_type"] = kind
            if span.kind is SpanKind.DOCUMENT:
                trace_id = self._trace_id(span.trace_id)
                if trace_id is not None:
                    # SDK v4/v5 take a trace context object, not ``trace_id``.
                    kwargs["trace_context"] = {"trace_id": trace_id}
            return starter(**kwargs)
        # SDK v4 named the two observations separately.
        if kind == "generation":
            starter = getattr(self.client, "start_as_current_generation", None)
        else:
            starter = getattr(self.client, "start_as_current_span", None)
        if starter is None:
            raise RuntimeError("langfuse client exposes no span API")
        return starter(**kwargs)

    def _trace_id(self, trace_id: str) -> str | None:
        """Return a Langfuse-compatible trace id, or ``None`` to let it decide."""
        creator = getattr(self.client, "create_trace_id", None)
        if creator is None:
            return None
        try:
            return creator(seed=trace_id)
        except Exception as exc:  # noqa: BLE001 - tracing is best effort
            self._record(exc)
            return None

    def _update(self, observation: Any, span: Span) -> None:
        """Copy the span's outcome onto its Langfuse observation."""
        update = getattr(observation, "update", None)
        if update is None:
            return
        kwargs: dict[str, Any] = {"metadata": dict(span.attributes)}
        if span.status == "error":
            kwargs["level"] = "ERROR"
            if span.error:
                kwargs["status_message"] = span.error
        if span.kind is SpanKind.LLM_CALL:
            usage: dict[str, int] = {}
            for key, value in (
                ("input", span.prompt_tokens),
                ("output", span.completion_tokens),
                ("total", span.total_tokens),
            ):
                if value is not None:
                    usage[key] = value
            if usage:
                kwargs["usage_details"] = usage
            if span.cost_usd is not None:
                kwargs["cost_details"] = {"total": span.cost_usd}
        update(**kwargs)

    def _record(self, exc: BaseException) -> None:
        """Keep a bounded note about a swallowed SDK failure."""
        self.errors.append(_error_text(exc))


class _ObservationContext(AbstractContextManager[Any]):
    """Close a Langfuse observation and copy the finished span onto it."""

    def __init__(
        self,
        context: AbstractContextManager[Any],
        span: Span,
        sink: LangfuseSink,
    ) -> None:
        self.context = context
        self.span = span
        self.sink = sink
        self.observation: Any | None = None

    def __enter__(self) -> Any | None:
        try:
            self.observation = self.context.__enter__()
        except Exception as exc:  # noqa: BLE001 - tracing is best effort
            self.sink._record(exc)
            self.observation = None
            return None
        return self.observation

    def __exit__(self, *exc_info: Any) -> bool:
        if self.observation is None:
            return False
        try:
            self.sink._update(self.observation, self.span)
        except Exception as exc:  # noqa: BLE001 - tracing is best effort
            self.sink._record(exc)
        try:
            return bool(self.context.__exit__(*exc_info))
        except Exception as exc:  # noqa: BLE001 - tracing is best effort
            self.sink._record(exc)
            return False


__all__ = [
    "LANGFUSE_PUBLIC_KEY_ENV",
    "LANGFUSE_SECRET_KEY_ENV",
    "LangfuseSink",
    "Span",
    "SpanKind",
    "TraceRecorder",
    "TraceReconciliation",
    "TraceSink",
    "current_recorder",
    "document_trace",
    "record_calls",
    "stage_span",
]
