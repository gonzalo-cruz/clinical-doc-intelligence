"""Tests for the per-document execution trace ledger (FO-02).

Acceptance: one document's trace reconciles tokens and EUR with the FE-08
ledger, renders as a hierarchy, and marks cached replays so they do not inflate
live cost. The tests pin the span tree, the known-only totals, the replay split,
the refusal to disagree with ``costs.json``, and the optional Langfuse mirror.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from cdi.observe.cost import CallLedger, CallUsage
from cdi.observe.trace import (
    LangfuseSink,
    SpanKind,
    TraceRecorder,
    document_trace,
    record_calls,
    stage_span,
)


def _usage(
    *,
    prompt: int | None = 100,
    completion: int | None = 20,
    total: int | None = 120,
    cost_usd: float | None = 0.002,
    milliseconds: float = 50.0,
    error: str | None = None,
) -> CallUsage:
    """Return one priced provider row, shaped like the FE-08 ledger's."""
    return CallUsage(
        model="gemini/gemini-2.5-flash",
        milliseconds=milliseconds,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        cost_usd=cost_usd,
        error=error,
    )


def _record_one_document(
    recorder: TraceRecorder,
    *,
    document_id: str = "doc-1",
    cache_hit: bool = False,
    usage: CallUsage | None = None,
) -> None:
    """Drive the same span tree ``extract_with_correction`` produces."""
    with (
        recorder.activate(),
        document_trace(
            document_id,
            "clean",
            language="es",
            text_chars=120,
            cache_hit=cache_hit,
        ) as root,
    ):
        assert root is not None
        with stage_span("segment", SpanKind.SEGMENT) as segment:
            assert segment is not None
            segment.set_attribute("sections", 4)
        with stage_span("extract", SpanKind.EXTRACT, attempt=0):
            recorder.record_call(usage or _usage())
            with stage_span("validate", SpanKind.VALIDATE):
                pass


def test_spans_nest_into_one_document_trace() -> None:
    """The document root parents every stage, and the call under extract."""
    recorder = TraceRecorder(run_id="run-1", eur_per_usd=0.5)

    _record_one_document(recorder)

    payload = recorder.as_payload()
    assert payload["currency"] == "EUR"
    assert payload["eur_per_usd"] == 0.5
    assert payload["totals"]["traces"] == 1
    assert payload["totals"]["spans"] == 5

    trace = payload["traces"][0]
    assert trace["document_id"] == "doc-1"
    assert trace["variant"] == "clean"
    assert trace["cache_hit"] is False
    assert [span["kind"] for span in trace["spans"]] == [
        "document",
        "segment",
        "extract",
        "llm_call",
        "validate",
    ]
    by_kind = {span["kind"]: span for span in trace["spans"]}
    root = by_kind["document"]
    assert root["parent_id"] is None
    assert root["attributes"] == {"language": "es", "text_chars": 120}
    assert by_kind["segment"]["parent_id"] == root["span_id"]
    assert by_kind["llm_call"]["parent_id"] == by_kind["extract"]["span_id"]
    assert by_kind["validate"]["parent_id"] == by_kind["extract"]["span_id"]
    assert by_kind["segment"]["attributes"] == {"sections": 4}


def test_call_span_copies_tokens_and_euros_from_the_cost_row() -> None:
    """The trace cannot disagree with FE-08 about the call it copied."""
    recorder = TraceRecorder(run_id="run-1", eur_per_usd=0.5)

    _record_one_document(recorder, usage=_usage())

    trace = recorder.as_payload()["traces"][0]
    call = next(span for span in trace["spans"] if span["kind"] == "llm_call")
    assert call["prompt_tokens"] == 100
    assert call["completion_tokens"] == 20
    assert call["total_tokens"] == 120
    assert call["cost_usd"] == 0.002
    assert call["cost_eur"] == 0.001
    assert call["duration_ms"] == 50.0
    assert trace["totals"]["total_tokens"] == 120
    assert trace["totals"]["cost_eur"] == 0.001


def test_cache_hit_cost_is_split_from_live_cost() -> None:
    """A replay trace is tagged and never counted as live spend."""
    recorder = TraceRecorder(run_id="run-1", eur_per_usd=0.5)

    _record_one_document(recorder, document_id="live", usage=_usage())
    _record_one_document(
        recorder,
        document_id="replay",
        cache_hit=True,
        usage=_usage(),
    )

    payload = recorder.as_payload()
    totals = payload["totals"]
    assert totals["llm_calls"] == 2
    assert totals["live_calls"] == 1
    assert totals["cache_hit_calls"] == 1
    assert totals["cost_eur"] == 0.002
    assert totals["live_cost_eur"] == 0.001
    assert totals["replay_cost_eur"] == 0.001

    replay = next(row for row in payload["traces"] if row["document_id"] == "replay")
    assert replay["cache_hit"] is True
    assert all(span["cache_hit"] for span in replay["spans"])


def test_reconcile_matches_the_call_ledger() -> None:
    """A trace built from ledger rows reconciles with costs.json exactly."""
    ledger = CallLedger(eur_per_usd=0.92)
    first, second = _usage(), _usage(prompt=50, completion=5, total=55, cost_usd=0.001)
    ledger.record(first)
    ledger.record(second)
    recorder = TraceRecorder(run_id="run-1", eur_per_usd=ledger.eur_per_usd)

    with (
        recorder.activate(),
        document_trace("doc-1", "clean"),
        stage_span("extract", SpanKind.EXTRACT, attempt=0),
    ):
        record_calls(ledger, 0)

    reconciliation = recorder.reconcile(ledger.as_payload())

    assert reconciliation.ok, reconciliation.mismatches
    assert reconciliation.mismatches == ()
    assert reconciliation.trace_totals["cost_eur"] == 0.00276


def test_reconcile_names_a_token_drift() -> None:
    """A trace that lost a token is refused instead of written."""
    ledger = CallLedger()
    ledger.record(_usage())
    recorder = TraceRecorder(run_id="run-1", eur_per_usd=ledger.eur_per_usd)

    with (
        recorder.activate(),
        document_trace("doc-1", "clean"),
        stage_span("extract", SpanKind.EXTRACT, attempt=0),
    ):
        record_calls(ledger, 0)

    costs = ledger.as_payload()
    costs["totals"]["total_tokens"] += 1

    reconciliation = recorder.reconcile(costs)

    assert not reconciliation.ok
    assert any("total_tokens" in mismatch for mismatch in reconciliation.mismatches)


def test_reconcile_flags_a_missing_call_span() -> None:
    """A ledger row without a trace span is a reconciliation failure."""
    ledger = CallLedger()
    ledger.record(_usage())
    recorder = TraceRecorder(run_id="run-1", eur_per_usd=ledger.eur_per_usd)

    with recorder.activate(), document_trace("doc-1", "clean"):
        pass

    reconciliation = recorder.reconcile(ledger.as_payload())

    assert not reconciliation.ok
    assert any("calls:" in mismatch for mismatch in reconciliation.mismatches)


def test_a_disabled_langfuse_sink_is_a_noop() -> None:
    """The local ledger works with no keys, no package and no network."""
    sink = LangfuseSink(disabled_reason="keys not set")
    recorder = TraceRecorder(run_id="run-1", eur_per_usd=0.5, sink=sink)

    _record_one_document(recorder)

    assert not sink.enabled
    assert len(recorder.as_payload()["traces"]) == 1
    assert sink.errors == []


def test_from_env_explains_that_langfuse_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing keys disable the sink with a readable reason."""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    sink = LangfuseSink.from_env()

    assert not sink.enabled
    assert "not set" in (sink.disabled_reason or "")


class FakeObservation:
    """Minimal stand-in for a Langfuse observation."""

    def __init__(self) -> None:
        """Start with empty call and update records."""
        self.kwargs: dict[str, Any] = {}
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        """Record the update the sink would send."""
        self.updates.append(kwargs)


class FakeLangfuse:
    """Minimal SDK-shaped client; no network, no background exporter."""

    def __init__(self) -> None:
        """Start with no observations and no flush."""
        self.observations: list[FakeObservation] = []
        self.flushed = False

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Iterator[FakeObservation]:
        """Yield one fake observation and keep the call's kwargs."""
        observation = FakeObservation()
        observation.kwargs = kwargs
        self.observations.append(observation)
        yield observation

    def create_trace_id(self, *, seed: str) -> str:
        """Return a deterministic trace id the way the SDK does."""
        return f"lf-{seed}"

    def flush(self) -> None:
        """Record the flush call."""
        self.flushed = True


def test_code_span_attaches_to_the_document_trace_and_mirror() -> None:
    """Coding is a child of the document root and mirrors as a span."""
    fake = FakeLangfuse()
    recorder = TraceRecorder(
        run_id="run-1",
        eur_per_usd=0.5,
        sink=LangfuseSink(client=fake),
    )

    with recorder.activate(), document_trace("doc-1", "clean"):
        with stage_span("segment", SpanKind.SEGMENT):
            pass
        with (
            stage_span("extract", SpanKind.EXTRACT, attempt=0),
            stage_span("validate", SpanKind.VALIDATE),
        ):
            pass
        with stage_span("code", SpanKind.CODE) as code:
            assert code is not None
            code.set_attribute("mentions", 2)
            code.set_attribute("candidates", 4)

    trace = recorder.as_payload()["traces"][0]
    kinds = [span["kind"] for span in trace["spans"]]
    assert kinds == ["document", "segment", "extract", "validate", "code"]
    root = trace["spans"][0]
    code_span = trace["spans"][-1]
    assert code_span["parent_id"] == root["span_id"]
    assert code_span["attributes"] == {"mentions": 2, "candidates": 4}
    assert [item.kwargs["name"] for item in fake.observations][-1] == "code"
    assert fake.observations[-1].kwargs["as_type"] == "span"


def test_langfuse_mirror_receives_spans_and_usage() -> None:
    """The optional sink mirrors the hierarchy and the call's usage."""
    fake = FakeLangfuse()
    recorder = TraceRecorder(
        run_id="run-1",
        eur_per_usd=0.5,
        sink=LangfuseSink(client=fake),
    )

    _record_one_document(recorder)

    assert fake.flushed is True
    root = fake.observations[0]
    assert root.kwargs["trace_context"]["trace_id"].startswith("lf-tr-")
    assert root.kwargs["metadata"]["cache_hit"] is False
    kinds = [item.kwargs["as_type"] for item in fake.observations]
    assert kinds == ["span", "span", "span", "generation", "span"]
    generation = fake.observations[3]
    update = generation.updates[-1]
    assert update["usage_details"] == {"input": 100, "output": 20, "total": 120}
    assert update["cost_details"] == {"total": 0.002}


def test_a_failing_stage_mirrors_its_error_status() -> None:
    """The sink sees level/status_message before the observation closes."""
    fake = FakeLangfuse()
    recorder = TraceRecorder(
        run_id="run-1",
        eur_per_usd=0.5,
        sink=LangfuseSink(client=fake),
    )

    with (
        pytest.raises(RuntimeError, match="boom"),
        recorder.activate(),
        document_trace("doc-1", "clean"),
        stage_span("extract", SpanKind.EXTRACT, attempt=0),
    ):
        raise RuntimeError("boom")

    extract = next(
        item for item in fake.observations if item.kwargs["name"] == "extract"
    )
    update = extract.updates[-1]
    assert update["level"] == "ERROR"
    assert "boom" in update["status_message"]
    trace = recorder.as_payload()["traces"][0]
    assert [span["status"] for span in trace["spans"]] == ["error", "error"]


def test_a_failing_sink_never_fails_the_run() -> None:
    """A tracing outage leaves the local ledger intact."""

    class BrokenLangfuse:
        @contextmanager
        def start_as_current_observation(self, **kwargs: Any) -> Iterator[None]:
            raise RuntimeError("langfuse is down")
            yield None

    recorder = TraceRecorder(
        run_id="run-1",
        eur_per_usd=0.5,
        sink=LangfuseSink(client=BrokenLangfuse()),
    )

    _record_one_document(recorder)

    assert len(recorder.as_payload()["traces"]) == 1
    assert recorder.sink is not None and recorder.sink.errors
