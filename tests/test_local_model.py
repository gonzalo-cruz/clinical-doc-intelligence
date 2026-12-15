"""Tests for the FR-03 local-model measurement path."""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from cdi.eval import local_model
from cdi.eval.local_model import (
    GpuInfo,
    LocalRunReport,
    PortableSchemaClient,
    VramReading,
    VramSampler,
    load_fixture_document,
    measure_local_document,
    parse_vllm_generation_throughput,
    portable_json_schema,
    read_gpu_info,
    read_vram,
)
from cdi.extract import Language
from cdi.extract.llm import extraction_json_schema
from cdi.observe.cost import CallLedger, CallUsage

FIXTURES = Path(__file__).parent / "fixtures"
TEXT = (FIXTURES / "discharge_summary_es.txt").read_text(encoding="utf-8")


def provider_payload() -> dict[str, Any]:
    """Convert the hand-written extraction into the provider's flat payload."""
    extraction = json.loads(
        (FIXTURES / "extraction_es.json").read_text(encoding="utf-8")
    )
    fields = []
    for field in extraction["fields"]:
        evidence = field["evidence"]
        fields.append(
            {
                "resource_type": field["resource_type"],
                "field_path": field["field_path"],
                "occurrence_index": field["occurrence_index"],
                "presence": field["presence"],
                "value": field["value"],
                "evidence_text": evidence["text"] if evidence else None,
            }
        )
    return {"fields": fields}


def test_portable_schema_spells_nullable_as_a_type_union() -> None:
    """The local dialect keeps the contract but not the OpenAPI keyword."""
    original = extraction_json_schema()
    converted = portable_json_schema(original)

    item = converted["properties"]["fields"]["items"]
    assert item["properties"]["value"]["type"] == ["string", "null"]
    assert item["properties"]["evidence_text"]["type"] == ["string", "null"]
    assert "nullable" not in json.dumps(converted)
    assert (
        item["properties"]["presence"]["enum"]
        == original["properties"]["fields"]["items"]["properties"]["presence"]["enum"]
    )
    assert item["required"] == original["properties"]["fields"]["items"]["required"]
    assert (
        original["properties"]["fields"]["items"]["properties"]["value"]["nullable"]
        is True
    )


def test_portable_schema_is_idempotent() -> None:
    """Converting an already-portable schema changes nothing."""
    converted = portable_json_schema(extraction_json_schema())

    assert portable_json_schema(converted) == converted


def test_wrapper_sends_the_portable_schema() -> None:
    """The wrapper converts the schema before the inner client sees it."""

    class SpyClient:
        """Record the schema the wrapper passes down."""

        model = "fake/local"
        ledger = CallLedger()

        def complete(
            self,
            *,
            messages: Sequence[Mapping[str, str]],
            response_schema: Mapping[str, Any],
            schema_name: str,
        ) -> str:
            """Keep the schema and return an empty object."""
            self.schema = response_schema
            return "{}"

    spy = SpyClient()
    PortableSchemaClient(spy).complete(
        messages=[],
        response_schema=extraction_json_schema(),
        schema_name="schema",
    )

    item = spy.schema["properties"]["fields"]["items"]
    assert item["properties"]["value"]["type"] == ["string", "null"]
    assert "nullable" not in json.dumps(spy.schema)


def test_wrapper_forwards_with_ledger_for_concurrent_workers() -> None:
    """A worker clone keeps the dialect and gets its own ledger."""

    class LedgerClient:
        """Minimal client implementing the worker-clone contract."""

        model = "fake/local"

        def __init__(self, ledger: CallLedger | None = None) -> None:
            self.ledger = ledger if ledger is not None else CallLedger()

        def complete(self, **_kwargs: object) -> str:
            """Return an empty payload."""
            return "{}"

        def with_ledger(self, ledger: CallLedger) -> LedgerClient:
            """Return a copy recording into ``ledger``."""
            return LedgerClient(ledger)

    ledger = CallLedger()
    clone = PortableSchemaClient(LedgerClient()).with_ledger(ledger)

    assert isinstance(clone, PortableSchemaClient)
    assert clone.ledger is ledger
    assert clone.model == "fake/local"


def test_wrapper_refuses_a_client_without_worker_clones() -> None:
    """The failure names the missing contract instead of surfacing later."""

    class NoClone:
        """A client that cannot isolate a worker ledger."""

        model = "fake/local"
        ledger = CallLedger()

        def complete(self, **_kwargs: object) -> str:
            """Return an empty payload."""
            return "{}"

    with pytest.raises(TypeError, match="per-worker ledgers"):
        PortableSchemaClient(NoClone()).with_ledger(CallLedger())


def test_read_vram_parses_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Used and total MiB come out of the CSV row."""
    monkeypatch.setattr(local_model, "_nvidia_smi", lambda _: "6144, 15360")

    assert read_vram() == VramReading(used_mb=6144, total_mb=15360)


def test_read_vram_returns_none_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing nvidia-smi is 'unknown', never zero."""
    monkeypatch.setattr(local_model, "_nvidia_smi", lambda _: None)

    assert read_vram() is None


def test_read_gpu_info_parses_name_memory_and_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The card description is read from one nvidia-smi query."""
    monkeypatch.setattr(
        local_model,
        "_nvidia_smi",
        lambda _: "Tesla T4, 15360, 535.104.05",
    )

    assert read_gpu_info() == GpuInfo(
        name="Tesla T4",
        total_mb=15360,
        driver="535.104.05",
    )


def test_sampler_keeps_the_highest_reading() -> None:
    """The peak survives readings below the baseline."""
    sampler = VramSampler(
        probe=lambda: VramReading(used_mb=1000, total_mb=15360),
        interval=10.0,
    )
    sampler.start()
    sampler.observe(VramReading(used_mb=12000, total_mb=15360))
    sampler.observe(VramReading(used_mb=4000, total_mb=15360))
    sampler.stop()

    assert sampler.baseline == VramReading(used_mb=1000, total_mb=15360)
    assert sampler.peak_used_mb == 12000
    assert sampler.total_mb == 15360


def test_parse_vllm_throughput_reads_the_gauge() -> None:
    """The vLLM lifetime average is summed over its label sets."""
    text = (
        "# HELP vllm:avg_generation_throughput_toks_per_s throughput\n"
        "# TYPE vllm:avg_generation_throughput_toks_per_s gauge\n"
        'vllm:avg_generation_throughput_toks_per_s{model_name="qwen"} 42.5\n'
        'vllm:avg_generation_throughput_toks_per_s{model_name="other"} 7.5\n'
    )

    assert parse_vllm_generation_throughput(text) == 50.0


def test_parse_vllm_throughput_ignores_missing_and_nan() -> None:
    """Absent or non-finite gauges are unknown, not zero."""
    assert parse_vllm_generation_throughput("") is None
    assert (
        parse_vllm_generation_throughput(
            "vllm:avg_generation_throughput_toks_per_s NaN\n"
        )
        is None
    )


def test_fixture_prefers_the_requested_language(tmp_path: Path) -> None:
    """A Spanish note is the default when the fixture has both languages."""
    path = tmp_path / "fixture.json"
    path.write_text(
        json.dumps(
            {
                "format": 1,
                "documents": [
                    {"document_id": "en-1", "language": "en", "text": "note"},
                    {"document_id": "es-1", "language": "es", "text": "nota"},
                ],
            }
        ),
        encoding="utf-8",
    )

    assert load_fixture_document(path)[0] == "en-1"
    assert load_fixture_document(path, language=Language.ES)[0] == "es-1"
    assert load_fixture_document(path, document_id="en-1")[0] == "en-1"
    with pytest.raises(ValueError):
        load_fixture_document(path, document_id="missing")


class ScriptedClient:
    """Completion client that answers once and records provider usage."""

    model = "fake/local"

    def __init__(self, payload: Mapping[str, Any]) -> None:
        """Store the response and start an empty ledger."""
        self.payload = payload
        self.ledger = CallLedger()

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Record one call with fixed usage and return the payload."""
        self.ledger.record(
            CallUsage(
                model=self.model,
                milliseconds=1000.0,
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
            )
        )
        return json.dumps(self.payload)


def test_measure_reports_tokens_rate_and_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One valid document yields the hardware and throughput facts."""
    gpu = GpuInfo(name="Tesla T4", total_mb=15360, driver="535.104.05")
    monkeypatch.setattr(local_model, "read_gpu_info", lambda: gpu)
    sampler = VramSampler(
        probe=lambda: VramReading(used_mb=6000, total_mb=15360),
        interval=10.0,
    )

    report = measure_local_document(
        document_id="syn-es-000123",
        language=Language.ES,
        text=TEXT,
        client=ScriptedClient(provider_payload()),
        quant="awq-4bit",
        context_tokens=8192,
        load_seconds=90.0,
        gpu_memory_utilization=0.9,
        server_generation_tokens_per_second=31.5,
        sampler=sampler,
    )

    assert isinstance(report, LocalRunReport)
    assert report.completed is True
    assert report.valid is True
    assert report.fields == 11
    assert report.call_seconds == 1.0
    assert report.output_tokens_per_second == pytest.approx(50.0)
    assert report.total_tokens_per_second == pytest.approx(150.0)
    assert report.gpu == gpu
    assert report.vram_baseline_mb == 6000
    assert report.vram_peak_mb == 6000
    assert report.vram_total_mb == 15360
    assert report.gpu_memory_utilization == 0.9
    assert report.load_seconds == 90.0
    assert report.server_generation_tokens_per_second == 31.5
    assert report.error is None


def test_measure_reports_an_invalid_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed call with a bad payload is invalid, not an exception."""
    monkeypatch.setattr(local_model, "read_gpu_info", lambda: None)
    sampler = VramSampler(probe=lambda: None, interval=10.0)

    report = measure_local_document(
        document_id="syn-es-000123",
        language=Language.ES,
        text=TEXT,
        client=ScriptedClient({"fields": []}),
        quant="awq-4bit",
        context_tokens=8192,
        sampler=sampler,
    )

    assert report.completed is True
    assert report.valid is False
    assert report.fields == 0
    assert report.error is not None and "no fields" in report.error


class _StubHandler(http.server.BaseHTTPRequestHandler):
    """OpenAI-compatible stub that records the request body."""

    requests: list[dict[str, Any]] = []
    payload: dict[str, Any] = {}

    def do_POST(self) -> None:
        """Answer a chat completion and keep the request."""
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).requests.append(body)
        content = json.dumps(type(self).payload)
        data = json.dumps(
            {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "created": 0,
                "model": "stub",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1234,
                    "completion_tokens": 567,
                    "total_tokens": 1801,
                },
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        """Expose the vLLM throughput gauge."""
        data = b"vllm:avg_generation_throughput_toks_per_s 31.5\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args: object) -> None:
        """Silence the test server."""


@pytest.fixture
def stub_server() -> Iterator[tuple[http.server.ThreadingHTTPServer, type]]:
    """Serve one OpenAI-compatible endpoint for the script test."""
    handler = type(
        "StubHandler",
        (_StubHandler,),
        {"requests": [], "payload": provider_payload()},
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_script_sends_the_portable_schema_and_reports_tokens(
    stub_server: tuple[http.server.ThreadingHTTPServer, type],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The measurement script talks to the server and prints the report."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    server, handler = stub_server
    fixture = tmp_path / "fixture.json"
    fixture.write_text(
        json.dumps(
            {
                "format": 1,
                "documents": [
                    {
                        "document_id": "syn-es-000123",
                        "language": "es",
                        "text": TEXT,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    import local_model_setup

    code = local_model_setup.main(
        [
            "--fixture",
            str(fixture),
            "--model",
            "hosted_vllm/qwen2.5-7b-instruct-awq",
            "--quant",
            "awq-4bit",
            "--context",
            "8192",
            "--load-seconds",
            "90",
            "--gpu-memory-utilization",
            "0.9",
            "--api-base",
            f"http://127.0.0.1:{server.server_port}/v1",
            "--api-key",
            "local",
            "--timeout",
            "30",
            "--log-level",
            "ERROR",
        ]
    )

    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["completed"] is True
    assert report["prompt_tokens"] == 1234
    assert report["completion_tokens"] == 567
    assert report["output_tokens_per_second"] > 0
    assert report["server_generation_tokens_per_second"] == 31.5
    assert report["load_seconds"] == 90.0
    assert report["gpu_memory_utilization"] == 0.9

    request = handler.requests[0]
    schema = request["response_format"]["json_schema"]["schema"]
    item = schema["properties"]["fields"]["items"]
    assert item["properties"]["value"]["type"] == ["string", "null"]
    assert (
        "Condition.code is the diagnosis display term"
        in request["messages"][0]["content"]
    )
