"""Measure one self-hosted model on one document (FR-03).

The self-hosted baseline is a quantized open model served behind an
OpenAI-compatible endpoint (vLLM on Colab Pro). The eval CLI already knows how
to extract a split; this module adds what the one-document setup needs and the
CLI does not report: the GPU, the quantization, the peak VRAM while the call
runs, the model load time, and the tokens per second of that call.

The document is taken from the committed replay fixture rather than the
synthetic corpus, so a Colab session can measure a model without generating
the corpus or holding the external data. The prompt and schema are the ones
:func:`~cdi.extract.llm.extract_document` uses for the frontier run; the only
difference is the JSON Schema dialect the local decoder needs
(:func:`~cdi.extract.llm.portable_json_schema`).

VRAM is sampled with ``nvidia-smi`` in a small thread because a chat completion
has no memory telemetry of its own. vLLM reserves most of the card for KV cache
up front, so the peak is the server's footprint, not the weight size alone; the
report keeps the total so the reader can see the fraction. On a host without a
CUDA GPU every GPU field stays ``None`` instead of inventing zero.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.request import urlopen

from pydantic import BaseModel, ConfigDict, Field

from cdi.extract import Language
from cdi.extract.llm import CompletionClient, ExtractionError, extract_document
from cdi.observe.cost import CallLedger

_METRIC = "vllm:avg_generation_throughput_toks_per_s"


def portable_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return the provider schema in standard JSON Schema for local decoders.

    ``extraction_json_schema`` marks nullable fields with OpenAPI's
    ``nullable: true`` because Gemini accepts it. A decoder that targets JSON
    Schema draft-07 (vLLM/xgrammar, llama.cpp grammars) treats the unknown
    keyword as absent, which turns a nullable string into a required string and
    rejects ``null``. This conversion spells the same contract with
    ``type: ["string", "null"]`` instead. Field paths, enums, required lists
    and the object shape are untouched, so the frontier and self-hosted runs
    still share one contract in two dialects.

    The conversion lives here, not in ``cdi.extract``, because the FO-06 replay
    lock hashes the extraction package: a self-hosted-only dialect must not
    declare the frozen benchmark stale.

    Args:
        schema: A JSON Schema object, typically ``extraction_json_schema()``.

    Returns:
        A new schema with every ``nullable`` keyword removed. The input is not
        mutated.
    """
    return _portable_node(copy.deepcopy(schema))


def _portable_node(node: Any) -> Any:
    """Convert one schema node and its children to the portable dialect."""
    if isinstance(node, list):
        return [_portable_node(item) for item in node]
    if not isinstance(node, dict):
        return node
    result = {
        key: _portable_node(value) for key, value in node.items() if key != "nullable"
    }
    declared = result.get("type")
    if node.get("nullable") is True:
        if isinstance(declared, str):
            result["type"] = [declared, "null"]
        elif isinstance(declared, list) and "null" not in declared:
            result["type"] = [*declared, "null"]
    return result


@dataclass(frozen=True, slots=True)
class PortableSchemaClient:
    """Wrap a completion client and send it standard JSON Schema.

    The wrapper keeps the dialect conversion on the eval side, so a self-hosted
    run does not touch the hashed extraction package. Model id and ledger are
    delegated, so the run layer and the cost report see the same objects.
    """

    client: CompletionClient

    @property
    def model(self) -> str:
        """Return the wrapped client's model id."""
        return self.client.model

    @property
    def ledger(self) -> CallLedger:
        """Return the wrapped client's call ledger."""
        return self.client.ledger

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Call the wrapped client with the portable schema."""
        return self.client.complete(
            messages=messages,
            response_schema=portable_json_schema(response_schema),
            schema_name=schema_name,
        )

    def with_ledger(self, ledger: CallLedger) -> PortableSchemaClient:
        """Return a worker copy sharing the dialect and isolating its ledger.

        The split runner supports concurrent workers by cloning the client per
        thread. The wrapper has to forward that contract, or a local run with
        ``--workers`` fails before the first call.
        """
        clone = getattr(self.client, "with_ledger", None)
        if not callable(clone):
            raise TypeError(
                f"{type(self.client).__name__} does not support per-worker ledgers"
            )
        return PortableSchemaClient(clone(ledger))


class GpuInfo(BaseModel):
    """The card a measurement ran on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    total_mb: int = Field(ge=0)
    driver: str | None = None


class LocalRunReport(BaseModel):
    """One document measured on one self-hosted model.

    ``request_seconds`` is the wall time around extraction (call plus local
    parsing and grounding); ``call_seconds`` is the provider request alone, and
    the token rates use it. ``server_generation_tokens_per_second`` is vLLM's
    own average since start, recorded when the server exposes ``/metrics``.
    ``gpu_memory_utilization`` is the fraction vLLM was told to reserve, so the
    peak can be read as a pool ceiling rather than a model requirement.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    model: str
    quant: str
    context_tokens: int = Field(gt=0)
    gpu: GpuInfo | None = None
    vram_baseline_mb: int | None = Field(default=None, ge=0)
    vram_peak_mb: int | None = Field(default=None, ge=0)
    vram_total_mb: int | None = Field(default=None, ge=0)
    gpu_memory_utilization: float | None = Field(default=None, gt=0, le=1)
    load_seconds: float | None = Field(default=None, ge=0)
    request_seconds: float = Field(ge=0)
    call_seconds: float | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    output_tokens_per_second: float | None = Field(default=None, ge=0)
    total_tokens_per_second: float | None = Field(default=None, ge=0)
    server_generation_tokens_per_second: float | None = Field(default=None, ge=0)
    completed: bool
    valid: bool
    fields: int = Field(ge=0)
    error: str | None = None


@dataclass(frozen=True, slots=True)
class VramReading:
    """One ``nvidia-smi`` memory reading, in MiB."""

    used_mb: int
    total_mb: int


def _nvidia_smi(fields: str) -> str | None:
    """Return one ``nvidia-smi`` CSV query, or ``None`` when it cannot run."""
    command = [
        "nvidia-smi",
        f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = result.stdout.strip()
    if result.returncode != 0 or not output:
        return None
    return output


def read_vram() -> VramReading | None:
    """Return the first GPU's used and total memory, or ``None`` off-GPU."""
    output = _nvidia_smi("memory.used,memory.total")
    if output is None:
        return None
    first = output.splitlines()[0]
    parts = [part.strip() for part in first.split(",")]
    if len(parts) < 2:
        return None
    try:
        used_mb, total_mb = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if used_mb < 0 or total_mb <= 0:
        return None
    return VramReading(used_mb=used_mb, total_mb=total_mb)


def read_gpu_info() -> GpuInfo | None:
    """Return the first GPU's name, total memory and driver, or ``None``."""
    output = _nvidia_smi("name,memory.total,driver_version")
    if output is None:
        return None
    first = output.splitlines()[0]
    parts = [part.strip() for part in first.split(",")]
    if len(parts) < 2:
        return None
    try:
        total_mb = int(parts[1])
    except ValueError:
        return None
    if total_mb <= 0:
        return None
    driver = parts[2] if len(parts) > 2 and parts[2] else None
    return GpuInfo(name=parts[0], total_mb=total_mb, driver=driver)


class VramSampler:
    """Sample GPU memory while a call runs and keep the highest reading.

    The sampler owns the thread, not the caller: start it before the request
    and stop it after, or use it as a context manager. A probe that returns
    ``None`` (no CUDA GPU, ``nvidia-smi`` missing) leaves every reading unset
    instead of recording a misleading zero.
    """

    def __init__(
        self,
        probe: Callable[[], VramReading | None] = read_vram,
        interval: float = 0.2,
    ) -> None:
        """Store the probe and sampling interval (seconds)."""
        self._probe = probe
        self._interval = interval
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline: VramReading | None = None
        self.peak_used_mb: int | None = None
        self.total_mb: int | None = None

    def start(self) -> None:
        """Take the baseline reading and start sampling in the background."""
        self._stop.clear()
        self.baseline = self._probe()
        self.observe(self.baseline)
        self._thread = threading.Thread(target=self._run, name="vram-sampler")
        self._thread.daemon = True
        self._thread.start()

    def stop(self) -> None:
        """Stop the background sampler and wait briefly for its thread."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._interval * 5))

    def observe(self, reading: VramReading | None) -> None:
        """Fold one reading into the baseline and the peak."""
        if reading is None:
            return
        with self._lock:
            self.total_mb = reading.total_mb
            peak = self.peak_used_mb
            if peak is None or reading.used_mb > peak:
                self.peak_used_mb = reading.used_mb

    def _run(self) -> None:
        """Sample until ``stop`` is called."""
        while not self._stop.wait(self._interval):
            self.observe(self._probe())

    def __enter__(self) -> VramSampler:
        """Start sampling."""
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        """Stop sampling."""
        self.stop()


def parse_vllm_generation_throughput(text: str) -> float | None:
    """Return vLLM's average generation throughput from Prometheus text.

    The gauge is averaged over the server's lifetime, so it is a second
    opinion on the call's token rate, not a replacement for it. Several label
    sets are summed because vLLM may report one per served model.
    """
    values: list[float] = []
    for line in text.splitlines():
        if not line.startswith(_METRIC):
            continue
        _, _, raw = line.rpartition(" ")
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0:
            values.append(value)
    return sum(values) if values else None


def fetch_vllm_generation_throughput(
    api_base: str,
    timeout: float = 2.0,
) -> float | None:
    """Read the throughput gauge from a vLLM server, or ``None``.

    ``/metrics`` lives on the server root, not under the OpenAI ``/v1`` prefix,
    so the prefix is removed before the request.
    """
    base = api_base.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        with urlopen(f"{base}/metrics", timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    return parse_vllm_generation_throughput(body)


def load_fixture_document(
    path: Path,
    document_id: str | None = None,
    language: Language | None = None,
) -> tuple[str, str, Language]:
    """Read one note out of a committed replay fixture.

    Args:
        path: Fixture JSON with a ``documents`` list of ``document_id``,
            ``language`` and ``text``.
        document_id: Exact document to load; when omitted the first match for
            ``language`` (or the first document) is used.
        language: Preferred language when ``document_id`` is omitted.

    Returns:
        The document id, its note text and its language.

    Raises:
        ValueError: If the fixture is empty or the requested document is
            missing.
    """
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    documents = payload.get("documents") if isinstance(payload, Mapping) else None
    if not isinstance(documents, list) or not documents:
        raise ValueError(f"fixture {path} has no documents")
    if document_id is not None:
        for document in documents:
            if isinstance(document, Mapping) and document.get("document_id") == (
                document_id
            ):
                return _document(document)
        raise ValueError(f"document {document_id!r} is not in {path}")
    candidates = documents
    if language is not None:
        preferred = [
            document
            for document in documents
            if isinstance(document, Mapping)
            and document.get("language") == language.value
        ]
        candidates = preferred or documents
    document = candidates[0]
    if not isinstance(document, Mapping):
        raise ValueError(f"fixture {path} has a malformed first document")
    return _document(document)


def _document(document: Mapping[str, Any]) -> tuple[str, str, Language]:
    """Validate and unpack one fixture document."""
    document_id = document.get("document_id")
    text = document.get("text")
    language = document.get("language")
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("fixture document has no document_id")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"fixture document {document_id} has no text")
    if not isinstance(language, str):
        raise ValueError(f"fixture document {document_id} has no language")
    return document_id, text, Language(language)


def measure_local_document(
    *,
    document_id: str,
    language: Language,
    text: str,
    client: CompletionClient,
    quant: str,
    context_tokens: int,
    load_seconds: float | None = None,
    gpu_memory_utilization: float | None = None,
    server_generation_tokens_per_second: float | None = None,
    sampler: VramSampler | None = None,
    gpu: GpuInfo | None = None,
) -> LocalRunReport:
    """Run one document and report the hardware and throughput facts.

    Args:
        document_id: Document id from the fixture.
        language: Language of the note.
        text: Note text.
        client: Provider adapter. Exactly one call is expected; its ledger row
            supplies the token counts and the request time.
        quant: Quantization label, for example ``awq-4bit``.
        context_tokens: Context window the server was started with.
        load_seconds: Time from server start to readiness, when measured.
        gpu_memory_utilization: Fraction of the card vLLM was told to reserve.
        server_generation_tokens_per_second: vLLM's own throughput gauge.
        sampler: Memory sampler; a default one is created when omitted.
        gpu: Card description; probed with ``nvidia-smi`` when omitted.

    Returns:
        The report. A schema-invalid extraction is reported as
        ``valid=False`` with the error, not raised: the call still ran and its
        cost is part of the measurement.
    """
    sampler = sampler or VramSampler()
    calls_before = len(client.ledger.calls)
    started = perf_counter()
    extraction = None
    error: str | None = None
    sampler.start()
    try:
        extraction = extract_document(
            document_id,
            language,
            text,
            client=client,
        )
    except ExtractionError as exc:
        error = str(exc)
    finally:
        request_seconds = perf_counter() - started
        sampler.stop()

    calls = client.ledger.calls[calls_before:]
    usage = calls[-1] if calls else None
    completed = usage is not None and usage.error is None
    if usage is not None and usage.error is not None:
        error = error or usage.error
    if error is None and not completed:
        error = "no provider call was recorded"
    call_seconds = (
        usage.milliseconds / 1000.0
        if usage is not None and usage.milliseconds
        else None
    )
    completion_tokens = usage.completion_tokens if usage is not None else None
    total_tokens = usage.total_tokens if usage is not None else None
    output_rate = _rate(completion_tokens, call_seconds)
    total_rate = _rate(total_tokens, call_seconds)
    return LocalRunReport(
        document_id=document_id,
        model=client.model,
        quant=quant,
        context_tokens=context_tokens,
        gpu=gpu or read_gpu_info(),
        vram_baseline_mb=sampler.baseline.used_mb if sampler.baseline else None,
        vram_peak_mb=sampler.peak_used_mb,
        vram_total_mb=sampler.total_mb,
        gpu_memory_utilization=gpu_memory_utilization,
        load_seconds=load_seconds,
        request_seconds=request_seconds,
        call_seconds=call_seconds,
        prompt_tokens=usage.prompt_tokens if usage is not None else None,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        output_tokens_per_second=output_rate,
        total_tokens_per_second=total_rate,
        server_generation_tokens_per_second=server_generation_tokens_per_second,
        completed=completed,
        valid=extraction is not None,
        fields=len(extraction.fields) if extraction is not None else 0,
        error=error,
    )


def _rate(tokens: int | None, seconds: float | None) -> float | None:
    """Return tokens per second, or ``None`` when either side is unknown."""
    if tokens is None or seconds is None or seconds <= 0:
        return None
    return tokens / seconds


__all__ = [
    "GpuInfo",
    "LocalRunReport",
    "PortableSchemaClient",
    "VramReading",
    "VramSampler",
    "fetch_vllm_generation_throughput",
    "load_fixture_document",
    "measure_local_document",
    "parse_vllm_generation_throughput",
    "portable_json_schema",
    "read_gpu_info",
    "read_vram",
]
