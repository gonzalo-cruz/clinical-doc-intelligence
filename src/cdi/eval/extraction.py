"""Run Extraction v0 over a split and count schema-valid documents (FE-02/05).

A document is *schema-valid* when the provider response survives extraction,
validation and — when enabled — the bounded self-correction loop: the flat
payload parses, every field names a catalogue path, every present or negated
field carries a value and an evidence span that slices out of the note, the
document validates as a :class:`~cdi.extract.fields.DocumentExtraction`, and
the assembled record passes :func:`cdi.validate.validate_extraction`. The loop
retries a rejected response with its named issues up to a cap; the cap is
recorded in ``corrections.json`` beside the run.

Invalid documents are not written into the prediction run. Their ids go into
``schema_validity.json`` (and the loop's history into ``corrections.json``), so
the harness reports them as missing instead of scoring a half-valid file, and
both the acceptance rate and the retry gain/cost are reproducible from the run
directory. A document that is still invalid at the cap is marked failed, never
silently dropped.

Every provider call is also written to ``costs.json`` from the client's ledger:
one row per call (retries and transport failures included) with tokens, USD,
EUR and milliseconds, plus the rate used to convert USD→EUR (FE-08). A replay
cache hit (FE-09) is a row too, marked ``cache_hit`` and carrying no usage, so
the attempt count stays complete while the live spend is zero. A document whose
rows were all replays is tagged in ``traces.json``, and its manifest says the
run was a replay.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from cdi import __version__
from cdi.code.coder import ClinicalCoder
from cdi.eval.harness import SplitGroundTruth
from cdi.eval.predictions import PredictionRun, Regime, Variant
from cdi.extract import DocumentExtraction, Language
from cdi.extract.llm import (
    PROMPT_VERSION,
    CompletionClient,
    ExtractionError,
)
from cdi.ingest import SegmentationError, segment_document
from cdi.observe.cost import CallLedger
from cdi.observe.trace import (
    Span,
    SpanKind,
    TraceRecorder,
    TraceSink,
    current_recorder,
    document_trace,
    stage_span,
)
from cdi.validate.repair import (
    DEFAULT_MAX_RETRIES,
    CorrectionOutcome,
    extract_with_correction,
)

logger = logging.getLogger(__name__)

VALIDITY_FILE = "schema_validity.json"
CORRECTIONS_FILE = "corrections.json"
COSTS_FILE = "costs.json"
TRACES_FILE = "traces.json"


@dataclass(frozen=True, slots=True)
class ExtractionInput:
    """One document variant to extract.

    Attributes:
        document_id: Document id from the split manifest.
        language: Language the note is written in.
        variant: Clean or degraded variant.
        text: Note text the extractor receives.
        cache_hit: Declare the input a replay when the caller already knows
            every response is cached. Per-document hits are otherwise detected
            from the ledger rows, so a replay is tagged either way (FE-09/FO-02).
    """

    document_id: str
    language: Language
    variant: Variant
    text: str
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class ExtractionFailure:
    """One document that failed the extraction or validation contract."""

    document_id: str
    variant: Variant
    reason: str


@dataclass(frozen=True, slots=True)
class SchemaValidityReport:
    """How many documents of a run came back as valid extractions."""

    documents: int
    valid: int
    failures: tuple[ExtractionFailure, ...]

    @property
    def rate(self) -> float | None:
        """Return the valid fraction, or ``None`` for an empty request."""
        if self.documents == 0:
            return None
        return self.valid / self.documents

    def meets(self, minimum: float) -> bool:
        """Return whether the run reaches an acceptance threshold."""
        rate = self.rate
        return rate is not None and rate >= minimum

    def as_payload(self, minimum: float) -> dict[str, Any]:
        """Return the deterministic JSON payload written beside the run."""
        return {
            "documents": self.documents,
            "valid": self.valid,
            "valid_rate": self.rate,
            "minimum_rate": minimum,
            "passed": self.meets(minimum),
            "failures": [
                {
                    "document_id": failure.document_id,
                    "variant": failure.variant.value,
                    "reason": failure.reason,
                }
                for failure in self.failures
            ],
        }


@dataclass(frozen=True, slots=True)
class DocumentCorrection:
    """One document variant's retry history for the corrections report.

    Attributes:
        document_id: Document the attempts targeted.
        variant: Clean or degraded variant that was extracted.
        attempts: Number of provider calls made.
        recovered_at: 0-based attempt that validated, or ``None`` on failure.
        reason: Last named issues when the document failed.
        elapsed_seconds: Wall-clock time spent on its attempts.
    """

    document_id: str
    variant: Variant
    attempts: int
    recovered_at: int | None
    reason: str | None = None
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class CorrectionReport:
    """Retry gain and cost of one extraction run (FE-05).

    ``valid_first_attempt`` is the no-retry baseline; ``recovered_by_round``
    counts the documents each retry round recovered, which is the loop's gain.
    ``calls`` and ``retry_calls`` are the cost it added. A failed document stays
    in ``failed`` with its last issues: it is reported, not dropped.
    """

    max_retries: int
    corrections: tuple[DocumentCorrection, ...]

    @property
    def documents(self) -> int:
        """Return how many document variants were attempted."""
        return len(self.corrections)

    @property
    def valid(self) -> int:
        """Return how many variants produced a valid document."""
        return sum(1 for item in self.corrections if item.recovered_at is not None)

    @property
    def valid_first_attempt(self) -> int:
        """Return how many variants needed no retry."""
        return sum(1 for item in self.corrections if item.recovered_at == 0)

    def recovered_by_round(self) -> tuple[int, ...]:
        """Return documents recovered by each retry round, round 1 first."""
        return tuple(
            sum(1 for item in self.corrections if item.recovered_at == round_index)
            for round_index in range(1, self.max_retries + 1)
        )

    @property
    def failed(self) -> tuple[DocumentCorrection, ...]:
        """Return the documents still invalid at the cap."""
        return tuple(item for item in self.corrections if item.recovered_at is None)

    @property
    def calls(self) -> int:
        """Return the total provider calls, retries included."""
        return sum(item.attempts for item in self.corrections)

    @property
    def retry_calls(self) -> int:
        """Return the calls the loop added beyond one per document."""
        return sum(item.attempts - 1 for item in self.corrections)

    @property
    def elapsed_seconds(self) -> float:
        """Return the summed wall-clock time of every call."""
        return sum(item.elapsed_seconds for item in self.corrections)

    def as_payload(self) -> dict[str, Any]:
        """Return the JSON payload written beside the run."""
        recovered = [
            {
                "document_id": item.document_id,
                "variant": item.variant.value,
                "attempt": item.recovered_at,
            }
            for item in self.corrections
            if item.recovered_at is not None and item.recovered_at > 0
        ]
        return {
            "max_retries": self.max_retries,
            "documents": self.documents,
            "valid": self.valid,
            "valid_first_attempt": self.valid_first_attempt,
            "recovered_by_round": list(self.recovered_by_round()),
            "recovered": recovered,
            "failed": [
                {
                    "document_id": item.document_id,
                    "variant": item.variant.value,
                    "attempts": item.attempts,
                    "reason": item.reason,
                }
                for item in self.failed
            ],
            "cost": {
                "calls": self.calls,
                "retry_calls": self.retry_calls,
                "elapsed_seconds": round(self.elapsed_seconds, 3),
            },
        }


def _correction(outcome: CorrectionOutcome, variant: Variant) -> DocumentCorrection:
    """Turn one loop outcome into its report row."""
    return DocumentCorrection(
        document_id=outcome.document_id,
        variant=variant,
        attempts=len(outcome.attempts),
        recovered_at=outcome.recovered_at,
        reason=outcome.failure,
        elapsed_seconds=outcome.elapsed_seconds,
    )


def extraction_inputs(
    ground_truth: SplitGroundTruth,
    *,
    variants: Sequence[Variant] = (Variant.CLEAN, Variant.DEGRADED),
    limit: int | None = None,
    cache_hit: bool = False,
) -> list[ExtractionInput]:
    """Return the document variants to extract, in manifest order.

    Args:
        ground_truth: The split's documents and variant texts.
        variants: Variant directories to read; defaults to both.
        limit: Maximum documents per variant, for a smoke run.
        cache_hit: Tag every input as a replay of cached responses.

    Returns:
        One input per document and variant.

    Raises:
        ValueError: If ``limit`` is not a positive integer.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")
    entries = ground_truth.manifest.documents
    if limit is not None:
        entries = entries[:limit]
    return [
        ExtractionInput(
            document_id=entry.document_id,
            language=entry.language,
            variant=variant,
            text=ground_truth.texts[entry.document_id][variant],
            cache_hit=cache_hit,
        )
        for variant in variants
        for entry in entries
    ]


def _record_coding(
    coder: ClinicalCoder | None,
    item: ExtractionInput,
    outcome: CorrectionOutcome,
) -> None:
    """Attach the code span after a valid extraction when a coder is supplied."""
    if coder is None or outcome.extraction is None:
        return
    with stage_span(
        "code",
        SpanKind.CODE,
        available=True,
        coder=getattr(coder, "name", type(coder).__name__),
    ) as span:
        try:
            results = coder.code_extraction(item.text, outcome.extraction)
        except Exception as exc:  # noqa: BLE001 - coding must not drop a run
            if span is not None:
                span.set_error(str(exc))
            logger.warning(
                "coding failed for %s: %s",
                item.document_id,
                exc,
            )
            return
        if span is not None:
            span.set_attribute("mentions", len(results))
            span.set_attribute(
                "candidates",
                sum(len(row.candidates) for row in results),
            )


def _extract_one(
    item: ExtractionInput,
    client: CompletionClient,
    *,
    max_retries: int,
    coder: ClinicalCoder | None = None,
) -> CorrectionOutcome:
    """Run segmentation and bounded extraction for one document variant."""
    calls_before = len(client.ledger.calls)
    with document_trace(
        item.document_id,
        item.variant.value,
        language=item.language.value,
        text_chars=len(item.text),
        cache_hit=item.cache_hit,
    ) as document_span:
        _record_segmentation(item.text, item.language)
        outcome = extract_with_correction(
            item.document_id,
            item.language,
            item.text,
            client=client,
            max_retries=max_retries,
        )
        _mark_replay(document_span, client.ledger, calls_before)
        _record_coding(coder, item, outcome)
        if outcome.extraction is None and document_span is not None:
            document_span.set_error(outcome.failure or "extraction failed")
    return outcome


def _run_worker_item(
    item: ExtractionInput,
    client: CompletionClient,
    *,
    max_retries: int,
    parent_recorder: TraceRecorder | None,
    coder: ClinicalCoder | None = None,
) -> tuple[CorrectionOutcome, CallLedger, TraceRecorder | None, int, int]:
    """Run one extraction inside a worker thread with isolated ledger and trace."""
    clone = getattr(client, "with_ledger", None)
    if not callable(clone):
        raise ValueError(
            f"workers > 1 requires a client with with_ledger(); "
            f"got {type(client).__name__}"
        )
    local_ledger = CallLedger(eur_per_usd=client.ledger.eur_per_usd)
    worker_client = clone(local_ledger)
    if parent_recorder is None:
        outcome = _extract_one(
            item,
            worker_client,
            max_retries=max_retries,
            coder=coder,
        )
        return (
            outcome,
            local_ledger,
            None,
            getattr(worker_client, "hits", 0),
            getattr(worker_client, "misses", 0),
        )
    local_recorder = TraceRecorder(
        run_id=parent_recorder.run_id,
        eur_per_usd=parent_recorder.eur_per_usd,
        sink=parent_recorder.sink,
    )
    with local_recorder.activate():
        outcome = _extract_one(
            item,
            worker_client,
            max_retries=max_retries,
            coder=coder,
        )
    return (
        outcome,
        local_ledger,
        local_recorder,
        getattr(worker_client, "hits", 0),
        getattr(worker_client, "misses", 0),
    )


def run_extraction(
    documents: Iterable[ExtractionInput],
    client: CompletionClient,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    workers: int = 1,
    coder: ClinicalCoder | None = None,
) -> tuple[
    dict[Variant, dict[str, DocumentExtraction]],
    SchemaValidityReport,
    CorrectionReport,
]:
    """Extract every input, retrying rejected responses up to the cap.

    Args:
        documents: Document variants to extract.
        client: Provider adapter, or a test double.
        max_retries: Correction attempts after the first call; 0 disables the
            loop.
        workers: Number of concurrent extraction threads (default 1). When
            greater than 1, each worker uses an isolated ledger and trace
            recorder that are merged back in manifest order so artifacts stay
            deterministic.
        coder: Optional CIE-10-ES coder; when supplied, each valid document
            records its ``code`` span inside the same trace.

    Returns:
        Valid extractions keyed by variant then document id, the validity
        report covering every requested input, and the retry gain/cost report.
        A document still invalid at the cap appears in both reports' failures.

    Raises:
        ValueError: If ``max_retries`` is outside the supported range or
            ``workers`` is less than 1.
    """
    if workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers}")
    predictions: dict[Variant, dict[str, DocumentExtraction]] = {
        variant: {} for variant in Variant
    }
    failures: list[ExtractionFailure] = []
    corrections: list[DocumentCorrection] = []
    items = list(documents)
    total = len(items)

    if workers == 1:
        outcomes: list[CorrectionOutcome] = []
        for idx, item in enumerate(items, start=1):
            outcomes.append(
                _extract_one(
                    item,
                    client,
                    max_retries=max_retries,
                    coder=coder,
                )
            )
            if total >= 50 and (idx % 50 == 0 or idx == total):
                logger.info("extracted %d/%d document variants", idx, total)
    else:
        parent_recorder = current_recorder()
        outcomes = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _run_worker_item,
                    item,
                    client,
                    max_retries=max_retries,
                    parent_recorder=parent_recorder,
                    coder=coder,
                )
                for item in items
            ]
            for idx, future in enumerate(futures, start=1):
                outcome, local_ledger, local_recorder, hits, misses = future.result()
                outcomes.append(outcome)
                for call in local_ledger.calls:
                    client.ledger.record(call)
                if hasattr(client, "hits"):
                    client.hits += hits  # type: ignore[attr-defined]
                if hasattr(client, "misses"):
                    client.misses += misses  # type: ignore[attr-defined]
                if parent_recorder is not None and local_recorder is not None:
                    parent_recorder.merge(local_recorder)
                if total >= 50 and (idx % 50 == 0 or idx == total):
                    logger.info("extracted %d/%d document variants", idx, total)

    for item, outcome in zip(items, outcomes, strict=True):
        corrections.append(_correction(outcome, item.variant))
        if outcome.extraction is None:
            failures.append(
                ExtractionFailure(
                    document_id=item.document_id,
                    variant=item.variant,
                    reason=outcome.failure or "extraction failed",
                )
            )
            continue
        predictions[item.variant][item.document_id] = outcome.extraction

    valid = sum(len(entries) for entries in predictions.values())
    return (
        predictions,
        SchemaValidityReport(
            documents=total,
            valid=valid,
            failures=tuple(failures),
        ),
        CorrectionReport(max_retries=max_retries, corrections=tuple(corrections)),
    )


def _mark_replay(span: Span | None, ledger: CallLedger, start: int) -> bool:
    """Tag a document trace when every call it made was a cache hit.

    The trace opens before the cache has answered, so the decision comes after
    the loop. A mixed document — some rows live, some replayed — is left live:
    it did spend money, and the per-call spans still carry the exact split.
    """
    added = ledger.calls[start:]
    replay = bool(added) and all(call.cache_hit for call in added)
    if replay and span is not None:
        recorder = current_recorder()
        if recorder is not None:
            recorder.mark_cache_hit(span.trace_id)
    return replay


def _record_segmentation(text: str, language: Language) -> None:
    """Measure the segment stage without letting it fail the extraction.

    The split artifacts already carry the final note text, so segmentation is
    not on the extraction path. It is still the first stage of the trace:
    running it here records the section count, or the reason a degraded note
    does not segment, and a segmentation failure stays a trace fact instead of
    becoming a new failure mode for the extractor.
    """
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


def default_run_id(split: str, model: str) -> str:
    """Return a prediction-run id that is safe as a directory name."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "model"
    return f"llm-{split}-{slug}"


def write_llm_run(
    ground_truth: SplitGroundTruth,
    run_dir: Path,
    client: CompletionClient,
    *,
    variants: Sequence[Variant] = (Variant.CLEAN, Variant.DEGRADED),
    limit: int | None = None,
    run_id: str | None = None,
    minimum_rate: float = 0.9,
    max_retries: int = DEFAULT_MAX_RETRIES,
    workers: int = 1,
    cache_hit: bool = False,
    sink: TraceSink | None = None,
    coder: ClinicalCoder | None = None,
) -> tuple[SchemaValidityReport, CorrectionReport]:
    """Extract a split, write valid predictions and all three run reports.

    ``costs.json`` covers only the calls this invocation made, even when the
    client is reused, and its row count is checked against the loop's call
    count before anything is written. ``traces.json`` is the local execution
    ledger; it is reconciled against ``costs.json`` and the run is refused if
    they disagree.

    Args:
        ground_truth: The split's manifests, texts and labels.
        run_dir: Destination directory. It must not already hold files: a
            stale valid document beside a new failure would make the run lie.
        client: Provider adapter, or a test double.
        variants: Variant directories to extract; defaults to both.
        limit: Maximum documents per variant, for a smoke run.
        run_id: Prediction-run id; defaults to ``llm-<split>-<model>``.
        minimum_rate: Acceptance threshold recorded in the validity report.
        max_retries: Correction attempts after the first call; 0 disables the
            loop.
        workers: Concurrent extraction threads (default 1).
        cache_hit: Tag every trace as a replay when the caller already knows
            the responses are cached. A run whose ledger rows are all cache hits
            is also tagged automatically, so a second run needs no extra flag.
        sink: Optional live trace sink. ``None`` writes only the local ledger,
            which is the offline default.
        coder: Optional CIE-10-ES coder; when supplied, each valid document
            records its ``code`` span in ``traces.json`` and the sink.

    Returns:
        The schema-validity report and the retry gain/cost report.

    Raises:
        ExtractionError: If the destination is not empty, the ledger loses a
            call, or the trace does not reconcile with ``costs.json``.
        ValueError: If ``variants`` is empty or repeats, or ``max_retries`` is
            outside the supported range.
        OSError: If a prediction file cannot be written.
    """
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("variants must be a non-empty list without repeats")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ExtractionError(
            f"{run_dir} is not empty; choose a new --out rather than mixing runs"
        )

    split = ground_truth.manifest.split.value
    resolved_run_id = run_id or default_run_id(split, client.model)
    calls_before = len(client.ledger.calls)
    recorder = TraceRecorder(
        run_id=resolved_run_id,
        eur_per_usd=client.ledger.eur_per_usd,
        sink=sink,
    )
    with recorder.activate():
        predictions, report, corrections = run_extraction(
            extraction_inputs(
                ground_truth,
                variants=variants,
                limit=limit,
                cache_hit=cache_hit,
            ),
            client,
            max_retries=max_retries,
            workers=workers,
            coder=coder,
        )
    run_ledger = client.ledger.snapshot(calls_before)
    if cache_hit:
        # The caller declared the run a replay, so every measured row is a
        # replay row. Keep its tokens (the trace still shows what the recorded
        # response looked like) but keep it out of the live column.
        run_ledger = CallLedger(
            eur_per_usd=run_ledger.eur_per_usd,
            calls=[replace(call, cache_hit=True) for call in run_ledger.calls],
        )
    if len(run_ledger) != corrections.calls:
        raise ExtractionError(
            f"ledger recorded {len(run_ledger)} calls but the loop made "
            f"{corrections.calls}; the client must record every call"
        )
    full_replay = bool(run_ledger.calls) and all(
        call.cache_hit for call in run_ledger.calls
    )
    costs_payload = run_ledger.as_payload()
    reconciliation = recorder.reconcile(costs_payload)
    if not reconciliation.ok:
        raise ExtractionError(
            "trace ledger does not reconcile with costs.json: "
            + "; ".join(reconciliation.mismatches)
        )
    run = PredictionRun(
        run_id=resolved_run_id,
        split=ground_truth.manifest.split,
        regime=Regime.SAMPLING,
        predictor=f"litellm:{client.model}",
        variants=tuple(variants),
        metadata={
            "extractor": "llm-v0",
            "prompt_version": PROMPT_VERSION,
            "model": client.model,
            "max_retries": str(max_retries),
            "self_correction": "on" if max_retries else "off",
            "cache_hit": "true" if cache_hit or full_replay else "false",
            "package_version": __version__,
        },
    )

    for variant, items in predictions.items():
        if variant not in variants:
            continue
        for document_id, extraction in items.items():
            _write_json(
                run_dir / variant.value / f"{document_id}.json",
                extraction.model_dump(mode="json"),
            )
    traces_payload = recorder.as_payload()
    traces_payload["reconciliation"] = reconciliation.as_payload()
    _write_json(run_dir / "manifest.json", run.model_dump(mode="json"))
    _write_json(run_dir / VALIDITY_FILE, report.as_payload(minimum_rate))
    _write_json(run_dir / CORRECTIONS_FILE, corrections.as_payload())
    _write_json(run_dir / COSTS_FILE, costs_payload)
    _write_json(run_dir / TRACES_FILE, traces_payload)
    return report, corrections


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic JSON: sorted keys, two-space indent, final newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


__all__ = [
    "CORRECTIONS_FILE",
    "COSTS_FILE",
    "TRACES_FILE",
    "VALIDITY_FILE",
    "CorrectionReport",
    "DocumentCorrection",
    "ExtractionFailure",
    "ExtractionInput",
    "SchemaValidityReport",
    "default_run_id",
    "extraction_inputs",
    "run_extraction",
    "write_llm_run",
]
