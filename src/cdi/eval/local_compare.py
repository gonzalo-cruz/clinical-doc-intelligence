"""Local vs frontier comparison and report (FR-05).

The FR-04 local run and the frontier run share the same split, variants,
prompt contract and correction cap; only the model differs. This module turns
their existing artifacts into the comparison the task asks for:

- **same documents and prompts**: the FR-04 coverage and contract checks are
  recomputed and reported, not asserted in prose;
- **cost and latency**: euros per document from the run's cost ledger (frontier)
  or amortised GPU wall time at a stated hourly rate (self-hosted), p50/p95
  document and provider-call latency from the trace roots and spans, and output
  tokens per second from completion tokens over live provider call time;
- **hardware**: GPU, VRAM, quantisation and context from a recorded hardware
  profile, kept separate from the trace ledger because the run itself does not
  store the card;
- **the gap**: schema validity and field-level quality (macro F1, critical miss,
  per-field degraded F1) plus failure categories and valid rate by degradation
  class.

Everything is read from files on disk; no provider is called and no timestamp
is written, so the same inputs produce the same JSON and Markdown bytes.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cdi.degrade import TextClass
from cdi.eval.extraction import (
    CORRECTIONS_FILE,
    COSTS_FILE,
    TRACES_FILE,
    VALIDITY_FILE,
)
from cdi.eval.harness import HarnessError, evaluate
from cdi.eval.local_run import (
    LocalRunError,
    check_run_coverage,
    compare_run_contract,
    load_split_manifest,
)
from cdi.eval.predictions import PredictionError, Variant, load_prediction_run
from cdi.eval.report import EvalReport
from cdi.eval.splits import SplitManifest

JSON_REPORT = "local_vs_frontier.json"
MARKDOWN_REPORT = "local_vs_frontier.md"
DEFAULT_HARDWARE_PATH = Path("evals/local-run/fr04-hardware.json")

# Colab Pro A100 amortised planning rate, not a live quote. A 40 GB A100 with
# 0.30 GPU utilisation ran the FR-04 split; the report stamps the rate used so
# changing it is a new assumption, not a silent rewrite of the old figure.
DEFAULT_GPU_EUR_PER_HOUR = 1.50

_VARIANT_ORDER = {Variant.CLEAN: 0, Variant.DEGRADED: 1}
_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("grounding", re.compile(r"has no evidence in the note", re.IGNORECASE)),
    (
        "context window exceeded",
        re.compile(r"contextwindowexceedederror|context length", re.IGNORECASE),
    ),
    ("invalid canonical value", re.compile(r"not canonical timing|is not a dose")),
    (
        "invalid date",
        re.compile(r"not a calendar date|is not an iso 8601 date", re.IGNORECASE),
    ),
    ("negated without value", re.compile(r"negated without a value", re.IGNORECASE)),
    ("present without value", re.compile(r"present without a value", re.IGNORECASE)),
    (
        "missing required patient name",
        re.compile(r"no name was extracted|must identify the patient", re.IGNORECASE),
    ),
    ("invalid JSON", re.compile(r"not valid json", re.IGNORECASE)),
    ("provider call failed", re.compile(r"call failed", re.IGNORECASE)),
    ("empty extraction", re.compile(r"no fields", re.IGNORECASE)),
)


class ComparisonError(RuntimeError):
    """The comparison inputs are missing, malformed or not comparable."""


class HardwareProfile(BaseModel):
    """The self-hosted runtime facts the local run artifacts do not store."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gpu: str = Field(min_length=1)
    quantization: str = Field(min_length=1)
    vram_total_mb: int | None = Field(default=None, ge=0)
    vram_peak_mb: int | None = Field(default=None, ge=0)
    gpu_memory_utilization: float | None = Field(default=None, gt=0, le=1)
    context_tokens: int | None = Field(default=None, gt=0)
    concurrency: int | None = Field(default=None, ge=1)
    model: str | None = None
    driver: str | None = None
    vram_note: str | None = None
    provenance: str | None = None


class FailureCategory(BaseModel):
    """Count of recorded failures for one variant and reason category."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: Variant
    category: str = Field(min_length=1)
    count: int = Field(ge=1)


class VariantQuality(BaseModel):
    """Scored field quality of one variant in one run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: Variant
    documents_expected: int = Field(ge=0)
    documents_scored: int = Field(ge=0)
    documents_missing: int = Field(ge=0)
    macro_f1: float | None = None
    critical_miss: float | None = None
    unsupported_claim_rate: float | None = None


class FieldQuality(BaseModel):
    """One field path scored by both runs on clean and degraded variants."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: str = Field(min_length=1)
    field_path: str = Field(min_length=1)
    local_clean_f1: float | None = None
    frontier_clean_f1: float | None = None
    local_degraded_f1: float | None = None
    frontier_degraded_f1: float | None = None


class QualityProfile(BaseModel):
    """Field-level quality of one run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variants: tuple[VariantQuality, ...] = ()


class RunProfile(BaseModel):
    """Every measured fact about one run that the comparison reports."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    predictor: str = Field(min_length=1)
    model: str | None = None
    documents_expected: int = Field(ge=0)
    documents_valid: int = Field(ge=0)
    documents_failed: int = Field(ge=0)
    valid_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    calls: int = Field(ge=0)
    live_calls: int = Field(ge=0)
    cache_hit_calls: int = Field(ge=0)
    failed_calls: int = Field(ge=0)
    retry_calls: int | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    tokens_complete: bool
    output_tokens_per_second: float | None = Field(default=None, ge=0)
    wall_seconds: float | None = Field(default=None, ge=0)
    measured_documents: int = Field(ge=0)
    document_latency_p50_ms: float | None = Field(default=None, ge=0)
    document_latency_p95_ms: float | None = Field(default=None, ge=0)
    call_latency_p50_ms: float | None = Field(default=None, ge=0)
    call_latency_p95_ms: float | None = Field(default=None, ge=0)
    total_cost_eur: float | None = Field(default=None, ge=0)
    euros_per_document: float | None = Field(default=None, ge=0)
    cost_basis: str = Field(min_length=1)
    failure_categories: tuple[FailureCategory, ...] = ()
    quality: QualityProfile | None = None


class DegradationClassValidity(BaseModel):
    """Valid rate of both runs on documents carrying one degradation class."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text_class: str = Field(min_length=1)
    documents: int = Field(ge=0)
    local_valid: int = Field(ge=0)
    frontier_valid: int = Field(ge=0)
    local_valid_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    frontier_valid_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class LocalVsFrontierReport(BaseModel):
    """The deterministic local-vs-frontier comparison and its assumptions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str = Field(min_length=1)
    local: RunProfile
    frontier: RunProfile
    hardware: HardwareProfile | None = None
    gpu_eur_per_hour: float = Field(gt=0)
    contract: dict[str, Any]
    contract_parameters: dict[str, Any]
    coverage: dict[str, dict[str, Any]]
    comparable: bool
    fields: tuple[FieldQuality, ...] = ()
    degradation_classes: tuple[DegradationClassValidity, ...] = ()
    assumptions: tuple[str, ...] = ()


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Return a linearly interpolated percentile, or ``None`` when empty.

    The rank is ``(n - 1) * fraction``, matching ``scripts/load_test.py`` so a
    p95 in this report is reproducible by hand from the same sorted samples.

    Args:
        values: Measured values.
        fraction: Quantile in ``[0, 1]``, e.g. ``0.95``.

    Returns:
        The interpolated value, or ``None`` when ``values`` is empty.

    Raises:
        ValueError: If ``fraction`` is outside ``[0, 1]``.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def classify_failure(reason: str) -> str:
    """Map one failure reason to a stable reporting category."""
    for category, pattern in _CATEGORY_PATTERNS:
        if pattern.search(reason):
            return category
    return "other validation"


def _read_json(path: Path) -> Any:
    """Read one JSON artifact, raising :class:`ComparisonError` on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ComparisonError(f"missing file: {path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"{path} is not readable JSON: {exc}") from exc


def _read_object(path: Path) -> dict[str, Any]:
    """Read a JSON object artifact."""
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ComparisonError(f"{path} must contain a JSON object")
    return payload


def load_hardware(path: Path) -> HardwareProfile:
    """Load and validate a recorded hardware profile."""
    payload = _read_object(path)
    try:
        return HardwareProfile.model_validate(payload)
    except ValidationError as exc:
        raise ComparisonError(f"{path} is not a hardware profile: {exc}") from exc


def _validity(run_dir: Path) -> tuple[int, int, list[dict[str, Any]]]:
    """Return documents, valid count and failure rows of a run."""
    payload = _read_object(run_dir / VALIDITY_FILE)
    documents = payload.get("documents")
    valid = payload.get("valid")
    failures = payload.get("failures")
    if not isinstance(documents, int) or not isinstance(valid, int):
        raise ComparisonError(f"{run_dir / VALIDITY_FILE} has no document counts")
    if not isinstance(failures, list) or not all(
        isinstance(row, dict) for row in failures
    ):
        raise ComparisonError(f"{run_dir / VALIDITY_FILE} has malformed failures")
    return documents, valid, failures


def _failure_pairs(
    failures: Iterable[dict[str, Any]],
) -> set[tuple[str, str]]:
    """Return the (document id, variant) pairs recorded as failures."""
    pairs: set[tuple[str, str]] = set()
    for row in failures:
        document_id = row.get("document_id")
        variant = row.get("variant")
        if not isinstance(document_id, str) or not isinstance(variant, str):
            raise ComparisonError("schema_validity failure is missing id or variant")
        if variant not in {item.value for item in Variant}:
            raise ComparisonError(f"schema_validity has unknown variant {variant!r}")
        pairs.add((document_id, variant))
    return pairs


def _failure_categories(
    failures: Sequence[dict[str, Any]],
) -> tuple[FailureCategory, ...]:
    """Group failure reasons by variant and category."""
    counts: Counter[tuple[Variant, str]] = Counter()
    for row in failures:
        variant_raw = row.get("variant")
        reason = row.get("reason")
        if not isinstance(variant_raw, str) or not isinstance(reason, str):
            raise ComparisonError("schema_validity failure is malformed")
        try:
            variant = Variant(variant_raw)
        except ValueError as exc:
            raise ComparisonError(
                f"schema_validity has unknown variant {variant_raw!r}"
            ) from exc
        counts[(variant, classify_failure(reason))] += 1
    ordered = sorted(
        counts.items(),
        key=lambda item: (_VARIANT_ORDER[item[0][0]], -item[1], item[0][1]),
    )
    return tuple(
        FailureCategory(variant=variant, category=category, count=count)
        for (variant, category), count in ordered
    )


def _latency_profile(
    traces_payload: dict[str, Any],
) -> tuple[
    float | None,
    list[float],
    list[float],
]:
    """Return run wall seconds, live document durations and live call durations."""
    traces = traces_payload.get("traces")
    if not isinstance(traces, list):
        raise ComparisonError("traces.json has no traces list")
    starts: list[float] = []
    ends: list[float] = []
    document_ms: list[float] = []
    call_ms: list[float] = []
    for trace in traces:
        if not isinstance(trace, dict):
            raise ComparisonError("traces.json has a malformed trace")
        trace_cache_hit = bool(trace.get("cache_hit", False))
        spans = trace.get("spans", [])
        if not isinstance(spans, list):
            raise ComparisonError("traces.json has malformed spans")
        for span in spans:
            if not isinstance(span, dict):
                raise ComparisonError("traces.json has a malformed span")
            kind = span.get("kind")
            if kind == "document":
                started_raw = span.get("started_at")
                duration = span.get("duration_ms", 0.0)
                if not isinstance(duration, (int, float)):
                    continue
                if isinstance(started_raw, str) and started_raw:
                    try:
                        start = datetime.fromisoformat(started_raw).timestamp()
                    except ValueError:
                        start = None
                    if start is not None:
                        starts.append(start)
                        ends.append(start + float(duration) / 1000.0)
                if not trace_cache_hit and not bool(span.get("cache_hit", False)):
                    document_ms.append(float(duration))
            elif kind == "llm_call":
                if trace_cache_hit or bool(span.get("cache_hit", False)):
                    continue
                duration = span.get("duration_ms", 0.0)
                if isinstance(duration, (int, float)):
                    call_ms.append(float(duration))
    wall_seconds = max(ends) - min(starts) if starts and ends else None
    return wall_seconds, document_ms, call_ms


def _quality_for_report(report: EvalReport) -> tuple[VariantQuality, ...]:
    """Extract compact variant quality rows from an eval report."""
    rows: list[VariantQuality] = []
    for variant in report.variants:
        rows.append(
            VariantQuality(
                variant=variant.variant,
                documents_expected=variant.documents_expected,
                documents_scored=variant.documents_scored,
                documents_missing=len(variant.documents_missing),
                macro_f1=variant.macro.f1,
                critical_miss=variant.summary.critical_miss,
                unsupported_claim_rate=variant.summary.unsupported_claim_rate,
            )
        )
    return tuple(rows)


def _field_map(report: EvalReport) -> dict[tuple[str, str, str], float | None]:
    """Index per-field F1 by (variant, resource, field path)."""
    mapping: dict[tuple[str, str, str], float | None] = {}
    for variant in report.variants:
        for field in variant.fields:
            mapping[
                (
                    variant.variant.value,
                    field.resource_type.value,
                    field.field_path,
                )
            ] = field.summary.f1
    return mapping


def _paired_fields(local: EvalReport, frontier: EvalReport) -> tuple[FieldQuality, ...]:
    """Pair the two runs' field scores on the union of field paths."""
    local_fields = _field_map(local)
    frontier_fields = _field_map(frontier)
    keys = sorted(
        {
            (resource, field_path)
            for _variant, resource, field_path in (*local_fields, *frontier_fields)
        }
    )
    rows: list[FieldQuality] = []
    for resource, field_path in keys:
        rows.append(
            FieldQuality(
                resource_type=resource,
                field_path=field_path,
                local_clean_f1=local_fields.get(
                    (Variant.CLEAN.value, resource, field_path)
                ),
                frontier_clean_f1=frontier_fields.get(
                    (Variant.CLEAN.value, resource, field_path)
                ),
                local_degraded_f1=local_fields.get(
                    (Variant.DEGRADED.value, resource, field_path)
                ),
                frontier_degraded_f1=frontier_fields.get(
                    (Variant.DEGRADED.value, resource, field_path)
                ),
            )
        )
    return tuple(rows)


def _quality_profile(
    split_dir: Path,
    local_run_dir: Path,
    frontier_run_dir: Path,
) -> tuple[QualityProfile, QualityProfile, EvalReport, EvalReport]:
    """Score both runs and return their variant quality plus reports."""
    try:
        local = evaluate(split_dir, local_run_dir)
        frontier = evaluate(split_dir, frontier_run_dir)
    except (HarnessError, PredictionError) as exc:
        raise ComparisonError(f"could not score the comparison runs: {exc}") from exc
    local_quality = QualityProfile(variants=_quality_for_report(local))
    frontier_quality = QualityProfile(variants=_quality_for_report(frontier))
    return local_quality, frontier_quality, local, frontier


def _degradation_validity(
    manifest: SplitManifest,
    local_failures: set[tuple[str, str]],
    frontier_failures: set[tuple[str, str]],
) -> tuple[DegradationClassValidity, ...]:
    """Valid rate by degradation class for both runs' degraded variants."""
    totals: defaultdict[str, int] = defaultdict(int)
    local_valid: defaultdict[str, int] = defaultdict(int)
    frontier_valid: defaultdict[str, int] = defaultdict(int)

    def record(
        text_class: str,
        document_id: str,
        variant: str,
    ) -> None:
        totals[text_class] += 1
        if (document_id, variant) not in local_failures:
            local_valid[text_class] += 1
        if (document_id, variant) not in frontier_failures:
            frontier_valid[text_class] += 1

    for document in manifest.documents:
        record("clean", document.document_id, Variant.CLEAN.value)
        classes = sorted(
            {transform.text_class.value for transform in document.transforms}
        )
        if not classes:
            classes = ["none"]
        for text_class in classes:
            record(text_class, document.document_id, Variant.DEGRADED.value)

    order = ["clean", *[text_class.value for text_class in TextClass], "none"]
    rows: list[DegradationClassValidity] = []
    for text_class in order:
        if text_class not in totals:
            continue
        count = totals[text_class]
        rows.append(
            DegradationClassValidity(
                text_class=text_class,
                documents=count,
                local_valid=local_valid[text_class],
                frontier_valid=frontier_valid[text_class],
                local_valid_rate=local_valid[text_class] / count if count else None,
                frontier_valid_rate=(
                    frontier_valid[text_class] / count if count else None
                ),
            )
        )
    return tuple(rows)


def measure_run(
    run_dir: Path,
    *,
    gpu_eur_per_hour: float | None = None,
) -> RunProfile:
    """Read one run's artifacts into the comparison profile.

    Args:
        run_dir: Prediction run directory holding the manifest, validity,
            corrections, costs and traces artifacts.
        gpu_eur_per_hour: Amortised GPU rate used only when the run's cost
            ledger has no euro total (the self-hosted case).

    Returns:
        The measured run profile.

    Raises:
        ComparisonError: If a required artifact is missing or malformed.
    """
    try:
        run = load_prediction_run(run_dir)
    except (PredictionError, OSError, ValidationError) as exc:
        raise ComparisonError(str(exc)) from exc
    costs = _read_object(run_dir / COSTS_FILE)
    totals = costs.get("totals")
    if not isinstance(totals, dict):
        raise ComparisonError(f"{run_dir / COSTS_FILE} has no totals")
    documents, valid_documents, failures = _validity(run_dir)
    traces = _read_object(run_dir / TRACES_FILE)
    corrections = None
    if (run_dir / CORRECTIONS_FILE).is_file():
        corrections = _read_object(run_dir / CORRECTIONS_FILE)

    wall_seconds, document_ms, call_ms = _latency_profile(traces)
    calls = int(totals.get("calls", 0))
    live_calls = int(totals.get("live_calls", 0))
    cache_hit_calls = int(totals.get("cache_hit_calls", 0))
    failed_calls = int(totals.get("failed_calls", 0))
    completion_tokens = totals.get("completion_tokens")
    provider_ms = totals.get("milliseconds")
    output_rate = None
    if (
        isinstance(completion_tokens, int)
        and isinstance(provider_ms, (int, float))
        and provider_ms > 0
    ):
        output_rate = completion_tokens / (provider_ms / 1000.0)

    retry_calls = None
    if isinstance(corrections, dict):
        cost_block = corrections.get("cost")
        if isinstance(cost_block, dict) and isinstance(
            cost_block.get("retry_calls"), int
        ):
            retry_calls = cost_block["retry_calls"]

    ledger_cost = totals.get("cost_eur")
    total_cost = ledger_cost if isinstance(ledger_cost, (int, float)) else None
    cost_basis = "provider_ledger"
    if total_cost is None:
        if (
            gpu_eur_per_hour is not None
            and gpu_eur_per_hour > 0
            and wall_seconds is not None
        ):
            total_cost = wall_seconds / 3600.0 * gpu_eur_per_hour
            cost_basis = "amortized_gpu"
        else:
            cost_basis = "unknown"
    euros_per_document = (
        total_cost / documents if total_cost is not None and documents > 0 else None
    )

    return RunProfile(
        run_id=run.run_id,
        predictor=run.predictor,
        model=run.metadata.get("model"),
        documents_expected=documents,
        documents_valid=valid_documents,
        documents_failed=len(failures),
        valid_rate=valid_documents / documents if documents > 0 else None,
        calls=calls,
        live_calls=live_calls,
        cache_hit_calls=cache_hit_calls,
        failed_calls=failed_calls,
        retry_calls=retry_calls,
        prompt_tokens=totals.get("prompt_tokens"),
        completion_tokens=completion_tokens,
        tokens_complete=bool(totals.get("tokens_complete")),
        output_tokens_per_second=output_rate,
        wall_seconds=wall_seconds,
        measured_documents=len(document_ms),
        document_latency_p50_ms=percentile(document_ms, 0.50),
        document_latency_p95_ms=percentile(document_ms, 0.95),
        call_latency_p50_ms=percentile(call_ms, 0.50),
        call_latency_p95_ms=percentile(call_ms, 0.95),
        total_cost_eur=total_cost,
        euros_per_document=euros_per_document,
        cost_basis=cost_basis,
        failure_categories=_failure_categories(failures),
    )


def _assumptions(gpu_eur_per_hour: float) -> tuple[str, ...]:
    """Return the accounting assumptions the report is read against."""
    return (
        (
            "Local cost is amortised GPU wall time: wall seconds / 3600 × "
            f"€{gpu_eur_per_hour:.2f}/h divided by attempted documents. It "
            "excludes model load/server startup, electricity and hardware "
            "purchase; Colab is not on-premise."
        ),
        (
            "Frontier cost is the run's provider ledger (costs.json cost_eur) "
            "divided by attempted documents; retries and failed calls are "
            "included and cache hits cost zero."
        ),
        (
            "p95 latency is the 95th percentile of live document-root spans "
            "from traces.json (cache-hit replay traces excluded). Call p95 "
            "and tokens/s use live provider call rows only; tokens/s is "
            "completion tokens over call milliseconds, retries included."
        ),
        (
            "A failed document is scored as an empty extraction, not dropped; "
            "valid rate is schema-valid variants over attempted variants."
        ),
    )


def build_comparison(
    split_dir: Path,
    local_run_dir: Path,
    frontier_run_dir: Path,
    *,
    hardware: HardwareProfile | None = None,
    gpu_eur_per_hour: float = DEFAULT_GPU_EUR_PER_HOUR,
    include_quality: bool = True,
) -> LocalVsFrontierReport:
    """Build the local-vs-frontier comparison from two run directories.

    Args:
        split_dir: Split directory both runs were extracted from.
        local_run_dir: Self-hosted prediction run.
        frontier_run_dir: Frontier prediction run.
        hardware: Optional recorded hardware profile of the self-hosted run.
        gpu_eur_per_hour: Amortised GPU rate for the local cost assumption.
        include_quality: Score both runs against the split labels. Set false
            only when the caller needs a contract/cost report without scoring.

    Returns:
        The deterministic comparison report.

    Raises:
        ComparisonError: If the inputs are unreadable or cannot be compared.
    """
    if not math.isfinite(gpu_eur_per_hour) or gpu_eur_per_hour <= 0:
        raise ComparisonError(
            f"--gpu-eur-per-hour must be finite and positive, got {gpu_eur_per_hour}"
        )
    try:
        manifest = load_split_manifest(split_dir)
        local_coverage = check_run_coverage(split_dir, local_run_dir)
        frontier_coverage = check_run_coverage(split_dir, frontier_run_dir)
        contract = compare_run_contract(local_run_dir, frontier_run_dir)
    except LocalRunError as exc:
        raise ComparisonError(str(exc)) from exc

    local_failures = _failure_pairs(
        _validity(local_run_dir)[2],
    )
    frontier_failures = _failure_pairs(
        _validity(frontier_run_dir)[2],
    )
    local = measure_run(local_run_dir, gpu_eur_per_hour=gpu_eur_per_hour)
    frontier = measure_run(frontier_run_dir)
    field_rows: tuple[FieldQuality, ...] = ()
    if include_quality:
        local_quality, frontier_quality, local_report, frontier_report = (
            _quality_profile(split_dir, local_run_dir, frontier_run_dir)
        )
        local = local.model_copy(update={"quality": local_quality})
        frontier = frontier.model_copy(update={"quality": frontier_quality})
        field_rows = _paired_fields(local_report, frontier_report)

    try:
        local_manifest = load_prediction_run(local_run_dir)
    except (PredictionError, OSError, ValidationError) as exc:
        raise ComparisonError(str(exc)) from exc
    contract_parameters = {
        "split": local_manifest.split.value,
        "variants": [variant.value for variant in local_manifest.variants],
        **{
            key: local_manifest.metadata.get(key)
            for key in ("prompt_version", "extractor", "max_retries", "self_correction")
        },
    }
    comparable = (
        local_coverage.complete and frontier_coverage.complete and contract.matches
    )
    return LocalVsFrontierReport(
        split=manifest.split.value,
        local=local,
        frontier=frontier,
        hardware=hardware,
        gpu_eur_per_hour=gpu_eur_per_hour,
        contract=contract.as_payload(),
        contract_parameters=contract_parameters,
        coverage={
            "local": local_coverage.as_payload(),
            "frontier": frontier_coverage.as_payload(),
        },
        comparable=comparable,
        fields=field_rows,
        degradation_classes=_degradation_validity(
            manifest, local_failures, frontier_failures
        ),
        assumptions=_assumptions(gpu_eur_per_hour),
    )


def _percent(value: float | None) -> str:
    """Render a 0–1 rate as a percentage, or n/a."""
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _seconds(value_ms: float | None) -> str:
    """Render a millisecond latency in seconds with two decimals."""
    if value_ms is None:
        return "n/a"
    return f"{value_ms / 1000.0:.2f} s"


def _eur(value: float | None) -> str:
    """Render a euro amount with enough precision for per-document costs."""
    if value is None:
        return "n/a"
    if abs(value) < 0.01:
        return f"€{value:.5f}"
    return f"€{value:.4f}"


def _number(value: float | None, digits: int = 1) -> str:
    """Render a float or n/a."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _gap(local: float | None, frontier: float | None, digits: int = 1) -> str:
    """Render local minus frontier."""
    if local is None or frontier is None:
        return "n/a"
    return f"{local - frontier:+.{digits}f}"


def _cell(value: str) -> str:
    """Make one Markdown table cell safe."""
    return " ".join(value.splitlines()).replace("\\", "\\\\").replace("|", "\\|")


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    """Render a deterministic Markdown table."""
    lines = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    return lines


def render_markdown(report: LocalVsFrontierReport) -> str:
    """Render the comparison as deterministic Markdown."""
    local = report.local
    frontier = report.frontier
    lines = [
        f"# Local vs frontier — {report.split}",
        "",
        f"- Local: `{local.run_id}` (`{local.model or local.predictor}`)",
        f"- Frontier: `{frontier.run_id}` (`{frontier.model or frontier.predictor}`)",
        "- Same documents and prompts: " + ("PASS" if report.comparable else "FAIL"),
        "",
        "## Contract and coverage",
        "",
        *_table(
            ("Check", "Value"),
            [
                (
                    "Contract",
                    "matches"
                    if report.contract.get("matches")
                    else f"differs ({len(report.contract.get('mismatches', []))})",
                ),
                (
                    "Local coverage",
                    f"{report.coverage['local']['predicted']} predicted + "
                    f"{report.coverage['local']['failed']} failed = "
                    f"{report.coverage['local']['expected']} "
                    f"({'complete' if report.coverage['local']['complete'] else 'INCOMPLETE'})",
                ),
                (
                    "Frontier coverage",
                    f"{report.coverage['frontier']['predicted']} predicted + "
                    f"{report.coverage['frontier']['failed']} failed = "
                    f"{report.coverage['frontier']['expected']} "
                    f"({'complete' if report.coverage['frontier']['complete'] else 'INCOMPLETE'})",
                ),
                (
                    "Shared contract fields",
                    ", ".join(
                        f"{key}={', '.join(value) if isinstance(value, list) else value}"
                        for key, value in sorted(report.contract_parameters.items())
                    ),
                ),
            ],
        ),
        "",
    ]

    if report.hardware is not None:
        hardware = report.hardware
        lines.extend(
            [
                "## Self-hosted hardware",
                "",
                *_table(
                    ("Item", "Value"),
                    [
                        ("GPU", hardware.gpu),
                        (
                            "Total VRAM",
                            f"{hardware.vram_total_mb:,} MiB"
                            if hardware.vram_total_mb is not None
                            else "n/a",
                        ),
                        (
                            "Peak / pool VRAM",
                            f"{hardware.vram_peak_mb:,} MiB"
                            + (
                                f" ({hardware.gpu_memory_utilization:.2f} × total pool)"
                                if hardware.gpu_memory_utilization is not None
                                else ""
                            )
                            if hardware.vram_peak_mb is not None
                            else "n/a",
                        ),
                        ("Quantization", hardware.quantization),
                        (
                            "Context tokens",
                            str(hardware.context_tokens)
                            if hardware.context_tokens is not None
                            else "n/a",
                        ),
                        (
                            "Concurrency",
                            str(hardware.concurrency)
                            if hardware.concurrency is not None
                            else "n/a",
                        ),
                        ("Driver", hardware.driver or "not recorded"),
                        ("GPU rate assumption", f"€{report.gpu_eur_per_hour:.2f}/h"),
                    ],
                ),
                "",
            ]
        )
        if hardware.vram_note:
            lines.extend([hardware.vram_note, ""])
        if hardware.provenance:
            lines.extend([hardware.provenance, ""])

    lines.extend(
        [
            "## Cost, latency and throughput",
            "",
            *_table(
                ("Metric", "Local", "Frontier", "Gap (local − frontier)"),
                [
                    (
                        "Schema-valid documents",
                        f"{local.documents_valid}/{local.documents_expected} "
                        f"({_percent(local.valid_rate)})",
                        f"{frontier.documents_valid}/{frontier.documents_expected} "
                        f"({_percent(frontier.valid_rate)})",
                        _gap_percent(local.valid_rate, frontier.valid_rate),
                    ),
                    (
                        "Total cost",
                        _eur(local.total_cost_eur),
                        _eur(frontier.total_cost_eur),
                        _eur_diff(local.total_cost_eur, frontier.total_cost_eur),
                    ),
                    (
                        "€ / document",
                        _eur(local.euros_per_document),
                        _eur(frontier.euros_per_document),
                        _eur_diff(
                            local.euros_per_document, frontier.euros_per_document
                        ),
                    ),
                    (
                        "Cost basis",
                        local.cost_basis,
                        frontier.cost_basis,
                        "",
                    ),
                    (
                        "p50 document latency (live)",
                        _seconds(local.document_latency_p50_ms),
                        _seconds(frontier.document_latency_p50_ms),
                        _seconds_diff(
                            local.document_latency_p50_ms,
                            frontier.document_latency_p50_ms,
                        ),
                    ),
                    (
                        "p95 document latency (live)",
                        _seconds(local.document_latency_p95_ms),
                        _seconds(frontier.document_latency_p95_ms),
                        _seconds_diff(
                            local.document_latency_p95_ms,
                            frontier.document_latency_p95_ms,
                        ),
                    ),
                    (
                        "p95 provider call latency (live)",
                        _seconds(local.call_latency_p95_ms),
                        _seconds(frontier.call_latency_p95_ms),
                        _seconds_diff(
                            local.call_latency_p95_ms,
                            frontier.call_latency_p95_ms,
                        ),
                    ),
                    (
                        "Output tokens/s (live calls)",
                        _number(local.output_tokens_per_second),
                        _number(frontier.output_tokens_per_second),
                        _gap(
                            local.output_tokens_per_second,
                            frontier.output_tokens_per_second,
                        ),
                    ),
                    (
                        "Completion tokens",
                        f"{local.completion_tokens:,}"
                        if local.completion_tokens is not None
                        else "n/a",
                        f"{frontier.completion_tokens:,}"
                        if frontier.completion_tokens is not None
                        else "n/a",
                        "",
                    ),
                    (
                        "Calls (live / cache hits / failed)",
                        f"{local.calls} ({local.live_calls} / "
                        f"{local.cache_hit_calls} / {local.failed_calls})",
                        f"{frontier.calls} ({frontier.live_calls} / "
                        f"{frontier.cache_hit_calls} / {frontier.failed_calls})",
                        "",
                    ),
                    (
                        "Retry calls",
                        str(local.retry_calls)
                        if local.retry_calls is not None
                        else "n/a",
                        str(frontier.retry_calls)
                        if frontier.retry_calls is not None
                        else "n/a",
                        "",
                    ),
                    (
                        "Wall time",
                        _seconds(
                            local.wall_seconds * 1000.0
                            if local.wall_seconds is not None
                            else None
                        ),
                        _seconds(
                            frontier.wall_seconds * 1000.0
                            if frontier.wall_seconds is not None
                            else None
                        ),
                        "",
                    ),
                    (
                        "Live documents measured for latency",
                        str(local.measured_documents),
                        str(frontier.measured_documents),
                        "",
                    ),
                ],
            ),
            "",
        ]
    )

    if local.quality is not None and frontier.quality is not None:
        lines.extend(
            [
                "## Quality gap",
                "",
                *_table(
                    (
                        "Variant",
                        "Local valid",
                        "Frontier valid",
                        "Local macro F1",
                        "Frontier macro F1",
                        "Local critical miss",
                        "Frontier critical miss",
                    ),
                    [
                        (
                            variant.variant.value,
                            f"{variant.documents_scored}/{variant.documents_expected}",
                            f"{_frontier_variant(frontier, variant.variant).documents_scored}/"
                            f"{_frontier_variant(frontier, variant.variant).documents_expected}",
                            _percent(variant.macro_f1),
                            _percent(
                                _frontier_variant(frontier, variant.variant).macro_f1
                            ),
                            _percent(variant.critical_miss),
                            _percent(
                                _frontier_variant(
                                    frontier, variant.variant
                                ).critical_miss
                            ),
                        )
                        for variant in local.quality.variants
                    ],
                ),
                "",
                "### Degraded F1 by field",
                "",
                *_table(
                    (
                        "Resource",
                        "Field",
                        "Local F1",
                        "Frontier F1",
                        "Gap",
                    ),
                    [
                        (
                            field.resource_type,
                            field.field_path,
                            _percent(field.local_degraded_f1),
                            _percent(field.frontier_degraded_f1),
                            _gap_percent(
                                field.local_degraded_f1,
                                field.frontier_degraded_f1,
                            ),
                        )
                        for field in sorted(
                            (
                                row
                                for row in report.fields
                                if row.local_degraded_f1 is not None
                                or row.frontier_degraded_f1 is not None
                            ),
                            key=lambda row: (
                                row.local_degraded_f1 is None,
                                row.local_degraded_f1
                                if row.local_degraded_f1 is not None
                                else 1.0,
                                row.resource_type,
                                row.field_path,
                            ),
                        )
                    ],
                ),
                "",
            ]
        )

    lines.extend(["## Failure categories", ""])
    rows: list[tuple[str, str, int]] = []
    for profile_label, profile in (("local", local), ("frontier", frontier)):
        rows.extend(
            (
                profile_label,
                category.variant.value,
                category.category,
                category.count,
            )
            for category in profile.failure_categories
        )
    if rows:
        lines.extend(
            _table(
                ("Run", "Variant", "Category", "Failures"),
                [
                    (run_label, variant, category, str(count))
                    for run_label, variant, category, count in rows
                ],
            )
        )
    else:
        lines.append("No recorded failures.")

    lines.extend(["", "## Valid rate by degradation class", ""])
    if report.degradation_classes:
        lines.extend(
            _table(
                (
                    "Class",
                    "Documents",
                    "Local valid",
                    "Local rate",
                    "Frontier valid",
                    "Frontier rate",
                ),
                [
                    (
                        row.text_class,
                        str(row.documents),
                        str(row.local_valid),
                        _percent(row.local_valid_rate),
                        str(row.frontier_valid),
                        _percent(row.frontier_valid_rate),
                    )
                    for row in report.degradation_classes
                ],
            )
        )
    else:
        lines.append("No degradation classes.")

    lines.extend(["", "## Assumptions", ""])
    lines.extend(f"- {assumption}" for assumption in report.assumptions)
    return "\n".join(lines) + "\n"


def _frontier_variant(profile: RunProfile, variant: Variant) -> VariantQuality:
    """Return one frontier variant quality row."""
    assert profile.quality is not None
    for row in profile.quality.variants:
        if row.variant is variant:
            return row
    raise ComparisonError(f"frontier quality has no {variant.value} variant")


def _seconds_diff(local_ms: float | None, frontier_ms: float | None) -> str:
    """Render a latency gap in seconds."""
    if local_ms is None or frontier_ms is None:
        return "n/a"
    return f"{(local_ms - frontier_ms) / 1000.0:+.2f} s"


def _eur_diff(local: float | None, frontier: float | None) -> str:
    """Render a euro gap."""
    if local is None or frontier is None:
        return "n/a"
    return f"{local - frontier:+.5f}"


def _gap_percent(local: float | None, frontier: float | None) -> str:
    """Render a rate gap in percentage points."""
    if local is None or frontier is None:
        return "n/a"
    return f"{(local - frontier) * 100:+.1f} pp"


def write_comparison_report(
    report: LocalVsFrontierReport,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write ``local_vs_frontier.json`` and ``local_vs_frontier.md``.

    Args:
        report: The typed comparison report.
        out_dir: Destination directory, created when missing.

    Returns:
        The JSON and Markdown paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_REPORT
    markdown_path = out_dir / MARKDOWN_REPORT
    payload = report.model_dump(mode="json")
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


__all__ = [
    "DEFAULT_GPU_EUR_PER_HOUR",
    "DEFAULT_HARDWARE_PATH",
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "ComparisonError",
    "DegradationClassValidity",
    "FailureCategory",
    "FieldQuality",
    "HardwareProfile",
    "LocalVsFrontierReport",
    "QualityProfile",
    "RunProfile",
    "VariantQuality",
    "build_comparison",
    "classify_failure",
    "load_hardware",
    "measure_run",
    "percentile",
    "render_markdown",
    "write_comparison_report",
]
