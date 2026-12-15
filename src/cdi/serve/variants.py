"""Pipeline variant registry, calibrated policy loader, and demo fixtures.

Separates variant routing and real/synthetic fixture loading from ``app.py`` so
the FastAPI layer stays thin while supporting all experimental variants:

- ``calibrated-mondrian-decoupled`` (default best policy: B2 + calibrated-lr-v1 +
  decoupled Mondrian CRC ``alpha_crit=0.0075, alpha_non=0.10``)
- ``calibrated-mondrian`` (B2 + calibrated-lr-v1 + Mondrian CRC ``alpha=0.10``)
- ``calibrated-global`` (B2 + calibrated-lr-v1 + single global cutoff ablation)
- ``heuristic-mondrian`` (B3: B2 + heuristic-v1 + Mondrian CRC ``alpha=0.10``)
- ``b2-raw`` (B2 + FHIR validation/repair, un-gated)
- ``b1-zeroshot`` (B1: zero-shot LLM, ``max_retries=0``, un-gated)
- ``b0-regex`` (B0: deterministic regex/template floor, zero LLM calls)

Also supports an optional gitignored real-data (CodiEsp) fixture manifest via
``CDI_REAL_FIXTURE`` so cached OOD runs from ``FR-14`` plug into the workbench
without ever committing real clinical text to the repository (D27).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cdi.conformal.calibrated import CALIBRATED_SCORE_VERSION, CalibratedScoreWeights
from cdi.conformal.calibration import MondrianCalibration, StratumCalibration
from cdi.conformal.quality import QUALITY_PROXY_VERSION
from cdi.conformal.scores import SCORE_VERSION
from cdi.extract import DocumentExtraction, Language, ResourceType
from cdi.extract.b0 import extract_document as extract_b0
from cdi.extract.cache import ReplayCache, cache_key
from cdi.extract.llm import (
    SCHEMA_NAME,
    CompletionClient,
    ExtractionError,
    build_extraction,
    build_messages,
    extraction_json_schema,
    parse_payload,
)
from cdi.observe.trace import SpanKind, record_calls, stage_span
from cdi.review import ReviewQueue, build_queue_with_signals
from cdi.review.queue import FieldScorer
from cdi.serve.settings import ServiceSettings
from cdi.serve.state import ServiceUnavailableError
from cdi.validate.record import ClinicalValidationError, validate_extraction
from cdi.validate.repair import Attempt, CorrectionOutcome, extract_with_correction

logger = logging.getLogger("cdi.serve.variants")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEPLOY_FIXTURE = REPO_ROOT / "evals" / "deploy" / "fixture.json"
DEFAULT_CLEAN_FIXTURE = REPO_ROOT / "evals" / "deploy" / "clean_fixture.json"
DEFAULT_PROSE_FIXTURE = REPO_ROOT / "evals" / "deploy" / "prose_fixture.json"
DEFAULT_SMOKE_NOTE = REPO_ROOT / "evals" / "smoke" / "degraded_note_es.txt"
DEFAULT_POLICIES_PATH = REPO_ROOT / "evals" / "deploy" / "policies.json"
DEFAULT_REAL_FIXTURE = REPO_ROOT / "data" / "demo" / "codiesp_fixture.json"
DEFAULT_DEPLOY_REAL_FIXTURE = REPO_ROOT / "evals" / "deploy" / "codiesp_fixture.json"
DEFAULT_DEMO_MODEL_ID = "deepseek/deepseek-flash"
POLICIES_FORMAT = "cdi-demo-policies-v1"

PipelineVariantId = Literal[
    "calibrated-mondrian-decoupled",
    "calibrated-mondrian",
    "calibrated-global",
    "heuristic-mondrian",
    "b2-raw",
    "b1-zeroshot",
    "b0-regex",
]
ExtractionMode = Literal["full", "diagnosis_only"]
DemoDomain = Literal["synthetic", "real"]
SplitVariant = Literal["degraded", "clean", "prose", "real"]

DEFAULT_UI_VARIANT: PipelineVariantId = "calibrated-mondrian-decoupled"


class VariantView(BaseModel):
    """Metadata describing one selectable pipeline variant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: PipelineVariantId
    label: str
    short_label: str
    extractor: str
    scorer: str
    policy: str
    headline: str
    alpha: float | None = None
    non_critical_alpha: float | None = None
    is_default: bool = False
    available: bool = True


class VariantsResponse(BaseModel):
    """Catalogue of pipeline variants available in this service instance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_variant: PipelineVariantId
    calibrated_auc: float | None = None
    calibrated_brier: float | None = None
    variants: tuple[VariantView, ...]


class DemoNoteView(BaseModel):
    """One preloaded clinical note for the interactive workbench."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    language: Language
    label: str
    text: str
    domain: DemoDomain = "synthetic"
    split_variant: SplitVariant = "degraded"
    extraction_mode: ExtractionMode = "full"
    cached: bool = True
    gold_codes: tuple[str, ...] = ()


class DemoNotesResponse(BaseModel):
    """Preloaded synthetic and (when mounted) real demo fixtures."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    demo_mode: str
    real_available: bool = False
    real_hint: str = (
        "CodiEsp case reports (CLEF eHealth 2020, CC-BY-4.0) load from "
        "evals/deploy/codiesp_fixture.json or CDI_REAL_FIXTURE."
    )
    notes: tuple[DemoNoteView, ...] = ()


class PolicyPack(BaseModel):
    """Validated bundle of calibrated logistic weights and variant calibrations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1)
    calibrated_scorer: CalibratedScoreWeights
    calibrations: dict[str, MondrianCalibration]


@dataclass(frozen=True, slots=True)
class ResolvedVariant:
    """Concrete extraction, scoring, and threshold policy for one request."""

    variant_id: str
    extractor: Literal["b0", "b1", "b2"]
    scorer_name: str
    calibration: MondrianCalibration
    scorer: FieldScorer | None = None


def _canonical_sha256(payload: dict[str, Any]) -> str:
    """Return canonical SHA-256 hex digest matching export_demo_policies.py."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _resolve_candidate(configured: Path | None, default: Path) -> Path | None:
    """Return the first existing file among configured, repo-root, and cwd paths."""
    candidates: list[Path] = []
    if configured is not None:
        candidates.append(configured)
    else:
        candidates.append(default)
        try:
            rel = default.relative_to(REPO_ROOT)
            candidates.append(Path.cwd() / rel)
        except ValueError:
            pass
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_policy_pack(configured: Path | None = None) -> PolicyPack | None:
    """Load and digest-check ``policies.json`` if present on disk.

    Args:
        configured: Explicit path from ``CDI_POLICIES_PATH``; ``None`` searches
            ``evals/deploy/policies.json``.

    Returns:
        The verified :class:`PolicyPack`, or ``None`` when no file is present.

    Raises:
        ServiceUnavailableError: If the file exists but is malformed or its
            SHA-256 digest does not match.
    """
    path = _resolve_candidate(configured, DEFAULT_POLICIES_PATH)
    if path is None:
        return None
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ServiceUnavailableError(
            f"demo policy pack at {path} is unreadable: {exc}"
        ) from exc
    if not isinstance(envelope, dict) or envelope.get("format") != POLICIES_FORMAT:
        raise ServiceUnavailableError(
            f"demo policy pack at {path} has unsupported format "
            f"{envelope.get('format')!r}"
        )
    body = envelope.get("policies")
    expected_sha = envelope.get("sha256")
    if not isinstance(body, dict) or not isinstance(expected_sha, str):
        raise ServiceUnavailableError(
            f"demo policy pack at {path} is missing policies or sha256"
        )
    actual_sha = _canonical_sha256(body)
    if actual_sha != expected_sha:
        raise ServiceUnavailableError(
            f"demo policy pack at {path} failed digest check "
            f"({actual_sha[:12]} != {expected_sha[:12]})"
        )
    try:
        return PolicyPack.model_validate(body)
    except ValidationError as exc:
        raise ServiceUnavailableError(
            f"demo policy pack at {path} is invalid: {exc}"
        ) from exc


def list_variants(policies: PolicyPack | None) -> VariantsResponse:
    """Return all 7 pipeline variants and mark calibrated ones available."""
    has_cal = policies is not None
    default_id: PipelineVariantId = (
        DEFAULT_UI_VARIANT if has_cal else "heuristic-mondrian"
    )
    variants = (
        VariantView(
            id="calibrated-mondrian-decoupled",
            label="Calibrated Mondrian · Decoupled (Best)",
            short_label="Calibrated Decoupled",
            extractor="B2 · LLM + FHIR repair",
            scorer="calibrated-lr-v1 (0.921 AUC)",
            policy="Mondrian CRC (α_crit=0.0075, α_non=0.10)",
            headline="1.46% crit. miss · 37.1% degraded review",
            alpha=0.0075,
            non_critical_alpha=0.10,
            is_default=default_id == "calibrated-mondrian-decoupled",
            available=has_cal,
        ),
        VariantView(
            id="calibrated-mondrian",
            label="Calibrated Mondrian (α = 0.10)",
            short_label="Calibrated α=0.10",
            extractor="B2 · LLM + FHIR repair",
            scorer="calibrated-lr-v1 (0.921 AUC)",
            policy="Mondrian CRC (uniform α=0.10)",
            headline="5.2% pooled review · 88.7–93.9% cov.",
            alpha=0.10,
            non_critical_alpha=None,
            is_default=False,
            available=has_cal,
        ),
        VariantView(
            id="calibrated-global",
            label="Calibrated Global (Stratification Ablation)",
            short_label="Calibrated Global",
            extractor="B2 · LLM + FHIR repair",
            scorer="calibrated-lr-v1 (0.921 AUC)",
            policy="Single global cutoff (α=0.10, no Mondrian)",
            headline="2.3% review · low/critical collapses to 67.8% (FAIL)",
            alpha=0.10,
            non_critical_alpha=None,
            is_default=False,
            available=has_cal,
        ),
        VariantView(
            id="heuristic-mondrian",
            label="Heuristic Mondrian · B3 (α = 0.10)",
            short_label="Heuristic B3",
            extractor="B2 · LLM + FHIR repair",
            scorer="heuristic-v1",
            policy="Mondrian CRC (α=0.10)",
            headline="11.2% pooled review · 63.5% low/critical review",
            alpha=0.10,
            non_critical_alpha=None,
            is_default=default_id == "heuristic-mondrian",
            available=True,
        ),
        VariantView(
            id="b2-raw",
            label="B2 · LLM + FHIR Repair (Un-gated)",
            short_label="B2 Raw",
            extractor="B2 · LLM + FHIR repair",
            scorer="heuristic-v1 (display only)",
            policy="Auto-accept all (0% review)",
            headline="79.9% degraded F1 · 36.1% crit. miss",
            alpha=None,
            non_critical_alpha=None,
            is_default=False,
            available=True,
        ),
        VariantView(
            id="b1-zeroshot",
            label="B1 · Zero-Shot LLM (No Repair)",
            short_label="B1 Zero-Shot",
            extractor="B1 · LLM (max_retries=0)",
            scorer="heuristic-v1 (display only)",
            policy="Auto-accept all (0% review)",
            headline="46.1% degraded F1 · 76.6% crit. miss",
            alpha=None,
            non_critical_alpha=None,
            is_default=False,
            available=True,
        ),
        VariantView(
            id="b0-regex",
            label="B0 · Deterministic Regex Baseline",
            short_label="B0 Regex",
            extractor="B0 · regex/template (€0, no LLM)",
            scorer="heuristic-v1",
            policy="Mondrian CRC (α=0.10)",
            headline="72.6% degraded F1 · works without LLM cache",
            alpha=0.10,
            non_critical_alpha=None,
            is_default=False,
            available=True,
        ),
    )
    return VariantsResponse(
        default_variant=default_id,
        calibrated_auc=(
            None if policies is None else policies.calibrated_scorer.artifact.auc
        ),
        calibrated_brier=(
            None if policies is None else policies.calibrated_scorer.artifact.brier
        ),
        variants=variants,
    )


def _auto_accept_calibration(base: MondrianCalibration) -> MondrianCalibration:
    """Build a permissive calibration (threshold=1.0) for un-gated B1/B2."""
    strata = tuple(
        StratumCalibration(
            quality=row.quality,
            criticality=row.criticality,
            fields=row.fields,
            allowed_errors=row.allowed_errors,
            accepted=0,
            errors=0,
            threshold=1.0,
        )
        for row in base.strata
    )
    return MondrianCalibration(
        alpha=base.alpha,
        non_critical_alpha=None,
        quality_threshold=base.quality_threshold,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=SCORE_VERSION,
        calibration_split=base.calibration_split,
        calibration_run=base.calibration_run,
        calibration_documents=base.calibration_documents,
        calibration_fields=base.calibration_fields,
        strata=strata,
    )


def resolve_variant(
    variant_id: PipelineVariantId | None,
    *,
    bundle_calibration: MondrianCalibration,
    policies: PolicyPack | None,
) -> ResolvedVariant:
    """Map an optional request variant to its extractor, scorer, and calibration.

    When ``variant_id`` is ``None``, the active ``@production`` bundle's
    calibration is used unchanged so D66 registry semantics and all existing
    serving/smoke tests behave identically.

    Raises:
        ServiceUnavailableError: If a calibrated variant is requested when no
            ``policies.json`` pack is available.
    """
    if variant_id is None:
        return ResolvedVariant(
            variant_id="bundle-default",
            extractor="b2",
            scorer_name=bundle_calibration.score_version,
            calibration=bundle_calibration,
            scorer=None,
        )

    if variant_id in {
        "calibrated-mondrian-decoupled",
        "calibrated-mondrian",
        "calibrated-global",
    }:
        if policies is None or variant_id not in policies.calibrations:
            raise ServiceUnavailableError(
                f"variant {variant_id!r} requires evals/deploy/policies.json "
                "(run scripts/export_demo_policies.py)"
            )
        return ResolvedVariant(
            variant_id=variant_id,
            extractor="b2",
            scorer_name=CALIBRATED_SCORE_VERSION,
            calibration=policies.calibrations[variant_id],
            scorer=policies.calibrated_scorer.score_field,
        )

    heuristic_cal = (
        policies.calibrations["heuristic-mondrian"]
        if policies is not None and "heuristic-mondrian" in policies.calibrations
        else bundle_calibration
    )
    if variant_id == "heuristic-mondrian":
        return ResolvedVariant(
            variant_id=variant_id,
            extractor="b2",
            scorer_name=SCORE_VERSION,
            calibration=heuristic_cal,
            scorer=None,
        )
    if variant_id == "b2-raw":
        return ResolvedVariant(
            variant_id=variant_id,
            extractor="b2",
            scorer_name=SCORE_VERSION,
            calibration=_auto_accept_calibration(heuristic_cal),
            scorer=None,
        )
    if variant_id == "b1-zeroshot":
        return ResolvedVariant(
            variant_id=variant_id,
            extractor="b1",
            scorer_name=SCORE_VERSION,
            calibration=_auto_accept_calibration(heuristic_cal),
            scorer=None,
        )
    # b0-regex
    return ResolvedVariant(
        variant_id="b0-regex",
        extractor="b0",
        scorer_name=SCORE_VERSION,
        calibration=heuristic_cal,
        scorer=None,
    )


def _load_real_fixture_rows(path: Path | None) -> list[dict[str, Any]]:
    """Read CodiEsp fixture rows from ``path``, local demo, or deploy bundle."""
    resolved = _resolve_candidate(path, DEFAULT_REAL_FIXTURE)
    if resolved is None and path is None:
        resolved = _resolve_candidate(None, DEFAULT_DEPLOY_REAL_FIXTURE)
    if resolved is None:
        return []
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("ignoring unreadable real fixture at %s: %s", resolved, exc)
        return []
    docs = payload.get("documents", ()) if isinstance(payload, dict) else ()
    return [doc for doc in docs if isinstance(doc, dict) and doc.get("text")]


def lookup_precomputed_real_prediction(
    settings: ServiceSettings,
    *,
    document_id: str,
    text: str,
) -> DocumentExtraction | None:
    """Return a pre-recorded diagnosis-only prediction from the local real fixture."""
    for row in _load_real_fixture_rows(settings.real_fixture_path):
        if row.get("document_id") != document_id or row.get("text") != text:
            continue
        raw_pred = row.get("prediction")
        if raw_pred is None:
            return None
        try:
            return DocumentExtraction.model_validate(raw_pred)
        except ValidationError as exc:
            logger.warning("invalid prediction for %s: %s", document_id, exc)
            return None
    return None


def lookup_precomputed_real_coding(
    settings: ServiceSettings,
    *,
    document_id: str,
    text: str,
) -> tuple[dict[str, Any], ...] | None:
    """Return pre-recorded CIE-10-ES coding candidates from the CodiEsp fixture."""
    for row in _load_real_fixture_rows(settings.real_fixture_path):
        if row.get("document_id") != document_id or row.get("text") != text:
            continue
        raw_coding = row.get("coding")
        if not isinstance(raw_coding, list) or not raw_coding:
            return None
        return tuple(entry for entry in raw_coding if isinstance(entry, dict))
    return None


def run_variant_extraction(
    *,
    resolved_variant: ResolvedVariant,
    extraction_mode: ExtractionMode,
    document_id: str,
    language: Language,
    text: str,
    client: CompletionClient,
    settings: ServiceSettings,
) -> CorrectionOutcome:
    """Execute the requested extractor variant in full or diagnosis-only mode."""
    started = perf_counter()
    if resolved_variant.extractor == "b0":
        with (
            stage_span("extract", SpanKind.EXTRACT, attempt=0),
            stage_span("validate", SpanKind.VALIDATE),
        ):
            extraction = extract_b0(document_id, language, text)
            if extraction_mode == "diagnosis_only":
                extraction = DocumentExtraction(
                    document_id=extraction.document_id,
                    language=extraction.language,
                    fields=[
                        field
                        for field in extraction.fields
                        if field.resource_type is ResourceType.CONDITION
                    ],
                )
                record = None
            else:
                try:
                    record = validate_extraction(extraction)
                except ClinicalValidationError:
                    record = None
        attempt = Attempt(index=0, issues=(), elapsed_seconds=perf_counter() - started)
        return CorrectionOutcome(
            document_id=document_id,
            extraction=extraction,
            record=record,
            attempts=(attempt,),
        )

    if extraction_mode == "diagnosis_only":
        precomputed = lookup_precomputed_real_prediction(
            settings, document_id=document_id, text=text
        )
        if precomputed is not None:
            with (
                stage_span("extract", SpanKind.EXTRACT, attempt=0),
                stage_span("validate", SpanKind.VALIDATE),
            ):
                cond_only = DocumentExtraction(
                    document_id=document_id,
                    language=language,
                    fields=[
                        field
                        for field in precomputed.fields
                        if field.resource_type is ResourceType.CONDITION
                    ],
                )
            attempt = Attempt(
                index=0, issues=(), elapsed_seconds=perf_counter() - started
            )
            return CorrectionOutcome(
                document_id=document_id,
                extraction=cond_only,
                record=None,
                attempts=(attempt,),
            )
        with stage_span("extract", SpanKind.EXTRACT, attempt=0) as span:
            calls_before = len(client.ledger.calls)
            try:
                raw = client.complete(
                    messages=build_messages(text, language),
                    response_schema=extraction_json_schema(),
                    schema_name=SCHEMA_NAME,
                )
            except ExtractionError as exc:
                record_calls(client.ledger, calls_before)
                if span is not None:
                    span.set_error(str(exc))
                attempt = Attempt(
                    index=0,
                    issues=(str(exc),),
                    elapsed_seconds=perf_counter() - started,
                    transport_failure=True,
                )
                return CorrectionOutcome(document_id, None, None, (attempt,))
            record_calls(client.ledger, calls_before)
        try:
            with stage_span("validate", SpanKind.VALIDATE):
                parsed = build_extraction(
                    document_id, language, text, parse_payload(raw)
                )
                cond_only = DocumentExtraction(
                    document_id=parsed.document_id,
                    language=parsed.language,
                    fields=[
                        field
                        for field in parsed.fields
                        if field.resource_type is ResourceType.CONDITION
                    ],
                )
        except ExtractionError as exc:
            attempt = Attempt(
                index=0,
                issues=(str(exc),),
                elapsed_seconds=perf_counter() - started,
            )
            return CorrectionOutcome(document_id, None, None, (attempt,))
        attempt = Attempt(index=0, issues=(), elapsed_seconds=perf_counter() - started)
        return CorrectionOutcome(document_id, cond_only, None, (attempt,))

    if resolved_variant.extractor == "b1":
        return extract_with_correction(
            document_id, language, text, client=client, max_retries=0
        )
    return extract_with_correction(document_id, language, text, client=client)


def build_variant_queue(
    *,
    resolved_variant: ResolvedVariant,
    text: str,
    extraction: DocumentExtraction,
    ocr_confidence: float | None = None,
) -> tuple[ReviewQueue, Any]:
    """Score and partition an extraction under the resolved variant policy."""
    return build_queue_with_signals(
        text,
        extraction,
        resolved_variant.calibration,
        scorer=resolved_variant.scorer,
        score_version=resolved_variant.scorer_name,
        ocr_confidence=ocr_confidence,
    )


def _is_replay_cached(
    settings: ServiceSettings,
    *,
    model_id: str,
    text: str,
    language: Language,
) -> bool:
    """Return whether a note hits the configured replay cache (always True in live)."""
    if not settings.replay:
        return True
    key = cache_key(
        model=model_id,
        messages=build_messages(text, language),
        response_schema=extraction_json_schema(),
        schema_name=SCHEMA_NAME,
        temperature=0.0,
    )
    return ReplayCache(directory=settings.cache_dir).path_for(key).is_file()


def _load_fixture_documents(
    path: Path | None,
    *,
    default: Path,
    split_variant: SplitVariant,
    labels: dict[Language, str],
    settings: ServiceSettings,
    model_id: str,
) -> list[DemoNoteView]:
    """Load synthetic fixture documents and compute replay-cache availability."""
    resolved = _resolve_candidate(path, default)
    if resolved is None:
        return []
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    effective_model = model_id or str(payload.get("model_id", DEFAULT_DEMO_MODEL_ID))
    notes: list[DemoNoteView] = []
    for doc in payload.get("documents", ()):
        language = Language(doc["language"])
        text = str(doc["text"])
        notes.append(
            DemoNoteView(
                document_id=str(doc["document_id"]),
                language=language,
                label=labels.get(language, language.value.upper()),
                text=text,
                domain="synthetic",
                split_variant=split_variant,
                extraction_mode="full",
                cached=_is_replay_cached(
                    settings,
                    model_id=effective_model,
                    text=text,
                    language=language,
                ),
            )
        )
    return notes


def load_demo_notes(
    settings: ServiceSettings,
    *,
    model_id: str,
    deploy_fixture_override: Path | None = None,
    prose_fixture_override: Path | None = None,
) -> DemoNotesResponse:
    """Return synthetic (degraded + clean + prose) and optional real notes."""
    effective_model = model_id or DEFAULT_DEMO_MODEL_ID
    notes: list[DemoNoteView] = []
    notes.extend(
        _load_fixture_documents(
            deploy_fixture_override,
            default=DEFAULT_DEPLOY_FIXTURE,
            split_variant="degraded",
            labels={
                Language.ES: "ES · Degraded",
                Language.EN: "EN · Degraded",
            },
            settings=settings,
            model_id=effective_model,
        )
    )
    notes.extend(
        _load_fixture_documents(
            None,
            default=DEFAULT_CLEAN_FIXTURE,
            split_variant="clean",
            labels={
                Language.ES: "ES · Clean",
                Language.EN: "EN · Clean",
            },
            settings=settings,
            model_id=effective_model,
        )
    )
    notes.extend(
        _load_fixture_documents(
            prose_fixture_override,
            default=DEFAULT_PROSE_FIXTURE,
            split_variant="prose",
            labels={
                Language.ES: "ES · Prose (AEMPS)",
                Language.EN: "EN · Prose",
            },
            settings=settings,
            model_id=effective_model,
        )
    )

    if settings.replay and not any(
        note.cached and note.domain == "synthetic" for note in notes
    ):
        smoke_path = _resolve_candidate(None, DEFAULT_SMOKE_NOTE)
        if smoke_path is not None:
            smoke_text = smoke_path.read_text(encoding="utf-8")
            if _is_replay_cached(
                settings,
                model_id=effective_model,
                text=smoke_text,
                language=Language.ES,
            ):
                notes.insert(
                    0,
                    DemoNoteView(
                        document_id="smoke-degraded-note",
                        language=Language.ES,
                        label="ES · Compose Smoke",
                        text=smoke_text,
                        domain="synthetic",
                        split_variant="degraded",
                        extraction_mode="full",
                        cached=True,
                    ),
                )

    real_rows = _load_real_fixture_rows(settings.real_fixture_path)
    for row in real_rows:
        language = Language(row.get("language", "es"))
        text = str(row["text"])
        has_pred = row.get("prediction") is not None
        cached = has_pred or _is_replay_cached(
            settings,
            model_id=effective_model,
            text=text,
            language=language,
        )
        raw_codes = row.get("gold_codes") or ()
        notes.append(
            DemoNoteView(
                document_id=str(row["document_id"]),
                language=language,
                label=str(row.get("label") or f"CodiEsp · {row['document_id']}"),
                text=text,
                domain="real",
                split_variant="real",
                extraction_mode=row.get("extraction_mode", "diagnosis_only"),
                cached=cached,
                gold_codes=tuple(str(code) for code in raw_codes),
            )
        )

    return DemoNotesResponse(
        demo_mode=settings.demo_mode,
        real_available=bool(real_rows),
        notes=tuple(notes),
    )


__all__ = [
    "DEFAULT_CLEAN_FIXTURE",
    "DEFAULT_DEMO_MODEL_ID",
    "DEFAULT_DEPLOY_FIXTURE",
    "DEFAULT_DEPLOY_REAL_FIXTURE",
    "DEFAULT_POLICIES_PATH",
    "DEFAULT_PROSE_FIXTURE",
    "DEFAULT_REAL_FIXTURE",
    "DEFAULT_SMOKE_NOTE",
    "DEFAULT_UI_VARIANT",
    "POLICIES_FORMAT",
    "DemoDomain",
    "DemoNoteView",
    "DemoNotesResponse",
    "ExtractionMode",
    "PipelineVariantId",
    "PolicyPack",
    "ResolvedVariant",
    "SplitVariant",
    "VariantView",
    "VariantsResponse",
    "build_variant_queue",
    "list_variants",
    "load_demo_notes",
    "load_policy_pack",
    "lookup_precomputed_real_coding",
    "lookup_precomputed_real_prediction",
    "resolve_variant",
    "run_variant_extraction",
]
