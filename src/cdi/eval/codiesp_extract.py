"""Diagnosis-only LLM extraction mode for real Spanish clinical prose (FR-14).

CodiEsp annotates free-text Spanish case reports with document-level CIE-10
diagnosis codes and ships no Synthea section headers and no Patient,
MedicationRequest, or AllergyIntolerance ground truth. Forcing the four-resource
FHIR Patient validator onto CodiEsp would reject every real case report for a
missing patient header.

This module provides a clean diagnosis-only extraction path that shares the
exact provider infrastructure with the Synthea pipeline:

- the same :class:`~cdi.extract.llm.CompletionClient` /
  :class:`~cdi.extract.llm.LiteLlmClient` adapter and temperature/reasoning
  controls;
- the same :class:`~cdi.extract.cache.CachedClient` and
  :class:`~cdi.extract.cache.ReplayCache` under ``data/cache/llm``;
- the same :class:`~cdi.observe.cost.CallLedger` and
  :class:`~cdi.observe.trace.TraceRecorder` with strict cost/trace
  reconciliation;
- the same flat :class:`~cdi.extract.llm.ProviderPayload` JSON shape, scoped
  to ``Condition.code`` mentions;
- mandatory verbatim evidence-span grounding via
  :func:`~cdi.extract.llm.resolve_evidence`, extended on negated mentions to
  recognise natural Spanish clinical negation cues alongside the synthetic
  degradation cues.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cdi import __version__
from cdi.eval.codiesp import CodiEspCase
from cdi.eval.extraction import (
    CORRECTIONS_FILE,
    COSTS_FILE,
    TRACES_FILE,
    VALIDITY_FILE,
    CorrectionReport,
    DocumentCorrection,
    ExtractionFailure,
    SchemaValidityReport,
)
from cdi.eval.predictions import Variant
from cdi.extract import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
)
from cdi.extract.llm import (
    MAX_FEEDBACK_ISSUES,
    REPAIR_FEEDBACK_TEMPLATE,
    CompletionClient,
    ExtractionError,
    ProviderPayload,
    parse_payload,
    resolve_evidence,
)
from cdi.extract.surface import contains_surface_form
from cdi.observe.cost import CallLedger, CallUsage
from cdi.observe.trace import (
    Span,
    SpanKind,
    TraceRecorder,
    TraceSink,
    current_recorder,
    document_trace,
    record_calls,
    stage_span,
)
from cdi.validate.repair import DEFAULT_MAX_RETRIES, MAX_RETRIES, Attempt

DIAGNOSIS_SCHEMA_NAME: Final = "clinical_diagnosis_extraction"
DIAGNOSIS_PROMPT_VERSION: Final = "diag-v1"
GROUNDING_FILE: Final = "grounding.json"
EXTRACTIONS_DIR: Final = "extractions"

_SENTENCE_BREAKS: Final = ".!?;\n"

# Real Spanish clinical prose uses broader negation phrasing than Synthea's
# synthetic cue table ("No antecedentes de...", "negativo para...", "ausencia
# de...", "se descarta..."). Keep the synthetic cues first, then prose cues.
_SPANISH_PROSE_NEGATION_CUES: Final[tuple[str, ...]] = (
    "no evidencia de",
    "no constatar",
    "no presenta",
    "no refiere",
    "no antecedentes",
    "no se observa",
    "no se observan",
    "no se evidencian",
    "no se identifica",
    "no muestra",
    "ausencia de",
    "negativo para",
    "negativa para",
    "sin datos de",
    "sin evidencia de",
    "sin signos de",
    "se descarta",
    "se descartó",
    "descartándose",
    "descartando",
    "descartado",
    "descartada",
    "negativo",
    "negativa",
    "negativos",
    "negativas",
    "ausente",
    "carece de",
    "libre de",
    "niega",
    "sin",
    "tampoco",
    "nunca",
    "ni",
    "no",
)

_CONTRAST_MARKERS: Final[tuple[str, ...]] = (
    "pero",
    "aunque",
    "sin embargo",
    "no obstante",
)

DIAGNOSIS_SYSTEM_PROMPT: Final = """\
You extract clinical diagnoses and pathological findings from a Spanish clinical
case report. Return only a JSON object that matches the supplied schema. Do not
return prose or markdown.

Extraction rules:
- Extract every diagnosis, disease, syndrome, injury, pathological finding, or
  relevant clinical condition/status stated in the note. Never invent a finding.
- Every row must use resource_type="Condition" and field_path="code".
- presence is "present" when the patient has, develops, or has a history of the
  condition (including suspected/probable/possible conditions), and "negated"
  when the note explicitly denies or rules out the condition (e.g. niega, sin,
  no presenta, no refiere, ausencia de, negativo para, se descarta).
- Do not emit "absent" rows unless the entire document explicitly states there
  are no diagnoses at all.
- value must be the Spanish diagnosis term as written in the note (a contiguous
  phrase copied from the note, without translating to English, without adding
  words absent from the quote, and without emitting ICD/CIE-10/SNOMED codes).
- evidence_text is mandatory for "present" and "negated" rows and must be copied
  character for character from the note. Use the shortest quote that contains
  the diagnosis term (and its negation cue when presence is "negated").
- occurrence_index is 0, 1, 2, ... in order of first appearance in the note;
  every row must carry a distinct occurrence_index.
"""

logger = logging.getLogger("cdi.eval.codiesp_extract")


def diagnosis_json_schema() -> dict[str, Any]:
    """Return the flat JSON schema for diagnosis-only extraction."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "resource_type": {
                            "type": "string",
                            "enum": [ResourceType.CONDITION.value],
                        },
                        "field_path": {
                            "type": "string",
                            "enum": ["code"],
                        },
                        "occurrence_index": {
                            "type": "integer",
                            "description": (
                                "0-based index of the diagnosis mention in note order."
                            ),
                        },
                        "presence": {
                            "type": "string",
                            "enum": [
                                Presence.PRESENT.value,
                                Presence.NEGATED.value,
                                Presence.ABSENT.value,
                            ],
                        },
                        "value": {
                            "type": "string",
                            "nullable": True,
                            "description": (
                                "Spanish diagnosis term as written in the note; "
                                "null when absent."
                            ),
                        },
                        "evidence_text": {
                            "type": "string",
                            "nullable": True,
                            "description": (
                                "Verbatim quote from the note supporting the "
                                "diagnosis; null when absent."
                            ),
                        },
                    },
                    "required": [
                        "resource_type",
                        "field_path",
                        "occurrence_index",
                        "presence",
                        "value",
                        "evidence_text",
                    ],
                },
            }
        },
        "required": ["fields"],
    }


def diagnosis_prompt_hashes() -> dict[str, str]:
    """Return SHA-256 digests of the diagnosis system and repair prompts."""
    templates = {
        "system": DIAGNOSIS_SYSTEM_PROMPT,
        "repair": REPAIR_FEEDBACK_TEMPLATE,
    }
    return {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in templates.items()
    }


def build_diagnosis_messages(
    text: str,
    language: Language = Language.ES,
) -> list[dict[str, str]]:
    """Build the system and user messages for one diagnosis-only extraction."""
    user = f"Language: {language.value}\nDocument:\n<<<DOCUMENT\n{text}\nDOCUMENT>>>"
    return [
        {"role": "system", "content": DIAGNOSIS_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def build_diagnosis_repair_messages(
    text: str,
    previous_response: str,
    issues: Sequence[str],
    language: Language = Language.ES,
) -> list[dict[str, str]]:
    """Build repair messages naming every grounding/schema failure."""
    listed = [f"- {issue}" for issue in issues[:MAX_FEEDBACK_ISSUES]]
    omitted = len(issues) - len(listed)
    if omitted > 0:
        listed.append(f"- ... and {omitted} more issue(s); fix all of them")
    feedback = REPAIR_FEEDBACK_TEMPLATE.format(issues="\n".join(listed))
    return [
        *build_diagnosis_messages(text, language),
        {"role": "assistant", "content": previous_response},
        {"role": "user", "content": feedback},
    ]


def _clean(value: str | None) -> str | None:
    """Collapse whitespace and treat empty text as missing."""
    if value is None:
        return None
    collapsed = " ".join(value.split())
    return collapsed or None


def _clause_start(text: str, span_start: int) -> int:
    """Return the start of the mention's clause after any contrast marker."""
    start = span_start
    while start > 0 and text[start - 1] not in _SENTENCE_BREAKS:
        start -= 1
    prefix = text[start:span_start]
    last_marker_end = 0
    for marker in _CONTRAST_MARKERS:
        for match in re.finditer(rf"\b{re.escape(marker)}\b", prefix, re.IGNORECASE):
            last_marker_end = max(last_marker_end, match.end())
    return start + last_marker_end


def _ground_prose_negation(text: str, span: EvidenceSpan) -> EvidenceSpan | None:
    """Widen a span to its clause and verify a Spanish negation cue is present."""
    start = _clause_start(text, span.start)
    end = span.end
    while end < len(text) and text[end - 1] not in _SENTENCE_BREAKS:
        end += 1
    clause = text[start:end]
    for cue in _SPANISH_PROSE_NEGATION_CUES:
        if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", clause, re.IGNORECASE):
            return EvidenceSpan(text=clause, start=start, end=end)
    return None


def resolve_diagnosis_evidence(
    text: str,
    quote: str | None,
    value: str,
    *,
    presence: Presence,
    language: Language = Language.ES,
) -> EvidenceSpan | None:
    """Resolve a verbatim evidence span supporting a diagnosis display term.

    Uses :func:`cdi.extract.llm.resolve_evidence` for exact/folded/fuzzy
    verbatim matching and surface-form verification. For negated findings in
    real Spanish prose, negation cue verification runs against the broader
    Spanish clinical negation cue set rather than Synthea's four-cue table.
    """
    span = resolve_evidence(
        text,
        quote,
        value,
        surface_form=value,
        presence=Presence.PRESENT,
        language=language,
        occurrence_index=0,
    )
    if span is None:
        return None
    if presence is Presence.NEGATED:
        return _ground_prose_negation(text, span)
    return span


@dataclass(frozen=True, slots=True)
class UngroundedMention:
    """One model mention dropped because no verbatim span supported it."""

    occurrence_index: int
    presence: Presence
    value: str
    reason: str = "no verbatim supporting evidence"

    def as_payload(self) -> dict[str, Any]:
        """Return a deterministic JSON-friendly representation."""
        return {
            "occurrence_index": self.occurrence_index,
            "presence": self.presence.value,
            "value": self.value,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class DiagnosisDraft:
    """A partially grounded diagnosis extraction and the mentions it dropped."""

    extraction: DocumentExtraction
    dropped_mentions: tuple[UngroundedMention, ...] = ()


def validate_diagnosis_extraction(
    document_id: str,
    text: str,
    payload: ProviderPayload,
    *,
    language: Language = Language.ES,
) -> DiagnosisDraft:
    """Validate a payload and drop individual ungrounded mentions.

    Schema violations (wrong path, missing value, duplicate instance) still
    reject the document. A mention whose evidence span cannot be resolved
    verbatim is dropped and reported instead of failing every other grounded
    mention in the note. A document with no grounded mention left is rejected.
    """
    if not payload.fields:
        raise ExtractionError(f"document {document_id} has no diagnosis fields")

    fields: list[ExtractedField] = []
    dropped: list[UngroundedMention] = []
    for index, item in enumerate(payload.fields):
        if (
            item.resource_type is not ResourceType.CONDITION
            or item.field_path != "code"
        ):
            raise ExtractionError(
                f"field {index} must be Condition.code in diagnosis-only mode, "
                f"got {item.resource_type.value}.{item.field_path}"
            )
        value = _clean(item.value)
        if item.presence is Presence.ABSENT:
            value = None
            evidence = None
        else:
            if value is None:
                raise ExtractionError(
                    f"field {index} (Condition.code) is {item.presence.value} "
                    "without a value"
                )
            evidence = resolve_diagnosis_evidence(
                text,
                item.evidence_text,
                value,
                presence=item.presence,
                language=language,
            )
            if evidence is None:
                dropped.append(
                    UngroundedMention(
                        occurrence_index=item.occurrence_index,
                        presence=item.presence,
                        value=value,
                    )
                )
                continue
        try:
            fields.append(
                ExtractedField(
                    resource_type=ResourceType.CONDITION,
                    field_path="code",
                    occurrence_index=item.occurrence_index,
                    presence=item.presence,
                    value=value,
                    evidence=evidence,
                )
            )
        except ValidationError as exc:
            raise ExtractionError(
                f"field {index} (Condition.code) is invalid: {exc}"
            ) from exc

    if not fields:
        raise ExtractionError(
            f"document {document_id} has no grounded diagnosis mentions; "
            f"dropped {len(dropped)} mention(s) with no verbatim supporting "
            "evidence in the note"
        )
    try:
        extraction = DocumentExtraction(
            document_id=document_id,
            language=language,
            fields=fields,
        )
    except ValidationError as exc:
        raise ExtractionError(f"document {document_id} is invalid: {exc}") from exc
    return DiagnosisDraft(
        extraction=extraction,
        dropped_mentions=tuple(dropped),
    )


def build_diagnosis_extraction(
    document_id: str,
    text: str,
    payload: ProviderPayload,
    *,
    language: Language = Language.ES,
) -> DocumentExtraction:
    """Validate a diagnosis-only payload with mention-level partial grounding.

    Skips Patient, MedicationRequest, AllergyIntolerance, and FHIR bundle
    assembly, while enforcing mandatory verbatim evidence-span grounding on
    every accepted ``Condition.code`` claim. Ungrounded mentions are dropped
    individually by :func:`validate_diagnosis_extraction`.
    """
    return validate_diagnosis_extraction(
        document_id,
        text,
        payload,
        language=language,
    ).extraction


def _measure_raw_grounding(
    text: str,
    raw: str,
    *,
    language: Language = Language.ES,
) -> tuple[int, int]:
    """Count (total_claims, grounded_claims) on a parseable attempt-0 payload."""
    try:
        payload = parse_payload(raw)
    except ExtractionError:
        return (0, 0)
    total = 0
    grounded = 0
    for item in payload.fields:
        if item.presence is Presence.ABSENT:
            continue
        if (
            item.resource_type is not ResourceType.CONDITION
            or item.field_path != "code"
        ):
            continue
        total += 1
        value = _clean(item.value)
        if value is None:
            continue
        span = resolve_diagnosis_evidence(
            text,
            item.evidence_text,
            value,
            presence=item.presence,
            language=language,
        )
        if span is not None and text[span.start : span.end] == span.text:
            grounded += 1
    return (total, grounded)


@dataclass(frozen=True, slots=True)
class DiagnosisOutcome:
    """Extraction result for one CodiEsp case report."""

    document_id: str
    extraction: DocumentExtraction | None
    attempts: tuple[Attempt, ...]
    raw_claims_attempt0: int = 0
    raw_grounded_attempt0: int = 0
    dropped_mentions: tuple[UngroundedMention, ...] = ()

    @property
    def succeeded(self) -> bool:
        """Return whether an attempt produced a grounded extraction."""
        return self.extraction is not None

    @property
    def recovered_at(self) -> int | None:
        """Return the 0-based attempt that succeeded, or ``None``."""
        if not self.succeeded:
            return None
        return len(self.attempts) - 1

    @property
    def elapsed_seconds(self) -> float:
        """Return total wall-clock seconds across attempts."""
        return sum(attempt.elapsed_seconds for attempt in self.attempts)

    @property
    def failure(self) -> str | None:
        """Return the last failure message, or ``None`` on success."""
        if self.succeeded:
            return None
        last = self.attempts[-1]
        return "; ".join(last.issues) or "no attempt produced a response"


def extract_diagnosis_with_correction(
    document_id: str,
    text: str,
    *,
    client: CompletionClient,
    max_retries: int = DEFAULT_MAX_RETRIES,
    language: Language = Language.ES,
) -> DiagnosisOutcome:
    """Run diagnosis-only extraction with bounded grounding/schema retry."""
    if max_retries < 0 or max_retries > MAX_RETRIES:
        raise ValueError(
            f"max_retries must be between 0 and {MAX_RETRIES}, got {max_retries}"
        )

    messages = build_diagnosis_messages(text, language)
    schema = diagnosis_json_schema()
    attempts: list[Attempt] = []
    raw_claims_attempt0 = 0
    raw_grounded_attempt0 = 0

    for index in range(max_retries + 1):
        kind = SpanKind.EXTRACT if index == 0 else SpanKind.RETRY
        name = "extract" if index == 0 else f"retry[{index}]"
        with stage_span(name, kind, attempt=index) as attempt_span:
            calls_before = len(client.ledger.calls)
            started = perf_counter()
            try:
                raw = client.complete(
                    messages=messages,
                    response_schema=schema,
                    schema_name=DIAGNOSIS_SCHEMA_NAME,
                )
            except ExtractionError as exc:
                record_calls(client.ledger, calls_before)
                if attempt_span is not None:
                    attempt_span.set_error(str(exc))
                attempts.append(
                    Attempt(
                        index,
                        (str(exc),),
                        perf_counter() - started,
                        transport_failure=True,
                    )
                )
                break

            record_calls(client.ledger, calls_before)
            if index == 0:
                raw_claims_attempt0, raw_grounded_attempt0 = _measure_raw_grounding(
                    text, raw, language=language
                )

            try:
                with stage_span("validate", SpanKind.VALIDATE):
                    draft = validate_diagnosis_extraction(
                        document_id,
                        text,
                        parse_payload(raw),
                        language=language,
                    )
            except ExtractionError as exc:
                issues = (str(exc),)
            else:
                attempts.append(Attempt(index, (), perf_counter() - started))
                return DiagnosisOutcome(
                    document_id=document_id,
                    extraction=draft.extraction,
                    attempts=tuple(attempts),
                    raw_claims_attempt0=raw_claims_attempt0,
                    raw_grounded_attempt0=raw_grounded_attempt0,
                    dropped_mentions=draft.dropped_mentions,
                )

            if attempt_span is not None:
                attempt_span.set_error("; ".join(issues))
            attempts.append(Attempt(index, issues, perf_counter() - started))
            if index < max_retries:
                messages = build_diagnosis_repair_messages(
                    text, raw, issues, language=language
                )

    return DiagnosisOutcome(
        document_id=document_id,
        extraction=None,
        attempts=tuple(attempts),
        raw_claims_attempt0=raw_claims_attempt0,
        raw_grounded_attempt0=raw_grounded_attempt0,
    )


class GroundingSummary(BaseModel):
    """Extraction and verbatim evidence-span grounding summary on CodiEsp."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    documents: int = Field(ge=0)
    valid_documents: int = Field(ge=0)
    valid_rate: float = Field(ge=0.0, le=1.0)
    valid_first_attempt: int = Field(ge=0)
    recovered_by_retry: int = Field(ge=0)
    failed_documents: int = Field(ge=0)
    raw_claims_attempt0: int = Field(ge=0)
    raw_grounded_attempt0: int = Field(ge=0)
    raw_unsupported_attempt0: int = Field(ge=0)
    attempt0_groundedness: float | None = Field(default=None, ge=0.0, le=1.0)
    attempt0_unsupported_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    extracted_mentions: int = Field(ge=0)
    present_mentions: int = Field(ge=0)
    negated_mentions: int = Field(ge=0)
    absent_rows: int = Field(ge=0)
    mentions_per_doc: float = Field(ge=0.0)
    present_per_doc: float = Field(ge=0.0)
    final_grounded_claims: int = Field(ge=0)
    final_unsupported_claims: int = Field(ge=0)
    final_groundedness: float | None = Field(default=None, ge=0.0, le=1.0)
    final_unsupported_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    dropped_ungrounded_mentions: int = Field(default=0, ge=0)
    documents_with_dropped_mentions: int = Field(default=0, ge=0)


class DiagnosisRunManifest(BaseModel):
    """Provenance written to ``manifest.json`` for a CodiEsp diagnosis run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    corpus: str = "codiesp"
    split: str = Field(min_length=1)
    mode: str = "diagnosis-only"
    predictor: str = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DiagnosisExtractionResult:
    """Complete output of a diagnosis-only extraction run over CodiEsp cases."""

    extractions: dict[str, DocumentExtraction]
    validity: SchemaValidityReport
    corrections: CorrectionReport
    grounding: GroundingSummary
    costs_payload: dict[str, Any]
    traces_payload: dict[str, Any]


def _extract_case(
    case: CodiEspCase,
    client: CompletionClient,
    *,
    max_retries: int,
    cache_hit: bool,
) -> DiagnosisOutcome:
    """Run trace-wrapped diagnosis extraction for one CodiEsp case."""
    calls_before = len(client.ledger.calls)
    with document_trace(
        case.article_id,
        "codiesp",
        language=Language.ES.value,
        text_chars=len(case.text),
        cache_hit=cache_hit,
    ) as document_span:
        outcome = extract_diagnosis_with_correction(
            case.article_id,
            case.text,
            client=client,
            max_retries=max_retries,
            language=Language.ES,
        )
        _mark_replay(document_span, client.ledger, calls_before)
        if outcome.extraction is None and document_span is not None:
            document_span.set_error(outcome.failure or "extraction failed")
    return outcome


def _mark_replay(span: Span | None, ledger: CallLedger, start: int) -> bool:
    """Tag a document trace when every call it made was a cache hit."""
    added = ledger.calls[start:]
    replay = bool(added) and all(call.cache_hit for call in added)
    if replay and span is not None:
        recorder = current_recorder()
        if recorder is not None:
            recorder.mark_cache_hit(span.trace_id)
    return replay


def _run_worker_case(
    case: CodiEspCase,
    client: CompletionClient,
    *,
    max_retries: int,
    cache_hit: bool,
    parent_recorder: TraceRecorder | None,
) -> tuple[DiagnosisOutcome, CallLedger, TraceRecorder | None, int, int]:
    """Run one CodiEsp extraction inside a worker thread."""
    clone = getattr(client, "with_ledger", None)
    if not callable(clone):
        raise ValueError(
            f"workers > 1 requires a client with with_ledger(); "
            f"got {type(client).__name__}"
        )
    local_ledger = CallLedger(eur_per_usd=client.ledger.eur_per_usd)
    worker_client = clone(local_ledger)
    if parent_recorder is None:
        outcome = _extract_case(
            case,
            worker_client,
            max_retries=max_retries,
            cache_hit=cache_hit,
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
        outcome = _extract_case(
            case,
            worker_client,
            max_retries=max_retries,
            cache_hit=cache_hit,
        )
    return (
        outcome,
        local_ledger,
        local_recorder,
        getattr(worker_client, "hits", 0),
        getattr(worker_client, "misses", 0),
    )


def _is_verbatim_grounded(text: str, field: ExtractedField) -> bool:
    """Return whether a final non-absent claim is verbatim grounded in ``text``."""
    if field.evidence is None or field.value is None:
        return False
    span = field.evidence
    if span.end > len(text) or text[span.start : span.end] != span.text:
        return False
    return contains_surface_form(span.text, field.value) or bool(
        resolve_diagnosis_evidence(
            text,
            span.text,
            field.value,
            presence=field.presence,
            language=Language.ES,
        )
    )


def summarize_grounding(
    cases: Sequence[CodiEspCase],
    outcomes: Sequence[DiagnosisOutcome],
    corrections: CorrectionReport,
) -> GroundingSummary:
    """Compute schema validity, mention counts and verbatim groundedness."""
    case_by_id = {case.article_id: case for case in cases}
    raw_claims = sum(item.raw_claims_attempt0 for item in outcomes)
    raw_grounded = sum(item.raw_grounded_attempt0 for item in outcomes)
    raw_unsupported = raw_claims - raw_grounded

    present_mentions = 0
    negated_mentions = 0
    absent_rows = 0
    final_claims = 0
    final_grounded = 0
    dropped_mentions = 0
    documents_with_dropped = 0
    for outcome in outcomes:
        dropped_mentions += len(outcome.dropped_mentions)
        if outcome.dropped_mentions:
            documents_with_dropped += 1
        if outcome.extraction is None:
            continue
        text = case_by_id[outcome.document_id].text
        for item in outcome.extraction.fields:
            if item.presence is Presence.ABSENT:
                absent_rows += 1
                continue
            final_claims += 1
            if item.presence is Presence.PRESENT:
                present_mentions += 1
            elif item.presence is Presence.NEGATED:
                negated_mentions += 1
            if _is_verbatim_grounded(text, item):
                final_grounded += 1

    valid_docs = sum(1 for item in outcomes if item.extraction is not None)
    docs = len(cases)
    extracted_mentions = present_mentions + negated_mentions
    return GroundingSummary(
        documents=docs,
        valid_documents=valid_docs,
        valid_rate=valid_docs / docs if docs else 0.0,
        valid_first_attempt=corrections.valid_first_attempt,
        recovered_by_retry=sum(corrections.recovered_by_round()),
        failed_documents=len(corrections.failed),
        raw_claims_attempt0=raw_claims,
        raw_grounded_attempt0=raw_grounded,
        raw_unsupported_attempt0=raw_unsupported,
        attempt0_groundedness=(raw_grounded / raw_claims if raw_claims else None),
        attempt0_unsupported_rate=(
            raw_unsupported / raw_claims if raw_claims else None
        ),
        extracted_mentions=extracted_mentions,
        present_mentions=present_mentions,
        negated_mentions=negated_mentions,
        absent_rows=absent_rows,
        mentions_per_doc=(extracted_mentions / docs if docs else 0.0),
        present_per_doc=(present_mentions / docs if docs else 0.0),
        final_grounded_claims=final_grounded,
        final_unsupported_claims=final_claims - final_grounded,
        final_groundedness=(final_grounded / final_claims if final_claims else None),
        final_unsupported_rate=(
            (final_claims - final_grounded) / final_claims if final_claims else None
        ),
        dropped_ungrounded_mentions=dropped_mentions,
        documents_with_dropped_mentions=documents_with_dropped,
    )


def default_codesp_run_id(split: str, model: str) -> str:
    """Return a safe directory name for a CodiEsp LLM extraction run."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "model"
    return f"codiesp-{split}-{slug}"


def run_diagnosis_extraction(
    cases: Sequence[CodiEspCase],
    client: CompletionClient,
    *,
    run_id: str,
    split: str,
    run_dir: Path | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    workers: int = 1,
    minimum_rate: float = 0.9,
    cache_hit: bool = False,
    sink: TraceSink | None = None,
    force: bool = False,
) -> DiagnosisExtractionResult:
    """Extract diagnoses from CodiEsp cases and optionally persist artifacts."""
    if workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers}")
    if (
        run_dir is not None
        and not force
        and run_dir.exists()
        and any(run_dir.iterdir())
    ):
        raise ExtractionError(
            f"{run_dir} is not empty; pass --force or choose a new --run-dir"
        )

    calls_before = len(client.ledger.calls)
    recorder = TraceRecorder(
        run_id=run_id,
        eur_per_usd=client.ledger.eur_per_usd,
        sink=sink,
    )
    ordered_cases = list(cases)
    total = len(ordered_cases)
    with recorder.activate():
        if workers == 1:
            outcomes = []
            for index, case in enumerate(ordered_cases, start=1):
                outcomes.append(
                    _extract_case(
                        case,
                        client,
                        max_retries=max_retries,
                        cache_hit=cache_hit,
                    )
                )
                if total >= 50 and (index % 50 == 0 or index == total):
                    logger.info("extracted %d/%d CodiEsp cases", index, total)
        else:
            parent_recorder = current_recorder()
            outcomes = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        _run_worker_case,
                        case,
                        client,
                        max_retries=max_retries,
                        cache_hit=cache_hit,
                        parent_recorder=parent_recorder,
                    )
                    for case in ordered_cases
                ]
                for index, future in enumerate(futures, start=1):
                    outcome, local_ledger, local_recorder, hits, misses = (
                        future.result()
                    )
                    outcomes.append(outcome)
                    for call in local_ledger.calls:
                        client.ledger.record(call)
                    if hasattr(client, "hits"):
                        client.hits += hits  # type: ignore[attr-defined]
                    if hasattr(client, "misses"):
                        client.misses += misses  # type: ignore[attr-defined]
                    if parent_recorder is not None and local_recorder is not None:
                        parent_recorder.merge(local_recorder)
                    if total >= 50 and (index % 50 == 0 or index == total):
                        logger.info("extracted %d/%d CodiEsp cases", index, total)

    extractions: dict[str, DocumentExtraction] = {}
    failures: list[ExtractionFailure] = []
    corrections_rows: list[DocumentCorrection] = []
    for outcome in outcomes:
        corrections_rows.append(
            DocumentCorrection(
                document_id=outcome.document_id,
                variant=Variant.DEGRADED,
                attempts=len(outcome.attempts),
                recovered_at=outcome.recovered_at,
                reason=outcome.failure,
                elapsed_seconds=outcome.elapsed_seconds,
            )
        )
        if outcome.extraction is None:
            failures.append(
                ExtractionFailure(
                    document_id=outcome.document_id,
                    variant=Variant.DEGRADED,
                    reason=outcome.failure or "extraction failed",
                )
            )
        else:
            extractions[outcome.document_id] = outcome.extraction

    validity = SchemaValidityReport(
        documents=total,
        valid=len(extractions),
        failures=tuple(failures),
    )
    corrections = CorrectionReport(
        max_retries=max_retries,
        corrections=tuple(corrections_rows),
    )
    grounding = summarize_grounding(ordered_cases, outcomes, corrections)

    run_ledger = client.ledger.snapshot(calls_before)
    if cache_hit:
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
    traces_payload = recorder.as_payload()
    traces_payload["reconciliation"] = reconciliation.as_payload()

    if run_dir is not None:
        manifest = DiagnosisRunManifest(
            run_id=run_id,
            split=split,
            predictor=f"litellm:{client.model}",
            metadata={
                "extractor": "diagnosis-only",
                "prompt_version": DIAGNOSIS_PROMPT_VERSION,
                "schema_name": DIAGNOSIS_SCHEMA_NAME,
                "model": client.model,
                "max_retries": str(max_retries),
                "cache_hit": "true" if cache_hit or full_replay else "false",
                "package_version": __version__,
            },
        )
        for document_id, extraction in extractions.items():
            _write_json(
                run_dir / EXTRACTIONS_DIR / f"{document_id}.json",
                extraction.model_dump(mode="json"),
            )
        _write_json(run_dir / "manifest.json", manifest.model_dump(mode="json"))
        _write_json(run_dir / VALIDITY_FILE, validity.as_payload(minimum_rate))
        _write_json(run_dir / CORRECTIONS_FILE, corrections.as_payload())
        _write_json(run_dir / COSTS_FILE, costs_payload)
        _write_json(run_dir / TRACES_FILE, traces_payload)
        _write_json(run_dir / GROUNDING_FILE, grounding.model_dump(mode="json"))

    return DiagnosisExtractionResult(
        extractions=extractions,
        validity=validity,
        corrections=corrections,
        grounding=grounding,
        costs_payload=costs_payload,
        traces_payload=traces_payload,
    )


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic JSON with sorted keys and trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


@dataclass(frozen=True, slots=True)
class ReplayOnlyClient:
    """Completion client that refuses live calls so replays stay EUR 0 offline."""

    model: str
    temperature: float = 0.0
    reasoning: str | None = None
    ledger: CallLedger = field(default_factory=CallLedger, compare=False, repr=False)

    def complete(
        self,
        *,
        messages: Sequence[dict[str, str]] | Sequence[Any],
        response_schema: dict[str, Any] | Any,
        schema_name: str,
    ) -> str:
        """Record a failed lookup and raise on a replay cache miss."""
        message = (
            f"replay-only miss for model {self.model!r}; populate the replay "
            "cache first or run without --replay-only"
        )
        self.ledger.record(CallUsage(model=self.model, milliseconds=0.0, error=message))
        raise ExtractionError(message)

    def with_ledger(self, ledger: CallLedger) -> ReplayOnlyClient:
        """Return a worker copy recording into ``ledger``."""
        return ReplayOnlyClient(
            model=self.model,
            temperature=self.temperature,
            reasoning=self.reasoning,
            ledger=ledger,
        )


def load_diagnosis_run(
    run_dir: Path,
    cases: Iterable[CodiEspCase],
) -> tuple[dict[str, DocumentExtraction], GroundingSummary, dict[str, Any]]:
    """Load an already-extracted CodiEsp diagnosis run from disk."""
    extractions: dict[str, DocumentExtraction] = {}
    for case in cases:
        path = run_dir / EXTRACTIONS_DIR / f"{case.article_id}.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        extractions[case.article_id] = DocumentExtraction.model_validate(payload)
    grounding = GroundingSummary.model_validate(
        json.loads((run_dir / GROUNDING_FILE).read_text(encoding="utf-8"))
    )
    costs_payload = json.loads((run_dir / COSTS_FILE).read_text(encoding="utf-8"))
    return extractions, grounding, costs_payload


__all__ = [
    "DIAGNOSIS_PROMPT_VERSION",
    "DIAGNOSIS_SCHEMA_NAME",
    "DIAGNOSIS_SYSTEM_PROMPT",
    "EXTRACTIONS_DIR",
    "GROUNDING_FILE",
    "DiagnosisDraft",
    "DiagnosisExtractionResult",
    "DiagnosisOutcome",
    "DiagnosisRunManifest",
    "GroundingSummary",
    "ReplayOnlyClient",
    "UngroundedMention",
    "build_diagnosis_extraction",
    "build_diagnosis_messages",
    "build_diagnosis_repair_messages",
    "default_codesp_run_id",
    "diagnosis_json_schema",
    "diagnosis_prompt_hashes",
    "extract_diagnosis_with_correction",
    "load_diagnosis_run",
    "resolve_diagnosis_evidence",
    "run_diagnosis_extraction",
    "summarize_grounding",
    "validate_diagnosis_extraction",
]
