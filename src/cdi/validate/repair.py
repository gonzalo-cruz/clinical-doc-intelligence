"""Bounded self-correction loop for one document (FE-05).

Extraction v0 is one call and a strict parse (FE-02), and validation names
every field that fails its contract (FE-04). This module joins them: a
document whose response cannot be parsed or validated is sent back to the model
with its own rejected answer and the named issues, and the model re-emits the
complete object. The loop stops at a fixed cap; the cap is a parameter, not a
"until it works" condition, because a model that cannot fix a field will not
fix it on the tenth attempt and every attempt is a paid call.

The two acceptance numbers are produced by the caller, not guessed here:

- **gain** — which attempt first produced a valid document. A document valid on
  attempt 0 is the no-retry baseline; a document valid on attempt k > 0 is what
  the loop bought, and is reported per round.
- **cost** — attempts, retry attempts and wall-clock seconds. Token and euro
  accounting comes from the client's per-call ledger (FE-08); this loop only
  adds rows to it, which is the cost dimension it controls.

A document that is still invalid at the cap is returned as a failure with its
last issues. It is never returned as an empty extraction: the run layer has to
record it as failed so the evaluator reports a missing document instead of
scoring a silent absence.

Transport failures are not corrected. A provider error carries no model output
to repair, and replaying a dead call would inflate both rounds and cost, so the
first such error ends the document's attempts. Only a response that fails
parsing, grounding or validation earns a retry.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from cdi.extract import ClinicalRecord, DocumentExtraction, Language
from cdi.extract.llm import (
    SCHEMA_NAME,
    CompletionClient,
    ExtractionError,
    build_extraction,
    build_messages,
    build_repair_messages,
    extraction_json_schema,
    parse_payload,
)
from cdi.observe.trace import SpanKind, record_calls, stage_span
from cdi.validate.record import ClinicalValidationError, FieldIssue, validate_extraction

# Two rounds recover most feedback-fixable documents while keeping a batch run
# affordable; the evaluation design reports 0-3, so three is the hard cap.
DEFAULT_MAX_RETRIES = 2
MAX_RETRIES = 3

# The document id comes from the split manifest, not from the model, so no
# amount of feedback can repair it. It is the one named issue a retry must not
# spend a call on, and a document carrying it fails after the first attempt
# even if it also has fixable issues.
_NON_RETRYABLE_FIELDS = frozenset({"Patient[0].id"})


def _retryable(issues: tuple[FieldIssue, ...]) -> bool:
    """Return whether feedback could fix every issue in the document.

    All-or-nothing, not any: one unfixable issue re-fails on every attempt, so
    a mixed failure would spend the whole cap on calls that can never validate.
    """
    return bool(issues) and all(
        issue.field not in _NON_RETRYABLE_FIELDS for issue in issues
    )


@dataclass(frozen=True, slots=True)
class Attempt:
    """One provider call and its verdict.

    Attributes:
        index: 0-based call index; 0 is the un-retried extraction.
        issues: Named failures of this call, empty when it succeeded.
        elapsed_seconds: Wall-clock time of the call and its local validation.
        transport_failure: The provider call itself failed, so no model output
            existed to correct. Kept typed instead of inferred from the issue
            text, because an HTTP layer has to tell an outage from a document
            the model could not represent.
    """

    index: int
    issues: tuple[str, ...]
    elapsed_seconds: float
    transport_failure: bool = False

    @property
    def ok(self) -> bool:
        """Return whether this attempt produced a valid document."""
        return not self.issues


@dataclass(frozen=True, slots=True)
class CorrectionOutcome:
    """The loop's result for one document variant.

    Attributes:
        document_id: Document the attempts targeted.
        extraction: Accepted field extraction, or ``None`` after the cap.
        record: Validated FHIR record, or ``None`` after the cap.
        attempts: Every call made, in order.
    """

    document_id: str
    extraction: DocumentExtraction | None
    record: ClinicalRecord | None
    attempts: tuple[Attempt, ...]

    @property
    def succeeded(self) -> bool:
        """Return whether an attempt produced a valid document."""
        return self.extraction is not None

    @property
    def provider_failure(self) -> bool:
        """Return whether the last attempt died at the provider, not validation.

        A transport failure ends the document on its first attempt
        (:func:`extract_with_correction`), so the last attempt carries the
        flag whenever the whole outcome is an outage.
        """
        return bool(self.attempts) and self.attempts[-1].transport_failure

    @property
    def recovered_at(self) -> int | None:
        """Return the attempt index that first validated, or ``None``.

        ``0`` means the first call was already valid, so the loop bought
        nothing for this document; ``k > 0`` is a document recovered by retry.
        """
        if not self.succeeded:
            return None
        return len(self.attempts) - 1

    @property
    def elapsed_seconds(self) -> float:
        """Return the summed wall-clock time of every attempt."""
        return sum(attempt.elapsed_seconds for attempt in self.attempts)

    @property
    def failure(self) -> str | None:
        """Return the last named issues, or ``None`` when the loop succeeded."""
        if self.succeeded:
            return None
        last = self.attempts[-1]
        return "; ".join(last.issues) or "no attempt produced a response"


def extract_with_correction(
    document_id: str,
    language: Language,
    text: str,
    *,
    client: CompletionClient,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> CorrectionOutcome:
    """Extract, validate, and retry a rejected response up to the cap.

    Args:
        document_id: Document id from the split manifest.
        language: Language the note is written in.
        text: Clean or degraded note text.
        client: Provider adapter, or a test double.
        max_retries: Correction attempts after the first call; 0 disables the
            loop. Must be between 0 and :data:`MAX_RETRIES`.

    Returns:
        The accepted extraction and record, or a failed outcome carrying every
        attempt and the last issues. A failure is returned, never raised, so
        the caller can mark the document failed and keep the batch running.

    Raises:
        ValueError: If ``max_retries`` is outside the supported range.
    """
    if max_retries < 0 or max_retries > MAX_RETRIES:
        raise ValueError(
            f"max_retries must be between 0 and {MAX_RETRIES}, got {max_retries}"
        )

    messages = build_messages(text, language)
    attempts: list[Attempt] = []
    for index in range(max_retries + 1):
        # Attempt 0 is the extraction; later rounds are retries that name the
        # rejected response's issues. The trace keeps them apart so the cost of
        # the correction loop is visible per round (D43/FO-02).
        kind = SpanKind.EXTRACT if index == 0 else SpanKind.RETRY
        name = "extract" if index == 0 else f"retry[{index}]"
        with stage_span(name, kind, attempt=index) as attempt_span:
            calls_before = len(client.ledger.calls)
            started = perf_counter()
            try:
                raw = client.complete(
                    messages=messages,
                    response_schema=extraction_json_schema(),
                    schema_name=SCHEMA_NAME,
                )
            except ExtractionError as exc:
                # No model output exists to correct, so a transport failure ends
                # the document instead of spending the remaining attempts on it.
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

            # The adapter recorded the call; the exact rows become this
            # attempt's llm_call spans, so tokens and euros reconcile with
            # costs.json instead of being measured twice.
            record_calls(client.ledger, calls_before)

            try:
                with stage_span("validate", SpanKind.VALIDATE):
                    extraction = build_extraction(
                        document_id,
                        language,
                        text,
                        parse_payload(raw),
                    )
                    record = validate_extraction(extraction)
            except ExtractionError as exc:
                issues = (str(exc),)
                retryable = True
            except ClinicalValidationError as exc:
                issues = tuple(str(issue) for issue in exc.issues)
                retryable = _retryable(exc.issues)
            else:
                attempts.append(Attempt(index, (), perf_counter() - started))
                return CorrectionOutcome(
                    document_id, extraction, record, tuple(attempts)
                )

            if attempt_span is not None:
                attempt_span.set_error("; ".join(issues))
            attempts.append(Attempt(index, issues, perf_counter() - started))
            if not retryable:
                break
            if index < max_retries:
                messages = build_repair_messages(text, language, raw, issues)

    return CorrectionOutcome(document_id, None, None, tuple(attempts))


__all__ = [
    "DEFAULT_MAX_RETRIES",
    "MAX_RETRIES",
    "Attempt",
    "CorrectionOutcome",
    "extract_with_correction",
]
