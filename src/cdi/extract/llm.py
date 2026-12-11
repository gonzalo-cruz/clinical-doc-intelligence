"""Extraction v0: one LiteLLM structured-output call per document (FE-02).

The model is not asked for the evaluation schema directly. Pydantic's schema
carries unions, defaults and references that providers do not all accept, and a
provider-side ``ValidationError`` would say nothing about which clinical field
is wrong. The provider contract is therefore a deliberately flat payload
(:class:`ProviderPayload`): one row per field, an exact evidence quote instead
of character offsets, and nullable value fields. This module owns the small,
testable translation from that payload into the project's
:class:`~cdi.extract.fields.DocumentExtraction`.

Offsets are never trusted from a model. A model cannot count characters, so it
quotes the supporting text and :func:`resolve_evidence` finds that quote in the
source, returning a span that slices back to it. The quote is tried exactly
first, then casefolded and accent-stripped, so a damaged accent in the note
cannot turn a correct quote into a schema failure. A quote that cannot be found
is an extraction failure, not a guessed span.

A resolved span must also *support* the field. For a field whose value is the
printed surface — a condition's display term, a medication name — the span has
to contain that value after normalisation, or a close damaged copy of it; a
model that cites a condition's code instead is relocated to the term or fails
the field (FE-03/D30). A negated field must cite the sentence that states the
negation. Canonical values (an ISO date, a canonical dose) are exempt because
the note renders a different surface for them.

The client is injected (:class:`CompletionClient`). ``LiteLlmClient`` is the
production adapter; tests use a scripted client and never need a provider key,
and the CLI can report a missing key before the first network call. The adapter
also meters every call — tokens, USD, EUR and milliseconds — on its
:class:`~cdi.observe.cost.CallLedger`, which the run layer writes as
``costs.json`` (FE-08).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cdi.extract.criticality import (
    FIELD_SPECS,
    ResourceType,
    ValueForm,
    tier_for,
    value_form_for,
)
from cdi.extract.cues import CONTRAST_MARKERS, NEGATION_CUES
from cdi.extract.fields import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
)
from cdi.extract.surface import contains_surface_form
from cdi.observe.cost import CallLedger, CallUsage

SCHEMA_NAME = "clinical_document_extraction"
DEFAULT_MODEL = "gemini/gemini-2.5-flash"
PROMPT_VERSION = "v1"

# Minimum similarity for a damaged copy of a printed surface to still ground a
# field. Deliberately high: OCR damages a character, it does not change a term.
_SURFACE_RATIO = 0.85
# Sentence boundaries used to widen a negated span to its negation cue.
_SENTENCE_BREAKS = ".!?;\n"

# Provider model names whose adapter needs a key before it can be called.
_REQUIRED_KEYS: Mapping[str, str] = {
    "gemini/": "GEMINI_API_KEY",
    "groq/": "GROQ_API_KEY",
    "mistral/": "MISTRAL_API_KEY",
    "openrouter/": "OPENROUTER_API_KEY",
}

# Reasoning settings a provider may expose. "off" disables thinking for models
# that support it; the other values are the provider's effort levels.
REASONING_OPTIONS = ("off", "low", "high", "max")

_CLINICAL_STATUSES = (
    "active",
    "recurrence",
    "relapse",
    "inactive",
    "remission",
    "resolved",
)
_GENDERS = ("male", "female", "other", "unknown")


class ExtractionError(RuntimeError):
    """A provider call, payload or field cannot be turned into an extraction."""


class CompletionClient(Protocol):
    """The one provider operation extraction needs.

    The client owns a ledger because it is the only object that sees the
    provider response: token counts, cost and latency cannot be reconstructed
    afterwards. Every ``complete`` call must append exactly one row, including
    a call that raises (FE-08).
    """

    model: str
    ledger: CallLedger

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Return the model's JSON text for one structured-output call."""


class ProviderField(BaseModel):
    """One field row in the provider-facing payload."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    occurrence_index: int = Field(default=0, ge=0)
    presence: Presence
    value: str | None = Field(
        default=None,
        description="Canonical value, or null when the field is absent.",
    )
    evidence_text: str | None = Field(
        default=None,
        description="Exact quote from the note supporting the field.",
    )


class ProviderPayload(BaseModel):
    """The flat JSON object the model returns."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    fields: list[ProviderField] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LiteLlmClient:
    """Call any LiteLLM-supported provider with a JSON-schema response format.

    The key check is intentionally narrow: it covers the two hosted providers
    this project names in its docs, so the CLI fails with a sentence instead of
    a provider stack trace. A custom ``api_base`` or an SDK-level key still
    works because the check only fires when none of the expected variables are
    present.
    """

    model: str = field(default_factory=lambda: os.environ.get("CDI_MODEL", ""))
    temperature: float = 0.0
    timeout: float = 90.0
    max_tokens: int | None = None
    reasoning: str | None = None
    ledger: CallLedger = field(default_factory=CallLedger, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Default the model from ``CDI_MODEL`` and fail before a dead call."""
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError(
                f"max_tokens must be a positive integer, got {self.max_tokens}"
            )
        if self.reasoning is not None and self.reasoning not in REASONING_OPTIONS:
            raise ValueError(
                f"reasoning must be one of {', '.join(REASONING_OPTIONS)}, "
                f"got {self.reasoning!r}"
            )
        model = self.model or os.environ.get("CDI_MODEL") or DEFAULT_MODEL
        object.__setattr__(self, "model", model)
        for prefix, variable in _REQUIRED_KEYS.items():
            if not model.startswith(prefix):
                continue
            alternatives = (
                (variable, "GOOGLE_API_KEY") if prefix == "gemini/" else (variable,)
            )
            if not any(os.environ.get(name) for name in alternatives):
                raise ExtractionError(
                    f"model {model!r} needs {variable} to be set; "
                    "export the key or select an offline model"
                )

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Call LiteLLM and return the assistant's JSON text.

        Every call is recorded on the client's ledger, including one that
        raises: latency is always measured, tokens and cost only when the
        response exposes them.

        Raises:
            ExtractionError: If the provider call fails or returns no content.
        """
        # LiteLLM fetches its model-cost map over the network at import time
        # unless this is set. Evaluation must not depend on that fetch: it is
        # slow, it can fail offline, and the bundled map is sufficient here.
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        started = perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "timeout": self.timeout,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": dict(response_schema),
                },
            },
        }
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.reasoning == "off":
            kwargs["thinking"] = {"type": "disabled"}
        elif self.reasoning is not None:
            kwargs["reasoning_effort"] = self.reasoning
        try:
            response = litellm.completion(**kwargs)
        except Exception as exc:  # noqa: BLE001 - provider errors are open-ended
            self.ledger.record(
                CallUsage(
                    model=self.model,
                    milliseconds=_milliseconds_since(started),
                    error=_error_text(exc),
                )
            )
            raise ExtractionError(f"{self.model} call failed: {exc}") from exc

        milliseconds = _milliseconds_since(started)
        prompt_tokens, completion_tokens, total_tokens = _usage(response)
        content = _response_text(response)
        empty_message = f"{self.model} returned no JSON content"
        empty = content is None or not content.strip()
        self.ledger.record(
            CallUsage(
                model=self.model,
                milliseconds=milliseconds,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost_usd=_cost_usd(response, litellm),
                error=empty_message if empty else None,
            )
        )
        if content is None or not content.strip():
            raise ExtractionError(empty_message)
        return content

    def with_ledger(self, ledger: CallLedger) -> LiteLlmClient:
        """Return a copy of this client recording into ``ledger``."""
        return LiteLlmClient(
            model=self.model,
            temperature=self.temperature,
            timeout=self.timeout,
            max_tokens=self.max_tokens,
            reasoning=self.reasoning,
            ledger=ledger,
        )


def _milliseconds_since(started: float) -> float:
    """Return the elapsed wall-clock time in milliseconds."""
    return (perf_counter() - started) * 1000.0


def _error_text(exc: Exception) -> str:
    """Return a one-line, bounded description of a provider failure."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= 200 else text[:197] + "..."


def _count(value: object) -> int | None:
    """Return a non-negative token count, or ``None`` for anything else."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _usage(response: object) -> tuple[int | None, int | None, int | None]:
    """Read prompt, completion and total tokens from a LiteLLM response.

    Providers differ in which of the three they report, so each is read on its
    own. A missing total is derived only when both parts are known.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return (None, None, None)
    if isinstance(usage, Mapping):
        prompt = _count(usage.get("prompt_tokens"))
        completion = _count(usage.get("completion_tokens"))
        total = _count(usage.get("total_tokens"))
    else:
        prompt = _count(getattr(usage, "prompt_tokens", None))
        completion = _count(getattr(usage, "completion_tokens", None))
        total = _count(getattr(usage, "total_tokens", None))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return (prompt, completion, total)


def _number(value: object) -> float | None:
    """Return a finite non-negative float, or ``None`` for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _cost_usd(response: object, litellm: Any) -> float | None:
    """Return LiteLLM's USD cost for a response, or ``None`` when unknown.

    The hidden parameter is what LiteLLM's callbacks use and is authoritative
    when present; newer responses also carry the bill on ``usage.cost``. The
    last fallback prices the response from the bundled map; both a model absent
    from that map and a response without usage raise there, and an unpriced call
    is recorded as unknown rather than zero.
    """
    hidden = getattr(response, "_hidden_params", None)
    if isinstance(hidden, Mapping):
        cost = _number(hidden.get("response_cost"))
        if cost is not None:
            return cost
    usage = getattr(response, "usage", None)
    if usage is not None:
        cost = _number(getattr(usage, "cost", None))
        if cost is not None:
            return cost
    try:
        return _number(litellm.completion_cost(completion_response=response))
    except Exception:  # noqa: BLE001 - an unpriced model must not kill a run
        return None


def _response_text(response: object) -> str | None:
    """Read the assistant text out of a LiteLLM chat response."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, Mapping) and isinstance(item.get("text"), str)
        ]
        return "".join(parts)
    return None


def extraction_json_schema() -> dict[str, Any]:
    """Return the flat JSON schema sent to the provider.

    The schema stays inside the intersection of what Gemini and the other
    LiteLLM providers accept: object, array, string, integer, enum and
    nullable fields. No ``$ref``, ``anyOf`` or default values. Field paths are
    enumerated so an invented path is rejected at parse time instead of
    producing a document that only fails later.
    """
    field_paths = sorted({spec.field_path for spec in FIELD_SPECS})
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
                            "enum": [resource.value for resource in ResourceType],
                        },
                        "field_path": {
                            "type": "string",
                            "enum": field_paths,
                        },
                        "occurrence_index": {
                            "type": "integer",
                            "description": (
                                "0-based position of the owning resource in note order."
                            ),
                        },
                        "presence": {
                            "type": "string",
                            "enum": [presence.value for presence in Presence],
                        },
                        "value": {
                            "type": "string",
                            "nullable": True,
                            "description": "Canonical value; null when absent.",
                        },
                        "evidence_text": {
                            "type": "string",
                            "nullable": True,
                            "description": (
                                "Verbatim quote from the note supporting the "
                                "field; null when absent."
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


def _catalogue() -> str:
    """Render the field catalogue for the system prompt."""
    lines = []
    for spec in FIELD_SPECS:
        lines.append(
            f"- {spec.resource_type.value}.{spec.field_path}: {spec.description}"
        )
    return "\n".join(lines)


SYSTEM_PROMPT = f"""\
You extract structured clinical data from a synthetic discharge summary written
in Spanish or English. Return only a JSON object that matches the supplied
schema. Do not return prose or markdown.

Extraction rules:
- Extract only what the note states. Never invent a value.
- presence is "present" when the note states the field, "negated" when a
  negation cue applies to it, and "absent" when the note does not mention it
  at all. Negation cues include niega, no presenta, sin, no constatar, denies,
  no evidence of, without and cannot confirm.
- "cannot confirm" and "no constatar" are negation cues, not uncertainty: when
  either applies to a field, return "negated" and quote the cue with the value.
- An uncertainty cue (posible, probable, descartar, rule out, not excluded)
  does not make a field negated: the note still states it, so return
  "present" and quote the cue with the value.
- For "present" and "negated" fields, value and evidence_text are required.
  Never return a present row with a null value. evidence_text must be copied
  character for character from the note. Use the shortest quote that contains
  the value and its cue; never paraphrase it.
- Only emit paths that belong to the resource. Patient has name, birthDate and
  gender; Condition has code, clinicalStatus and onsetDateTime;
  MedicationRequest has medicationCodeableConcept, dose and timing;
  AllergyIntolerance has code and reaction.manifestation. Do not invent paths
  such as AllergyIntolerance.clinicalStatus.
- For "absent" fields, value and evidence_text must both be null.
- occurrence_index is the 0-based position of the owning resource among
  resources of the same type, in the order the note states them. A field
  missing from one condition still keeps its condition's index.
- Condition.code is the diagnosis display term exactly as printed. Never invent
  an ICD or SNOMED code: a separate coding stage maps the term.
- Patient.gender is one of {", ".join(_GENDERS)}.
- Condition.clinicalStatus is one of {", ".join(_CLINICAL_STATUSES)}.
- Dates are ISO 8601 and keep the note's precision (2015, 2015-03,
  2015-03-14).
- Dose is "<number> <unit>" (5 mg). Timing is "<frequency>/<period> <unit>"
  (1/1 d, 1/8 h, 2/1 d). The note may spell the timing in prose.
- doseQuantity is the amount given per administration that the note states
  separately from the product name. Never treat a strength embedded in a
  medication product name as a dose: in "Ibuprofen 400 MG Oral Tablet" the
  400 mg describes the product, so the dose is absent unless the note states
  a separate amount. A bare count before a frequency ("1 every 24 hours") is
  the stated dose; keep it as written ("1"). Do not turn the timing into a
  dose.

Field catalogue:
{_catalogue()}
"""


def build_messages(text: str, language: Language) -> list[dict[str, str]]:
    """Build the two messages for one document extraction.

    Args:
        text: Clean or degraded note text.
        language: Language the note is written in.

    Returns:
        A system message and a user message with the note fenced by markers.
    """
    user = f"Language: {language.value}\nDocument:\n<<<DOCUMENT\n{text}\nDOCUMENT>>>"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


# A retry prompt lists every failing field, but a pathological document must not
# turn the feedback into a second document. The count still tells the model that
# the list is truncated.
MAX_FEEDBACK_ISSUES = 20

# The stable part of the repair prompt. FO-03 hashes it together with the
# system prompt, so a prompt edit changes the bundle's identity.
REPAIR_FEEDBACK_TEMPLATE = (
    "The previous response failed these checks:\n"
    "{issues}\n\n"
    "Return the complete corrected JSON object for the same document "
    "and schema. Fix every issue above and keep the fields that already "
    "passed. Evidence must still be quoted character for character from "
    "the note. Return only the JSON object."
)


def prompt_hashes() -> dict[str, str]:
    """Return SHA-256 hashes of the prompt texts extraction sends.

    The repair hash covers the stable instruction, not the per-document issue
    list, so two runs with different failures still share a prompt identity.

    Returns:
        ``"system"`` and ``"repair"`` mapped to lowercase hex digests.
    """
    templates = {
        "system": SYSTEM_PROMPT,
        "repair": REPAIR_FEEDBACK_TEMPLATE,
    }
    return {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in templates.items()
    }


def build_repair_messages(
    text: str,
    language: Language,
    previous_response: str,
    issues: Sequence[str],
) -> list[dict[str, str]]:
    """Build the messages for one self-correction retry (FE-05).

    The model sees its own rejected response followed by every issued failure,
    then is asked to re-emit the complete object. Naming all issues of a
    document is why validation collects them before raising: one retry can fix
    all of them instead of spending one round per field.

    Args:
        text: The note the retry targets.
        language: Language the note is written in.
        previous_response: The rejected response text, replayed verbatim.
        issues: Validation or extraction failures, one sentence each.

    Returns:
        The original two messages, the rejected response, and the repair
        instruction.
    """
    listed = [f"- {issue}" for issue in issues[:MAX_FEEDBACK_ISSUES]]
    omitted = len(issues) - len(listed)
    if omitted > 0:
        listed.append(f"- ... and {omitted} more issue(s); fix all of them")
    feedback = REPAIR_FEEDBACK_TEMPLATE.format(issues="\n".join(listed))
    return [
        *build_messages(text, language),
        {"role": "assistant", "content": previous_response},
        {"role": "user", "content": feedback},
    ]


def parse_payload(raw: str) -> ProviderPayload:
    """Parse the provider's JSON text into the flat payload.

    Providers occasionally wrap JSON in a markdown fence even when asked not
    to; the fence is stripped before parsing. Everything else is strict: a
    missing or malformed object raises and the document is counted invalid.

    Raises:
        ExtractionError: If the response is not a JSON object in the payload
            shape.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"response is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ExtractionError("response must be a JSON object")
    try:
        return ProviderPayload.model_validate(payload)
    except ValidationError as exc:
        raise ExtractionError(f"response does not match the schema: {exc}") from exc


def _fold_with_map(text: str) -> tuple[str, list[int]]:
    """Casefold and strip accents while mapping each output char to its source.

    ``str.casefold`` can expand a character (``ß`` -> ``ss``), so every output
    character keeps the index of the input character it came from. The map is
    what makes a normalised search return a span into the original note.
    Whitespace runs collapse to a single space: a model quote that joins two
    lines names the same text the note prints, and refusing it would fail a
    document over formatting.
    """
    folded: list[str] = []
    positions: list[int] = []
    for index, char in enumerate(text):
        if char.isspace():
            if folded and folded[-1] == " ":
                continue
            folded.append(" ")
            positions.append(index)
            continue
        decomposed = unicodedata.normalize("NFKD", char)
        stripped = "".join(
            item for item in decomposed if not unicodedata.combining(item)
        ).casefold()
        for item in stripped:
            if item == " " and folded and folded[-1] == " ":
                continue
            folded.append(item)
            positions.append(index)
    return "".join(folded), positions


def _locate(
    text: str,
    quote: str,
    occurrence: int = 0,
) -> EvidenceSpan | None:
    """Find a quote in the source and return a span that slices back to it.

    ``occurrence`` selects a repeated match, so relocating a value to its
    evidence can use the owning resource's index instead of always taking the
    first identical mention.
    """
    if not quote:
        return None
    start = _find_nth(text, quote, occurrence)
    if start >= 0:
        return EvidenceSpan(text=quote, start=start, end=start + len(quote))

    folded_text, positions = _fold_with_map(text)
    folded_quote, _ = _fold_with_map(quote)
    if not folded_quote:
        return None
    start = _find_nth(folded_text, folded_quote, occurrence)
    if start < 0:
        return None
    original_start = positions[start]
    original_end = positions[start + len(folded_quote) - 1] + 1
    return EvidenceSpan(
        text=text[original_start:original_end],
        start=original_start,
        end=original_end,
    )


def _find_nth(haystack: str, needle: str, occurrence: int) -> int:
    """Return the index of the ``occurrence``-th match, or ``-1``.

    A missing later occurrence is not silently replaced by the first: citing
    the first of several identical terms for occurrence 1 would claim another
    resource's text.
    """
    start = haystack.find(needle)
    for _ in range(occurrence):
        if start < 0:
            return -1
        start = haystack.find(needle, start + 1)
    return start


def _locate_fuzzy(text: str, quote: str) -> EvidenceSpan | None:
    """Find the closest source window when OCR or mojibake damaged the quote.

    Degradation can change one character of a quoted surface (``1`` -> ``7``,
    accent loss, mojibake). The exact and folded searches then miss even though
    the model read the right field. This fallback keeps a span only when the
    best matching window is close enough; a wildly different quote still fails.
    """
    if not quote:
        return None
    folded_text, positions = _fold_with_map(text)
    folded_quote, _ = _fold_with_map(quote)
    if not folded_quote or not folded_text:
        return None

    matcher = difflib.SequenceMatcher(None, folded_quote, folded_text, autojunk=False)
    match = matcher.find_longest_match(0, len(folded_quote), 0, len(folded_text))
    minimum = max(6, int(0.6 * len(folded_quote)))
    if match.size < minimum:
        return None

    start = max(0, match.b - match.a)
    end = min(len(folded_text), start + len(folded_quote))
    if end - start < minimum:
        return None
    ratio = difflib.SequenceMatcher(
        None, folded_quote, folded_text[start:end], autojunk=False
    ).ratio()
    if ratio < 0.7:
        return None

    original_start = positions[start]
    original_end = positions[end - 1] + 1
    return EvidenceSpan(
        text=text[original_start:original_end],
        start=original_start,
        end=original_end,
    )


def _supports_surface(span_text: str, surface_form: str) -> bool:
    """Return whether a cited span carries a printed surface form.

    Exact containment after normalisation is the rule. A damaged copy passes
    only when the closest window is close *and* keeps the surface's digits:
    OCR turns ``1`` into ``7`` or drops an accent, and the field is still the
    field, but ``tipo 2`` and ``tipo 1`` are different diagnoses, not damage.
    A code cited in place of a condition's display term fails both tests.
    """
    if contains_surface_form(span_text, surface_form):
        return True
    folded_span, _ = _fold_with_map(span_text)
    folded_form, _ = _fold_with_map(surface_form)
    if not folded_span or not folded_form:
        return False
    matcher = difflib.SequenceMatcher(None, folded_form, folded_span, autojunk=False)
    match = matcher.find_longest_match(0, len(folded_form), 0, len(folded_span))
    start = max(0, match.b - match.a)
    window = folded_span[start : start + len(folded_form)]
    if not window:
        return False
    digits = "".join(character for character in folded_form if character.isdigit())
    if digits and digits not in window:
        return False
    ratio = difflib.SequenceMatcher(None, folded_form, window, autojunk=False).ratio()
    return ratio >= _SURFACE_RATIO


def _negation_cues(language: Language) -> tuple[str, ...]:
    """Return the negation cues of one language."""
    return tuple(cue for cue, cue_language in NEGATION_CUES if cue_language is language)


def _clause_start(text: str, span_start: int) -> int:
    """Return where the mention's clause starts, after any contrast marker."""
    start = span_start
    while start > 0 and text[start - 1] not in _SENTENCE_BREAKS:
        start -= 1
    prefix = text[start:span_start]
    last_marker_end = 0
    for marker in CONTRAST_MARKERS:
        for match in re.finditer(rf"\b{re.escape(marker)}\b", prefix, re.IGNORECASE):
            last_marker_end = max(last_marker_end, match.end())
    return start + last_marker_end


def _ground_negation(
    text: str,
    span: EvidenceSpan,
    language: Language,
) -> EvidenceSpan | None:
    """Return a span in which a cue governs this mention.

    A negated field whose span says only ``penicilina`` does not support the
    negation. The span is widened to its clause, and the cue must sit in that
    clause: ``Niega asma, pero confirma alergia a penicilina`` denies the
    asthma, not the allergy, so the allergy clause fails.
    """
    start = _clause_start(text, span.start)
    end = span.end
    while end < len(text) and text[end - 1] not in _SENTENCE_BREAKS:
        end += 1
    clause = text[start:end]
    for cue in _negation_cues(language):
        if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", clause, re.IGNORECASE):
            return EvidenceSpan(text=clause, start=start, end=end)
    return None


def resolve_evidence(
    text: str,
    quote: str | None,
    value: str | None,
    *,
    surface_form: str | None = None,
    presence: Presence = Presence.PRESENT,
    language: Language = Language.ES,
    occurrence_index: int = 0,
) -> EvidenceSpan | None:
    """Resolve a model quote to a source span that supports the field.

    Candidates are tried in order — the quote, then the canonical value, then a
    close match for a quote damaged by OCR or mojibake — and the first one that
    passes the support checks wins.

    Args:
        text: The note the evidence must come from.
        quote: The model's verbatim quote, if it supplied one.
        value: The canonical value, used only when the quote cannot be found.
        surface_form: The text the note is expected to print, for fields whose
            value is a surface (see :class:`~cdi.extract.criticality.ValueForm`).
            The span must contain it, or a close damaged copy of it. ``None``
            for canonical values, which the note renders differently.
        presence: The field's presence state. A negated field must cite the
            cue that states the negation.
        language: Language of the note, which selects the negation cues.
        occurrence_index: Index used when relocating to a repeated value.

    Returns:
        A span whose ``text`` slices out of ``text`` at its offsets, or
        ``None`` when nothing in the note supports the field.
    """
    candidates = (
        _locate(text, quote or ""),
        _locate(text, value or "", occurrence=occurrence_index),
        _locate_fuzzy(text, quote or ""),
    )
    for span in candidates:
        if span is None:
            continue
        if surface_form is not None and not _supports_surface(span.text, surface_form):
            continue
        if presence is Presence.NEGATED:
            span = _ground_negation(text, span, language)
            if span is None:
                continue
        return span
    return None


def _clean(value: str | None) -> str | None:
    """Collapse whitespace and treat an empty string as missing."""
    if value is None:
        return None
    collapsed = " ".join(value.split())
    return collapsed or None


def build_extraction(
    document_id: str,
    language: Language,
    text: str,
    payload: ProviderPayload,
) -> DocumentExtraction:
    """Translate a provider payload into the project's extraction schema.

    Args:
        document_id: Document id from the split manifest.
        language: Language of the note.
        text: The note the evidence quotes must come from.
        payload: The parsed provider response.

    Returns:
        A validated extraction. Only fields the note states are required; an
        absent row is kept so the model can report absence explicitly.

    Raises:
        ExtractionError: If a field is malformed, names an unknown path, lacks
            a value or evidence, or cannot be grounded in the note.
    """
    if not payload.fields:
        raise ExtractionError(f"document {document_id} has no fields")

    fields: list[ExtractedField] = []
    for index, item in enumerate(payload.fields):
        try:
            tier_for(item.resource_type, item.field_path)
        except KeyError:
            # A path valid for another resource (for example
            # AllergyIntolerance.clinicalStatus) cannot be represented. Drop
            # it instead of failing the whole document; the valid fields around
            # it are still scored.
            continue
        value = _clean(item.value)
        if item.presence is Presence.ABSENT:
            value = None
            evidence = None
        else:
            if value is None:
                raise ExtractionError(
                    f"field {index} ({item.resource_type.value}."
                    f"{item.field_path}) is {item.presence.value} without a value"
                )
            value_form = value_form_for(item.resource_type, item.field_path)
            evidence = resolve_evidence(
                text,
                item.evidence_text,
                value,
                surface_form=value if value_form is ValueForm.PRINTED else None,
                presence=item.presence,
                language=language,
                occurrence_index=item.occurrence_index,
            )
            if evidence is None:
                raise ExtractionError(
                    f"field {index} ({item.resource_type.value}."
                    f"{item.field_path}) has no evidence in the note"
                )
        try:
            fields.append(
                ExtractedField(
                    resource_type=item.resource_type,
                    field_path=item.field_path,
                    occurrence_index=item.occurrence_index,
                    presence=item.presence,
                    value=value,
                    evidence=evidence,
                )
            )
        except ValidationError as exc:
            raise ExtractionError(
                f"field {index} ({item.resource_type.value}."
                f"{item.field_path}) is invalid: {exc}"
            ) from exc

    if not fields:
        raise ExtractionError(f"document {document_id} has no catalogue fields")

    try:
        return DocumentExtraction(
            document_id=document_id,
            language=language,
            fields=fields,
        )
    except ValidationError as exc:
        raise ExtractionError(f"document {document_id} is invalid: {exc}") from exc


def extract_document(
    document_id: str,
    language: Language,
    text: str,
    *,
    client: CompletionClient,
) -> DocumentExtraction:
    """Run one structured-output call and validate its extraction.

    Args:
        document_id: Document id from the split manifest.
        language: Language of the note.
        text: Clean or degraded note text.
        client: Provider adapter, or a test double.

    Returns:
        The validated extraction.

    Raises:
        ExtractionError: If the call fails or the response cannot be validated.
    """
    raw = client.complete(
        messages=build_messages(text, language),
        response_schema=extraction_json_schema(),
        schema_name=SCHEMA_NAME,
    )
    payload = parse_payload(raw)
    return build_extraction(document_id, language, text, payload)


__all__ = [
    "DEFAULT_MODEL",
    "MAX_FEEDBACK_ISSUES",
    "PROMPT_VERSION",
    "REPAIR_FEEDBACK_TEMPLATE",
    "SCHEMA_NAME",
    "CompletionClient",
    "ExtractionError",
    "LiteLlmClient",
    "ProviderField",
    "ProviderPayload",
    "build_extraction",
    "build_messages",
    "build_repair_messages",
    "extract_document",
    "extraction_json_schema",
    "parse_payload",
    "prompt_hashes",
    "resolve_evidence",
]
