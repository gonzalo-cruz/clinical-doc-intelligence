"""Batched contextual LLM reranking of CIE-10-ES candidates on CodiEsp.

One JSON-schema provider call per CodiEsp document (250 calls for dev) sends
every extracted present diagnosis mention together with its surrounding
sentence and the context-expanded hybrid candidate list. The model must select
a code strictly from that list (or null/NONE to abstain); an out-of-list or
malformed answer is rejected and the document is recorded as failed/invalid
rather than fabricated.

The runner sits behind the same provider adapters as FR-14:
:class:`~cdi.extract.llm.LiteLlmClient`, :class:`~cdi.extract.cache.CachedClient`
with :class:`~cdi.extract.cache.ReplayCache`, and
:class:`~cdi.observe.cost.CallLedger`. Every call records one ledger row; a
cache hit records a zero-cost replay row, so an offline ``--replay-only`` run
reads byte-identical predictions with zero live calls and EUR 0 spend.
``examples`` are never included in the artifact: only deterministic candidate
codes, selected codes, status and configuration are written.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cdi.code.context_rerank import sentence_context
from cdi.code.hybrid import HybridIndex, context_retrieval_query
from cdi.code.retrieval import Candidate
from cdi.eval.codiesp import CodiEspCase
from cdi.extract import DocumentExtraction, Presence, ResourceType
from cdi.extract.cache import CachedClient, ReplayCache
from cdi.extract.llm import CompletionClient, ExtractionError
from cdi.observe.cost import CallLedger

LLM_RERANK_PROMPT_VERSION: Final = "codiesp-rerank-v1"
LLM_RERANK_SCHEMA_NAME: Final = "codiesp_candidate_rerank_v1"
DEFAULT_LLM_RERANK_MODEL: Final = "deepseek/deepseek-flash"
DEFAULT_LLM_RERANK_WORKERS: Final = 24
DEFAULT_LLM_RERANK_MAX_TOKENS: Final = 8192
DEFAULT_POOL_PER_QUERY: Final = 20
DEFAULT_MAX_CANDIDATES: Final = 40
RERANK_FILE: Final = "rerank.json"
MANIFEST_FILE: Final = "manifest.json"
COSTS_FILE: Final = "costs.json"

_WHITESPACE: Final = re.compile(r"\s+")

logger = logging.getLogger("cdi.eval.codiesp_llm_rerank")


class LLMRerankError(RuntimeError):
    """The batched LLM rerank run or its replay cache failed."""


class RerankResponseError(ValueError):
    """The provider returned text that does not match the rerank contract."""


class LLMRerankSelectionPayload(BaseModel):
    """One provider choice for one mention occurrence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    occurrence_index: int
    code: str | None = None


class LLMRerankResponsePayload(BaseModel):
    """The provider response shape for one document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selections: tuple[LLMRerankSelectionPayload, ...]


class RerankSelectionRecord(BaseModel):
    """Deterministic per-mention rerank decision stored in the artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    occurrence_index: int = Field(ge=0)
    mention: str
    sentence: str
    candidate_codes: tuple[str, ...]
    selected_code: str | None = None
    status: str


class RerankDocumentRecord(BaseModel):
    """All decisions for one CodiEsp document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str
    selections: tuple[RerankSelectionRecord, ...]
    failed: bool = False
    error: str | None = None


class LLMRerankArtifact(BaseModel):
    """Complete deterministic output of one live or replayed rerank run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = 1
    run_id: str
    split: str
    model: str
    prompt_version: str
    schema_name: str
    prompt_sha256: str
    pool_per_query: int = Field(ge=1)
    max_candidates: int = Field(ge=1)
    documents: tuple[RerankDocumentRecord, ...]
    calls: int = Field(ge=0)
    mentions: int = Field(ge=0)
    selected_mentions: int = Field(ge=0)
    null_selections: int = Field(ge=0)
    invalid_choices: int = Field(ge=0)
    missing_selections: int = Field(ge=0)
    failed_documents: int = Field(ge=0)


class LLMRerankManifest(BaseModel):
    """Immutable run configuration written beside the rerank artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    split: str
    model: str
    prompt_version: str
    schema_name: str
    prompt_sha256: str
    pool_per_query: int = Field(ge=1)
    max_candidates: int = Field(ge=1)
    workers: int = Field(ge=1)


@dataclass(frozen=True, slots=True)
class LLMRerankResult:
    """Artifact + measured ledger output from a rerank run."""

    artifact: LLMRerankArtifact
    costs_payload: Mapping[str, Any]
    hits: int
    misses: int
    transport_failures: int
    calls: int


LLM_RERANK_SYSTEM_PROMPT: Final = """\
You are a Spanish clinical coding assistant selecting CIE-10-ES diagnosis codes
for CodiEsp case reports. For each extracted diagnosis mention below, choose the
single best matching code from that mention's candidate list. Use the mention
and its surrounding sentence (laterality, chronicity, severity, complications,
and documented specificity). Return only the supplied JSON schema.

Rules:
- Return exactly one selection per input occurrence_index, in any order.
- code must be copied exactly from that mention's candidate list; never invent,
  translate or modify a code.
- If no candidate matches the documented diagnosis, return null (or "NONE").
- Prefer the candidate matching documented specificity; do not choose a more
  specific code when its qualifiers are not stated in the note.
- If the input mentions array is empty, return {"selections": []}.
"""


def llm_rerank_json_schema() -> dict[str, Any]:
    """Return the flat JSON schema enforced on each batched rerank call."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "selections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "occurrence_index": {
                            "type": "integer",
                            "description": "The input mention occurrence_index.",
                        },
                        "code": {
                            "type": "string",
                            "nullable": True,
                            "description": (
                                "Exact code from that mention's candidate list, "
                                "or null/NONE when no candidate applies."
                            ),
                        },
                    },
                    "required": ["occurrence_index", "code"],
                },
            }
        },
        "required": ["selections"],
    }


def llm_rerank_prompt_hash() -> str:
    """Return the SHA-256 digest of the rerank system prompt."""
    return hashlib.sha256(LLM_RERANK_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def default_llm_rerank_run_id(split: str, model: str) -> str:
    """Return the deterministic default run id for a rerank run."""
    slug = model.replace("/", "-")
    return f"codiesp-rerank-{split}-{slug}-v1"


def _present_mentions(
    case: CodiEspCase,
    extraction: DocumentExtraction | None,
) -> list[tuple[int, str, str, tuple[Candidate, ...]]]:
    """Return sorted ``(occurrence_index, mention, sentence, candidates)``."""
    if extraction is None:
        return []
    fields = sorted(
        (
            field
            for field in extraction.fields
            if field.resource_type is ResourceType.CONDITION
            and field.field_path == "code"
            and field.presence is Presence.PRESENT
            and field.value
        ),
        key=lambda field: field.occurrence_index,
    )
    rows: list[tuple[int, str, str, tuple[Candidate, ...]]] = []
    for field in fields:
        if field.evidence is not None:
            context = sentence_context(
                case.text, field.evidence.start, field.evidence.end
            )
        else:
            context = sentence_context(case.text, None, None)
        rows.append((field.occurrence_index, field.value or "", context, ()))
    return rows


def build_rerank_messages(
    entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Build system + user messages for one document's batched rerank call."""
    payload = {"mentions": list(entries)}
    user = "Select one candidate code per mention.\n" + json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    )
    return [
        {"role": "system", "content": LLM_RERANK_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_rerank_response(raw: str) -> LLMRerankResponsePayload:
    """Parse and strictly validate one provider response."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise RerankResponseError(f"response is not valid JSON: {error}") from error
    try:
        return LLMRerankResponsePayload.model_validate(payload)
    except ValidationError as error:
        raise RerankResponseError(f"response does not match schema: {error}") from error


def _normalise_code(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = _WHITESPACE.sub(" ", raw).strip()
    if not value or value.casefold() in {"none", "null", "ninguno", "n/a"}:
        return None
    return value


def _parse_document(
    document_id: str,
    rows: Sequence[tuple[int, str, str, tuple[Candidate, ...]]],
    raw: str,
) -> tuple[RerankDocumentRecord, int, int, int]:
    """Validate one document's response against its candidate lists.

    Returns:
        ``(record, invalid_choices, missing_selections, null_selections)``.
    """
    candidates_by_index = {
        index: (mention, sentence, tuple(candidate.code for candidate in candidates))
        for index, mention, sentence, candidates in rows
    }
    invalid = 0
    missing = 0
    nulls = 0
    try:
        response = parse_rerank_response(raw)
    except RerankResponseError as error:
        records = tuple(
            RerankSelectionRecord(
                document_id=document_id,
                occurrence_index=index,
                mention=mention,
                sentence=sentence,
                candidate_codes=codes,
                selected_code=None,
                status="failed",
            )
            for index, (mention, sentence, codes) in candidates_by_index.items()
        )
        missing += len(rows)
        return (
            RerankDocumentRecord(
                document_id=document_id,
                selections=records,
                failed=True,
                error=str(error)[:240],
            ),
            invalid,
            missing,
            nulls,
        )
    received: dict[int, str | None] = {}
    extra = 0
    duplicates = 0
    for item in response.selections:
        if item.occurrence_index not in candidates_by_index:
            extra += 1
            continue
        if item.occurrence_index in received:
            duplicates += 1
            continue
        received[item.occurrence_index] = _normalise_code(item.code)
    invalid += extra + duplicates
    records_list: list[RerankSelectionRecord] = []
    for index in sorted(candidates_by_index):
        mention, sentence, codes = candidates_by_index[index]
        if index not in received:
            selected = None
            status = "missing"
            missing += 1
        else:
            raw_code = received[index]
            if raw_code is None:
                selected = None
                status = "none"
                nulls += 1
            elif raw_code in codes:
                selected = raw_code
                status = "selected"
            else:
                selected = None
                status = "invalid_choice"
                invalid += 1
        records_list.append(
            RerankSelectionRecord(
                document_id=document_id,
                occurrence_index=index,
                mention=mention,
                sentence=sentence,
                candidate_codes=codes,
                selected_code=selected,
                status=status,
            )
        )
    return (
        RerankDocumentRecord(
            document_id=document_id,
            selections=tuple(records_list),
            failed=False,
            error=None,
        ),
        invalid,
        missing,
        nulls,
    )


def _prepare_requests(
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    hybrid: HybridIndex,
    *,
    pool_per_query: int,
    max_candidates: int,
) -> list[tuple[CodiEspCase, list[tuple[int, str, str, tuple[Candidate, ...]]]]]:
    """Build candidate pools for every document, batch-embedding queries first."""
    queries: list[str] = []
    for case in cases:
        for _, mention, context, _ in _present_mentions(
            case, extractions.get(case.article_id)
        ):
            queries.append(mention)
            queries.append(context_retrieval_query(mention, context))
    if queries and hasattr(hybrid, "dense"):
        hybrid.dense.prepare_queries(list(dict.fromkeys(queries)))
    requests = []
    for case in cases:
        rows = []
        for index, mention, context, _ in _present_mentions(
            case, extractions.get(case.article_id)
        ):
            candidates = tuple(
                hybrid.retrieve_contextual(
                    mention,
                    context,
                    per_query_k=pool_per_query,
                    max_candidates=max_candidates,
                )
            )
            rows.append((index, mention, context, candidates))
        requests.append((case, rows))
    return requests


def _messages_for(
    rows: Sequence[tuple[int, str, str, tuple[Candidate, ...]]],
) -> list[dict[str, str]]:
    entries = [
        {
            "occurrence_index": index,
            "mention": mention,
            "sentence": sentence,
            "candidates": [
                {"code": candidate.code, "description": candidate.description}
                for candidate in candidates
            ],
        }
        for index, mention, sentence, candidates in rows
    ]
    return build_rerank_messages(entries)


def _run_one_request(
    client: CachedClient,
    case_id: str,
    rows: Sequence[tuple[int, str, str, tuple[Candidate, ...]]],
) -> tuple[RerankDocumentRecord, CallLedger, int, int, bool]:
    """Run one document call on a worker-local client and ledger."""
    clone = client.with_ledger(CallLedger(eur_per_usd=client.ledger.eur_per_usd))
    messages = _messages_for(rows)
    schema = llm_rerank_json_schema()
    try:
        raw = clone.complete(
            messages=messages,
            response_schema=schema,
            schema_name=LLM_RERANK_SCHEMA_NAME,
        )
    except ExtractionError as error:
        records = tuple(
            RerankSelectionRecord(
                document_id=case_id,
                occurrence_index=index,
                mention=mention,
                sentence=sentence,
                candidate_codes=tuple(candidate.code for candidate in candidates),
                selected_code=None,
                status="failed",
            )
            for index, mention, sentence, candidates in rows
        )
        return (
            RerankDocumentRecord(
                document_id=case_id,
                selections=records,
                failed=True,
                error=str(error)[:240],
            ),
            clone.ledger,
            clone.hits,
            clone.misses,
            True,
        )
    record, _, _, _ = _parse_document(case_id, rows, raw)
    return (
        record,
        clone.ledger,
        clone.hits,
        clone.misses,
        False,
    )


def _artifact_json(artifact: LLMRerankArtifact) -> str:
    return (
        json.dumps(
            artifact.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_llm_rerank(
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    hybrid: HybridIndex,
    client: CachedClient,
    *,
    run_id: str,
    split: str,
    pool_per_query: int = DEFAULT_POOL_PER_QUERY,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    workers: int = DEFAULT_LLM_RERANK_WORKERS,
    replay_only: bool = False,
    run_dir: Path | None = None,
    force: bool = False,
) -> LLMRerankResult:
    """Run one batched rerank call per CodiEsp document with replay support.

    Args:
        cases: CodiEsp cases in deterministic order.
        extractions: Diagnosis extractions loaded from the FR-14 run.
        hybrid: Hybrid retriever building mention + context candidate pools.
        client: Cached LiteLLM client (or replay-only wrapper) whose ledger
            records every provider or cache-hit call.
        run_id: Run identifier written to the artifact and manifest.
        split: CodiEsp split name.
        pool_per_query: Top-k from the mention and context rankings each.
        max_candidates: Cap on the deduplicated union pool sent to the LLM.
        workers: Concurrent document calls.
        replay_only: Refuse live calls; fail loudly on a cache miss.
        run_dir: Optional artifact directory.
        force: Allow overwriting a non-empty run directory.

    Returns:
        Deterministic artifact plus measured cost ledger.

    Raises:
        ValueError: If a numeric setting is invalid.
        LLMRerankError: If a replay-only run hits a cache miss or fails to
            persist its artifact.
    """
    if workers < 1:
        raise ValueError(f"workers must be positive, got {workers}")
    if pool_per_query < 1 or max_candidates < 1:
        raise ValueError("pool sizes must be positive")
    if (
        run_dir is not None
        and not force
        and run_dir.exists()
        and any(run_dir.iterdir())
    ):
        raise LLMRerankError(
            f"{run_dir} is not empty; pass --force or choose another --llm-run-dir"
        )

    requests = _prepare_requests(
        cases,
        extractions,
        hybrid,
        pool_per_query=pool_per_query,
        max_candidates=max_candidates,
    )
    records: list[RerankDocumentRecord] = []
    local_ledgers: list[CallLedger] = []
    hits = 0
    misses = 0
    transport_failures = 0
    if workers == 1:
        outcomes = []
        for case, rows in requests:
            outcome = _run_one_request(client, case.article_id, rows)
            outcomes.append(outcome)
            if outcome[4]:
                transport_failures += 1
            hits += outcome[2]
            misses += outcome[3]
    else:
        outcomes = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_run_one_request, client, case.article_id, rows)
                for case, rows in requests
            ]
            for future in futures:
                outcome = future.result()
                outcomes.append(outcome)
                if outcome[4]:
                    transport_failures += 1
                hits += outcome[2]
                misses += outcome[3]
    for record, ledger, _, _, _ in outcomes:
        records.append(record)
        local_ledgers.extend(ledger.calls)

    calls = len(local_ledgers)
    if replay_only and transport_failures:
        raise LLMRerankError(
            f"replay-only miss in {transport_failures}/{len(requests)} documents; "
            "populate the rerank cache first or run without --replay-only"
        )
    invalid = 0
    missing = 0
    nulls = 0
    selected = 0
    failed_documents = 0
    for record in records:
        if record.failed:
            failed_documents += 1
        for selection in record.selections:
            if selection.status == "selected":
                selected += 1
            elif selection.status == "none":
                nulls += 1
            elif selection.status == "invalid_choice":
                invalid += 1
            elif selection.status in {"missing", "failed"}:
                missing += 1
    artifact = LLMRerankArtifact(
        run_id=run_id,
        split=split,
        model=client.model,
        prompt_version=LLM_RERANK_PROMPT_VERSION,
        schema_name=LLM_RERANK_SCHEMA_NAME,
        prompt_sha256=llm_rerank_prompt_hash(),
        pool_per_query=pool_per_query,
        max_candidates=max_candidates,
        documents=tuple(records),
        calls=calls,
        mentions=sum(len(record.selections) for record in records),
        selected_mentions=selected,
        null_selections=nulls,
        invalid_choices=invalid,
        missing_selections=missing,
        failed_documents=failed_documents,
    )
    run_ledger = CallLedger(eur_per_usd=client.ledger.eur_per_usd, calls=local_ledgers)
    costs_payload = run_ledger.as_payload()
    result = LLMRerankResult(
        artifact=artifact,
        costs_payload=costs_payload,
        hits=hits,
        misses=misses,
        transport_failures=transport_failures,
        calls=calls,
    )
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / RERANK_FILE).write_text(_artifact_json(artifact), encoding="utf-8")
        manifest = LLMRerankManifest(
            run_id=run_id,
            split=split,
            model=artifact.model,
            prompt_version=artifact.prompt_version,
            schema_name=artifact.schema_name,
            prompt_sha256=artifact.prompt_sha256,
            pool_per_query=pool_per_query,
            max_candidates=max_candidates,
            workers=workers,
        )
        _write_json(run_dir / MANIFEST_FILE, manifest.model_dump(mode="json"))
        _write_json(run_dir / COSTS_FILE, costs_payload)
    logger.info(
        "LLM rerank %s: %d docs, %d calls (%d live/%d cache hits), "
        "selected %d/%d mentions (%d null, %d invalid, %d missing, %d failed docs)",
        run_id,
        len(records),
        calls,
        int(costs_payload.get("totals", {}).get("live_calls", 0)),
        hits,
        selected,
        artifact.mentions,
        nulls,
        invalid,
        missing,
        failed_documents,
    )
    return result


def make_cached_client(
    inner: CompletionClient,
    cache_dir: Path,
) -> CachedClient:
    """Wrap a completion client with the FR-14 replay cache."""
    return CachedClient(inner, ReplayCache(cache_dir))


def cache_dir_default() -> Path:
    """Return the configured replay cache directory (``$CDI_CACHE_DIR``)."""
    raw = os.environ.get("CDI_CACHE_DIR", "").strip()
    return Path(raw) if raw else Path("data/cache/llm")


__all__ = [
    "COSTS_FILE",
    "DEFAULT_LLM_RERANK_MAX_TOKENS",
    "DEFAULT_LLM_RERANK_MODEL",
    "DEFAULT_LLM_RERANK_WORKERS",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_POOL_PER_QUERY",
    "LLM_RERANK_PROMPT_VERSION",
    "LLM_RERANK_SCHEMA_NAME",
    "LLM_RERANK_SYSTEM_PROMPT",
    "MANIFEST_FILE",
    "RERANK_FILE",
    "LLMRerankArtifact",
    "LLMRerankError",
    "LLMRerankManifest",
    "LLMRerankResponsePayload",
    "LLMRerankResult",
    "LLMRerankSelectionPayload",
    "RerankDocumentRecord",
    "RerankResponseError",
    "RerankSelectionRecord",
    "build_rerank_messages",
    "cache_dir_default",
    "default_llm_rerank_run_id",
    "llm_rerank_json_schema",
    "llm_rerank_prompt_hash",
    "make_cached_client",
    "parse_rerank_response",
    "run_llm_rerank",
]
