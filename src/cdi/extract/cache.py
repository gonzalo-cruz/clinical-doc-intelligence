"""Deterministic replay cache for completion calls (FE-09).

Every extraction call is identified by the request the provider sees: the model,
the prompt and the response schema. :func:`cache_key` hashes exactly that, so a
second run on the same split, model and prompt reads the recorded response
instead of paying for it again. The cached text is stored byte for byte, which
is what makes the replay identical rather than merely similar: parsing,
grounding and validation all run again over the same characters.

The cache wraps a :class:`~cdi.extract.llm.CompletionClient` instead of living
inside the adapter. That keeps the adapter a pure provider call and lets any
client — the LiteLLM adapter, a scripted test double — be replayed the same way.

A cache hit is still recorded on the ledger, with ``cache_hit=True`` and no
tokens, cost or provider latency. The row is not a provider call, but the run
layer counts attempts and refuses a ledger that lost one; marking the row is how
``costs.json`` and ``traces.json`` can prove a replay cost nothing without
losing the attempt (FE-08/FO-02).

Things that should invalidate an entry are all part of the key: the model, the
messages (so the prompt version and the note), the schema name and its body, the
sampling temperature and the cache format version. A different provider, a
changed prompt or a changed schema is a miss by construction; there is no TTL,
because an evaluation cache must not expire silently.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from cdi.extract.llm import CompletionClient
from cdi.observe.cost import CallLedger, CallUsage

CACHE_DIR_ENV = "CDI_CACHE_DIR"
DEFAULT_CACHE_DIR = Path("data/cache/llm")

# Bump when the on-disk entry shape changes; every old entry then misses instead
# of being parsed under a new contract.
CACHE_FORMAT_VERSION = 1


class CacheError(RuntimeError):
    """A cache entry exists but cannot be trusted or read back."""


def cache_dir_from_env() -> Path:
    """Return the cache directory from ``CDI_CACHE_DIR``, or the default.

    An empty value is treated as unset so a blank line in ``.env`` keeps the
    default rather than pointing the cache at the repository root.
    """
    raw = os.environ.get(CACHE_DIR_ENV, "").strip()
    return Path(raw) if raw else DEFAULT_CACHE_DIR


def _canonical_json(value: Any) -> str:
    """Return the one JSON spelling used for hashing and writing entries."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _sha256(value: Any) -> str:
    """Return the SHA-256 hex digest of a canonical JSON value."""
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CacheKey:
    """Identity of one completion request.

    Attributes:
        key: Digest of the whole request; the cache file name.
        prompt_sha256: Digest of the messages alone, kept for inspection.
        model: Model id the request was sent to.
        schema_name: Name of the structured-output schema.
    """

    key: str
    prompt_sha256: str
    model: str
    schema_name: str


def cache_key(
    *,
    model: str,
    messages: Sequence[Mapping[str, str]],
    response_schema: Mapping[str, Any],
    schema_name: str,
    temperature: float | None = None,
    reasoning: str | None = None,
) -> CacheKey:
    """Return the cache identity of one completion request.

    Two calls share a key only when every input that can change the provider's
    answer is equal. Timeouts and retry settings are deliberately excluded: they
    change how hard the call tries, not what was asked.

    Args:
        model: Provider model id.
        messages: The exact messages sent to the provider.
        response_schema: The JSON schema enforced on the response.
        schema_name: Provider-facing schema name.
        temperature: Sampling temperature, or ``None`` when the adapter has no
            such setting. It changes the distribution of answers, so it is part
            of the identity.
        reasoning: Reasoning effort, or ``None`` for the provider default. A
            model that thinks before answering can produce a different response
            at another effort, so a non-default setting is part of the identity.

    Returns:
        The request's key.
    """
    prompt_sha256 = _sha256([dict(message) for message in messages])
    request = {
        "cache_format": CACHE_FORMAT_VERSION,
        "model": model,
        "prompt_sha256": prompt_sha256,
        "schema_name": schema_name,
        "schema": dict(response_schema),
        "temperature": temperature,
    }
    # Only a non-default setting enters the hash, so every entry recorded before
    # reasoning controls existed keeps its key and still replays.
    if reasoning is not None:
        request["reasoning"] = reasoning
    return CacheKey(
        key=_sha256(request),
        prompt_sha256=prompt_sha256,
        model=model,
        schema_name=schema_name,
    )


@dataclass(frozen=True, slots=True)
class ReplayCache:
    """The on-disk store of provider responses.

    One JSON file per request, sharded by the first two hex characters so a
    split's few hundred entries do not sit in one directory. Files are written
    to a temporary sibling and replaced, so an interrupted run cannot leave a
    half-written entry that a replay would parse.

    Attributes:
        directory: Root directory of the cache.
    """

    directory: Path = field(default_factory=cache_dir_from_env)

    def path_for(self, key: CacheKey) -> Path:
        """Return the entry path of a key."""
        return self.directory / key.key[:2] / f"{key.key}.json"

    def read(self, key: CacheKey) -> str | None:
        """Return the cached response text, or ``None`` on a miss.

        Raises:
            CacheError: If the entry exists but is unreadable, is from another
                cache format, or belongs to a different request. Falling back to
                a live call would hide a corrupted or hand-edited entry.
        """
        path = self.path_for(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CacheError(f"cache entry {path} is unreadable: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise CacheError(f"cache entry {path} is not a JSON object")
        if payload.get("cache_format") != CACHE_FORMAT_VERSION:
            raise CacheError(
                f"cache entry {path} has format {payload.get('cache_format')!r}, "
                f"expected {CACHE_FORMAT_VERSION}; delete it or use another cache dir"
            )
        if payload.get("key") != key.key:
            raise CacheError(
                f"cache entry {path} belongs to key {payload.get('key')!r}, "
                f"not {key.key!r}"
            )
        response = payload.get("response")
        if not isinstance(response, str):
            raise CacheError(f"cache entry {path} has no response text")
        return response

    def write(self, key: CacheKey, response: str) -> Path:
        """Store a response and return the entry path.

        The entry is deterministic: same key and response produce the same
        bytes, so a committed cache or two runs' caches can be diffed.

        Raises:
            OSError: If the entry cannot be written. A cache that cannot record
                a paid response makes the run irreproducible, so the failure is
                not swallowed.
        """
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cache_format": CACHE_FORMAT_VERSION,
            "key": key.key,
            "model": key.model,
            "prompt_sha256": key.prompt_sha256,
            "schema_name": key.schema_name,
            "response": response,
        }
        text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
        return path


@dataclass(slots=True)
class CachedClient:
    """A completion client that replays recorded responses and records misses.

    The ledger property delegates to the wrapped client, because that adapter is
    still the object that measures a live provider call. A hit appends its own
    zero-cost row marked ``cache_hit=True``, so the attempt count stays complete
    and the run's live spend stays zero.

    Attributes:
        inner: The client that makes live calls.
        cache: The store read before and written after a live call.
        hits: Number of responses served from the cache.
        misses: Number of live provider calls made.
    """

    inner: CompletionClient
    cache: ReplayCache
    hits: int = 0
    misses: int = 0

    @property
    def model(self) -> str:
        """Return the wrapped client's model id."""
        return self.inner.model

    @property
    def ledger(self) -> CallLedger:
        """Return the wrapped client's per-call ledger."""
        return self.inner.ledger

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Return the cached response, or call the provider and cache it.

        Args:
            messages: The exact messages for this call.
            response_schema: The JSON schema enforced on the response.
            schema_name: Provider-facing schema name.

        Returns:
            The response text, byte for byte as the provider produced it.

        Raises:
            CacheError: If a matching entry is corrupt.
            ExtractionError: If the wrapped client's call fails.
        """
        key = cache_key(
            model=self.model,
            messages=messages,
            response_schema=response_schema,
            schema_name=schema_name,
            temperature=getattr(self.inner, "temperature", None),
            reasoning=getattr(self.inner, "reasoning", None),
        )
        cached = self.cache.read(key)
        if cached is not None:
            self.hits += 1
            self.ledger.record(
                CallUsage(model=self.model, milliseconds=0.0, cache_hit=True)
            )
            return cached
        response = self.inner.complete(
            messages=messages,
            response_schema=response_schema,
            schema_name=schema_name,
        )
        self.cache.write(key, response)
        self.misses += 1
        return response

    def with_ledger(self, ledger: CallLedger) -> CachedClient:
        """Return a worker copy sharing the cache with an isolated ledger."""
        clone = getattr(self.inner, "with_ledger", None)
        if not callable(clone):
            raise TypeError(
                f"{type(self.inner).__name__} does not support per-worker ledgers"
            )
        return CachedClient(inner=clone(ledger), cache=self.cache)


__all__ = [
    "CACHE_DIR_ENV",
    "CACHE_FORMAT_VERSION",
    "DEFAULT_CACHE_DIR",
    "CacheError",
    "CacheKey",
    "CachedClient",
    "ReplayCache",
    "cache_dir_from_env",
    "cache_key",
]
