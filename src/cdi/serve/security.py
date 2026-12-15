"""API-key auth, per-client rate limiting and the daily spend breaker (V2-06).

The serving API spends provider money only in ``CDI_DEMO_MODE=live``, so those
routes need three guards before the demo can face a public network:

- **API keys** protect ``/v1/extract`` and ``/v1/review``. A missing key is
  ``401`` with ``WWW-Authenticate: ApiKey``; a wrong key is ``403``. Keys are
  compared with :func:`hmac.compare_digest`, never logged and never echoed in an
  error body. Multiple keys are comma-separated so each client has its own
  rate-limit bucket.
- **Rate limiting** is a sliding window per client identity (a short hash of the
  API key, or the peer address when auth is off in replay mode). Over the limit
  is ``429`` with ``Retry-After``.
- **The daily spend circuit breaker** reads the FE-08 :class:`CallLedger` for
  known live EUR spend since the UTC day started. Once spend reaches the cap,
  a live extraction is ``503`` with a pointer to replay mode; a call attempted
  inside a retry loop is stopped before the next provider call. Replay mode is
  unaffected because cache hits are free.

The breaker persists only its daily EUR aggregate (``spend_state.json`` under
``CDI_STATE_DIR``), not provider details or secrets. The FE-08 ledger owns the
per-call accounting; this module never re-prices a call.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from cdi.extract.llm import CompletionClient
from cdi.observe.cost import CallLedger

logger = logging.getLogger("cdi.serve.security")

API_KEY_HEADER = "X-API-Key"
SPEND_STATE_FILE = "spend_state.json"
SPEND_STATE_FORMAT = 1


class SpendCapError(RuntimeError):
    """The hard daily EUR spend cap has been reached."""

    def __init__(self, spent_eur: float, cap_eur: float) -> None:
        """Store the observed spend and cap for the 503 response."""
        self.spent_eur = spent_eur
        self.cap_eur = cap_eur
        super().__init__(
            f"daily spend cap of EUR {cap_eur:.4f} reached "
            f"(spent EUR {spent_eur:.4f}); switch to CDI_DEMO_MODE=replay "
            "or wait for the next UTC day"
        )


@dataclass(frozen=True, slots=True)
class RateDecision:
    """One rate-limit decision and how long to wait when denied."""

    allowed: bool
    retry_after: float = 0.0


def protected_path(path: str) -> bool:
    """Return whether a request path requires API-key authentication."""
    normalized = path.rstrip("/") or "/"
    return (
        normalized == "/v1/extract"
        or path.startswith("/v1/extract/")
        or normalized == "/v1/review"
        or path.startswith("/v1/review/")
    )


def extract_api_key(headers: Mapping[str, str]) -> str | None:
    """Return the supplied API key from ``X-API-Key`` or a Bearer header."""
    supplied = headers.get(API_KEY_HEADER, "").strip()
    if supplied:
        return supplied
    authorization = headers.get("Authorization", "").strip()
    if not authorization:
        return None
    scheme, _, credential = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return None
    credential = credential.strip()
    return credential or None


def key_is_valid(keys: Sequence[str], supplied: str | None) -> bool:
    """Compare a supplied key against every configured key in constant time."""
    if not supplied:
        return False
    valid = False
    for key in keys:
        if hmac.compare_digest(supplied, key):
            valid = True
    return valid


def client_identity(api_key: str | None, host: str) -> str:
    """Return a stable, non-secret rate-limit bucket for one client."""
    if api_key:
        digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
        return f"key:{digest}"
    return f"ip:{host}"


class RateLimiter:
    """Sliding-window request limiter keyed by client identity."""

    def __init__(
        self,
        *,
        requests: int,
        window_seconds: float,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        """Create a limiter allowing ``requests`` calls per window."""
        if requests < 1:
            raise ValueError(f"requests must be a positive integer, got {requests}")
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError(
                f"window_seconds must be a positive finite number, got {window_seconds}"
            )
        self.requests = requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_id: str) -> RateDecision:
        """Record one request or report how long the client must wait."""
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            events = self._events.setdefault(client_id, deque())
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.requests:
                retry_after = max(events[0] + self.window_seconds - now, 0.0)
                return RateDecision(allowed=False, retry_after=retry_after)
            events.append(now)
            return RateDecision(allowed=True)


class SpendCircuitBreaker:
    """Persisted daily EUR cap backed by the FE-08 call ledger."""

    def __init__(
        self,
        *,
        cap_eur: float,
        state_path: Path | None = None,
    ) -> None:
        """Create a breaker for one UTC day at ``cap_eur``."""
        if not math.isfinite(cap_eur) or cap_eur < 0.0:
            raise ValueError(
                f"cap_eur must be a non-negative finite number, got {cap_eur}"
            )
        self.cap_eur = float(cap_eur)
        self.state_path = state_path
        self._lock = threading.Lock()
        self._loaded = False
        self._day: date | None = None
        self._spent_eur = 0.0
        self._observed_ledger_eur = 0.0

    def spent_eur(
        self,
        ledger: CallLedger,
        *,
        now: datetime | None = None,
    ) -> float:
        """Update and return the EUR spent today from the FE-08 ledger."""
        when = now if now is not None else datetime.now(UTC)
        with self._lock:
            return self._spent_locked(ledger, when)

    def check(
        self,
        ledger: CallLedger,
        *,
        now: datetime | None = None,
    ) -> float:
        """Raise :class:`SpendCapError` when today's spend has hit the cap."""
        spent = self.spent_eur(ledger, now=now)
        if self.cap_eur <= 0.0 or spent >= self.cap_eur:
            raise SpendCapError(spent, self.cap_eur)
        return spent

    def remaining_eur(
        self,
        ledger: CallLedger,
        *,
        now: datetime | None = None,
    ) -> float:
        """Return the non-negative budget left for today."""
        spent = self.spent_eur(ledger, now=now)
        return max(self.cap_eur - spent, 0.0)

    def _spent_locked(self, ledger: CallLedger, when: datetime) -> float:
        """Advance the daily aggregate under the breaker lock."""
        today = when.date()
        ledger_total = ledger.live_spend_eur()
        if not self._loaded:
            self._loaded = True
            persisted = self._load_state()
            if persisted is not None and persisted[0] == today:
                self._day = today
                self._spent_eur = persisted[1]
                self._observed_ledger_eur = ledger_total
            else:
                self._day = today
                self._spent_eur = max(ledger_total, 0.0)
                self._observed_ledger_eur = ledger_total
                self._persist_locked()
            return self._spent_eur
        if self._day != today:
            # The ledger has no per-call timestamps, so totals observed before
            # the first check of a new day are treated as yesterday's baseline.
            self._day = today
            self._spent_eur = 0.0
            self._observed_ledger_eur = ledger_total
            self._persist_locked()
            return self._spent_eur
        delta = ledger_total - self._observed_ledger_eur
        if delta < 0.0:
            # A client ledger was replaced in memory; keep what was already
            # spent today instead of subtracting it.
            self._observed_ledger_eur = ledger_total
        elif delta > 0.0:
            self._spent_eur += delta
            self._observed_ledger_eur = ledger_total
            self._persist_locked()
        return self._spent_eur

    def _load_state(self) -> tuple[date, float] | None:
        """Read the persisted day/spend pair, or ``None`` when unusable."""
        path = self.state_path
        if path is None or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("format") != SPEND_STATE_FORMAT:
                logger.warning("ignoring spend state at %s: unknown format", path)
                return None
            day = date.fromisoformat(payload["date"])
            spent = float(payload["spent_eur"])
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("ignoring unreadable spend state at %s: %s", path, exc)
            return None
        if not math.isfinite(spent) or spent < 0.0:
            logger.warning("ignoring invalid spend state at %s", path)
            return None
        return day, spent

    def _persist_locked(self) -> None:
        """Write the daily aggregate atomically, logging rather than failing."""
        path = self.state_path
        if path is None or self._day is None:
            return
        payload = {
            "format": SPEND_STATE_FORMAT,
            "date": self._day.isoformat(),
            "spent_eur": self._spent_eur,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(path)
        except OSError as exc:
            logger.warning("could not persist spend state to %s: %s", path, exc)


class SpendGuardedClient:
    """Completion client proxy that refuses calls after the spend cap trips."""

    def __init__(
        self,
        inner: CompletionClient,
        breaker: SpendCircuitBreaker,
    ) -> None:
        """Wrap a completion client with the shared daily breaker."""
        self.inner = inner
        self.breaker = breaker

    @property
    def model(self) -> str:
        """Return the wrapped client's model id."""
        return self.inner.model

    @property
    def ledger(self) -> CallLedger:
        """Return the wrapped client's FE-08 ledger."""
        return self.inner.ledger

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Check the daily cap before delegating one provider call."""
        self.breaker.check(self.inner.ledger)
        return self.inner.complete(
            messages=messages,
            response_schema=response_schema,
            schema_name=schema_name,
        )


__all__ = [
    "API_KEY_HEADER",
    "SPEND_STATE_FILE",
    "SPEND_STATE_FORMAT",
    "RateDecision",
    "RateLimiter",
    "SpendCapError",
    "SpendCircuitBreaker",
    "SpendGuardedClient",
    "client_identity",
    "extract_api_key",
    "key_is_valid",
    "protected_path",
]
