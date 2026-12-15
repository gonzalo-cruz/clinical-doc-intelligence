"""Per-call token, euro and latency ledger (FE-08).

Every provider call produces exactly one :class:`CallUsage` row, recorded by the
adapter that made the call. That placement is deliberate: the ledger cannot be
skipped by a caller, retries are rows like any other call, and a call that fails
after the provider was reached is still a row with its latency and error. A
replay cache hit (FE-09) also appends a row, marked ``cache_hit=True`` and with
no tokens, cost or latency: the attempt happened, but the provider was not
called, so it must count toward the run's attempts and never toward its spend.
The run layer writes the ledger beside ``schema_validity.json`` and
``corrections.json`` as ``costs.json``.

Three rules keep the numbers honest:

- **No invented usage.** A provider response without a usage block, a pricing
  map without the model, and a transport failure all record ``null`` for the
  unknown field and are counted. A total that has no known value is ``null``,
  not ``0``; a partial sum is marked with ``tokens_complete`` /
  ``cost_complete: false``, so it cannot be read as a full run cost.
- **One accounting path.** LiteLLM is the only source of token counts and USD
  cost; the eval code does not re-price a call (D43).
- **Latency is the call, not the document.** ``milliseconds`` spans the
  provider request. Local parsing, grounding and validation live in
  ``corrections.json``'s ``elapsed_seconds``, which therefore sums to more.

Costs are stored in USD because that is what LiteLLM's model-cost map uses, and
reported in EUR with one pinned rate. The rate is read once per ledger from
``CDI_EUR_PER_USD`` (default :data:`DEFAULT_EUR_PER_USD`) and stamped into the
artifact, so a run can be reproduced with the conversion it actually used.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

CURRENCY = "EUR"
EUR_PER_USD_ENV = "CDI_EUR_PER_USD"

# Pinned planning rate, not a live quote: a run's euro figure must not change
# when it is re-read next week. Override it for a new batch; the artifact keeps
# the rate it used.
DEFAULT_EUR_PER_USD = 0.92


def read_eur_per_usd() -> float:
    """Return the configured USD→EUR rate.

    Raises:
        ValueError: If ``CDI_EUR_PER_USD`` is not a finite positive number.
    """
    raw = os.environ.get(EUR_PER_USD_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_EUR_PER_USD
    try:
        rate = float(raw)
    except ValueError as exc:
        raise ValueError(f"{EUR_PER_USD_ENV} must be a number, got {raw!r}") from exc
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{EUR_PER_USD_ENV} must be finite and positive, got {raw!r}")
    return rate


@dataclass(frozen=True, slots=True)
class CallUsage:
    """One provider call as measured by the adapter.

    Attributes:
        model: Model identifier sent to the provider.
        milliseconds: Wall-clock time of the provider request.
        prompt_tokens: Input tokens, or ``None`` when the response omitted them.
        completion_tokens: Output tokens, or ``None`` when omitted.
        total_tokens: Provider total, or prompt + completion when it omitted
            only the total.
        cost_usd: Cost from LiteLLM's map, or ``None`` when it cannot price the
            call (unknown model, no usage, transport failure).
        error: One-line failure text when the call raised; ``None`` on success.
        cache_hit: Whether a replay cache answered the call (FE-09). A hit is
            appended as a row so the attempt count stays complete, but it has no
            provider tokens, cost or latency and is excluded from the live
            completeness checks.
    """

    model: str
    milliseconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    error: str | None = None
    cache_hit: bool = False

    @property
    def failed(self) -> bool:
        """Return whether the provider call raised."""
        return self.error is not None

    def as_payload(self, eur_per_usd: float) -> dict[str, Any]:
        """Return one JSON row, with euros derived from the ledger's rate."""
        return {
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": _rounded(self.cost_usd, 6),
            "cost_eur": _rounded(_times(self.cost_usd, eur_per_usd), 6),
            "milliseconds": _rounded(self.milliseconds, 3),
            "error": self.error,
            "cache_hit": self.cache_hit,
        }


@dataclass(slots=True)
class CallLedger:
    """Every provider call of one run, plus the rate used to price it.

    Attributes:
        eur_per_usd: USD→EUR rate stamped into the artifact.
        calls: Recorded calls, in call order.
    """

    eur_per_usd: float = field(default_factory=read_eur_per_usd)
    calls: list[CallUsage] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Refuse a non-finite or non-positive rate before it prices anything."""
        if not math.isfinite(self.eur_per_usd) or self.eur_per_usd <= 0:
            raise ValueError(
                f"eur_per_usd must be finite and positive, got {self.eur_per_usd}"
            )

    def __len__(self) -> int:
        """Return the number of recorded calls."""
        return len(self.calls)

    def record(self, call: CallUsage) -> None:
        """Append one measured call."""
        self.calls.append(call)

    def live_spend_eur(self) -> float:
        """Return known EUR spent on live provider calls.

        Cache hits and calls with an unknown ``cost_usd`` contribute zero, the
        same known-only rule as :meth:`totals`: an unpriced call is not
        invented into a number. The serving spend breaker sums this value and
        persists its own daily baseline because a row has no timestamp.
        """
        usd = sum(
            call.cost_usd
            for call in self.calls
            if not call.cache_hit and call.cost_usd is not None
        )
        return float(usd * self.eur_per_usd)

    def snapshot(self, start: int = 0) -> CallLedger:
        """Return a ledger over the calls appended at or after ``start``.

        A client may outlive one run. The run artifact must cover only its own
        calls, so the run layer snapshots the index before extraction and
        writes that slice instead of the client's lifetime ledger.

        Raises:
            ValueError: If ``start`` is outside ``0..len(calls)``.
        """
        if start < 0 or start > len(self.calls):
            raise ValueError(
                f"start must be between 0 and {len(self.calls)}, got {start}"
            )
        return CallLedger(eur_per_usd=self.eur_per_usd, calls=self.calls[start:])

    def totals(self) -> dict[str, Any]:
        """Return the aggregate row written beside the per-call rows.

        Token and cost fields sum only the known values and are ``None`` when
        no call reports a value. ``tokens_complete`` and ``cost_complete`` say
        whether every call contributed, so a partial sum is never mistaken for
        a run total. Replay rows (cache hits) carry no provider usage: they are
        counted in ``calls`` and ``cache_hit_calls`` but excluded from the
        unpriced/complete checks, because a replay has nothing to price.
        """
        calls = self.calls
        live = [call for call in calls if not call.cache_hit]
        with_tokens = sum(1 for call in calls if call.total_tokens is not None)
        unpriced = sum(1 for call in live if call.cost_usd is None)
        priced_live = len(live) - unpriced
        known_usd = _sum_known_float(call.cost_usd for call in calls)
        return {
            "calls": len(calls),
            "live_calls": len(live),
            "cache_hit_calls": len(calls) - len(live),
            "failed_calls": sum(1 for call in calls if call.failed),
            "calls_with_tokens": with_tokens,
            "tokens_complete": with_tokens == len(calls),
            "prompt_tokens": _sum_known_or_none(call.prompt_tokens for call in calls),
            "completion_tokens": _sum_known_or_none(
                call.completion_tokens for call in calls
            ),
            "total_tokens": _sum_known_or_none(call.total_tokens for call in calls),
            "unpriced_calls": unpriced,
            "cost_complete": unpriced == 0,
            "cost_usd": _rounded(known_usd, 6) if priced_live else None,
            "cost_eur": (
                _rounded(_times(known_usd, self.eur_per_usd), 6)
                if priced_live
                else None
            ),
            "milliseconds": _rounded(sum(call.milliseconds for call in calls), 3),
        }

    def as_payload(self) -> dict[str, Any]:
        """Return the deterministic ``costs.json`` payload."""
        return {
            "currency": CURRENCY,
            "eur_per_usd": self.eur_per_usd,
            "totals": self.totals(),
            "calls": [call.as_payload(self.eur_per_usd) for call in self.calls],
        }


def _times(value: float | None, factor: float) -> float | None:
    """Multiply a known value, preserving ``None`` for an unknown one."""
    if value is None:
        return None
    return value * factor


def _rounded(value: float | None, places: int) -> float | None:
    """Round a known value, preserving ``None``."""
    if value is None:
        return None
    return float(round(value, places))


def _sum_known_or_none(values: Iterable[int | None]) -> int | None:
    """Sum the known integer values, or ``None`` when none is known."""
    known = [value for value in values if value is not None]
    return sum(known) if known else None


def _sum_known_float(values: Iterable[float | None]) -> float:
    """Sum the known float values of an iterable, ignoring ``None``."""
    return float(sum(value for value in values if value is not None))


__all__ = [
    "CURRENCY",
    "DEFAULT_EUR_PER_USD",
    "EUR_PER_USD_ENV",
    "CallLedger",
    "CallUsage",
    "read_eur_per_usd",
]
