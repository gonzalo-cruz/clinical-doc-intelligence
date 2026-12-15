"""Tests for the per-call cost ledger (FE-08).

Acceptance: every call records tokens, euros and milliseconds. These tests pin
the aggregate arithmetic, the USD→EUR conversion and the rule that an unknown
value stays ``None`` instead of becoming a zero.
"""

from __future__ import annotations

import pytest

from cdi.observe.cost import (
    DEFAULT_EUR_PER_USD,
    EUR_PER_USD_ENV,
    CallLedger,
    CallUsage,
    read_eur_per_usd,
)


def test_totals_sum_tokens_euros_and_milliseconds() -> None:
    """Two priced calls produce one reconciled total row."""
    ledger = CallLedger(eur_per_usd=0.5)
    ledger.record(
        CallUsage(
            model="gemini/gemini-2.5-flash",
            milliseconds=100.0,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.002,
        )
    )
    ledger.record(
        CallUsage(
            model="gemini/gemini-2.5-flash",
            milliseconds=50.5,
            prompt_tokens=4,
            completion_tokens=1,
            total_tokens=5,
            cost_usd=0.001,
        )
    )

    assert ledger.totals() == {
        "calls": 2,
        "live_calls": 2,
        "cache_hit_calls": 0,
        "failed_calls": 0,
        "calls_with_tokens": 2,
        "tokens_complete": True,
        "prompt_tokens": 14,
        "completion_tokens": 6,
        "total_tokens": 20,
        "unpriced_calls": 0,
        "cost_complete": True,
        "cost_usd": 0.003,
        "cost_eur": 0.0015,
        "milliseconds": 150.5,
    }


def test_an_empty_ledger_writes_unknown_totals() -> None:
    """A run with no calls still produces a valid artifact."""
    payload = CallLedger().as_payload()

    assert payload["calls"] == []
    assert payload["totals"]["calls"] == 0
    assert payload["totals"]["prompt_tokens"] is None
    assert payload["totals"]["total_tokens"] is None
    assert payload["totals"]["cost_eur"] is None
    assert payload["totals"]["milliseconds"] == 0.0


def test_a_replay_row_is_counted_but_never_priced_as_a_failure() -> None:
    """A cache hit keeps the attempt count and stays out of the live spend."""
    ledger = CallLedger(eur_per_usd=0.5)
    ledger.record(
        CallUsage(
            model="m",
            milliseconds=100.0,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.002,
        )
    )
    ledger.record(CallUsage(model="m", milliseconds=0.0, cache_hit=True))

    totals = ledger.totals()

    assert totals["calls"] == 2
    assert totals["live_calls"] == 1
    assert totals["cache_hit_calls"] == 1
    assert totals["unpriced_calls"] == 0
    assert totals["cost_complete"] is True
    assert totals["cost_usd"] == 0.002
    assert totals["cost_eur"] == 0.001
    assert totals["tokens_complete"] is False


def test_live_spend_eur_sums_known_priced_calls_only() -> None:
    """The serving breaker reads known live EUR and excludes hits/unknowns."""
    ledger = CallLedger(eur_per_usd=0.5)
    ledger.record(CallUsage(model="m", milliseconds=10.0, cost_usd=0.4))
    ledger.record(CallUsage(model="m", milliseconds=0.0, cache_hit=True))
    ledger.record(CallUsage(model="m", milliseconds=10.0, cost_usd=None))

    assert ledger.live_spend_eur() == pytest.approx(0.2)


def test_a_wholly_replayed_ledger_has_no_live_cost() -> None:
    """A replay run reports zero live calls and an unknown, not zero, cost."""
    ledger = CallLedger()
    ledger.record(CallUsage(model="m", milliseconds=0.0, cache_hit=True))

    totals = ledger.totals()

    assert totals["calls"] == 1
    assert totals["live_calls"] == 0
    assert totals["cache_hit_calls"] == 1
    assert totals["cost_usd"] is None
    assert totals["cost_eur"] is None
    assert totals["cost_complete"] is True


def test_a_wholly_unknown_call_does_not_become_zero() -> None:
    """A failed unpriced call has unknown usage and cost, not free usage."""
    ledger = CallLedger()
    ledger.record(
        CallUsage(
            model="m",
            milliseconds=20.0,
            error="RuntimeError: quota exhausted",
        )
    )

    totals = ledger.totals()

    assert totals["prompt_tokens"] is None
    assert totals["completion_tokens"] is None
    assert totals["total_tokens"] is None
    assert totals["cost_usd"] is None
    assert totals["cost_eur"] is None
    assert totals["tokens_complete"] is False
    assert totals["cost_complete"] is False
    assert totals["milliseconds"] == 20.0


def test_a_failed_or_unpriced_call_is_not_padded_with_zeros() -> None:
    """Unknown usage and unknown cost are counted, not summed as zero."""
    ledger = CallLedger(eur_per_usd=0.5)
    ledger.record(
        CallUsage(
            model="m",
            milliseconds=100.0,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cost_usd=0.002,
        )
    )
    ledger.record(
        CallUsage(
            model="m",
            milliseconds=20.0,
            error="RuntimeError: quota exhausted",
        )
    )

    totals = ledger.totals()

    assert totals["calls"] == 2
    assert totals["failed_calls"] == 1
    assert totals["calls_with_tokens"] == 1
    assert totals["tokens_complete"] is False
    assert totals["total_tokens"] == 15
    assert totals["unpriced_calls"] == 1
    assert totals["cost_complete"] is False
    assert totals["cost_usd"] == 0.002
    assert totals["cost_eur"] == 0.001
    assert totals["milliseconds"] == 120.0


def test_payload_stamps_the_rate_and_converts_every_row() -> None:
    """The artifact carries the conversion it used, per call and in totals."""
    ledger = CallLedger(eur_per_usd=0.5)
    ledger.record(
        CallUsage(
            model="m",
            milliseconds=12.3456,
            prompt_tokens=1,
            completion_tokens=2,
            total_tokens=3,
            cost_usd=0.01,
        )
    )
    ledger.record(CallUsage(model="m", milliseconds=1.0))

    payload = ledger.as_payload()

    assert payload["currency"] == "EUR"
    assert payload["eur_per_usd"] == 0.5
    assert payload["calls"][0] == {
        "model": "m",
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
        "cost_usd": 0.01,
        "cost_eur": 0.005,
        "milliseconds": 12.346,
        "error": None,
        "cache_hit": False,
    }
    assert payload["calls"][1]["cost_eur"] is None
    assert payload["totals"]["cost_eur"] == 0.005
    assert payload["totals"]["cost_complete"] is False
    assert payload["totals"]["unpriced_calls"] == 1


def test_the_rate_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An operator can re-price a new batch without touching code."""
    monkeypatch.setenv(EUR_PER_USD_ENV, "0.8")

    assert read_eur_per_usd() == 0.8
    assert CallLedger().eur_per_usd == 0.8


def test_the_default_rate_is_pinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no override the ledger uses the documented planning rate."""
    monkeypatch.delenv(EUR_PER_USD_ENV, raising=False)

    assert read_eur_per_usd() == DEFAULT_EUR_PER_USD


@pytest.mark.parametrize("raw", ["not-a-number", "0", "-0.5", "inf", "nan"])
def test_a_bad_rate_is_loud(
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
) -> None:
    """A broken conversion must not silently produce free calls."""
    monkeypatch.setenv(EUR_PER_USD_ENV, raw)

    with pytest.raises(ValueError, match=EUR_PER_USD_ENV):
        CallLedger()


@pytest.mark.parametrize("rate", [0.0, -0.5, float("inf"), float("nan")])
def test_an_explicit_bad_rate_is_refused(rate: float) -> None:
    """Constructing a ledger directly does not bypass the same check."""
    with pytest.raises(ValueError, match="finite and positive"):
        CallLedger(eur_per_usd=rate)


def test_snapshot_keeps_only_the_calls_of_one_run() -> None:
    """A reused client's earlier calls must not leak into a run artifact."""
    ledger = CallLedger(eur_per_usd=0.5)
    earlier = CallUsage(model="m", milliseconds=10.0, total_tokens=1, cost_usd=0.001)
    current = CallUsage(model="m", milliseconds=20.0, total_tokens=2, cost_usd=0.002)
    ledger.record(earlier)
    ledger.record(current)

    snapshot = ledger.snapshot(1)

    assert len(ledger) == 2
    assert len(snapshot) == 1
    assert snapshot.calls == [current]
    assert snapshot.totals()["total_tokens"] == 2
    assert snapshot.eur_per_usd == 0.5


@pytest.mark.parametrize("start", [-1, 3])
def test_snapshot_refuses_an_out_of_range_start(start: int) -> None:
    """A wrong slice would silently drop or invent calls."""
    ledger = CallLedger()
    ledger.record(CallUsage(model="m", milliseconds=1.0))
    ledger.record(CallUsage(model="m", milliseconds=1.0))

    with pytest.raises(ValueError, match="start must be between"):
        ledger.snapshot(start)
