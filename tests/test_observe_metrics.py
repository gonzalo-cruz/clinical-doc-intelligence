"""Tests for the Prometheus telemetry layer (FO-07).

The units are pure: each test feeds a known event and reads the text exposition
back. That is the contract Prometheus scrapes, so the assertions are on the
rendered series rather than on private collector objects.
"""

from __future__ import annotations

from cdi.observe.cost import CallUsage
from cdi.observe.metrics import DECLARED_METRICS, LATENCY_BUCKETS, Metrics


def _render(metrics: Metrics) -> str:
    """Return the text exposition of one metrics instance."""
    return metrics.render().decode("utf-8")


def test_every_declared_family_is_exposed() -> None:
    """An untouched registry still declares each family the dashboards query."""
    metrics = Metrics()

    text = _render(metrics)

    for name in DECLARED_METRICS:
        assert f"# HELP {name} " in text or f"# TYPE {name} " in text


def test_extraction_meters_tokens_and_converts_cost_to_eur() -> None:
    """The ledger's USD cost becomes EUR at the ledger's rate."""
    metrics = Metrics()
    calls = [
        CallUsage(
            model="deepseek/deepseek-flash",
            milliseconds=100.0,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            cost_usd=0.01,
        ),
        CallUsage(
            model="deepseek/deepseek-flash",
            milliseconds=0.0,
            cache_hit=True,
        ),
    ]

    metrics.observe_extraction(
        language="es",
        succeeded=True,
        attempts=2,
        calls=calls,
        eur_per_usd=0.5,
    )

    text = _render(metrics)
    assert 'cdi_documents_total{language="es",outcome="extracted"} 1.0' in text
    assert 'cdi_schema_valid_total{valid="true"} 1.0' in text
    assert "cdi_extraction_attempts_total 2.0" in text
    assert "cdi_extraction_retries_total 1.0" in text
    assert (
        'cdi_llm_calls_total{cached="false",model="deepseek/deepseek-flash"} 1.0'
        in text
    )
    assert (
        'cdi_llm_calls_total{cached="true",model="deepseek/deepseek-flash"} 1.0' in text
    )
    assert (
        'cdi_llm_tokens_total{direction="prompt",model="deepseek/deepseek-flash"} 100.0'
        in text
    )
    assert (
        'cdi_llm_tokens_total{direction="completion",model="deepseek/deepseek-flash"}'
        " 20.0" in text
    )
    assert 'cdi_llm_cost_eur_total{model="deepseek/deepseek-flash"} 0.005' in text


def test_a_replay_extraction_costs_nothing() -> None:
    """A cache hit is a call with no tokens and no spend, not a free live call."""
    metrics = Metrics()

    metrics.observe_extraction(
        language="en",
        succeeded=True,
        attempts=1,
        calls=[CallUsage(model="m", milliseconds=0.0, cache_hit=True)],
        eur_per_usd=0.92,
    )

    text = _render(metrics)
    assert 'cdi_llm_calls_total{cached="true",model="m"} 1.0' in text
    assert 'cdi_llm_cost_eur_total{model="m"}' not in text
    assert "cdi_llm_tokens_total{" not in text


def test_latency_histogram_buckets_are_cumulative_and_monotonic() -> None:
    """histogram_quantile needs non-decreasing buckets ending at the count."""
    metrics = Metrics()

    for duration in (0.003, 0.02, 0.07, 0.3, 5.0):
        metrics.observe_request("POST", "/v1/extract", 200, duration)

    text = _render(metrics)
    buckets = {
        line.split('le="')[1].split('"')[0]: float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith("cdi_http_request_duration_seconds_bucket")
    }
    ordered = [buckets[str(bound)] for bound in LATENCY_BUCKETS]
    ordered.append(buckets["+Inf"])

    assert ordered == sorted(ordered)
    assert ordered[-1] == 5.0
    assert "cdi_http_request_duration_seconds_count" in text
    assert "cdi_http_request_duration_seconds_sum" in text


def test_queue_counts_fields_and_escalations_per_stratum() -> None:
    """The escalation rate is a ratio of two cumulative counters."""
    metrics = Metrics()

    metrics.observe_queue(
        [("high/critical", True), ("high/critical", False), ("low/non_critical", True)]
    )
    metrics.observe_queue([("low/non_critical", False)])

    text = _render(metrics)
    assert 'cdi_review_fields_total{stratum="high/critical"} 2.0' in text
    assert 'cdi_review_escalated_fields_total{stratum="high/critical"} 1.0' in text
    assert 'cdi_review_fields_total{stratum="low/non_critical"} 2.0' in text
    assert 'cdi_review_escalated_fields_total{stratum="low/non_critical"} 1.0' in text


def test_review_updates_verdicts_coverage_and_alpha() -> None:
    """One completed review publishes its verdict mix, coverage and new budget."""
    metrics = Metrics()

    metrics.observe_review(
        actions={"accept": 3, "edit": 1, "reject": 0},
        coverage=[("high/critical", True), ("high/critical", False)],
        updated=True,
        alpha=0.09,
        target=0.1,
        pending=2,
    )

    text = _render(metrics)
    assert 'cdi_review_verdicts_total{action="accept"} 3.0' in text
    assert 'cdi_review_verdicts_total{action="edit"} 1.0' in text
    assert 'cdi_review_verdicts_total{action="reject"}' not in text
    assert 'cdi_coverage_fields_total{stratum="high/critical"} 2.0' in text
    assert 'cdi_coverage_fields_covered_total{stratum="high/critical"} 1.0' in text
    assert 'cdi_aci_updates_total{updated="true"} 1.0' in text
    assert "cdi_aci_alpha_t 0.09" in text
    assert "cdi_aci_target_alpha 0.1" in text
    assert "cdi_review_pending 2.0" in text


def test_policy_info_replaces_the_previous_bundle_series() -> None:
    """A promotion updates the identity gauge instead of stacking versions."""
    metrics = Metrics()

    metrics.set_policy(bundle_version="1", model="m", alpha=0.1, target=0.1)
    metrics.set_policy(bundle_version="2", model="m", alpha=0.08, target=0.1)

    text = _render(metrics)
    assert 'cdi_policy_info{bundle_version="1",model="m"}' not in text
    assert 'cdi_policy_info{bundle_version="2",model="m"} 1.0' in text
    assert "cdi_aci_alpha_t 0.08" in text
