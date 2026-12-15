"""Acceptance test for the FO-08 alert rules.

Two halves:

1. **The file.** ``ops/prometheus/alerts.yml`` must declare the four contract
   alerts, reference only families the service exposes, be loaded by the
   provisioned Prometheus, and stay inside the PromQL subset the test
   evaluator implements.
2. **The proof.** The same history shape is replayed twice through the real
   ``Metrics`` API: nominal traffic (the committed dev sample) and the same
   notes after an injected shift (lost section headings, mojibake, truncation,
   a failing queue and 5xx responses). The rules must stay inactive on the
   first and reach ``firing`` on the second — otherwise the alert file is
   decoration.

No Prometheus binary, container or provider call is involved: the evaluator in
``promql_lite`` reads the exposition the service renders.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from promql_lite import (
    PromQLError,
    Snapshot,
    alert_states,
    evaluate,
    load_rules,
    parse_exposition,
)

from cdi.conformal.quality import quality_signals
from cdi.extract import Language
from cdi.observe.drift import observable_features
from cdi.observe.metrics import DECLARED_METRICS, Metrics

ROOT = Path(__file__).resolve().parents[1]
ALERTS = ROOT / "ops" / "prometheus" / "alerts.yml"
PROMETHEUS = ROOT / "ops" / "prometheus" / "prometheus.yml"
COMPOSE = ROOT / "docker-compose.yml"
TRAFFIC = ROOT / "evals" / "monitoring" / "traffic.json"

EXPECTED_ALERTS = frozenset(
    {"CoverageBreach", "QualityProxyDrift", "ReviewVolumeSpike", "HighErrorOrLatency"}
)
# Fourteen one-minute scrapes: long enough for a 10-minute rate to have two
# points, and for the 5-minute quality alert to settle after the window fills.
MINUTES = 14
_METRIC = re.compile(r"\bcdi_[a-z0-9_]+\b")


def _rules():
    """Load the committed rules once per call, so a stale file is caught."""
    return load_rules(ALERTS)


def _base(name: str) -> str:
    """Return the family behind a histogram bucket/count/sum sample."""
    for suffix in ("_bucket", "_count", "_sum"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def test_the_rule_file_declares_the_four_contract_alerts() -> None:
    """Gate O names these four; a rename would quietly drop a page."""
    rules = _rules()

    assert {rule.name for rule in rules} == EXPECTED_ALERTS
    assert all(rule.for_seconds > 0 for rule in rules)
    assert all(rule.severity for rule in rules)
    assert all(rule.summary for rule in rules)


def test_every_rule_targets_a_declared_metric() -> None:
    """An alert on a renamed family never fires; the build must notice."""
    declared = set(DECLARED_METRICS)
    referenced: set[str] = set()
    for rule in _rules():
        names = _METRIC.findall(rule.expr)
        assert names, f"{rule.name} references no cdi metric"
        for name in names:
            base = _base(name)
            assert base in declared, f"{rule.name} references undeclared {name}"
            referenced.add(base)

    assert {
        "cdi_coverage_fields_total",
        "cdi_drift_ks",
        "cdi_review_pending",
        "cdi_http_requests_total",
    } <= referenced


def test_prometheus_loads_and_mounts_the_rule_file() -> None:
    """A correct file nothing reads is not an alert."""
    config = PROMETHEUS.read_text(encoding="utf-8")
    compose = COMPOSE.read_text(encoding="utf-8")

    assert "rule_files:" in config
    assert "/etc/prometheus/alerts.yml" in config
    assert "./ops/prometheus/alerts.yml:/etc/prometheus/alerts.yml:ro" in compose


def test_drift_alert_uses_ks_not_small_sample_psi() -> None:
    """PSI is exported for the dashboard; at 50 notes it is too noisy to page."""
    drift = next(rule for rule in _rules() if rule.name == "QualityProxyDrift")

    assert "cdi_drift_ks" in drift.expr
    assert "cdi_drift_psi" not in drift.expr


def test_rate_of_a_linear_counter_is_its_slope() -> None:
    """``rate`` divides the delta by the elapsed time inside the range."""
    history = [
        Snapshot(0.0, {("cdi_x_total", ()): 0.0}),
        Snapshot(60.0, {("cdi_x_total", ()): 60.0}),
    ]

    assert evaluate("rate(cdi_x_total[5m])", history) == {(): pytest.approx(1.0)}


def test_sum_by_groups_and_division_matches_label_sets() -> None:
    """The coverage ratio is two aggregations divided per stratum."""
    labels = (("stratum", "low"),)
    history = [
        Snapshot(
            0.0,
            {
                ("cdi_fields_total", labels): 10.0,
                ("cdi_covered_total", labels): 2.0,
            },
        ),
        Snapshot(
            60.0,
            {
                ("cdi_fields_total", labels): 30.0,
                ("cdi_covered_total", labels): 12.0,
            },
        ),
    ]

    result = evaluate(
        "sum by (stratum) (rate(cdi_covered_total[5m]))"
        " / sum by (stratum) (rate(cdi_fields_total[5m]))",
        history,
    )

    assert list(result) == [labels]
    assert result[labels] == pytest.approx(0.5)


def test_histogram_quantile_interpolates_inside_a_bucket() -> None:
    """A p90 on two 50/50 buckets lands on the linear interpolation."""
    samples = {
        ("cdi_latency_bucket", (("le", "1.0"),)): 50.0,
        ("cdi_latency_bucket", (("le", "2.0"),)): 100.0,
        ("cdi_latency_bucket", (("le", "+Inf"),)): 100.0,
    }
    history = [Snapshot(0.0, samples)]

    result = evaluate("histogram_quantile(0.9, cdi_latency_bucket)", history)

    assert result[()] == pytest.approx(1.8)


def test_comparison_or_and_unsupported_syntax() -> None:
    """Comparisons filter, ``or`` unions, and unknown constructs are rejected."""
    history = [Snapshot(0.0, {("cdi_pending", ()): 30.0})]

    assert evaluate("cdi_pending > 25", history) == {(): 30.0}
    assert evaluate("cdi_pending > 100", history) == {}
    assert evaluate("cdi_pending > 100 or cdi_pending > 25", history) == {(): 30.0}
    with pytest.raises(PromQLError):
        evaluate("topk(3, cdi_pending)", history)


def test_alert_stays_pending_until_the_for_window_elapses() -> None:
    """A single shifted scrape is a candidate, not a page."""
    rule = next(rule for rule in _rules() if rule.name == "QualityProxyDrift")
    labels = (("feature", "quality_score"),)
    history = [
        Snapshot(float(minute * 60), {("cdi_drift_ks", labels): 0.5})
        for minute in range(3)
    ]

    assert alert_states([rule], history)[rule.name] == "pending"


def _traffic() -> list[dict[str, str]]:
    """Return the committed nominal notes."""
    payload = json.loads(TRAFFIC.read_text(encoding="utf-8"))
    assert payload["format"] == "cdi-drift-traffic-v1"
    return payload["documents"]


def _shift(text: str) -> str:
    """Apply the injected shift: lost headings, mojibake and truncation.

    The corruption is text-level, so the test exercises the quality proxy and
    the drift features rather than injecting numbers into gauges.
    """
    lines = [
        line
        for line in text.splitlines()
        if not (line.rstrip().endswith(":") and len(line.strip()) < 45)
    ]
    body = "\n".join(lines)
    body = body[: max(20, int(len(body) * 0.55))]
    body = body.translate(
        str.maketrans(
            {
                "á": "Ã¡",
                "é": "Ã©",
                "í": "Ã­",
                "ó": "Ã³",
                "ú": "Ãº",
                "ñ": "Ã±",
            }
        )
    )
    return body + "\u00c3\u00a2" * 20


def _history(*, shifted: bool) -> list[Snapshot]:
    """Replay the same timeline with nominal or shifted traffic.

    Args:
        shifted: Whether the notes and the operational signals carry a shift.

    Returns:
        One snapshot per simulated minute, rendered by the real ``Metrics``.
    """
    documents = _traffic()
    metrics = Metrics()
    history: list[Snapshot] = []
    for minute in range(MINUTES):
        batch = [
            documents[(minute * 5 + offset) % len(documents)] for offset in range(5)
        ]
        for document in batch:
            text = _shift(document["text"]) if shifted else document["text"]
            language = Language(document["language"])
            signals = quality_signals(text, language)
            metrics.observe_inference(
                observable_features(
                    text=text,
                    language=document["language"],
                    quality_score=signals.score,
                    ocr_noise=signals.ocr_noise,
                    character_noise=signals.character_noise,
                    perplexity=signals.perplexity,
                    quality_threshold=0.8881042171739846,
                )
            )
            metrics.observe_extraction(
                language=document["language"],
                succeeded=True,
                attempts=1,
                calls=[],
                eur_per_usd=0.92,
            )
            escalated = 7 if shifted else 1
            metrics.observe_queue(
                (stratum, index < escalated)
                for stratum in ("high/critical", "low/non_critical")
                for index in range(10)
            )
            if shifted:
                metrics.observe_ticket("opened")
                for _ in range(8):
                    metrics.observe_request("POST", "/v1/extract", 200, 0.05)
                for _ in range(2):
                    metrics.observe_request("POST", "/v1/extract", 500, 3.0)
            else:
                metrics.observe_request("POST", "/v1/extract", 200, 0.05)
        covered = 5 if shifted else 9
        metrics.observe_review(
            actions={"accept": 10},
            coverage=[("high/critical", index < covered) for index in range(10)],
            updated=False,
            alpha=0.1,
            target=0.1,
            pending=30 if shifted else 2,
        )
        history.append(
            Snapshot(
                timestamp=float(minute * 60),
                samples=parse_exposition(metrics.render().decode("utf-8")),
            )
        )
    return history


def test_alerts_stay_quiet_on_nominal_traffic() -> None:
    """The dev sample and a healthy queue must not page anyone."""
    history = _history(shifted=False)

    states = alert_states(_rules(), history)

    assert states == dict.fromkeys(EXPECTED_ALERTS, "inactive")
    # Silence must not be the silence of missing data.
    names = {name for name, _ in history[-1].samples}
    assert "cdi_drift_ks" in names
    assert "cdi_coverage_fields_total" in names
    assert "cdi_http_request_duration_seconds_bucket" in names


def test_alerts_fire_under_injected_shift() -> None:
    """Degradation, a failing queue and provider errors must reach FIRING."""
    history = _history(shifted=True)

    states = alert_states(_rules(), history)

    assert states == dict.fromkeys(EXPECTED_ALERTS, "firing")


def test_the_injected_shift_is_a_drift_not_a_number_in_a_gauge() -> None:
    """The quality proxy itself moves, which is what the KS gauge sees."""
    nominal = _history(shifted=False)[-1].samples
    shifted = _history(shifted=True)[-1].samples

    quality = (("feature", "quality_score"),)
    assert shifted[("cdi_drift_ks", quality)] > 0.25
    assert nominal[("cdi_drift_ks", quality)] < 0.25


def test_a_language_mix_shift_trips_the_es_share_feature() -> None:
    """An English-only influx is a real drift signal, not an ignored label."""
    documents = [doc for doc in _traffic() if doc["language"] == "en"]
    metrics = Metrics()
    for index in range(30):
        document = documents[index % len(documents)]
        signals = quality_signals(document["text"], Language.EN)
        metrics.observe_inference(
            observable_features(
                text=document["text"],
                language="en",
                quality_score=signals.score,
                ocr_noise=signals.ocr_noise,
                character_noise=signals.character_noise,
                perplexity=signals.perplexity,
                quality_threshold=0.8881042171739846,
            )
        )

    history = [Snapshot(0.0, parse_exposition(metrics.render().decode("utf-8")))]

    result = evaluate(
        'cdi_drift_ks{feature="es_share"} > 0.25',
        history,
    )

    assert result == {(("feature", "es_share"),): pytest.approx(0.5)}
