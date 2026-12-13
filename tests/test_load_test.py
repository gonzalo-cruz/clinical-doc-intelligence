"""Tests for the FO-12 load baseline (FO-12).

The script is a measurement, so the tests pin the two things that would make a
quoted number wrong: the percentile arithmetic and the MLflow payload. One
request is also sent through an in-memory transport to check that a non-2xx
response is counted as an error rather than a success.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from load_test import (
    DEFAULT_FIXTURE,
    LoadSummary,
    Sample,
    _metric_payload,
    _param_payload,
    _post,
    load_fixture,
    log_to_mlflow,
    percentile,
)


def _summary(*, errors: int = 0) -> LoadSummary:
    """Build a four-request summary with known latencies and one wall second."""
    samples = [
        Sample(index=index, document_id=f"load-{index}", status=200, latency_ms=value)
        for index, value in enumerate((10.0, 20.0, 30.0, 40.0))
    ]
    if errors:
        samples[-1] = Sample(
            index=3,
            document_id="load-3",
            status=503,
            latency_ms=40.0,
            error="HTTP 503: no cache entry",
        )
    return LoadSummary(
        base_url="http://127.0.0.1:8000",
        label="test",
        fixture=DEFAULT_FIXTURE,
        documents=2,
        requests=4,
        concurrency=2,
        warmup=1,
        timeout=60.0,
        wall_seconds=2.0,
        warmup_seconds=0.5,
        samples=tuple(samples),
        git_sha="deadbeef",
    )


def test_percentile_interpolates_and_handles_edges() -> None:
    """The p95 row is reproducible from the same four numbers by hand."""
    values = [10.0, 20.0, 30.0, 40.0]

    assert percentile(values, 0.50) == 25.0
    assert percentile(values, 0.95) == pytest.approx(38.5)
    assert percentile(values, 1.00) == 40.0
    assert percentile([], 0.95) == 0.0
    assert percentile([7.0], 0.95) == 7.0
    with pytest.raises(ValueError, match="fraction"):
        percentile(values, 1.5)


def test_the_deploy_fixture_yields_only_request_fields() -> None:
    """The fixture carries labels; the request body must not."""
    notes = load_fixture(DEFAULT_FIXTURE)

    assert len(notes) == 2
    assert {note["language"] for note in notes} == {"es", "en"}
    assert set(notes[0]) == {"document_id", "language", "text"}
    assert all(note["text"] for note in notes)


def test_a_non_2xx_response_is_a_sample_with_an_error() -> None:
    """A 503 is measured and counted, not raised out of the worker."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "replay cache miss"})

    note = {"document_id": "ignored", "language": "es", "text": "Informe de alta"}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        sample = _post(client, "http://test/v1/extract", note, 7, 5.0)

    assert sample.document_id == "load-00007"
    assert sample.status == 503
    assert sample.ok is False
    assert sample.error is not None and "replay cache miss" in sample.error


def test_a_2xx_response_carries_the_bundle_identity() -> None:
    """The bundle version and demo mode are read from the successful body."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"bundle_version": "3", "demo_mode": "replay", "text": "ok"},
        )

    note = {"document_id": "ignored", "language": "es", "text": "Informe de alta"}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        sample = _post(client, "http://test/v1/extract", note, 1, 5.0)

    assert sample.ok is True
    assert sample.bundle_version == "3"
    assert sample.demo_mode == "replay"


def test_the_metric_payload_names_the_table_columns() -> None:
    """Bounds, throughput and the SLO flag are all present and numeric."""
    metrics = _metric_payload(_summary())

    assert metrics["latency_p50_ms"] == 25.0
    assert metrics["latency_p95_ms"] == pytest.approx(38.5)
    assert metrics["throughput_rps"] == 2.0
    assert metrics["p95_within_slo"] == 1.0
    assert metrics["errors"] == 0.0
    params = _param_payload(_summary())
    assert params["concurrency"] == "2"
    assert params["fixture"] == "evals/deploy/fixture.json"


def test_error_rate_is_reported_not_hidden() -> None:
    """One failed request out of four is a 25 % error rate."""
    metrics = _metric_payload(_summary(errors=1))

    assert metrics["successes"] == 3.0
    assert metrics["errors"] == 1.0
    assert metrics["error_rate"] == 0.25


def test_log_to_mlflow_records_the_same_numbers(tmp_path: Path) -> None:
    """The run carries the table's columns, readable from the SQLite store."""
    from mlflow.tracking import MlflowClient

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    summary = _summary()

    run_id = log_to_mlflow(summary, tracking_uri=tracking_uri, experiment="cdi-load")
    run = MlflowClient(tracking_uri=tracking_uri).get_run(run_id)
    payload: dict[str, Any] = run.data.metrics

    assert payload["latency_p95_ms"] == pytest.approx(38.5)
    assert payload["throughput_rps"] == pytest.approx(2.0)
    assert run.data.params["requests"] == "4"
    assert run.data.tags["load/demo_modes"] == "unknown"
    assert json.loads(run.data.tags["load/statuses"]) == {"200": 4}
