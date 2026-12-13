"""Measure the serving baseline and log it to MLflow (FO-12).

The runbook quotes one table: p50, p95, p99 and throughput for a fixed request
count against a known target. This script produces that row, keeps the raw
per-request latencies in the JSON summary, and records the run in MLflow under
``cdi-load`` so a later deployment can be compared with the committed baseline
instead of a number copied into a document.

The default target is the local Compose API and the committed deploy fixture:
two degraded notes in replay mode, so a baseline needs no corpus, no provider
key and no money. The same command points at the public Container App with
``--base-url``; the difference between the two rows is the deployment, not the
model, because both serve the same bundle and cache.

This is a closed-loop load test: ``--concurrency`` workers keep at most that
many requests in flight. It measures the service, not the provider, because a
live provider baseline would spend money and vary between runs. Use
``--no-track`` for a quick check without MLflow.

Usage::

    uv run python scripts/load_test.py --requests 60 --concurrency 8
    uv run python scripts/load_test.py --base-url https://<app>.<region>.azurecontainerapps.io
    uv run python scripts/load_test.py --no-track --requests 20

Exit codes are ``0`` for a clean run, ``1`` if any request failed, and ``2`` if
the run finished but could not be logged to MLflow.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any

import httpx

# MLflow prints an agent-oriented hint on import; a baseline command should
# print the table, not installation advice.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = ROOT / "evals" / "deploy" / "fixture.json"
DEFAULT_REQUESTS = 60
DEFAULT_CONCURRENCY = 8
DEFAULT_WARMUP = 5
DEFAULT_TIMEOUT = 60.0
DEFAULT_PORT = 8000
DEFAULT_EXPERIMENT = "cdi-load"
SLO_P95_SECONDS = 2.0
MAX_DETAIL_CHARS = 240


@dataclass(frozen=True, slots=True)
class Sample:
    """One request's outcome, including the latency the table summarizes."""

    index: int
    document_id: str
    status: int | None
    latency_ms: float
    response_bytes: int = 0
    error: str | None = None
    bundle_version: str | None = None
    demo_mode: str | None = None

    @property
    def ok(self) -> bool:
        """Return whether the request completed with a 2xx status."""
        return self.error is None and self.status is not None and self.status < 300


@dataclass(frozen=True, slots=True)
class LoadSummary:
    """The aggregate a baseline row reports, and its provenance."""

    base_url: str
    label: str
    fixture: Path
    documents: int
    requests: int
    concurrency: int
    warmup: int
    timeout: float
    wall_seconds: float
    warmup_seconds: float
    samples: tuple[Sample, ...]
    git_sha: str | None

    @property
    def latencies_ms(self) -> list[float]:
        """Return every measured request latency, in milliseconds."""
        return [sample.latency_ms for sample in self.samples]

    @property
    def successes(self) -> int:
        """Return the number of 2xx responses."""
        return sum(1 for sample in self.samples if sample.ok)

    @property
    def errors(self) -> int:
        """Return the number of failures, transport or otherwise."""
        return len(self.samples) - self.successes

    @property
    def p50_ms(self) -> float:
        """Return the median latency in milliseconds."""
        return percentile(self.latencies_ms, 0.50)

    @property
    def p95_ms(self) -> float:
        """Return the 95th percentile latency in milliseconds."""
        return percentile(self.latencies_ms, 0.95)

    @property
    def p99_ms(self) -> float:
        """Return the 99th percentile latency in milliseconds."""
        return percentile(self.latencies_ms, 0.99)

    @property
    def mean_ms(self) -> float:
        """Return the arithmetic mean of the measured latencies, in ms."""
        values = self.latencies_ms
        return sum(values) / len(values) if values else math.nan

    @property
    def throughput_rps(self) -> float:
        """Return completed requests per wall-clock second."""
        return len(self.samples) / self.wall_seconds if self.wall_seconds else 0.0

    @property
    def success_throughput_rps(self) -> float:
        """Return successful requests per wall-clock second."""
        return self.successes / self.wall_seconds if self.wall_seconds else 0.0

    @property
    def error_rate(self) -> float:
        """Return the fraction of requests that were not 2xx."""
        return self.errors / len(self.samples) if self.samples else 0.0

    @property
    def response_bytes_mean(self) -> float:
        """Return the mean response size over successful requests."""
        sizes = [sample.response_bytes for sample in self.samples if sample.ok]
        return sum(sizes) / len(sizes) if sizes else 0.0

    @property
    def statuses(self) -> dict[str, int]:
        """Return the status-code counts, with transport errors as ``error``."""
        counts = Counter(
            "error" if sample.status is None else str(sample.status)
            for sample in self.samples
        )
        return dict(sorted(counts.items()))

    @property
    def bundle_versions(self) -> list[str]:
        """Return the sorted bundle versions the responses reported."""
        return sorted(
            {
                sample.bundle_version
                for sample in self.samples
                if sample.bundle_version is not None
            }
        )

    @property
    def demo_modes(self) -> list[str]:
        """Return the sorted demo modes the responses reported."""
        return sorted(
            {
                sample.demo_mode
                for sample in self.samples
                if sample.demo_mode is not None
            }
        )


def percentile(values: list[float], fraction: float) -> float:
    """Return a linearly interpolated percentile.

    The implementation matches the usual monitoring convention: sort, place the
    rank at ``(n - 1) * fraction`` and interpolate between neighbours. It is
    stable for the small samples a manual baseline uses, where NumPy's default
    method would be an unnecessary dependency on the host.

    Args:
        values: Measured values; an empty list yields ``0.0``.
        fraction: Quantile between 0 and 1, e.g. ``0.95``.

    Returns:
        The interpolated value, or ``0.0`` when there is nothing to summarize.

    Raises:
        ValueError: If ``fraction`` is outside ``[0, 1]``.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def load_fixture(path: Path = DEFAULT_FIXTURE) -> list[dict[str, str]]:
    """Read the request bodies from a committed fixture.

    Only the fields the endpoint accepts are kept, so a fixture that also
    carries labels or recorded predictions can be used unchanged.

    Args:
        path: Fixture JSON with a ``documents`` array.

    Returns:
        One ``document_id``/``language``/``text`` mapping per note.

    Raises:
        SystemExit: If the file is missing, malformed or carries no note.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read fixture {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"fixture {path} is not JSON: {exc}") from exc
    documents = payload.get("documents") if isinstance(payload, dict) else None
    if not isinstance(documents, list) or not documents:
        raise SystemExit(f"fixture {path} carries no documents")
    notes: list[dict[str, str]] = []
    for index, document in enumerate(documents):
        if not isinstance(document, dict):
            raise SystemExit(f"fixture {path} document {index} is not an object")
        try:
            notes.append(
                {
                    "document_id": str(document["document_id"]),
                    "language": str(document["language"]),
                    "text": str(document["text"]),
                }
            )
        except KeyError as exc:
            raise SystemExit(
                f"fixture {path} document {index} is missing {exc.args[0]!r}"
            ) from exc
    return notes


def _default_base_url() -> str:
    """Return the API origin from the environment, then the Compose default."""
    configured = os.environ.get("CDI_SMOKE_URL", "").strip()
    if configured:
        return configured.rstrip("/")
    port = os.environ.get("API_PORT", str(DEFAULT_PORT))
    return f"http://127.0.0.1:{port}"


def _post(
    client: httpx.Client,
    url: str,
    document: dict[str, str],
    index: int,
    timeout: float,
) -> Sample:
    """Send one extraction request and time the full response."""
    document_id = f"load-{index:05d}"
    payload = {
        "document_id": document_id,
        "language": document["language"],
        "text": document["text"],
    }
    started = perf_counter()
    try:
        response = client.post(url, json=payload, timeout=timeout)
    except httpx.HTTPError as exc:
        return Sample(
            index=index,
            document_id=document_id,
            status=None,
            latency_ms=(perf_counter() - started) * 1000.0,
            error=f"{type(exc).__name__}: {exc}",
        )
    elapsed_ms = (perf_counter() - started) * 1000.0
    body: dict[str, Any] = {}
    if response.content:
        try:
            parsed = response.json()
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            body = parsed
    error = None
    if response.status_code >= 400:
        detail = body.get("detail", response.text)
        error = f"HTTP {response.status_code}: {str(detail)[:MAX_DETAIL_CHARS]}"
    return Sample(
        index=index,
        document_id=document_id,
        status=response.status_code,
        latency_ms=elapsed_ms,
        response_bytes=len(response.content),
        error=error,
        bundle_version=_as_str(body.get("bundle_version")),
        demo_mode=_as_str(body.get("demo_mode")),
    )


def _as_str(value: Any) -> str | None:
    """Return a response field as a string, or ``None`` when absent."""
    return None if value is None else str(value)


def run_load(
    *,
    base_url: str,
    notes: list[dict[str, str]],
    requests: int,
    concurrency: int,
    warmup: int,
    timeout: float,
    label: str,
    fixture: Path = DEFAULT_FIXTURE,
    git_sha: str | None = None,
) -> LoadSummary:
    """Drive ``requests`` extractions and return the latency summary.

    Warm-up requests are sent sequentially and excluded from the percentiles:
    the first replay extraction pays for lazy imports and FHIR validation, and
    folding that one-off into p50 would describe a service nobody runs. Their
    total time is reported separately as ``warmup_seconds``.

    Args:
        base_url: API origin, without a trailing slash.
        notes: Request bodies from :func:`load_fixture`.
        requests: Measured requests to send.
        concurrency: Maximum requests in flight.
        warmup: Sequential requests before the measurement.
        timeout: Per-request timeout in seconds.
        label: Short target label recorded with the run, e.g. ``local``.
        fixture: Fixture path, kept for provenance in the MLflow run.
        git_sha: Current commit, if available.

    Returns:
        The per-request samples and their aggregate.

    Raises:
        ValueError: If counts or timeouts are not positive.
        RuntimeError: If a warm-up request fails.
    """
    if requests < 1 or concurrency < 1 or timeout <= 0.0:
        raise ValueError("requests, concurrency and timeout must be positive")
    if not notes:
        raise ValueError("at least one note is required")
    url = f"{base_url.rstrip('/')}/v1/extract"
    with httpx.Client(headers={"User-Agent": "cdi-load-test/1"}) as client:
        warm_started = monotonic()
        for index in range(max(warmup, 0)):
            sample = _post(
                client,
                url,
                notes[index % len(notes)],
                index=90_000 + index,
                timeout=timeout,
            )
            if not sample.ok:
                raise RuntimeError(f"warm-up request failed: {sample.error}")
        warmup_seconds = monotonic() - warm_started

        started = monotonic()
        samples: list[Sample] = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(
                    _post, client, url, notes[index % len(notes)], index, timeout
                )
                for index in range(requests)
            ]
            for future in as_completed(futures):
                samples.append(future.result())
        wall_seconds = monotonic() - started

    samples.sort(key=lambda sample: sample.index)
    return LoadSummary(
        base_url=base_url,
        label=label,
        fixture=fixture,
        documents=len(notes),
        requests=requests,
        concurrency=concurrency,
        warmup=max(warmup, 0),
        timeout=timeout,
        wall_seconds=wall_seconds,
        warmup_seconds=warmup_seconds,
        samples=tuple(samples),
        git_sha=git_sha,
    )


def _git_sha() -> str | None:
    """Return the current commit, or ``None`` outside a git checkout."""
    from cdi.eval.tracking import read_git_info

    return read_git_info(ROOT).sha


def log_to_mlflow(
    summary: LoadSummary,
    *,
    tracking_uri: str | None = None,
    experiment: str = DEFAULT_EXPERIMENT,
) -> str:
    """Log one load run and return its MLflow run id.

    The metric keys are the table's columns, so comparing two runs in the
    MLflow UI is the same operation as comparing two rows of the runbook.

    Args:
        summary: The aggregate and samples of this run.
        tracking_uri: Explicit target; defaults to ``$MLFLOW_TRACKING_URI`` and
            then the local SQLite store.
        experiment: MLflow experiment name.

    Returns:
        The created run id.

    Raises:
        RuntimeError: If MLflow cannot create the experiment or log the run.
    """
    from mlflow.entities import Metric, Param
    from mlflow.tracking import MlflowClient

    from cdi.eval.tracking import resolve_target

    target = resolve_target(tracking_uri=tracking_uri, experiment=experiment)
    client = MlflowClient(tracking_uri=target.tracking_uri)
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    try:
        found = client.get_experiment_by_name(target.experiment)
        experiment_id = (
            found.experiment_id
            if found is not None
            else client.create_experiment(target.experiment)
        )
        run = client.create_run(
            experiment_id,
            run_name=f"load-{summary.label}-{stamp}",
            tags={
                "load/base_url": summary.base_url,
                "load/label": summary.label,
                "load/bundle_versions": ",".join(summary.bundle_versions) or "unknown",
                "load/demo_modes": ",".join(summary.demo_modes) or "unknown",
                "load/statuses": json.dumps(summary.statuses, sort_keys=True),
                "slo/p95_seconds": str(SLO_P95_SECONDS),
            },
        )
        client.log_batch(
            run.info.run_id,
            metrics=[
                Metric(key=key, value=value, timestamp=now_ms, step=0)
                for key, value in _metric_payload(summary).items()
            ],
            params=[
                Param(key=key, value=value)
                for key, value in _param_payload(summary).items()
            ],
        )
        client.set_terminated(run.info.run_id, status="FINISHED")
    except Exception as exc:  # noqa: BLE001 - tracking must not lose the measurement
        raise RuntimeError(
            f"cannot log the load run to {target.tracking_uri}: {exc}"
        ) from exc
    return run.info.run_id


def _metric_payload(summary: LoadSummary) -> dict[str, float]:
    """Map the summary onto the stable load metric names."""
    return {
        "latency_p50_ms": summary.p50_ms,
        "latency_p95_ms": summary.p95_ms,
        "latency_p99_ms": summary.p99_ms,
        "latency_mean_ms": summary.mean_ms,
        "latency_p95_seconds": summary.p95_ms / 1000.0,
        "throughput_rps": summary.throughput_rps,
        "success_throughput_rps": summary.success_throughput_rps,
        "requests": float(summary.requests),
        "successes": float(summary.successes),
        "errors": float(summary.errors),
        "error_rate": summary.error_rate,
        "response_bytes_mean": summary.response_bytes_mean,
        "wall_seconds": summary.wall_seconds,
        "warmup_seconds": summary.warmup_seconds,
        "p95_within_slo": 1.0 if summary.p95_ms / 1000.0 <= SLO_P95_SECONDS else 0.0,
    }


def _param_payload(summary: LoadSummary) -> dict[str, str]:
    """Map the run's provenance onto MLflow params."""
    return {
        "base_url": summary.base_url,
        "label": summary.label,
        "fixture": str(summary.fixture.relative_to(ROOT))
        if summary.fixture.is_relative_to(ROOT)
        else str(summary.fixture),
        "documents": str(summary.documents),
        "requests": str(summary.requests),
        "concurrency": str(summary.concurrency),
        "warmup": str(summary.warmup),
        "timeout_seconds": str(summary.timeout),
        "git_sha": summary.git_sha or "unknown",
    }


def _summary_payload(summary: LoadSummary) -> dict[str, Any]:
    """Return the JSON the command prints, raw latencies included."""
    return {
        "base_url": summary.base_url,
        "label": summary.label,
        "fixture": str(summary.fixture),
        "documents": summary.documents,
        "requests": summary.requests,
        "concurrency": summary.concurrency,
        "warmup": summary.warmup,
        "wall_seconds": round(summary.wall_seconds, 3),
        "warmup_seconds": round(summary.warmup_seconds, 3),
        "statuses": summary.statuses,
        "p50_ms": round(summary.p50_ms, 2),
        "p95_ms": round(summary.p95_ms, 2),
        "p99_ms": round(summary.p99_ms, 2),
        "mean_ms": round(summary.mean_ms, 2),
        "throughput_rps": round(summary.throughput_rps, 3),
        "success_throughput_rps": round(summary.success_throughput_rps, 3),
        "error_rate": round(summary.error_rate, 4),
        "bundle_versions": summary.bundle_versions,
        "demo_modes": summary.demo_modes,
        "latencies_ms": [round(value, 3) for value in summary.latencies_ms],
        "errors": [
            {"index": sample.index, "error": sample.error}
            for sample in summary.samples
            if not sample.ok
        ],
    }


def _markdown_row(summary: LoadSummary) -> str:
    """Render the one-line table row the runbook quotes."""
    errors = (
        "0" if summary.errors == 0 else f"{summary.errors} ({summary.error_rate:.1%})"
    )
    return (
        f"| {summary.label} | {summary.concurrency} | {summary.requests} "
        f"| {summary.p50_ms:.0f} ms | {summary.p95_ms:.0f} ms "
        f"| {summary.p99_ms:.0f} ms | {summary.throughput_rps:.1f} | {errors} "
        f"| {','.join(summary.bundle_versions) or 'unknown'} |"
    )


def main(argv: list[str] | None = None) -> int:
    """Run the load test as a command.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv``.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=_default_base_url(),
        help=f"API origin (default {_default_base_url()}).",
    )
    parser.add_argument(
        "--label",
        default="local",
        help="Short target name for the table and the MLflow run.",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DEFAULT_FIXTURE,
        help=f"Fixture with document texts (default {DEFAULT_FIXTURE.name}).",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=DEFAULT_REQUESTS,
        help=f"Measured requests (default {DEFAULT_REQUESTS}).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Requests in flight (default {DEFAULT_CONCURRENCY}).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Sequential warm-up requests (default {DEFAULT_WARMUP}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Per-request timeout in seconds (default {DEFAULT_TIMEOUT:g}).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI; defaults to $MLFLOW_TRACKING_URI or SQLite.",
    )
    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT,
        help=f"MLflow experiment (default {DEFAULT_EXPERIMENT}).",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Measure without logging to MLflow.",
    )
    args = parser.parse_args(argv)

    notes = load_fixture(args.fixture)
    try:
        summary = run_load(
            base_url=args.base_url,
            notes=notes,
            requests=args.requests,
            concurrency=args.concurrency,
            warmup=args.warmup,
            timeout=args.timeout,
            label=args.label,
            fixture=args.fixture,
            git_sha=_git_sha(),
        )
    except (RuntimeError, ValueError) as exc:
        print(f"load test failed: {exc}", file=sys.stderr)
        return 1

    run_id = None
    if not args.no_track:
        try:
            run_id = log_to_mlflow(
                summary,
                tracking_uri=args.tracking_uri,
                experiment=args.experiment,
            )
        except RuntimeError as exc:
            print(f"load test measured but not tracked: {exc}", file=sys.stderr)
            print(json.dumps(_summary_payload(summary), indent=2, sort_keys=True))
            return 2

    print(_markdown_row(summary))
    if run_id is not None:
        print(f"mlflow run: {run_id} (experiment {args.experiment})")
    print(json.dumps(_summary_payload(summary), indent=2, sort_keys=True))
    return 0 if summary.errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
