"""Populate the FO-07 dashboards from a 50-document replay.

The script has two halves:

1. **Fixture.** It reads ``evals/replay/fixture.json``, which carries 50 dev
   notes with their labels and the recorded model output, and turns each
   prediction into a replay cache entry in the provider contract the current
   code sends. The responses are the recorded model output re-serialised as
   :class:`ProviderPayload`, not labels: the extraction, grounding and
   validation run again over them, and the cache is safe to rebuild at any time.
2. **Replay.** It brings the Compose stack up with a benchmark-calibrated
   bundle, drives the 50 notes through ``POST /v1/extract``, and resolves every
   opened ticket with simulated verdicts. A verdict is ``accept`` when the
   claim matches the split's ground truth and ``reject`` otherwise; every third
   auto-accepted field is audited, which is what lets ``alpha_t`` move.

The fixture is committed, so the acceptance run needs neither the synthetic
corpus nor a provider call. Rebuilding it from a local dev run is a maintenance
step (``--refresh-fixture``) that does need both.

The acceptance check is read-only: it asks Prometheus for the values the
provisioned Grafana panels query, compares them with the API's own scrape, and
asks Grafana for both dashboards without creating anything. That is what
"zero-click" means here.

Usage::

    uv run python scripts/replay_telemetry.py --fresh --build
    uv run python scripts/replay_telemetry.py --prepare-only
    uv run python scripts/replay_telemetry.py --no-up

The script never calls a provider. The API runs with ``CDI_DEMO_MODE=replay``
and the prepared cache answers every note, so the run is offline and free.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import httpx

from cdi.eval.scoring import ExpectedField, FieldInstance, value_matches
from cdi.extract import (
    DocumentExtraction,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
)
from cdi.extract.cache import ReplayCache, cache_key
from cdi.extract.llm import (
    SCHEMA_NAME,
    ProviderField,
    ProviderPayload,
    build_messages,
    extraction_json_schema,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "evals" / "replay" / "fixture.json"
# Maintenance only: the committed fixture is built from these local artifacts,
# which are gitignored because the synthetic corpus is regenerable and the run
# needed a provider. The fixture is what makes the acceptance run work offline.
DEV_DOCUMENTS = ROOT / "data" / "splits" / "dev" / "documents"
PREDICTIONS = ROOT / "data" / "runs" / "llm-dev-deepseek-flash-v1" / "degraded"
CACHE_DIR = ROOT / "data" / "replay" / "cache" / "llm"
FIXTURE_FORMAT = 1
FIXTURE_TRUTH_KEYS = (
    "resource_type",
    "field_path",
    "occurrence_index",
    "presence",
    "value",
    "display",
)
MODEL_ID = "deepseek/deepseek-flash"
DOCUMENT_LIMIT = 50
AUDIT_EVERY = 3
COMPOSE_FILES = ("-f", "docker-compose.yml", "-f", "ops/compose.replay.yml")


@dataclass(frozen=True, slots=True)
class ReplayDocument:
    """One note the replay sends, with its recorded prediction and labels."""

    document_id: str
    language: str
    text: str
    truth: dict[FieldInstance, ExpectedField]
    prediction: DocumentExtraction


@dataclass
class ReplayReport:
    """What one replay did, printed as the acceptance evidence."""

    extracted: int = 0
    failed: int = 0
    tickets: int = 0
    reviews: int = 0
    accepted: int = 0
    rejected: int = 0
    audited: int = 0
    audited_wrong: int = 0
    alpha_before: float | None = None
    alpha_after: float | None = None
    errors: list[str] = field(default_factory=list)


def _base_url(explicit: str | None) -> str:
    """Return the API origin from the flag or the Compose port variable."""
    return explicit or os.environ.get(
        "CDI_SMOKE_URL",
        f"http://127.0.0.1:{os.environ.get('API_PORT', 8000)}",
    )


def _prometheus_url() -> str:
    """Return the Prometheus origin published by the Compose stack."""
    return os.environ.get(
        "CDI_PROMETHEUS_URL",
        f"http://127.0.0.1:{os.environ.get('PROMETHEUS_PORT', 9092)}",
    )


def _grafana_url() -> str:
    """Return the Grafana origin published by the Compose stack."""
    return os.environ.get(
        "CDI_GRAFANA_URL",
        f"http://127.0.0.1:{os.environ.get('GRAFANA_PORT', 3002)}",
    )


def _grafana_auth() -> tuple[str, str]:
    """Return the local Grafana credentials."""
    return (
        os.environ.get("GRAFANA_ADMIN_USER", "admin"),
        os.environ.get("GRAFANA_ADMIN_PASSWORD", "admin") or "admin",
    )


def load_fixture(path: Path = FIXTURE) -> list[ReplayDocument]:
    """Return the committed replay documents.

    The fixture carries the note text, its ground-truth labels and the recorded
    extraction in one file, so the acceptance run needs neither the synthetic
    corpus nor a paid provider call.

    Args:
        path: Fixture file to read.

    Returns:
        The notes with their predictions and labels.

    Raises:
        RuntimeError: If the fixture is missing, from another format, or its
            model does not match the cache key and bundle model.
    """
    if not path.exists():
        raise RuntimeError(
            f"replay fixture {path} is missing; rebuild it with "
            "`scripts/replay_telemetry.py --refresh-fixture` from a local dev run"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != FIXTURE_FORMAT:
        raise RuntimeError(
            f"replay fixture {path} has format {payload.get('format')!r}, "
            f"expected {FIXTURE_FORMAT}"
        )
    if payload.get("model_id") != MODEL_ID:
        raise RuntimeError(
            f"replay fixture is recorded for model {payload.get('model_id')!r}, "
            f"but the replay and its bundle use {MODEL_ID!r}"
        )
    documents = [
        ReplayDocument(
            document_id=row["document_id"],
            language=row["language"],
            text=row["text"],
            truth=_truth_map(row["truth"]),
            prediction=DocumentExtraction.model_validate(row["prediction"]),
        )
        for row in payload.get("documents", ())
    ]
    if not documents:
        raise RuntimeError(f"replay fixture {path} carries no documents")
    return documents


def select_documents(
    documents: list[ReplayDocument],
    limit: int = DOCUMENT_LIMIT,
) -> list[ReplayDocument]:
    """Return the first ``limit`` fixture documents.

    Args:
        documents: Every document in the fixture.
        limit: How many documents the replay should carry.

    Returns:
        The notes the replay sends.

    Raises:
        RuntimeError: If the fixture carries fewer notes than the acceptance
            run, so a partial fixture cannot masquerade as the acceptance run.
    """
    selected = documents[:limit]
    if len(selected) < limit:
        raise RuntimeError(
            f"the replay fixture carries {len(selected)} of the {limit} notes "
            "the acceptance run needs; rebuild it with --refresh-fixture"
        )
    return selected


def _truth_map(rows: Sequence[dict[str, Any]]) -> dict[FieldInstance, ExpectedField]:
    """Index one document's labels by field identity."""
    truth: dict[FieldInstance, ExpectedField] = {}
    for row in rows:
        instance = FieldInstance(
            resource_type=ResourceType(row["resource_type"]),
            field_path=row["field_path"],
            occurrence_index=row["occurrence_index"],
        )
        truth[instance] = ExpectedField(
            instance=instance,
            presence=Presence(row["presence"]),
            value=row["value"],
            expected_form=row.get("display"),
        )
    return truth


def build_fixture(
    path: Path = FIXTURE,
    *,
    documents_dir: Path = DEV_DOCUMENTS,
    predictions_dir: Path = PREDICTIONS,
    limit: int = DOCUMENT_LIMIT,
) -> int:
    """Rebuild the committed fixture from a local dev split and run.

    Maintenance entry point, not part of the acceptance run: it needs the
    gitignored synthetic split and a provider-recorded prediction per note.

    Args:
        path: Destination fixture file.
        documents_dir: Dev split documents with ``degraded_text`` and labels.
        predictions_dir: Recorded ``DocumentExtraction`` JSON per document.
        limit: How many notes to capture.

    Returns:
        Number of documents written.

    Raises:
        RuntimeError: If fewer than ``limit`` notes have a recorded prediction.
    """
    documents: list[dict[str, Any]] = []
    for document_path in sorted(documents_dir.glob("*.json")):
        prediction_path = predictions_dir / document_path.name
        if not prediction_path.exists():
            continue
        payload = json.loads(document_path.read_text(encoding="utf-8"))
        truth = [
            {key: row.get(key) for key in FIXTURE_TRUTH_KEYS}
            for row in payload["ground_truth"].get("fields", ())
        ]
        documents.append(
            {
                "document_id": payload["document_id"],
                "language": payload["language"],
                "text": payload["degraded_text"],
                "truth": truth,
                "prediction": json.loads(prediction_path.read_text(encoding="utf-8")),
            }
        )
        if len(documents) == limit:
            break
    if len(documents) < limit:
        raise RuntimeError(
            f"only {len(documents)} of {limit} dev notes have a recorded "
            f"prediction under {predictions_dir}"
        )
    fixture = {"format": FIXTURE_FORMAT, "model_id": MODEL_ID, "documents": documents}
    path.write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return len(documents)


def prepare_cache(
    documents: list[ReplayDocument],
    cache_dir: Path = CACHE_DIR,
) -> int:
    """Write one replay entry per document and return how many were written.

    Args:
        documents: Notes selected for the replay.
        cache_dir: Destination cache root.

    Returns:
        Number of entries written.
    """
    cache = ReplayCache(directory=cache_dir)
    written = 0
    for document in documents:
        messages = build_messages(document.text, Language(document.language))
        key = cache_key(
            model=MODEL_ID,
            messages=messages,
            response_schema=extraction_json_schema(),
            schema_name=SCHEMA_NAME,
            temperature=0.0,
        )
        cache.write(key, _provider_payload(document.prediction))
        written += 1
    return written


def _provider_payload(extraction: DocumentExtraction) -> str:
    """Render a recorded extraction as the flat provider payload."""
    fields = [
        ProviderField(
            resource_type=row.resource_type,
            field_path=row.field_path,
            occurrence_index=row.occurrence_index,
            presence=row.presence,
            value=row.value,
            evidence_text=None if row.evidence is None else row.evidence.text,
        )
        for row in extraction.fields
    ]
    return ProviderPayload(fields=fields).model_dump_json()


def _compose(*args: str) -> subprocess.CompletedProcess[str]:
    """Run one Compose command with the replay override and cache mount."""
    env = os.environ.copy()
    env["CDI_CACHE_DIR_HOST"] = str(CACHE_DIR.relative_to(ROOT))
    return subprocess.run(
        ["docker", "compose", *COMPOSE_FILES, *args],
        cwd=ROOT,
        env=env,
        check=True,
        text=True,
    )


def bring_up(*, build: bool, fresh: bool) -> None:
    """Start the stack, optionally resetting volumes and rebuilding the image."""
    if fresh:
        _compose("down", "-v")
    command = ["up", "-d"]
    if build:
        command.append("--build")
    command.append("--wait")
    _compose(*command)


def reset_prometheus_data() -> None:
    """Drop Prometheus's time series so the panels describe only this replay.

    The Compose project names the volume ``<project>_prometheus-data``. Removing
    it is scoped to telemetry: MLflow, reviews and ``alpha_t`` are untouched.
    """
    completed = subprocess.run(
        ["docker", "compose", *COMPOSE_FILES, "config", "--format", "json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    project = json.loads(completed.stdout).get("name") or "cdi"
    _compose("rm", "-sf", "prometheus")
    subprocess.run(
        ["docker", "volume", "rm", f"{project}_prometheus-data"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    _compose("up", "-d", "--wait", "prometheus")


def restart_api() -> None:
    """Restart the API so its Prometheus counters describe only this replay."""
    _compose("restart", "api")


def wait_until_ready(
    client: httpx.Client,
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Poll readiness until the API serves or the budget runs out."""
    deadline = monotonic() + timeout
    last_error = "no attempt made"
    while monotonic() < deadline:
        try:
            response = client.get("/health/ready", timeout=5.0)
        except httpx.HTTPError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            body = response.json() if response.headers else {}
            if response.status_code == 200 and body.get("status") == "ready":
                return body
            last_error = f"HTTP {response.status_code}: {response.text}"
        sleep(1.0)
    raise RuntimeError(f"API was not ready within {timeout:.0f}s: {last_error}")


def _claim_correct(
    claim: dict[str, Any], truth: dict[FieldInstance, ExpectedField]
) -> bool:
    """Return whether one escalated claim agrees with the split's label."""
    field = ExtractedField.model_validate(claim)
    instance = FieldInstance(
        resource_type=field.resource_type,
        field_path=field.field_path,
        occurrence_index=field.occurrence_index,
    )
    label = truth.get(instance)
    return label is not None and value_matches(label, field)


def _decision(
    item: dict[str, Any], truth: dict[FieldInstance, ExpectedField]
) -> dict[str, Any]:
    """Build one verdict from the claim and its ground-truth label."""
    claim = item["claim"]
    decision = {
        "resource_type": claim["resource_type"],
        "field_path": claim["field_path"],
        "occurrence_index": claim["occurrence_index"],
        "action": "accept" if _claim_correct(claim, truth) else "reject",
    }
    return decision


def _audits(
    queue: dict[str, Any],
    truth: dict[FieldInstance, ExpectedField],
) -> list[dict[str, Any]]:
    """Audit every third auto-accepted field, labelled from ground truth."""
    audits: list[dict[str, Any]] = []
    for index, item in enumerate(queue["auto_accepted"]):
        if index % AUDIT_EVERY:
            continue
        claim = item["claim"]
        audits.append(
            {
                "resource_type": claim["resource_type"],
                "field_path": claim["field_path"],
                "occurrence_index": claim["occurrence_index"],
                "correct": _claim_correct(claim, truth),
            }
        )
    return audits


def drive_replay(
    client: httpx.Client,
    documents: list[ReplayDocument],
    *,
    report: ReplayReport,
) -> ReplayReport:
    """Send every note, resolve its ticket and update the report."""
    for document in documents:
        response = client.post(
            "/v1/extract",
            json={
                "document_id": document.document_id,
                "language": document.language,
                "text": document.text,
            },
        )
        if response.status_code != 200:
            report.failed += 1
            report.errors.append(
                f"{document.document_id}: extract {response.status_code} "
                f"{response.text[:160]}"
            )
            continue
        body = response.json()
        report.extracted += 1
        if report.alpha_before is None:
            report.alpha_before = body["alpha_t"]
        review_id = body["review"]["review_id"]
        if review_id is None:
            continue
        report.tickets += 1
        detail = client.get(f"/v1/review/{review_id}")
        if detail.status_code != 200:
            report.errors.append(
                f"{document.document_id}: review detail {detail.status_code}"
            )
            continue
        queue = detail.json()["queue"]
        decisions = [_decision(item, document.truth) for item in queue["escalated"]]
        audits = _audits(queue, document.truth)
        reviewed = client.post(
            "/v1/review",
            json={
                "review_id": review_id,
                "reviewer": "replay-telemetry",
                "decisions": decisions,
                "audits": audits,
            },
        )
        if reviewed.status_code != 200:
            report.errors.append(
                f"{document.document_id}: review {reviewed.status_code} "
                f"{reviewed.text[:160]}"
            )
            continue
        result = reviewed.json()
        summary = result["review"]["summary"]
        report.reviews += 1
        report.accepted += summary["accepted"]
        report.rejected += summary["rejected"]
        report.audited += result["aci"]["audited"]
        report.audited_wrong += result["aci"]["audited_wrong"]
        report.alpha_after = result["aci"]["alpha_after"]
    return report


def query_prometheus(client: httpx.Client, expression: str) -> float:
    """Return one instant query's scalar value, or ``nan`` when empty."""
    response = client.get("/api/v1/query", params={"query": expression})
    response.raise_for_status()
    result = response.json()["data"]["result"]
    if not result:
        return float("nan")
    return float(result[0]["value"][1])


def wait_for_scrape(
    client: httpx.Client,
    *,
    expected: int,
    timeout: float = 90.0,
) -> None:
    """Wait until Prometheus has scraped the replay's extract traffic.

    ``up == 1`` is not enough: the target is up before the replay runs. The
    panel queries are cumulative (they describe the process, not a window), so
    one scrape that includes the replay is enough; waiting on the review
    counter as well proves the whole path was sustained.

    Args:
        client: Client pointed at Prometheus.
        expected: Documents the replay should have sent.
        timeout: Wall-clock budget.

    Raises:
        RuntimeError: If the series never arrive.
    """
    deadline = monotonic() + timeout
    checks = {
        "extract requests": 'sum(cdi_http_requests_total{route="/v1/extract"})',
        "latency count": (
            'sum(cdi_http_request_duration_seconds_count{route="/v1/extract"})'
        ),
        "review verdicts": "sum(cdi_review_verdicts_total)",
    }
    observed: dict[str, float] = {}
    while monotonic() < deadline:
        try:
            observed = {
                name: query_prometheus(client, expression)
                for name, expression in checks.items()
            }
        except (httpx.HTTPError, KeyError):
            observed = {}
        if (
            observed.get("extract requests", 0.0) >= expected
            and observed.get("latency count", 0.0) >= expected
            and observed.get("review verdicts", 0.0) > 0.0
        ):
            return
        sleep(2.0)
    raise RuntimeError(
        f"Prometheus did not scrape the replay within {timeout:.0f}s: {observed}"
    )


def verify_dashboards(
    prometheus: httpx.Client,
    grafana: httpx.Client,
    *,
    report: ReplayReport,
) -> dict[str, float]:
    """Assert the provisioned dashboards exist and query live metrics.

    Args:
        prometheus: Client pointed at Prometheus.
        grafana: Client pointed at Grafana, with auth configured.
        report: What the replay did, for the count assertions.

    Returns:
        Metric label -> value, as Prometheus answered the panel expressions.

    Raises:
        RuntimeError: If a dashboard is missing or a contract signal is empty.
    """
    expected = {"cdi-sre": "CDI · SRE & LLM", "cdi-contract": "CDI · Contract & Review"}
    dashboards: dict[str, dict[str, Any]] = {}
    for uid, title in expected.items():
        response = grafana.get(f"/api/dashboards/uid/{uid}")
        if response.status_code != 200:
            raise RuntimeError(f"dashboard {uid} is not provisioned: {response.text}")
        dashboard = response.json()["dashboard"]
        actual = dashboard["title"]
        if actual != title:
            raise RuntimeError(
                f"dashboard {uid} is titled {actual!r}, expected {title!r}"
            )
        dashboards[uid] = dashboard

    missing: list[str] = []
    for uid, dashboard in dashboards.items():
        for panel in dashboard.get("panels", ()):
            for target in panel.get("targets", ()):
                expression = target.get("expr")
                if not expression:
                    continue
                if math.isnan(query_prometheus(prometheus, expression)):
                    missing.append(f"{uid}: {panel.get('title')}")
    if missing:
        raise RuntimeError(f"panels with no series after the replay: {missing}")

    values = {
        "documents": query_prometheus(prometheus, "sum(cdi_documents_total)"),
        "extracted": query_prometheus(
            prometheus, 'sum(cdi_documents_total{outcome="extracted"})'
        ),
        "cache_hits": query_prometheus(
            prometheus, 'sum(cdi_llm_calls_total{cached="true"})'
        ),
        "review_verdicts": query_prometheus(
            prometheus, "sum(cdi_review_verdicts_total)"
        ),
        "coverage_strata": query_prometheus(
            prometheus, "count(cdi_coverage_fields_total)"
        ),
        "escalation_rate": query_prometheus(
            prometheus,
            "sum(cdi_review_escalated_fields_total) / "
            "clamp_min(sum(cdi_review_fields_total), 1e-9)",
        ),
        "alpha_t": query_prometheus(prometheus, "max(cdi_aci_alpha_t)"),
        "p95_seconds": query_prometheus(
            prometheus,
            "histogram_quantile(0.95, sum by (le) "
            "(cdi_http_request_duration_seconds_bucket))",
        ),
        "five_xx_ratio": query_prometheus(
            prometheus,
            'sum(cdi_http_requests_total{status=~"5.."}) / '
            "clamp_min(sum(cdi_http_requests_total), 1e-9) "
            "or vector(0)",
        ),
    }
    if values["documents"] < report.extracted:
        raise RuntimeError(
            f"Prometheus sees {values['documents']} documents, the replay sent "
            f"{report.extracted}"
        )
    if values["cache_hits"] < report.extracted:
        raise RuntimeError("the replay did not record as many cache hits as documents")
    if values["review_verdicts"] != report.accepted + report.rejected:
        raise RuntimeError(
            "Prometheus verdict count disagrees with the replay: "
            f"{values['review_verdicts']} vs {report.accepted + report.rejected}"
        )
    if values["coverage_strata"] < 1:
        raise RuntimeError("no per-stratum coverage series reached Prometheus")
    if not 0.0 < values["alpha_t"] < 1.0:
        raise RuntimeError(f"alpha_t is missing or outside (0, 1): {values['alpha_t']}")
    if not values["p95_seconds"] > 0.0:
        raise RuntimeError("the latency histogram has no observations")
    return values


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write the replay cache and stop.",
    )
    parser.add_argument(
        "--up",
        action="store_true",
        help="Bring the Compose stack up with the replay override.",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build the API image before starting the stack.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Run `docker compose down -v` before starting; destroys stack volumes.",
    )
    parser.add_argument(
        "--reset-prometheus",
        action="store_true",
        help="Drop Prometheus's series before the replay, keeping other volumes.",
    )
    parser.add_argument(
        "--no-up",
        action="store_true",
        help="Drive the replay against an already running stack.",
    )
    parser.add_argument(
        "--no-restart",
        action="store_true",
        help="Do not restart the API before driving the replay.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="API origin (default http://127.0.0.1:$API_PORT).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Readiness and scrape budget in seconds (default 120).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without starting Compose or sending requests.",
    )
    parser.add_argument(
        "--fixture",
        default=str(FIXTURE),
        help="Replay fixture (default evals/replay/fixture.json).",
    )
    parser.add_argument(
        "--refresh-fixture",
        action="store_true",
        help=(
            "Rebuild the committed fixture from data/splits and data/runs "
            "(maintenance; needs the local dev run)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the replay and print the acceptance evidence."""
    args = _parse_args(argv)
    fixture = Path(args.fixture)
    if args.refresh_fixture:
        written = build_fixture(fixture)
        print(f"wrote {written} documents to {fixture}")
        return 0
    documents = select_documents(load_fixture(fixture))
    written = prepare_cache(documents)
    print(f"prepared {written} replay entries under {CACHE_DIR.relative_to(ROOT)}")
    if args.prepare_only or args.dry_run:
        return 0

    if args.up and not args.no_up:
        bring_up(build=args.build, fresh=args.fresh)
        if args.reset_prometheus:
            reset_prometheus_data()
        if not args.no_restart:
            restart_api()

    report = ReplayReport()
    base_url = _base_url(args.base_url)
    with httpx.Client(base_url=base_url, timeout=180.0) as client:
        ready = wait_until_ready(client, timeout=args.timeout)
        print(
            f"ready: bundle {ready.get('bundle_version')} alpha_t {ready.get('alpha_t')}"
        )
        drive_replay(client, documents, report=report)

    print(
        f"replay: {report.extracted} extracted, {report.failed} failed, "
        f"{report.reviews}/{report.tickets} reviews completed"
    )
    print(
        f"verdicts: {report.accepted} accept, {report.rejected} reject, "
        f"{report.audited} audits ({report.audited_wrong} wrong)"
    )
    print(f"alpha_t: {report.alpha_before} -> {report.alpha_after}")
    for error in report.errors:
        print(f"  error: {error}")
    if report.failed:
        raise RuntimeError(f"{report.failed} documents failed during the replay")

    with httpx.Client(base_url=_prometheus_url(), timeout=30.0) as prometheus:
        wait_for_scrape(prometheus, expected=report.extracted, timeout=args.timeout)
        with httpx.Client(
            base_url=_grafana_url(),
            auth=_grafana_auth(),
            timeout=30.0,
        ) as grafana:
            values = verify_dashboards(prometheus, grafana, report=report)

    print("dashboards: cdi-sre, cdi-contract provisioned and populated")
    for label, value in values.items():
        print(f"  {label}: {value:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
