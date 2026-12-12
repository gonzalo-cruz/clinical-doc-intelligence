"""End-to-end smoke test for the public Azure Container App (FO-09).

The test is deliberately black-box: it talks to the deployed HTTPS origin and
checks the contract the demo promises, not the implementation behind it.

For one visibly degraded Spanish and one English note it verifies:

1. ``POST /v1/extract`` returns a validated extraction in ``replay`` mode;
2. every present field carries an evidence span that maps back to the source;
3. the response carries FHIR resources for the four in-scope types;
4. the calibrated policy opens a review ticket with escalated fields;
5. accepting the ticket and auditing its auto-accepted fields moves ``alpha_t``.

The notes and their labels come from the committed ``evals/deploy/fixture.json``
so the smoke is deterministic and never calls a provider.

Usage::

    uv run python scripts/smoke_deploy.py --base-url https://cdi-demo.<region>.azurecontainerapps.io

Or set ``CDI_DEPLOY_URL`` and omit the flag. The origin must already be warm or
scaled from zero; readiness is polled for ``--timeout`` seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import httpx
from replay_telemetry import ReplayDocument, load_fixture

from cdi.eval.scoring import ExpectedField, FieldInstance, value_matches
from cdi.extract import ExtractedField

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_FIXTURE = ROOT / "evals" / "deploy" / "fixture.json"
DEFAULT_TIMEOUT = 180.0
DEFAULT_REVIEWER = "deploy-smoke"


def _base_url(explicit: str | None) -> str:
    """Return the deploy origin from the flag or the environment.

    Args:
        explicit: ``--base-url`` value, if given.

    Returns:
        An origin without a trailing slash.

    Raises:
        SystemExit: If no origin is configured.
    """
    raw = (
        explicit or os.environ.get("CDI_DEPLOY_URL") or os.environ.get("CDI_SMOKE_URL")
    )
    if not raw:
        raise SystemExit(
            "set --base-url, CDI_DEPLOY_URL or CDI_SMOKE_URL to the public "
            "https://*.azurecontainerapps.io origin"
        )
    return raw.rstrip("/")


def _request(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call one endpoint and return its JSON body, raising on HTTP errors."""
    response = client.request(method, path, json=payload)
    if response.status_code >= 400:
        raise RuntimeError(
            f"{method} {path} -> {response.status_code}: {response.text}"
        )
    return response.json()


def wait_until_ready(
    client: httpx.Client,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Poll readiness until the public app answers or the budget runs out.

    Args:
        client: HTTP client pointed at the deployed API.
        timeout: Wall-clock budget in seconds; a cold Container App can take a
            minute to pull the image and seed the registry.

    Returns:
        The readiness body.

    Raises:
        RuntimeError: If the API never becomes ready, with the last error.
    """
    deadline = monotonic() + timeout
    last_error = "no attempt made"
    while monotonic() < deadline:
        try:
            response = client.get("/health/ready", timeout=10.0)
        except httpx.HTTPError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                body = response.json()
                if body.get("status") == "ready":
                    return body
                last_error = f"status={body.get('status')}: {body.get('error')}"
            else:
                last_error = f"HTTP {response.status_code}: {response.text}"
        sleep(2.0)
    raise RuntimeError(f"API was not ready within {timeout:.0f}s: {last_error}")


def assert_evidence_spans(text: str, extraction: dict[str, Any]) -> int:
    """Check that every present field cites verbatim source text.

    Args:
        text: Document text sent to the API.
        extraction: ``extraction`` object from the extract response.

    Returns:
        Number of verified spans.

    Raises:
        RuntimeError: If a present field has no evidence or the offsets do not
            select the cited text.
    """
    present = [field for field in extraction["fields"] if field["presence"] != "absent"]
    if not present:
        raise RuntimeError("the deployed extraction carries no present field")
    for field in present:
        span = field.get("evidence")
        if span is None:
            raise RuntimeError(
                "present field carries no evidence span: "
                f"{field['resource_type']} {field['field_path']}"
            )
        start, end = span["start"], span["end"]
        if text[start:end] != span["text"]:
            raise RuntimeError(
                "evidence span does not map back to the document: "
                f"{field['resource_type']} {field['field_path']} "
                f"[{start}:{end}]"
            )
    return len(present)


def assert_fhir_resources(fhir: dict[str, Any]) -> int:
    """Check the response carries a patient and at least one clinical resource.

    Args:
        fhir: ``fhir`` object from the extract response.

    Returns:
        Number of FHIR resources in the record.

    Raises:
        RuntimeError: If the patient or the clinical resources are missing.
    """
    patient = fhir.get("patient")
    if not patient or patient.get("resourceType") != "Patient":
        raise RuntimeError("the deployed response has no Patient resource")
    groups = ("conditions", "medication_requests", "allergy_intolerances")
    clinical = [row for group in groups for row in fhir.get(group, ())]
    if not clinical:
        raise RuntimeError("the deployed response has no Condition/Medication/Allergy")
    if any(not row.get("resourceType") for row in clinical):
        raise RuntimeError("a FHIR clinical resource has no resourceType")
    return 1 + len(clinical)


def _claim_correct(
    claim: dict[str, Any],
    truth: dict[FieldInstance, ExpectedField],
) -> bool:
    """Return whether one auto-accepted claim agrees with the note's label."""
    field = ExtractedField.model_validate(claim)
    instance = FieldInstance(
        resource_type=field.resource_type,
        field_path=field.field_path,
        occurrence_index=field.occurrence_index,
    )
    label = truth.get(instance)
    return label is not None and value_matches(label, field)


def run_document(
    client: httpx.Client,
    document: ReplayDocument,
    *,
    reviewer: str = DEFAULT_REVIEWER,
) -> dict[str, Any]:
    """Drive one note through extract, review and an ACI update.

    Args:
        client: HTTP client pointed at the deployed API.
        document: Committed note with its labels.
        reviewer: Name stamped on the review artifact.

    Returns:
        A JSON-ready summary of what this note verified.

    Raises:
        RuntimeError: If any assertion about the public contract fails.
    """
    extracted = _request(
        client,
        "POST",
        "/v1/extract",
        payload={
            "document_id": document.document_id,
            "language": document.language,
            "text": document.text,
        },
    )
    if extracted["demo_mode"] != "replay":
        raise RuntimeError(
            f"deployed app is in {extracted['demo_mode']!r} mode, expected replay"
        )
    spans = assert_evidence_spans(document.text, extracted["extraction"])
    resources = assert_fhir_resources(extracted["fhir"])

    review_id = extracted["review"]["review_id"]
    if review_id is None:
        raise RuntimeError("the calibrated policy did not flag a field for review")
    detail = _request(client, "GET", f"/v1/review/{review_id}")
    escalated = detail["queue"]["escalated"]
    auto_accepted = detail["queue"]["auto_accepted"]
    if not escalated:
        raise RuntimeError("the review ticket has no escalated field")
    if not auto_accepted:
        raise RuntimeError(
            "the ticket has no auto-accepted field, so the smoke cannot audit "
            "one and prove the ACI update"
        )

    decisions = [
        {
            "resource_type": item["claim"]["resource_type"],
            "field_path": item["claim"]["field_path"],
            "occurrence_index": item["claim"]["occurrence_index"],
            "action": "accept",
            "note": "deploy smoke: accepted verbatim",
        }
        for item in escalated
    ]
    audits = [
        {
            "resource_type": item["claim"]["resource_type"],
            "field_path": item["claim"]["field_path"],
            "occurrence_index": item["claim"]["occurrence_index"],
            "correct": _claim_correct(item["claim"], document.truth),
        }
        for item in auto_accepted
    ]
    reviewed = _request(
        client,
        "POST",
        "/v1/review",
        payload={
            "review_id": review_id,
            "reviewer": reviewer,
            "decisions": decisions,
            "audits": audits,
        },
    )
    summary = reviewed["review"]["summary"]
    if summary["accepted"] != len(decisions):
        raise RuntimeError(
            f"review accepted {summary['accepted']} of {len(decisions)} fields"
        )
    aci = reviewed["aci"]
    if not aci["updated"] or aci["alpha_after"] == aci["alpha_before"]:
        raise RuntimeError(
            "audited auto-accepted fields did not move alpha_t: "
            f"{aci['alpha_before']} -> {aci['alpha_after']}"
        )
    resolved = _request(client, "GET", f"/v1/review/{review_id}")
    if resolved["ticket"]["status"] != "completed":
        raise RuntimeError("review ticket is not completed after submission")

    return {
        "document_id": document.document_id,
        "language": document.language,
        "fields": extracted["review"]["fields"],
        "present_fields": spans,
        "spans_verified": spans,
        "fhir_resources": resources,
        "escalated": len(decisions),
        "auto_accepted": len(audits),
        "review_id": review_id,
        "accepted": summary["accepted"],
        "alpha_before": aci["alpha_before"],
        "alpha_after": aci["alpha_after"],
        "aci_updated": aci["updated"],
    }


def run_smoke(
    *,
    base_url: str,
    documents: list[ReplayDocument],
    timeout: float,
    reviewer: str = DEFAULT_REVIEWER,
) -> dict[str, Any]:
    """Run both deploy notes and report what the public origin verified.

    Args:
        base_url: Deployed API origin.
        documents: Notes with their labels and text.
        timeout: Readiness budget in seconds.
        reviewer: Reviewer name for the completed tickets.

    Returns:
        A JSON-ready summary.

    Raises:
        RuntimeError: If readiness or any document assertion fails.
    """
    with httpx.Client(base_url=base_url, timeout=120.0) as client:
        ready = wait_until_ready(client, timeout=timeout)
        if ready.get("demo_mode") != "replay":
            raise RuntimeError(
                f"deployed app is in {ready.get('demo_mode')!r} mode, expected replay"
            )
        results = [
            run_document(client, document, reviewer=reviewer) for document in documents
        ]
        final = _request(client, "GET", "/health/ready")
        if final.get("alpha_t") != results[-1]["alpha_after"]:
            raise RuntimeError(
                "the readiness probe disagrees with the last ACI update: "
                f"{final.get('alpha_t')} != {results[-1]['alpha_after']}"
            )
        return {
            "base_url": base_url,
            "bundle_version": ready.get("bundle_version"),
            "demo_mode": ready.get("demo_mode"),
            "documents": results,
            "alpha_t_final": final.get("alpha_t"),
            "pending_reviews": final.get("pending_reviews"),
        }


def main(argv: list[str] | None = None) -> int:
    """Run the deploy smoke as a command.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv``.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=None,
        help="Deployed origin (default $CDI_DEPLOY_URL or $CDI_SMOKE_URL).",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DEPLOY_FIXTURE,
        help="Committed deploy fixture (default evals/deploy/fixture.json).",
    )
    parser.add_argument(
        "--reviewer",
        default=DEFAULT_REVIEWER,
        help=f"Reviewer name (default {DEFAULT_REVIEWER}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Readiness budget in seconds (default {DEFAULT_TIMEOUT:.0f}).",
    )
    args = parser.parse_args(argv)

    try:
        summary = run_smoke(
            base_url=_base_url(args.base_url),
            documents=load_fixture(args.fixture),
            timeout=args.timeout,
            reviewer=args.reviewer,
        )
    except (httpx.HTTPError, RuntimeError, OSError) as exc:
        print(f"deploy smoke failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
