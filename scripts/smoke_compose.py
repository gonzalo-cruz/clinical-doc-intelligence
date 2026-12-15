"""End-to-end smoke test for the local Compose stack (FO-05).

The test is deliberately about the stack, not about the model: it feeds the
API one degraded Spanish note from a recorded replay cache, accepts every
escalated field as a review verdict, restarts the API container, and checks
that the completed review and ``alpha_t`` survived.

Usage::

    docker compose up -d --build --wait
    uv run python scripts/smoke_compose.py

Or let the script bring the stack up and time the healthy transition::

    uv run python scripts/smoke_compose.py --up

The script never calls a provider: the API runs with ``CDI_DEMO_MODE=replay``
and the mounted fixture cache answers the one document. That is why it can run
in CI without an API key.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
NOTE_PATH = ROOT / "evals" / "smoke" / "degraded_note_es.txt"
DEFAULT_PORT = 8000


def _base_url(explicit: str | None) -> str:
    """Return the API base URL from the flag or the Compose port variable."""
    return explicit or os.environ.get(
        "CDI_SMOKE_URL",
        f"http://127.0.0.1:{os.environ.get('API_PORT', DEFAULT_PORT)}",
    )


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
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Poll readiness until it answers 200 or the budget runs out.

    Args:
        client: HTTP client pointed at the API.
        timeout: Wall-clock budget in seconds.

    Returns:
        The readiness body.

    Raises:
        RuntimeError: If the API never becomes ready, with the last error.
    """
    deadline = monotonic() + timeout
    last_error = "no attempt made"
    while monotonic() < deadline:
        try:
            response = client.get("/health/ready", timeout=5.0)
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
        sleep(1.0)
    raise RuntimeError(f"API was not ready within {timeout:.0f}s: {last_error}")


def bring_up(*, timeout: float = 180.0) -> float:
    """Build and start the stack, returning the healthy transition time.

    Args:
        timeout: Compose's own wait budget.

    Returns:
        Seconds from ``up`` to every service being healthy (or completed).

    Raises:
        subprocess.CalledProcessError: If Compose fails or times out.
    """
    started = monotonic()
    subprocess.run(
        [
            "docker",
            "compose",
            "up",
            "-d",
            "--build",
            "--wait",
            "--wait-timeout",
            str(int(timeout)),
        ],
        cwd=ROOT,
        check=True,
    )
    return monotonic() - started


def restart_api() -> None:
    """Restart only the API container, leaving the volumes untouched."""
    subprocess.run(
        ["docker", "compose", "restart", "api"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def read_persisted_state(review_id: str) -> dict[str, Any]:
    """Read the review artifact and ACI state from the running API container.

    Pending and completed tickets and ``alpha_t`` live in the persistent store
    under the container's volume; the review artifact is also on disk. Reading
    them from the volume is what proves the restart did not lose state; the
    window count is the assertion that a fresh controller could not fake.

    Args:
        review_id: Review whose artifact should be present.

    Returns:
        The artifact identity, reviewer, persisted alpha and window count.

    Raises:
        subprocess.CalledProcessError: If the container cannot read the files.
    """
    program = (
        "import json, os, pathlib, sqlite3; "
        "review_dir = pathlib.Path(os.environ.get('CDI_REVIEW_DIR', "
        "'/var/lib/cdi/reviews')); "
        "state_dir = pathlib.Path(os.environ.get('CDI_STATE_DIR', "
        "'/var/lib/cdi/state')); "
        f"review = json.loads((review_dir / '{review_id}' / 'review.json')"
        ".read_text()); "
        "conn = sqlite3.connect(state_dir / 'cdi_state.sqlite3'); "
        "row = conn.execute('select alpha, windows_json from aci_state "
        "limit 1').fetchone(); "
        "print(json.dumps({'review_id': review['review_id'], "
        "'reviewer': review['reviewer'], 'alpha': row[0], "
        "'windows': len(json.loads(row[1]))}))"
    )
    completed = subprocess.run(
        ["docker", "compose", "exec", "-T", "api", "python", "-c", program],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def run_smoke(*, base_url: str, do_restart: bool, timeout: float) -> dict[str, Any]:
    """Run one degraded note through extract, review and a restart.

    Args:
        base_url: API origin.
        do_restart: Restart the API container and verify persistence.
        timeout: Readiness budget after start and after restart.

    Returns:
        A JSON-ready summary of what was verified.

    Raises:
        RuntimeError: If any assertion about the API contract fails.
    """
    text = NOTE_PATH.read_text(encoding="utf-8")
    with httpx.Client(base_url=base_url, timeout=120.0) as client:
        ready = wait_until_ready(client, timeout=timeout)

        extracted = _request(
            client,
            "POST",
            "/v1/extract",
            payload={
                "document_id": "smoke-degraded-note",
                "language": "es",
                "text": text,
            },
        )
        review_id = extracted["review"]["review_id"]
        if review_id is None:
            raise RuntimeError(
                "the demo bundle did not escalate a field; the smoke fixture "
                "cannot exercise the review path"
            )
        alpha_before = extracted["alpha_t"]

        detail = _request(client, "GET", f"/v1/review/{review_id}")
        escalated = detail["queue"]["escalated"]
        if not escalated:
            raise RuntimeError("pending ticket carries no escalated field")
        decisions = [
            {
                "resource_type": item["claim"]["resource_type"],
                "field_path": item["claim"]["field_path"],
                "occurrence_index": item["claim"]["occurrence_index"],
                "action": "accept",
                "note": "compose smoke: accepted verbatim",
            }
            for item in escalated
        ]
        reviewed = _request(
            client,
            "POST",
            "/v1/review",
            payload={
                "review_id": review_id,
                "reviewer": "compose-smoke",
                "decisions": decisions,
            },
        )
        summary = reviewed["review"]["summary"]
        if summary["accepted"] != len(decisions):
            raise RuntimeError(
                f"review accepted {summary['accepted']} of {len(decisions)} fields"
            )
        resolved = _request(client, "GET", f"/v1/review/{review_id}")
        if resolved["ticket"]["status"] != "completed":
            raise RuntimeError("review ticket is not completed after submission")

        result: dict[str, Any] = {
            "base_url": base_url,
            "bundle_version": ready.get("bundle_version"),
            "document_id": extracted["document_id"],
            "review_id": review_id,
            "fields": extracted["review"]["fields"],
            "escalated": len(decisions),
            "accepted": summary["accepted"],
            "alpha_t_before": alpha_before,
            "registered_reviewer": reviewed["review"]["reviewer"],
            "restarted": do_restart,
        }

        if not do_restart:
            return result

        restart_api()
        ready_after = wait_until_ready(client, timeout=timeout)
        persisted = read_persisted_state(review_id)
        if persisted["review_id"] != review_id:
            raise RuntimeError(
                f"persisted review is {persisted['review_id']}, expected {review_id}"
            )
        if persisted["reviewer"] != "compose-smoke":
            raise RuntimeError("persisted review lost its reviewer")
        if persisted["windows"] < 1:
            raise RuntimeError("the ACI state file lost its review windows")
        alpha_after = ready_after["alpha_t"]
        # alpha_t holds without audits, so a fresh controller would report the
        # same number; the window count and artifact above are the real proof.
        if alpha_after != alpha_before:
            raise RuntimeError(
                f"alpha_t changed across restart: {alpha_before} -> {alpha_after}"
            )
        if float(persisted["alpha"]) != alpha_after:
            raise RuntimeError(
                "the persisted ACI state disagrees with the readiness probe: "
                f"{persisted['alpha']} != {alpha_after}"
            )

        result["alpha_t_after_restart"] = alpha_after
        result["aci_windows_persisted"] = persisted["windows"]
        result["review_artifact_persisted"] = True
        result["pending_after_restart"] = ready_after.get("pending_reviews")
        return result


def main(argv: list[str] | None = None) -> int:
    """Run the smoke test as a command.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv``.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=None,
        help="API origin (default http://127.0.0.1:$API_PORT).",
    )
    parser.add_argument(
        "--up",
        action="store_true",
        help="Run `docker compose up -d --build --wait` and report its duration.",
    )
    parser.add_argument(
        "--no-restart",
        action="store_true",
        help="Skip the API restart (for a remote deployment).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Readiness budget in seconds (default 120).",
    )
    args = parser.parse_args(argv)

    if args.up:
        try:
            elapsed = bring_up(timeout=args.timeout + 60.0)
        except subprocess.CalledProcessError as exc:
            print(f"docker compose up failed: {exc}", file=sys.stderr)
            return 1
        print(f"compose reached healthy in {elapsed:.1f}s")

    try:
        summary = run_smoke(
            base_url=_base_url(args.base_url),
            do_restart=not args.no_restart,
            timeout=args.timeout,
        )
    except (httpx.HTTPError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"smoke failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
