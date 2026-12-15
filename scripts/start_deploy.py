"""Container entrypoint for the Azure demo (FO-09).

The image is the same one Compose runs, but a public Container App has no
``bundle-init`` sidecar and no MLflow server. This wrapper makes the image
self-contained: it registers the committed deploy bundle in a container-local
SQLite registry, then hands the process to uvicorn.

The registry stays the source of truth (D66); the deploy only changes where it
lives. A cold start seeds ``@production`` idempotently at
``/var/lib/cdi/mlflow/mlflow.db``, and the API resolves it exactly as it does
locally.

Usage::

    CDI_DEMO_MODE=replay CDI_CACHE_DIR=/app/evals/deploy/cache/llm \
      python /app/scripts/start_deploy.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ensure_demo_bundle import ensure_bundle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE = ROOT / "evals" / "deploy" / "bundle.json"
CONTAINER_STATE_ROOT = Path("/var/lib/cdi")


def _default_tracking_uri() -> str:
    """Return a writable SQLite store for a container or the local checkout.

    The Container App filesystem is writable only under ``/var/lib/cdi`` for the
    unprivileged user. A local manual run of this script falls back to the
    repository's normal ``data/mlflow`` store instead of failing on a missing
    system directory.
    """
    if CONTAINER_STATE_ROOT.is_dir():
        return "sqlite:////var/lib/cdi/mlflow/mlflow.db"
    return "sqlite:///data/mlflow/mlflow.db"


def _prepare_sqlite_parent(tracking_uri: str) -> None:
    """Create the directory a SQLite tracking URI points at.

    Args:
        tracking_uri: MLflow tracking URI, usually ``sqlite:///...``.

    Raises:
        OSError: If the directory cannot be created.
    """
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return
    database = Path(tracking_uri[len(prefix) :])
    database.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    """Seed the deploy bundle and replace this process with uvicorn.

    Returns:
        Process exit status if ``exec`` fails; otherwise this function does not
        return.
    """
    tracking_uri = os.environ.setdefault("MLFLOW_TRACKING_URI", _default_tracking_uri())
    _prepare_sqlite_parent(tracking_uri)
    for name in ("CDI_STATE_DIR", "CDI_REVIEW_DIR"):
        directory = os.environ.get(name)
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)

    bundle = Path(os.environ.get("CDI_DEPLOY_BUNDLE", DEFAULT_BUNDLE))
    alias = os.environ.get("CDI_BUNDLE_ALIAS", "production")
    try:
        version = ensure_bundle(bundle, tracking_uri=tracking_uri, alias=alias)
    except Exception as exc:  # noqa: BLE001 - fail the container with context
        print(f"could not seed {bundle} at @{alias}: {exc}", file=sys.stderr)
        return 1
    print(f"seeded {bundle} at @{alias} v{version} in {tracking_uri}", file=sys.stderr)

    port = os.environ.get("PORT", "8000")
    workers = os.environ.get("CDI_WORKERS") or os.environ.get("WEB_CONCURRENCY") or "1"
    if not workers.isdigit() or int(workers) < 1:
        print(
            f"CDI_WORKERS must be a positive integer, got {workers!r}", file=sys.stderr
        )
        return 1
    os.execvp(
        "uvicorn",
        [
            "uvicorn",
            "cdi.serve.app:app",
            "--host",
            "0.0.0.0",
            "--port",
            port,
            "--workers",
            workers,
            "--no-access-log",
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
