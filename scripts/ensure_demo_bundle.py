"""Ensure the demo bundle is registered as an alias (FO-05).

The Compose stack needs an immutable bundle in the MLflow registry before the
API can serve: ``BundleLoader`` asks for ``@production`` and has no file
fallback. This command is the stack's idempotent seed step:

- alias missing, or pointing at another digest: register the file and move the
  alias to the new version;
- alias already pointing at the same digest: do nothing, so restarting the
  stack does not accumulate versions.

Only the bundle bytes are read from the file; the registry is the source of
truth for what is served.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cdi.observe.registry import (
    PRODUCTION_ALIAS,
    BundleError,
    BundleRegistry,
    read_bundle,
)

logger = logging.getLogger("cdi.scripts.ensure_bundle")


def ensure_bundle(
    bundle_path: Path,
    *,
    tracking_uri: str | None = None,
    alias: str = PRODUCTION_ALIAS,
) -> str:
    """Register ``bundle_path`` at ``alias`` unless it is already active.

    Args:
        bundle_path: Sealed bundle JSON written by ``eval bundle package``.
        tracking_uri: MLflow tracking URI; defaults to ``$MLFLOW_TRACKING_URI``,
            then the local SQLite store.
        alias: Alias to seed, normally ``production``.

    Returns:
        The registry version the alias points at.

    Raises:
        BundleError: If the file is invalid or the registry cannot be reached.
    """
    artifact = read_bundle(bundle_path)
    registry = BundleRegistry(tracking_uri=tracking_uri)
    try:
        active = registry.load(alias)
    except BundleError as exc:
        logger.info("@%s is absent (%s); registering %s", alias, exc, bundle_path)
    else:
        if active.bundle_sha256 == artifact.bundle_sha256:
            logger.info(
                "@%s already points at %s v%s",
                alias,
                artifact.bundle_sha256,
                active.version,
            )
            return active.version
        logger.info(
            "@%s points at %s; moving it to %s",
            alias,
            active.bundle_sha256,
            artifact.bundle_sha256,
        )

    loaded = registry.register(artifact.bundle, alias=alias)
    logger.info(
        "registered %s as %s v%s (sha256 %s); @%s now points at it",
        bundle_path,
        registry.model_name,
        loaded.version,
        loaded.bundle_sha256,
        alias,
    )
    return loaded.version


def main(argv: list[str] | None = None) -> int:
    """Run the seed step as a command.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv``.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(
        description="Register a sealed pipeline bundle at an MLflow alias.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("evals/smoke/bundle.json"),
        help="Sealed bundle JSON (default evals/smoke/bundle.json).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI; defaults to $MLFLOW_TRACKING_URI.",
    )
    parser.add_argument(
        "--alias",
        default=PRODUCTION_ALIAS,
        help=f"Alias to seed (default {PRODUCTION_ALIAS}).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(message)s")
    try:
        ensure_bundle(
            args.bundle,
            tracking_uri=args.tracking_uri,
            alias=args.alias,
        )
    except BundleError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
