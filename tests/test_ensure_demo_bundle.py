"""Tests for the Compose demo-bundle seed step (FO-05)."""

from __future__ import annotations

from pathlib import Path

from ensure_demo_bundle import ensure_bundle

from cdi.conformal.calibration import MondrianCalibration, StratumCalibration
from cdi.conformal.quality import quality_proxy_config
from cdi.conformal.scores import SCORE_VERSION
from cdi.extract.cache import cache_key
from cdi.extract.fields import Language
from cdi.extract.llm import SCHEMA_NAME, build_messages, extraction_json_schema
from cdi.observe.registry import BundleRegistry, build_bundle, read_bundle, write_bundle

ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = ROOT / "evals" / "smoke"


def _calibration() -> MondrianCalibration:
    """Return a valid four-stratum calibration for a test bundle."""
    strata = [
        StratumCalibration(
            quality=quality,
            criticality=criticality,
            fields=0,
            allowed_errors=0,
            accepted=0,
            errors=0,
            threshold=1.0,
        )
        for quality in ("high", "low")
        for criticality in ("critical", "non_critical")
    ]
    return MondrianCalibration(
        alpha=0.1,
        quality_threshold=0.84,
        quality_proxy=quality_proxy_config().version,
        score_version=SCORE_VERSION,
        calibration_split="test",
        calibration_run="test-run",
        calibration_documents=0,
        calibration_fields=0,
        strata=tuple(strata),
    )


def _bundle_path(tmp_path: Path, model_id: str) -> Path:
    """Write one sealed bundle and return its path."""
    bundle = build_bundle(
        _calibration(),
        model_id=model_id,
        terminology_sha="a" * 64,
    )
    return write_bundle(bundle, tmp_path / f"{model_id.replace('/', '-')}.json")


def test_ensure_registers_and_is_idempotent(tmp_path: Path) -> None:
    """A second seed with the same bytes does not add a model version."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    bundle_path = _bundle_path(tmp_path, "deepseek/deepseek-flash")
    registry = BundleRegistry(tracking_uri=tracking_uri)

    first = ensure_bundle(bundle_path, tracking_uri=tracking_uri)
    second = ensure_bundle(bundle_path, tracking_uri=tracking_uri)

    assert first == second == "1"
    loaded = registry.load("production")
    assert loaded.version == "1"
    assert loaded.bundle.model_id == "deepseek/deepseek-flash"


def test_ensure_moves_the_alias_to_a_new_digest(tmp_path: Path) -> None:
    """A changed bundle becomes a new version and ``@production`` follows it."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    registry = BundleRegistry(tracking_uri=tracking_uri)

    first = ensure_bundle(
        _bundle_path(tmp_path, "deepseek/deepseek-flash"),
        tracking_uri=tracking_uri,
    )
    second = ensure_bundle(
        _bundle_path(tmp_path, "deepseek/deepseek-chat"),
        tracking_uri=tracking_uri,
    )

    assert (first, second) == ("1", "2")
    loaded = registry.load("production")
    assert loaded.version == "2"
    assert loaded.bundle.model_id == "deepseek/deepseek-chat"


def test_smoke_fixture_matches_the_prompt_and_forces_review() -> None:
    """The committed cache entry is still keyed by the current prompt/schema.

    A prompt edit silently changes every cache key. This catches that before the
    Compose smoke turns the stale fixture into a 503 at the end of a long run.
    """
    text = (SMOKE_DIR / "degraded_note_es.txt").read_text(encoding="utf-8")
    key = cache_key(
        model="deepseek/deepseek-flash",
        messages=build_messages(text, Language.ES),
        response_schema=extraction_json_schema(),
        schema_name=SCHEMA_NAME,
        temperature=0.0,
    )
    entry = SMOKE_DIR / "cache" / "llm" / key.key[:2] / f"{key.key}.json"
    assert entry.is_file(), (
        f"smoke cache entry {entry} is missing; re-record it with the current "
        "prompt and schema"
    )

    artifact = read_bundle(SMOKE_DIR / "bundle.json")
    assert artifact.bundle.model_id == "deepseek/deepseek-flash"
    assert all(
        row.threshold is None for row in artifact.bundle.mondrian_quantiles.strata
    ), "the smoke bundle must escalate every field so the review path runs"
