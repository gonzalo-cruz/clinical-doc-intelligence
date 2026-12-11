"""Tests for immutable pipeline bundles and the MLflow Registry (FO-03).

The acceptance criterion is operational, not structural: two registered
versions, an alias that moves between them, and a loader whose stamped
``bundle_version`` follows the alias without a code edit. These tests drive the
real MLflow client against a temporary SQLite store, because a mock would not
prove that the registry accepts the payload or that aliases resolve.

The calibration is built in-process with :func:`calibrate`; no ``data/`` tree is
required, so the suite runs on a clean clone and in CI.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cdi.conformal import (
    QUALITY_PROXY_VERSION,
    SCORE_VERSION,
    CalibrationSample,
    MondrianStratum,
    QualityBucket,
    calibrate,
)
from cdi.conformal.calibration import MondrianCalibration
from cdi.eval.cli import main
from cdi.extract import CriticalityStratum
from cdi.extract.llm import SYSTEM_PROMPT
from cdi.observe.registry import (
    BUNDLE_ALIAS_ENV,
    CANDIDATE_ALIAS,
    PRODUCTION_ALIAS,
    BundleError,
    BundleRegistry,
    build_bundle,
    bundle_digest,
    read_bundle,
    schema_fingerprint,
    write_bundle,
)
from cdi.serve import BundleLoader


def make_calibration(run: str = "calibration-run") -> MondrianCalibration:
    """Fit a complete four-stratum calibration for one bundle."""
    samples = {
        MondrianStratum(quality=quality, criticality=criticality): [
            CalibrationSample(score=0.1, correct=True) for _ in range(20)
        ]
        for quality in QualityBucket
        for criticality in CriticalityStratum
    }
    return calibrate(
        samples,
        alpha=0.1,
        quality_threshold=0.8,
        calibration_split="calibration",
        calibration_run=run,
        calibration_documents=10,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=SCORE_VERSION,
    )


def make_bundle(
    *,
    model_id: str = "test/model",
    run: str = "calibration-run",
    terminology_sha: str = "a" * 64,
):
    """Build one bundle from a fresh calibration."""
    return build_bundle(
        make_calibration(run),
        model_id=model_id,
        terminology_sha=terminology_sha,
    )


def make_registry(tmp_path: Path, model_name: str = "cdi-pipeline-test"):
    """Return a registry backed by a temporary SQLite store."""
    (tmp_path / "store").mkdir()
    return BundleRegistry(
        tracking_uri=f"sqlite:///{tmp_path / 'store' / 'mlflow.db'}",
        model_name=model_name,
    )


def test_bundle_pins_every_serving_input() -> None:
    """The bundle names model, prompts, schema, terminology and policy state."""
    bundle = make_bundle()
    labels = {row.label for row in bundle.mondrian_quantiles.strata}

    assert bundle.model_id == "test/model"
    assert (
        bundle.prompt_hashes.system
        == hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    )
    assert bundle.schema_version == schema_fingerprint()
    assert bundle.schema_version.startswith("clinical_document_extraction@sha256:")
    assert bundle.terminology_sha == "a" * 64
    assert labels == {
        "high/critical",
        "high/non_critical",
        "low/critical",
        "low/non_critical",
    }
    assert bundle.conformal_alpha == 0.1
    assert bundle.quality_proxy_config.version == QUALITY_PROXY_VERSION
    assert bundle.quality_proxy_config.threshold == 0.8
    assert bundle.mondrian_quantiles.score_version == SCORE_VERSION


def test_bundle_round_trips_and_detects_tampering(tmp_path: Path) -> None:
    """The file carries a digest that changes with any pinned field."""
    bundle = make_bundle()
    path = write_bundle(bundle, tmp_path / "bundle.json")

    artifact = read_bundle(path)

    assert artifact.bundle == bundle
    assert artifact.bundle_sha256 == bundle_digest(bundle)

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["bundle"]["model_id"] = "tampered/model"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BundleError, match="integrity"):
        read_bundle(path)


def test_register_rejects_an_alias_outside_the_contract(tmp_path: Path) -> None:
    """Only @candidate and @production are part of the serving contract."""
    registry = make_registry(tmp_path)

    with pytest.raises(BundleError, match="unknown alias"):
        registry.register(make_bundle(), alias="staging")


def test_alias_rollback_changes_version_without_code_edits(
    tmp_path: Path,
) -> None:
    """@production moves v2 -> v1; the loader stamps the version it served."""
    registry = make_registry(tmp_path)
    first = registry.register(make_bundle(run="calibration-v1"), alias=CANDIDATE_ALIAS)
    second = registry.register(make_bundle(run="calibration-v2"), alias=CANDIDATE_ALIAS)

    assert (first.version, second.version) == ("1", "2")

    registry.promote("1", alias=PRODUCTION_ALIAS)
    loader = BundleLoader(registry=registry, alias=PRODUCTION_ALIAS)
    assert loader.load().version == "1"
    assert loader.stamp({"answer": 42})["bundle_version"] == "1"

    registry.promote("2", alias=PRODUCTION_ALIAS)
    assert loader.load().version == "1"  # the cached bundle is deliberate
    assert loader.refresh().version == "2"
    assert loader.stamp({"answer": 42})["bundle_version"] == "2"

    registry.promote("1", alias=PRODUCTION_ALIAS)
    assert loader.refresh().version == "1"
    stamped = loader.stamp({"bundle_version": "caller", "answer": 42})

    assert stamped == {"bundle_version": "1", "answer": 42}
    assert loader.load().bundle == first.bundle
    assert loader.load().bundle_sha256 == first.bundle_sha256

    candidate = registry.load(CANDIDATE_ALIAS)
    assert candidate.version == "2"
    assert candidate.bundle == second.bundle


def test_loader_takes_its_alias_from_the_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``CDI_BUNDLE_ALIAS`` selects the alias when the caller passes none."""
    registry = make_registry(tmp_path)
    registry.register(make_bundle(), alias=CANDIDATE_ALIAS)
    monkeypatch.setenv(BUNDLE_ALIAS_ENV, CANDIDATE_ALIAS)

    loader = BundleLoader(registry=registry)

    assert loader.load().version == "1"
    assert loader.load().alias == CANDIDATE_ALIAS


def test_cli_packages_a_bundle_from_a_conformal_report(tmp_path: Path) -> None:
    """One command turns a calibration plus manifest into a sealed bundle."""
    calibration = make_calibration()
    calibration_path = tmp_path / "conformal.json"
    calibration_path.write_text(
        json.dumps({"calibration": calibration.model_dump(mode="json")}),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({"source": {"sha256": "b" * 64}}),
        encoding="utf-8",
    )
    out = tmp_path / "bundle.json"

    code = main(
        [
            "bundle",
            "package",
            "--calibration",
            str(calibration_path),
            "--model",
            "cli/model",
            "--terminology-manifest",
            str(manifest_path),
            "--out",
            str(out),
        ]
    )

    assert code == 0
    artifact = read_bundle(out)
    assert artifact.bundle.model_id == "cli/model"
    assert artifact.bundle.terminology_sha == "b" * 64
