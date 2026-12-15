"""Tests for the Benchmark v1.0 release metadata and packaging (FR-10)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cdi.eval import benchmark

_REPO = Path(__file__).resolve().parents[1]
_V1 = _REPO / "evals" / "benchmark" / "v1.0"
_V01 = _REPO / "evals" / "benchmark" / "v0.1"


def test_default_release_is_v1_full_dev() -> None:
    """The default evaluator target is the citable full dev release."""
    assert Path("evals/benchmark/v1.0") == benchmark.DEFAULT_RELEASE_DIR
    evaluation = benchmark.evaluate_release(_V1)

    assert evaluation.manifest.benchmark == "1.0"
    assert evaluation.manifest.patients == 200
    assert evaluation.manifest.documents == 400
    assert evaluation.table["documents"] == 400
    assert evaluation.manifest.license == "CC-BY-4.0"
    assert evaluation.manifest.dataset_card == "DATASET_CARD.md"
    assert evaluation.manifest.citation == "CITATION.cff"
    assert evaluation.manifest.doi is None
    assert "| B3 |" in evaluation.markdown


def test_v1_release_binds_metadata_files() -> None:
    """Dataset card, licence and citation are part of the verified release."""
    manifest = benchmark.verify_release(_V1)
    listed = {entry.path: entry for entry in manifest.files}

    for relative in ("DATASET_CARD.md", "LICENSE", "CITATION.cff"):
        assert relative in listed
        assert (_V1 / relative).is_file()

    card = (_V1 / "DATASET_CARD.md").read_text(encoding="utf-8")
    assert "CC-BY-4.0" in card
    assert "1504838176180356ea1f3443a80a31bea37bd392637ebbb08c02e3f3adea0521" in card
    license_text = (_V1 / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("Attribution 4.0 International")
    citation = (_V1 / "CITATION.cff").read_text(encoding="utf-8")
    assert 'version: "1.0"' in citation
    assert 'license: "CC-BY-4.0"' in citation


def test_root_licences_and_zenodo_metadata_agree() -> None:
    """The repo code licence is MIT and the dataset licence is CC-BY-4.0."""
    root_license = (_REPO / "LICENSE").read_text(encoding="utf-8")
    assert root_license.startswith("MIT License")
    assert "Permission is hereby granted" in root_license

    zenodo = json.loads((_REPO / ".zenodo.json").read_text(encoding="utf-8"))
    assert zenodo["version"] == "1.0"
    assert zenodo["license"] == "cc-by-4.0"
    assert zenodo["title"] == "Clinical Document Intelligence Benchmark v1.0"
    assert "doi" not in zenodo  # Zenodo mints the DOI; never fabricate one


def test_release_manifest_validates_doi() -> None:
    """A DOI field accepts only real DOI shape and never a placeholder."""
    payload = json.loads((_V1 / "release.json").read_text(encoding="utf-8"))
    payload["doi"] = "10.5281/zenodo.1234567"
    accepted = benchmark.ReleaseManifest.model_validate(payload)
    assert accepted.doi == "10.5281/zenodo.1234567"

    for bad in ("zenodo.123", "https://doi.org/10.5281/zenodo.123", "10.5281/"):
        payload["doi"] = bad
        with pytest.raises(ValidationError):
            benchmark.ReleaseManifest.model_validate(payload)


def test_release_manifest_requires_metadata_paths_to_be_listed() -> None:
    """A manifest cannot point at a dataset card the release does not bind."""
    payload = json.loads((_V1 / "release.json").read_text(encoding="utf-8"))
    payload["dataset_card"] = "MISSING.md"
    with pytest.raises(ValidationError, match="dataset_card"):
        benchmark.ReleaseManifest.model_validate(payload)


def test_v01_slice_stays_frozen_and_runnable() -> None:
    """The CI gate's 20-patient slice is untouched by the v1.0 release."""
    manifest = benchmark.verify_release(_V01)
    assert manifest.benchmark == "0.1"
    assert manifest.patients == 20
    assert manifest.documents == 40
    assert manifest.license is None
