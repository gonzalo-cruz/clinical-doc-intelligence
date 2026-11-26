"""Tests for the seeded synthetic-corpus generator.

The generator runs PySynthea in a subprocess, so the end-to-end tests are a
few seconds each; they generate a one-patient corpus twice and compare bytes.
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import generate_data
import pytest


def _options() -> generate_data.GenerationOptions:
    """Return a fast, fixed corpus request for tests."""
    return generate_data.GenerationOptions(
        seed=7,
        population=1,
        reference_date="20260101",
        locale="es",
        profile="none",
    )


@pytest.fixture(scope="session")
def corpus(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, object]]:
    """Generate the corpus once for the tests that only read it."""
    out = tmp_path_factory.mktemp("corpus")
    manifest = generate_data.generate(_options(), out)
    return out, manifest


def test_installed_generator_matches_the_pin() -> None:
    """The lockfile's release is the one the script pins."""
    assert generate_data.installed_version() == generate_data.PINNED_VERSION
    assert importlib.metadata.version("tietai-synthea") == generate_data.PINNED_VERSION


def test_cli_defaults_match_the_corpus_decision() -> None:
    """The defaults are the Spain-locale, plain-R4 corpus with a fixed date."""
    args = generate_data.build_parser().parse_args(["--seed", "1"])

    assert args.locale == "es"
    assert args.profile == "none"
    assert args.reference_date == "20260101"
    assert args.population == generate_data.DEFAULT_POPULATION


def test_same_seed_produces_byte_identical_output(
    corpus: tuple[Path, dict[str, object]],
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A second run with identical parameters reproduces every file and hash."""
    first_dir, first = corpus
    second_dir = tmp_path_factory.mktemp("corpus-repeat")
    second = generate_data.generate(_options(), second_dir)

    assert second["documents"] == first["documents"]
    assert second["corpus_sha256"] == first["corpus_sha256"]
    assert (second_dir / "manifest.json").read_bytes() == (
        first_dir / "manifest.json"
    ).read_bytes()

    first_files = sorted((first_dir / "fhir").glob("*.json"))
    assert first_files, "the corpus must contain at least one bundle"
    for path in first_files:
        twin = second_dir / "fhir" / path.name
        assert twin.exists(), f"{path.name} is missing from the second run"
        assert twin.read_bytes() == path.read_bytes()


def test_bundles_are_named_by_patient_id(
    corpus: tuple[Path, dict[str, object]],
) -> None:
    """One portable file per patient, keyed by the synthetic identifier."""
    out, manifest = corpus
    files = sorted((out / "fhir").glob("*.json"))

    assert len(files) == manifest["patients"] == 1
    for path in files:
        assert path.stem.isascii()
        assert path.name.endswith(".json")


def test_manifest_covers_every_file_and_validates_resources(
    corpus: tuple[Path, dict[str, object]],
) -> None:
    """The manifest hashes the corpus and reports in-scope resources."""
    out, manifest = corpus
    documents, digest = generate_data.hash_corpus(out / "fhir")

    assert manifest["documents"] == documents
    assert manifest["corpus_sha256"] == digest
    assert manifest["generator"] == "tietai-synthea"
    assert manifest["version"] == generate_data.PINNED_VERSION
    assert manifest["resources"]["Patient"] == 1
    for name in generate_data.IN_SCOPE_TYPES:
        assert name in manifest["resources"]


def test_existing_corpus_is_not_replaced_without_force(
    corpus: tuple[Path, dict[str, object]],
) -> None:
    """Regenerating over an existing corpus fails loudly."""
    out, _ = corpus

    with pytest.raises(generate_data.GenerationError, match="--force"):
        generate_data.generate(_options(), out)


def test_checksum_record_names_the_corpus_build(
    corpus: tuple[Path, dict[str, object]], tmp_path: Path
) -> None:
    """The committed record carries the parameters and the corpus digest."""
    _, manifest = corpus
    path = tmp_path / "corpus-checksum.json"

    record = generate_data.write_checksum_record(manifest, path)

    assert record["seed"] == 7
    assert record["population"] == 1
    assert record["reference_date"] == "20260101"
    assert record["corpus_sha256"] == manifest["corpus_sha256"]
    assert path.read_text(encoding="utf-8") == (
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
