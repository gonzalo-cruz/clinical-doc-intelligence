"""Tests for the patient-level corpus splits and their manifests.

The two split acceptance checks in ``docs/08-evaluation-design.md`` are covered here:
no patient appears in two splits, and every split is built with the same
degradation configuration and seed, so the noise is comparable across splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cdi.eval.cli import main
from cdi.eval.splits import (
    DEFAULT_SPLIT_SIZES,
    SPLIT_ORDER,
    SplitCorpus,
    SplitError,
    SplitName,
    assign_splits,
    build_split_corpus,
    canonical_digest,
    document_id_for,
    field_log_digest,
    sha256_text,
    verify_splits,
)
from cdi.extract import ClinicalRecord, Language

FIXTURES = Path(__file__).parent / "fixtures"
SEED = 20260101
SMALL_SIZES = {
    SplitName.DEV: 2,
    SplitName.CALIBRATION: 2,
    SplitName.GOLDEN: 1,
}


def load_records(count: int = 6) -> dict[str, ClinicalRecord]:
    """Return ``count`` patient records built from the hand-written fixture."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    record = ClinicalRecord.model_validate(payload)
    return {f"pat-{index:06d}": record for index in range(count)}


def build(records: dict[str, ClinicalRecord], **overrides: object) -> SplitCorpus:
    """Build the small split corpus with fixed provenance."""
    options = {
        "seed": SEED,
        "generator": "tietai-synthea",
        "generator_version": "1.5.0",
        "sizes": SMALL_SIZES,
        "corpus_sha256": "a" * 64,
    }
    options.update(overrides)
    return build_split_corpus(records, **options)


def test_default_sizes_partition_every_patient_once() -> None:
    """620 patients fill 200/300/60 and leave 60 in the pool."""
    patients = [f"pat-{index:06d}" for index in range(620)]

    assignment = assign_splits(patients, seed=SEED)

    assert {split: len(assignment.patients[split]) for split in SPLIT_ORDER} == {
        SplitName.DEV: 200,
        SplitName.CALIBRATION: 300,
        SplitName.GOLDEN: 60,
        SplitName.POOL: 60,
    }
    members = assignment.all_patients()
    assert len(members) == len(set(members)) == len(patients)
    assert set(members) == set(patients)
    assert sum(DEFAULT_SPLIT_SIZES.values()) == 560


def test_assignment_is_order_independent_and_seeded() -> None:
    """Reversing the input changes nothing; changing the seed does."""
    patients = [f"pat-{index:06d}" for index in range(20)]

    first = assign_splits(patients, seed=SEED, sizes=SMALL_SIZES)
    reversed_input = assign_splits(
        list(reversed(patients)), seed=SEED, sizes=SMALL_SIZES
    )
    other_seed = assign_splits(patients, seed=SEED + 1, sizes=SMALL_SIZES)

    assert first.patients == reversed_input.patients
    assert first.patients != other_seed.patients


def test_duplicate_or_short_patient_list_fails_loudly() -> None:
    """A duplicate id or too few patients cannot satisfy the contract."""
    with pytest.raises(SplitError, match="duplicate patient"):
        assign_splits(["pat-1", "pat-1", "pat-2"], seed=SEED, sizes=SMALL_SIZES)

    with pytest.raises(SplitError, match="cannot fill"):
        assign_splits(["pat-1", "pat-2"], seed=SEED, sizes=SMALL_SIZES)


def test_build_keeps_every_patient_in_one_split() -> None:
    """The manifests are disjoint by patient id and the helper checks it."""
    records = load_records()

    corpus = build(records)
    verify_splits(corpus.manifests)

    seen: set[str] = set()
    for split in SPLIT_ORDER:
        manifest = corpus.manifests[split]
        assert manifest.patient_count == len(corpus.assignment.patients[split])
        assert not seen & set(manifest.patient_ids)
        seen |= set(manifest.patient_ids)
        for document in manifest.documents:
            assert document.patient_id in manifest.patient_ids
    assert seen == set(records)

    # Both language variants follow their patient into the same split.
    for split in SPLIT_ORDER:
        manifest = corpus.manifests[split]
        expected = {
            document_id_for(patient_id, language)
            for patient_id in manifest.patient_ids
            for language in (Language.ES, Language.EN)
        }
        assert {document.document_id for document in manifest.documents} == expected


def test_build_uses_one_degradation_config_across_splits() -> None:
    """Every manifest names the same config, seeds and provenance."""
    corpus = build(load_records())
    first = corpus.manifests[SplitName.DEV]

    for split in SPLIT_ORDER:
        manifest = corpus.manifests[split]
        assert manifest.degradation == first.degradation
        assert manifest.degradation_seed == first.degradation_seed == SEED
        assert manifest.render_seed == first.render_seed == SEED
        assert manifest.seed == first.seed == SEED
        assert manifest.split_seed == first.split_seed
        assert manifest.generator == "tietai-synthea"
        assert manifest.generator_version == "1.5.0"
        assert manifest.corpus_sha256 == "a" * 64


def test_degradation_ignores_the_split_label() -> None:
    """A different split seed moves patients but never changes their noise."""
    records = load_records()
    first = build(records, split_seed=1)
    second = build(records, split_seed=2)

    def degraded_hashes(corpus) -> dict[str, str]:
        return {
            document.document_id: document.degraded_sha256
            for split in SPLIT_ORDER
            for document in corpus.manifests[split].documents
        }

    def membership(corpus) -> dict[str, SplitName]:
        return {
            patient_id: split
            for split in SPLIT_ORDER
            for patient_id in corpus.manifests[split].patient_ids
        }

    assert membership(first) != membership(second)
    assert degraded_hashes(first) == degraded_hashes(second)


def test_write_emits_manifest_texts_and_ground_truth(tmp_path: Path) -> None:
    """Each document artifact carries both variants and its transform log."""
    corpus = build(load_records())
    out = tmp_path / "splits"

    corpus.write(out)

    for split in SPLIT_ORDER:
        manifest_path = out / split.value / "manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert payload["split"] == split.value

        manifest = corpus.manifests[split]
        for document in corpus.documents[split]:
            artifact = json.loads(
                (out / split.value / document.artifact_path).read_text(encoding="utf-8")
            )
            assert artifact["patient_id"] == document.patient_id
            assert artifact["language"] == document.language.value
            assert artifact["clean_text"] == document.clean.text
            assert artifact["degraded_text"] == document.degraded.text
            assert artifact["ground_truth"]["document_id"] == document.document_id
            assert len(artifact["clean_fields"]) == len(document.clean.fields)
            assert len(artifact["degraded_fields"]) == len(document.degraded.fields)
            assert all(
                field["presence"] == "present" for field in artifact["clean_fields"]
            )
            assert artifact["degradation"]["document_id"] == document.document_id
            assert artifact["degradation"]["config"] == manifest.degradation.model_dump(
                mode="json"
            )

        for entry in manifest.documents:
            artifact = json.loads(
                (out / split.value / entry.artifact).read_text(encoding="utf-8")
            )
            assert entry.clean_sha256 == sha256_text(artifact["clean_text"])
            assert entry.ground_truth_sha256 == canonical_digest(
                artifact["ground_truth"]
            )
            assert entry.clean_fields_sha256 == field_log_digest(
                artifact["clean_fields"]
            )
            assert entry.degraded_fields_sha256 == field_log_digest(
                artifact["degraded_fields"]
            )
            assert entry.degraded_sha256 == sha256_text(artifact["degraded_text"])
            assert [item.model_dump(mode="json") for item in entry.transforms] == (
                artifact["degradation"]["transforms"]
            )


def test_write_refuses_to_replace_without_force(tmp_path: Path) -> None:
    """A second build over an existing manifest fails unless forced."""
    corpus = build(load_records())
    out = tmp_path / "splits"
    corpus.write(out)

    with pytest.raises(SplitError, match="force"):
        corpus.write(out)

    corpus.write(out, force=True)


def test_cli_builds_and_writes_a_small_corpus(tmp_path: Path) -> None:
    """``eval splits`` runs end to end from a bundle directory."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    corpus_dir = tmp_path / "corpus"
    fhir_dir = corpus_dir / "fhir"
    fhir_dir.mkdir(parents=True)
    resources = [
        payload["patient"],
        *payload["conditions"],
        *payload["medication_requests"],
        *payload["allergy_intolerances"],
    ]
    bundle = {
        "resourceType": "Bundle",
        "entry": [{"resource": item} for item in resources],
    }
    for index in range(6):
        (fhir_dir / f"pat-{index:06d}.json").write_text(
            json.dumps(bundle), encoding="utf-8"
        )
    (corpus_dir / "manifest.json").write_text(
        json.dumps(
            {
                "generator": "tietai-synthea",
                "version": "1.5.0",
                "parameters": {"seed": SEED},
                "patients": 6,
                "corpus_sha256": "b" * 64,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "splits"

    code = main(
        [
            "splits",
            "--corpus",
            str(corpus_dir),
            "--out",
            str(out),
            "--size",
            "dev=2",
            "--size",
            "calibration=2",
            "--size",
            "golden=1",
        ]
    )

    assert code == 0
    for split in SPLIT_ORDER:
        assert (out / split.value / "manifest.json").exists()
    manifest = json.loads((out / "dev" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["patient_ids"]
