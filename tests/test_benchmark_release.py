"""Tests for the frozen benchmark release and its evaluator (F3-13).

The acceptance criterion is that someone else can run the baseline table, so the
tests pin the two halves of that promise: a release verifies every file it
ships, and the evaluator rebuilds the published table bit-for-bit. Tampering
with an input or with the published table must stop the run, never shrink it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cdi.conformal import fit_calibration, load_run
from cdi.degrade import (
    CaptureConfig,
    DegradationConfig,
    EncodingConfig,
    LayoutConfig,
    LexicalConfig,
    NegationConfig,
    RedundancyConfig,
    StructuralLossConfig,
)
from cdi.eval import benchmark
from cdi.eval.baseline_table import build_table
from cdi.eval.predictions import Variant
from cdi.eval.splits import SplitCorpus, SplitName, build_split_corpus
from cdi.extract import ClinicalRecord

_FIXTURES = Path(__file__).parent / "fixtures"
_RELEASE = Path(__file__).resolve().parents[1] / "evals" / "benchmark" / "v0.1"
_SEED = 20260101
_SMALL_SIZES = {
    SplitName.DEV: 2,
    SplitName.CALIBRATION: 2,
    SplitName.GOLDEN: 1,
}


def _quiet_degradation() -> DegradationConfig:
    """Return a config with every degradation class disabled."""
    return DegradationConfig(
        seed=_SEED,
        lexical=LexicalConfig(enabled=False),
        negation=NegationConfig(enabled=False),
        redundancy=RedundancyConfig(enabled=False),
        layout=LayoutConfig(enabled=False),
        capture=CaptureConfig(enabled=False),
        encoding=EncodingConfig(enabled=False),
        structural_loss=StructuralLossConfig(enabled=False),
    )


def _make_split(tmp_path: Path) -> tuple[SplitCorpus, Path, Path]:
    """Build the small split tree and return the corpus and both split dirs."""
    payload = json.loads(
        (_FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    record = ClinicalRecord.model_validate(payload)
    records = {f"pat-{index:06d}": record for index in range(6)}
    corpus = build_split_corpus(
        records,
        seed=_SEED,
        generator="tietai-synthea",
        generator_version="1.5.0",
        sizes=_SMALL_SIZES,
        corpus_sha256="a" * 64,
        degradation=_quiet_degradation(),
    )
    out = tmp_path / "splits"
    corpus.write(out)
    return (
        corpus,
        out / SplitName.DEV.value,
        out / SplitName.CALIBRATION.value,
    )


def _write_run(
    run_dir: Path,
    corpus: SplitCorpus,
    *,
    split: SplitName,
    run_id: str,
    documents: int | None = None,
) -> None:
    """Write a run of empty extractions; every field is a miss, which is enough.

    The test is about packaging and reproducibility, not about accuracy: an
    empty extraction is a valid :class:`~cdi.extract.DocumentExtraction`, so the
    same scorer runs without a provider.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "split": split.value,
                "regime": "replay",
                "predictor": "test-empty",
                "variants": [variant.value for variant in Variant],
            }
        ),
        encoding="utf-8",
    )
    built_documents = corpus.documents[split]
    if documents is not None:
        built_documents = built_documents[:documents]
    for built in built_documents:
        for variant in Variant:
            path = run_dir / variant.value / f"{built.document_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "document_id": built.document_id,
                        "language": built.language.value,
                        "fields": [],
                    }
                ),
                encoding="utf-8",
            )


def _build(tmp_path: Path, *, patients: int = 2) -> Path:
    """Build a release from the small split and return its directory."""
    corpus, dev_dir, calibration_dir = _make_split(tmp_path)
    b1_run = tmp_path / "b1"
    b2_run = tmp_path / "b2"
    calibration_run = tmp_path / "calibration"
    _write_run(b1_run, corpus, split=SplitName.DEV, run_id="b1", documents=1)
    _write_run(b2_run, corpus, split=SplitName.DEV, run_id="b2")
    _write_run(
        calibration_run, corpus, split=SplitName.CALIBRATION, run_id="calibration"
    )
    release_dir = tmp_path / "release"
    benchmark.build_release(
        release_dir,
        split_dir=dev_dir,
        b1_run=b1_run,
        b2_run=b2_run,
        calibration_split_dir=calibration_dir,
        calibration_run=calibration_run,
        patients=patients,
        resamples=10,
        created="2026-01-01T00:00:00+00:00",
    )
    return release_dir


def test_committed_release_runs_offline() -> None:
    """The shipped v0.1 release verifies and rebuilds its table with no providers."""
    evaluation = benchmark.evaluate_release(_RELEASE)

    assert evaluation.table["documents"] == 40
    assert evaluation.table["alpha"] == 0.1
    assert "| B3 |" in evaluation.markdown


def test_release_slices_by_patient_and_verifies(tmp_path: Path) -> None:
    """A built release holds the first patients, the runs and a full file list."""
    release_dir = _build(tmp_path, patients=1)
    manifest = benchmark.verify_release(release_dir)

    assert manifest.patients == 1
    assert manifest.documents == 2
    assert manifest.alpha == 0.1
    assert manifest.source["package_version"]
    assert {entry.path for entry in manifest.files} >= {
        benchmark.CALIBRATION_NAME,
        benchmark.TABLE_JSON,
        benchmark.TABLE_MD,
    }
    release = benchmark.load_release(release_dir)
    split = json.loads((release.split_dir / "manifest.json").read_text())
    assert len(split["patient_ids"]) == 1
    assert len(split["documents"]) == 2
    assert release.calibration().alpha == 0.1
    sliced_b1 = json.loads((release.b1_run / "manifest.json").read_text())
    assert sliced_b1["run_id"] == "benchmark-0.1-b1"
    assert sliced_b1["metadata"]["slice_patients"] == "1"


def test_evaluator_rebuilds_the_published_table(tmp_path: Path) -> None:
    """The evaluator reproduces the committed table and prints Markdown."""
    release_dir = _build(tmp_path)
    evaluation = benchmark.evaluate_release(release_dir)

    published = json.loads((release_dir / benchmark.TABLE_JSON).read_text())
    assert evaluation.table == published
    assert evaluation.table["documents"] == 4
    assert evaluation.markdown.startswith("# Baselines B1–B3")


def test_artifact_and_run_calibration_score_identically(tmp_path: Path) -> None:
    """A frozen artifact is a faithful substitute for the calibration run."""
    corpus, dev_dir, calibration_dir = _make_split(tmp_path)
    b1_run = tmp_path / "b1"
    b2_run = tmp_path / "b2"
    calibration_run = tmp_path / "calibration"
    _write_run(b1_run, corpus, split=SplitName.DEV, run_id="b1")
    _write_run(b2_run, corpus, split=SplitName.DEV, run_id="b2")
    _write_run(
        calibration_run, corpus, split=SplitName.CALIBRATION, run_id="calibration"
    )

    ground_truth, run, predictions = load_run(calibration_dir, calibration_run)
    artifact = fit_calibration(ground_truth, run, predictions, alpha=0.1)
    from_run = build_table(
        dev_dir, b1_run, b2_run, calibration_dir, calibration_run, resamples=10
    )
    from_artifact = build_table(
        dev_dir,
        b1_run,
        b2_run,
        calibration_artifact=artifact,
        resamples=10,
    )

    assert from_run == from_artifact


def test_verify_rejects_a_changed_file(tmp_path: Path) -> None:
    """Editing one release file stops verification with its path."""
    release_dir = _build(tmp_path)
    target = release_dir / "runs" / "b1" / "clean"
    victim = next(target.glob("*.json"))
    victim.write_text(victim.read_text() + "\n", encoding="utf-8")

    with pytest.raises(
        benchmark.BenchmarkError, match=str(victim.relative_to(release_dir))
    ):
        benchmark.verify_release(release_dir)


def test_verify_rejects_an_unlisted_file(tmp_path: Path) -> None:
    """A stray file is a different benchmark, not a harmless extra."""
    release_dir = _build(tmp_path)
    (release_dir / "notes.txt").write_text("extra", encoding="utf-8")

    with pytest.raises(benchmark.BenchmarkError, match="does not list"):
        benchmark.verify_release(release_dir)


def _rebind(release_dir: Path, relative: str) -> None:
    """Recompute one file's manifest entry, as a careless editor would."""
    manifest = json.loads((release_dir / benchmark.RELEASE_MANIFEST).read_text())
    for entry in manifest["files"]:
        if entry["path"] == relative:
            entry["sha256"] = benchmark.sha256_file(release_dir / relative)
            entry["bytes"] = (release_dir / relative).stat().st_size
    (release_dir / benchmark.RELEASE_MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_evaluator_refuses_a_different_published_table(tmp_path: Path) -> None:
    """A table that no longer matches the inputs is an error, not a number."""
    release_dir = _build(tmp_path)
    table = json.loads((release_dir / benchmark.TABLE_JSON).read_text())
    table["documents"] = 999
    (release_dir / benchmark.TABLE_JSON).write_text(
        json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _rebind(release_dir, benchmark.TABLE_JSON)

    with pytest.raises(benchmark.BenchmarkError, match="does not match"):
        benchmark.evaluate_release(release_dir)


def test_evaluator_refuses_a_different_published_markdown(tmp_path: Path) -> None:
    """A renderer change is caught even when the table JSON is unchanged."""
    release_dir = _build(tmp_path)
    markdown_path = release_dir / benchmark.TABLE_MD
    markdown_path.write_text(
        markdown_path.read_text(encoding="utf-8") + "\nstale note\n",
        encoding="utf-8",
    )
    _rebind(release_dir, benchmark.TABLE_MD)

    with pytest.raises(benchmark.BenchmarkError, match="Markdown"):
        benchmark.evaluate_release(release_dir)


def test_missing_run_manifest_is_named_before_scoring(tmp_path: Path) -> None:
    """A stripped run fails verification with a precise message, not a traceback."""
    release_dir = _build(tmp_path)
    (release_dir / "runs" / "b1" / "manifest.json").unlink()
    manifest = json.loads((release_dir / benchmark.RELEASE_MANIFEST).read_text())
    manifest["files"] = [
        entry for entry in manifest["files"] if entry["path"] != "runs/b1/manifest.json"
    ]
    (release_dir / benchmark.RELEASE_MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(benchmark.BenchmarkError, match="b1"):
        benchmark.load_release(release_dir)


def test_build_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    """Rebuilding a release by accident is not allowed."""
    release_dir = _build(tmp_path)
    corpus, dev_dir, calibration_dir = _make_split(tmp_path / "other")
    b1_run = tmp_path / "other" / "b1"
    b2_run = tmp_path / "other" / "b2"
    calibration_run = tmp_path / "other" / "calibration"
    _write_run(b1_run, corpus, split=SplitName.DEV, run_id="b1")
    _write_run(b2_run, corpus, split=SplitName.DEV, run_id="b2")
    _write_run(
        calibration_run, corpus, split=SplitName.CALIBRATION, run_id="calibration"
    )

    with pytest.raises(benchmark.BenchmarkError, match="already exists"):
        benchmark.build_release(
            release_dir,
            split_dir=dev_dir,
            b1_run=b1_run,
            b2_run=b2_run,
            calibration_split_dir=calibration_dir,
            calibration_run=calibration_run,
            patients=1,
            resamples=10,
        )
