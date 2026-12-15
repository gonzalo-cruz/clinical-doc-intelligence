"""Tests for the FR-04 local-run acceptance checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cdi.degrade import DegradationConfig
from cdi.eval.local_run import (
    LocalRunError,
    check_run_coverage,
    compare_run_contract,
)

HASH = "a" * 64


def _write_split(
    tmp_path: Path, ids: tuple[str, ...] = ("syn-es-1", "syn-es-2")
) -> Path:
    """Write a minimal but valid dev split manifest."""
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    payload = {
        "split": "dev",
        "document_type": "Discharge Summary",
        "generator": "synthea",
        "generator_version": "1.5.0",
        "seed": 1,
        "split_seed": 1,
        "render_seed": 1,
        "degradation_seed": 7,
        "languages": ["es"],
        "degradation": DegradationConfig(seed=7).model_dump(mode="json"),
        "patient_ids": [f"p{index}" for index in range(len(ids))],
        "documents": [
            {
                "document_id": document_id,
                "patient_id": f"p{index}",
                "language": "es",
                "render_seed": 1,
                "clean_sha256": HASH,
                "degraded_sha256": HASH,
                "ground_truth_sha256": HASH,
                "clean_fields_sha256": HASH,
                "degraded_fields_sha256": HASH,
                "artifact": f"documents/{document_id}.json",
            }
            for index, document_id in enumerate(ids)
        ],
    }
    (split_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return split_dir


def _write_run(
    tmp_path: Path,
    *,
    run_id: str = "llm-dev-local",
    split: str = "dev",
    variants: tuple[str, ...] = ("clean", "degraded"),
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a prediction-run skeleton with the given variants."""
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    manifest = {
        "run_id": run_id,
        "split": split,
        "regime": "sampling",
        "predictor": "litellm:hosted_vllm/qwen",
        "variants": list(variants),
        "metadata": metadata
        or {
            "prompt_version": "v1",
            "extractor": "llm-v0",
            "max_retries": "2",
            "self_correction": "on",
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for variant in variants:
        (run_dir / variant).mkdir()
    return run_dir


def _write_validity(run_dir: Path, failures: list[dict[str, str]]) -> None:
    """Write the schema-validity report beside a run."""
    payload = {"documents": 4, "valid": 3, "failures": failures}
    (run_dir / "schema_validity.json").write_text(json.dumps(payload), encoding="utf-8")


def _predict(run_dir: Path, variant: str, document_id: str) -> None:
    """Create the prediction file the coverage check counts."""
    (run_dir / variant / f"{document_id}.json").write_text("{}", encoding="utf-8")


def test_coverage_counts_predictions_and_recorded_failures(tmp_path: Path) -> None:
    """A failure is coverage, not a hole."""
    split_dir = _write_split(tmp_path)
    run_dir = _write_run(tmp_path)
    _predict(run_dir, "clean", "syn-es-1")
    _predict(run_dir, "clean", "syn-es-2")
    _predict(run_dir, "degraded", "syn-es-1")
    _write_validity(
        run_dir,
        [{"document_id": "syn-es-2", "variant": "degraded", "reason": "bad"}],
    )

    coverage = check_run_coverage(split_dir, run_dir)

    assert coverage.complete is True
    assert coverage.expected == 4
    assert coverage.predicted == 3
    assert coverage.failed == 1
    assert coverage.missing == ()


def test_coverage_flags_a_document_neither_predicted_nor_failed(
    tmp_path: Path,
) -> None:
    """A dropped document makes the acceptance claim false."""
    split_dir = _write_split(tmp_path)
    run_dir = _write_run(tmp_path)
    _predict(run_dir, "clean", "syn-es-1")
    _predict(run_dir, "clean", "syn-es-2")
    _predict(run_dir, "degraded", "syn-es-1")
    _write_validity(run_dir, [])

    coverage = check_run_coverage(split_dir, run_dir)

    assert coverage.complete is False
    assert coverage.missing == (("syn-es-2", "degraded"),)


def test_coverage_flags_unknown_and_overlapping_documents(tmp_path: Path) -> None:
    """A run cannot claim a document twice or invent one."""
    split_dir = _write_split(tmp_path, ids=("syn-es-1",))
    run_dir = _write_run(tmp_path)
    _predict(run_dir, "clean", "syn-es-1")
    _predict(run_dir, "clean", "syn-es-unknown")
    _write_validity(
        run_dir,
        [
            {"document_id": "syn-es-1", "variant": "clean", "reason": "bad"},
            {"document_id": "syn-es-1", "variant": "degraded", "reason": "bad"},
        ],
    )

    coverage = check_run_coverage(split_dir, run_dir)

    assert coverage.complete is False
    assert coverage.overlap == (("syn-es-1", "clean"),)
    assert coverage.unknown == (("syn-es-unknown", "clean"),)


def test_missing_validity_file_is_an_error_not_a_green_run(tmp_path: Path) -> None:
    """Without the validity report coverage cannot be proven."""
    split_dir = _write_split(tmp_path)
    run_dir = _write_run(tmp_path)

    with pytest.raises(LocalRunError, match="missing file"):
        check_run_coverage(split_dir, run_dir)


def test_contract_matches_same_split_prompt_and_correction_settings(
    tmp_path: Path,
) -> None:
    """The model is the only field allowed to differ."""
    local = _write_run(tmp_path, run_id="llm-dev-local")
    frontier = _write_run(tmp_path, run_id="llm-dev-frontier")

    contract = compare_run_contract(local, frontier)

    assert contract.matches is True
    assert contract.mismatches == ()


def test_contract_flags_a_prompt_or_split_change(tmp_path: Path) -> None:
    """A different prompt or split makes the two runs incomparable."""
    local = _write_run(
        tmp_path,
        run_id="llm-dev-local",
        split="calibration",
        metadata={
            "prompt_version": "v2",
            "extractor": "llm-v0",
            "max_retries": "2",
            "self_correction": "on",
        },
    )
    frontier = _write_run(tmp_path, run_id="llm-dev-frontier")

    contract = compare_run_contract(local, frontier)

    assert contract.matches is False
    assert [item.field for item in contract.mismatches] == ["split", "prompt_version"]


def test_verify_script_writes_the_report_and_exits_zero(tmp_path: Path) -> None:
    """The script is the reproducible command behind the acceptance claim."""
    import verify_local_run

    split_dir = _write_split(tmp_path)
    run_dir = _write_run(tmp_path)
    frontier = _write_run(tmp_path, run_id="llm-dev-frontier")
    for document_id in ("syn-es-1", "syn-es-2"):
        _predict(run_dir, "clean", document_id)
    _predict(run_dir, "degraded", "syn-es-1")
    _write_validity(
        run_dir,
        [{"document_id": "syn-es-2", "variant": "degraded", "reason": "bad"}],
    )
    out = tmp_path / "coverage.json"

    code = verify_local_run.main(
        [
            "--split-dir",
            str(split_dir),
            "--run-dir",
            str(run_dir),
            "--frontier-run",
            str(frontier),
            "--out",
            str(out),
            "--log-level",
            "ERROR",
        ]
    )

    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["coverage"]["complete"] is True
    assert payload["contract"]["matches"] is True
