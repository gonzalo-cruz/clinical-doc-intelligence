"""Tests for the sampling-study noise estimator (FE-10).

The script is a measurement aid, so its tests pin the arithmetic and the
agreement counting — the two places where a quiet bug would corrupt a reported
number — without ever calling a provider.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from cdi.eval.predictions import Variant
from cdi.extract import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
)

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sampling_study.py"


def _load_module():
    """Import ``scripts/sampling_study.py`` without a package on the path."""
    spec = importlib.util.spec_from_file_location("sampling_study", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


study = _load_module()


def _field(
    *,
    resource_type: str = "Patient",
    field_path: str = "name",
    occurrence: int = 0,
    presence: Presence = Presence.PRESENT,
    value: str | None = "Ana  Gil",
    span: tuple[int, int] = (0, 5),
) -> ExtractedField:
    """Build one valid extracted field for agreement tests."""
    return ExtractedField(
        resource_type=resource_type,
        field_path=field_path,
        occurrence_index=occurrence,
        presence=presence,
        value=value,
        evidence=None
        if value is None
        else EvidenceSpan(start=span[0], end=span[1], text="abcde"),
    )


def _write_run(
    run_dir: Path,
    *,
    run_id: str,
    fields_by_document: dict[str, list[ExtractedField]],
    variant: Variant = Variant.CLEAN,
) -> Path:
    """Write a minimal prediction run with the given documents and fields."""
    run_dir.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "split": "dev",
        "regime": "sampling",
        "predictor": "test",
        "variants": [variant.value],
        "metadata": {},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    variant_dir = run_dir / variant.value
    variant_dir.mkdir()
    for document_id, fields in fields_by_document.items():
        extraction = DocumentExtraction(
            document_id=document_id,
            language=Language.ES,
            fields=fields,
        )
        (variant_dir / f"{document_id}.json").write_text(
            extraction.model_dump_json(indent=2), encoding="utf-8"
        )
    return run_dir


def test_describe_reports_mean_sample_sd_and_spread() -> None:
    """The noise summary uses the sample SD over the runs, not the population SD."""
    stats = study.describe([0.40, 0.44, 0.42])

    assert stats.mean == pytest.approx(0.42)
    assert stats.sd == pytest.approx(0.02)
    assert stats.spread == pytest.approx(0.04)
    assert stats.minimum == 0.40
    assert stats.maximum == 0.44
    assert stats.values == (0.40, 0.44, 0.42)


def test_describe_rejects_an_empty_series() -> None:
    """A metric without a value must not silently become zero."""
    with pytest.raises(ValueError):
        study.describe([])


def test_field_signature_normalises_case_and_whitespace() -> None:
    """Cosmetic formatting is not provider noise; an accent change is."""
    assert study.field_signature(_field(value="Ana  Gil")) == study.field_signature(
        _field(value="ana gil")
    )
    assert study.field_signature(_field(value="Ana Gil")) != study.field_signature(
        _field(value="Ana Gíl")
    )


def test_compare_documents_counts_claim_and_value_disagreements(
    tmp_path: Path,
) -> None:
    """Missing claims and differing values are counted apart."""
    stable = _field(field_path="name")
    drifted = _field(field_path="gender", value="female")
    drifted_other = _field(field_path="gender", value="male")
    absent = _field(field_path="birthDate", presence=Presence.ABSENT, value=None)
    present = _field(field_path="birthDate", value="1962-03-14")

    run_one = _write_run(
        tmp_path / "r1",
        run_id="r1",
        fields_by_document={"doc-a": [stable, drifted, absent]},
    )
    run_two = _write_run(
        tmp_path / "r2",
        run_id="r2",
        fields_by_document={"doc-a": [stable, drifted_other, present]},
    )

    documents, fields = study.compare_documents(
        [run_one, run_two], Variant.CLEAN, ["doc-a", "doc-b"]
    )

    assert documents.documents == 2
    assert documents.valid_in_all == 1
    assert documents.validity_flips == 0
    assert documents.invalid_in_all == 1
    assert documents.identical_in_all == 0
    assert fields.documents == 1
    assert fields.instances == 3
    assert fields.stable == 1
    assert fields.claim_disagreements == 0
    assert fields.value_disagreements == 2
    assert fields.presence_disagreements == 1
    assert (
        fields.stable + fields.claim_disagreements + fields.value_disagreements
        == fields.instances
    )


def test_compare_documents_sees_a_claim_only_one_run_made(tmp_path: Path) -> None:
    """A field present in one run and silently dropped by another is a claim flip."""
    shared = _field(field_path="name")
    extra = _field(field_path="gender", value="female")
    run_one = _write_run(
        tmp_path / "r1",
        run_id="r1",
        fields_by_document={"doc-a": [shared, extra]},
    )
    run_two = _write_run(
        tmp_path / "r2",
        run_id="r2",
        fields_by_document={"doc-a": [shared]},
    )

    _documents, fields = study.compare_documents(
        [run_one, run_two], Variant.CLEAN, ["doc-a"]
    )

    assert fields.instances == 2
    assert fields.stable == 1
    assert fields.claim_disagreements == 1


def test_identical_runs_report_full_agreement(tmp_path: Path) -> None:
    """Byte-identical predictions give a zero-noise read on every counter."""
    fields = [_field(field_path="name")]
    run_one = _write_run(
        tmp_path / "r1", run_id="r1", fields_by_document={"doc-a": fields}
    )
    run_two = _write_run(
        tmp_path / "r2", run_id="r2", fields_by_document={"doc-a": fields}
    )

    documents, agreement = study.compare_documents(
        [run_one, run_two], Variant.CLEAN, ["doc-a"]
    )

    assert documents.identical_in_all == 1
    assert agreement.stable == 1
    assert agreement.claim_disagreements == 0
    assert agreement.value_disagreements == 0
    assert agreement.evidence_disagreements == 0


def test_a_stable_value_with_another_span_is_reported(tmp_path: Path) -> None:
    """Same presence and value, different citation: stable extraction, moved span."""
    run_one = _write_run(
        tmp_path / "r1",
        run_id="r1",
        fields_by_document={"doc-a": [_field(field_path="name", span=(0, 5))]},
    )
    run_two = _write_run(
        tmp_path / "r2",
        run_id="r2",
        fields_by_document={"doc-a": [_field(field_path="name", span=(10, 15))]},
    )

    _documents, agreement = study.compare_documents(
        [run_one, run_two], Variant.CLEAN, ["doc-a"]
    )

    assert agreement.stable == 1
    assert agreement.value_disagreements == 0
    assert agreement.evidence_disagreements == 1


def test_collect_needs_at_least_two_runs(tmp_path: Path) -> None:
    """A single run has no spread to report, so it is refused."""
    with pytest.raises(ValueError, match="at least two runs"):
        study.collect([tmp_path / "only"], tmp_path, 1)
