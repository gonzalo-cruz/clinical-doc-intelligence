"""Tests for the B1–B3 baseline table (F3-06).

The script is a measurement aid, so the tests pin the arithmetic that a quiet
bug would corrupt — macro F1, the paired document draw, and the interval — plus
one end-to-end table built from the hand-written fixture. No provider is called.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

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
from cdi.eval.predictions import Variant
from cdi.eval.scoring import Tally, macro_metrics, summarise
from cdi.eval.splits import SplitCorpus, SplitName, build_split_corpus
from cdi.extract import ClinicalRecord, FieldKey, Presence, ResourceType
from cdi.render.terms import condition_display

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "baseline_table.py"
_FIXTURES = Path(__file__).parent / "fixtures"
_SEED = 20260101
_SMALL_SIZES = {
    SplitName.DEV: 2,
    SplitName.CALIBRATION: 2,
    SplitName.GOLDEN: 1,
}


def _load_module():
    """Import ``scripts/baseline_table.py`` without a package on the path."""
    spec = importlib.util.spec_from_file_location("baseline_table", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


baseline_table = _load_module()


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


def _prediction_payload(built, variant: Variant) -> dict:
    """Return a perfect extraction for one document variant."""
    if variant is Variant.CLEAN:
        labels = {
            field.key: (Presence.PRESENT, field.span) for field in built.clean.fields
        }
    else:
        labels = {
            field.key: (field.presence, field.span) for field in built.degraded.fields
        }
    fields = []
    for row in built.ground_truth.fields:
        key = (row.resource_type, row.field_path, row.occurrence_index)
        entry = {
            "resource_type": row.resource_type.value,
            "field_path": row.field_path,
            "occurrence_index": row.occurrence_index,
            "presence": row.presence.value,
        }
        if row.presence is Presence.PRESENT:
            presence, span = labels[key]
            entry["presence"] = presence.value
            if span is not None:
                value = row.value
                if (
                    row.resource_type is ResourceType.CONDITION
                    and row.field_path == "code"
                    and row.value is not None
                ):
                    value = condition_display(row.value, row.display, built.language)
                entry["value"] = value
                entry["evidence"] = {
                    "text": span.text,
                    "start": span.start,
                    "end": span.end,
                }
        fields.append(entry)
    return {
        "document_id": built.document_id,
        "language": built.language.value,
        "fields": fields,
    }


def _write_run(
    run_dir: Path,
    corpus: SplitCorpus,
    *,
    split: SplitName,
    run_id: str,
    documents: int | None = None,
) -> None:
    """Write a perfect prediction run, optionally limited to the first notes."""
    (run_dir / "manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "split": split.value,
                "regime": "replay",
                "predictor": "test",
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
                json.dumps(_prediction_payload(built, variant)), encoding="utf-8"
            )


def test_macro_f1_matches_the_scoring_module() -> None:
    """The table's macro F1 uses the harness arithmetic, not a second formula."""
    first = FieldKey(ResourceType.PATIENT, "name")
    second = FieldKey(ResourceType.CONDITION, "code")
    columns = {
        first: (
            baseline_table.FieldCounts(stated=4, predicted=5, correct=4),
            baseline_table.FieldCounts(stated=4, predicted=4, correct=2),
        ),
        second: (
            baseline_table.FieldCounts(stated=2, predicted=2, correct=2),
            baseline_table.FieldCounts(stated=2, predicted=2, correct=1),
        ),
    }
    tallies = {
        first: Tally(gt_stated=8, predicted_present=9, correct=6),
        second: Tally(gt_stated=4, predicted_present=4, correct=3),
    }
    expected = macro_metrics(summarise({key: row}) for key, row in tallies.items()).f1
    observed = baseline_table._macro_f1([first, second], columns, [1, 1])
    assert observed == expected


def test_deltas_are_paired_by_document_draw() -> None:
    """Each delta subtracts the same bootstrap draw, never two samples."""
    stats = {
        Variant.CLEAN: {"doc": baseline_table.DocumentStats(fields=10, covered=5)},
        Variant.DEGRADED: {"doc": baseline_table.DocumentStats(fields=10, covered=5)},
    }
    source = baseline_table.RowInput(
        name="B1",
        adds="",
        run_id="b1",
        predictor="test",
        review_policy=False,
        macro={Variant.CLEAN: {}, Variant.DEGRADED: {}},
        stats=stats,
        missing={},
    )
    target_stats = {
        Variant.CLEAN: {"doc": baseline_table.DocumentStats(fields=10, covered=7)},
        Variant.DEGRADED: {"doc": baseline_table.DocumentStats(fields=10, covered=8)},
    }
    target = baseline_table.RowInput(
        name="B2",
        adds="",
        run_id="b2",
        predictor="test",
        review_policy=False,
        macro={Variant.CLEAN: {}, Variant.DEGRADED: {}},
        stats=target_stats,
        missing={},
    )
    sampled = {
        ("B1", Variant.CLEAN): {"coverage": [0.5, 0.6]},
        ("B2", Variant.CLEAN): {"coverage": [0.7, 0.9]},
        ("B1", Variant.DEGRADED): {"coverage": [0.5, 0.5]},
        ("B2", Variant.DEGRADED): {"coverage": [0.8, 0.9]},
    }

    deltas = baseline_table._deltas([source, target], sampled, ["doc"], [], {})

    clean = next(
        row
        for row in deltas
        if row["from"] == "B1"
        and row["to"] == "B2"
        and row["variant"] == "clean"
        and row["metric"] == "coverage"
    )
    assert clean["estimate_pp"] == pytest.approx(20.0)
    assert clean["ci_low_pp"] == pytest.approx(20.25)
    assert clean["ci_high_pp"] == pytest.approx(29.75)


def test_build_table_writes_three_paired_rows(tmp_path: Path) -> None:
    """B1–B3 share the split's documents and produce paired deltas."""
    corpus, dev_dir, calibration_dir = _make_split(tmp_path)
    b1_run = tmp_path / "b1"
    b2_run = tmp_path / "b2"
    calibration_run = tmp_path / "calibration"
    _write_run(b1_run, corpus, split=SplitName.DEV, run_id="b1", documents=1)
    _write_run(b2_run, corpus, split=SplitName.DEV, run_id="b2")
    _write_run(
        calibration_run, corpus, split=SplitName.CALIBRATION, run_id="calibration"
    )

    table = baseline_table.build_table(
        dev_dir,
        b1_run,
        b2_run,
        calibration_dir,
        calibration_run,
        resamples=20,
    )

    assert table["documents"] == 4
    assert [row["name"] for row in table["rows"]] == ["B1", "B2", "B3"]
    assert table["rows"][0]["missing"]["degraded"] == 3
    assert table["rows"][1]["missing"]["degraded"] == 0
    assert table["rows"][2]["review_policy"] is True

    changes = {(row["from"], row["to"]) for row in table["deltas"]}
    assert ("B1", "B2") in changes
    assert ("B2", "B3") in changes

    b2_degraded = table["rows"][1]["variants"]["degraded"]["coverage"]["estimate"]
    b3_degraded = table["rows"][2]["variants"]["degraded"]["coverage"]["estimate"]
    assert b3_degraded >= b2_degraded
