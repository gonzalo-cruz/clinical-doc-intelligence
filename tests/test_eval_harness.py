"""End-to-end tests for the evaluation harness (FC-10).

The acceptance criterion is two-sided: a run must score from local files with
no network and produce markdown plus JSON, and malformed input must stop the
harness with a named error instead of shrinking the denominator. Both sides are
exercised here against a small split built from the hand-written fixture.
"""

from __future__ import annotations

import json
import logging
import socket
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
from cdi.eval.cli import main
from cdi.eval.harness import (
    HarnessError,
    evaluate,
    expected_fields,
    load_split_ground_truth,
    variant_tallies,
)
from cdi.eval.predictions import (
    PredictionError,
    Variant,
    document_path,
    load_extraction,
)
from cdi.eval.report import (
    MetricDelta,
    _format_delta,
    _table,
    render_markdown,
    write_report,
)
from cdi.eval.splits import (
    BuiltDocument,
    SplitCorpus,
    SplitName,
    build_split_corpus,
    canonical_digest,
    field_log_digest,
)
from cdi.extract import ClinicalRecord, Language, Presence, ResourceType
from cdi.render.terms import condition_display

FIXTURES = Path(__file__).parent / "fixtures"
SEED = 20260101
SMALL_SIZES = {
    SplitName.DEV: 2,
    SplitName.CALIBRATION: 2,
    SplitName.GOLDEN: 1,
}
RUN_ID = "test-run"


def only(**blocks: object) -> DegradationConfig:
    """Return a config with every class disabled except the given blocks."""
    defaults = {
        "lexical": LexicalConfig(enabled=False),
        "negation": NegationConfig(enabled=False),
        "redundancy": RedundancyConfig(enabled=False),
        "layout": LayoutConfig(enabled=False),
        "capture": CaptureConfig(enabled=False),
        "encoding": EncodingConfig(enabled=False),
        "structural_loss": StructuralLossConfig(enabled=False),
    }
    defaults.update(blocks)
    return DegradationConfig(seed=SEED, **defaults)


def quiet_degradation() -> DegradationConfig:
    """Return a config that applies no degradation, for exact-score tests."""
    return only()


def make_split(
    tmp_path: Path, degradation: DegradationConfig | None = None
) -> tuple[SplitCorpus, Path]:
    """Build and write the small split tree, returning the dev directory."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    record = ClinicalRecord.model_validate(payload)
    records = {f"pat-{index:06d}": record for index in range(6)}
    corpus = build_split_corpus(
        records,
        seed=SEED,
        generator="tietai-synthea",
        generator_version="1.5.0",
        sizes=SMALL_SIZES,
        corpus_sha256="a" * 64,
        degradation=degradation or quiet_degradation(),
    )
    out = tmp_path / "splits"
    corpus.write(out)
    return corpus, out / SplitName.DEV.value


def prediction_payload(built: BuiltDocument, variant: Variant) -> dict:
    """Return a perfect extraction for one document variant.

    Values come from the ground truth; evidence spans come from the renderer,
    so a perfect prediction is genuinely grounded rather than a copy of the
    ground truth with invented offsets.
    """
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


def write_run(
    run_dir: Path,
    corpus: SplitCorpus,
    *,
    variants: tuple[Variant, ...] = (Variant.CLEAN, Variant.DEGRADED),
    split: SplitName = SplitName.DEV,
    predictor: str = "test",
) -> None:
    """Write a prediction run that scores perfectly on the chosen split."""
    (run_dir / "manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": RUN_ID,
                "split": split.value,
                "regime": "replay",
                "predictor": predictor,
                "variants": [variant.value for variant in variants],
            }
        ),
        encoding="utf-8",
    )
    for built in corpus.documents[split]:
        for variant in variants:
            path = run_dir / variant.value / f"{built.document_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(prediction_payload(built, variant)), encoding="utf-8"
            )


def perfect_run(tmp_path: Path) -> tuple[SplitCorpus, Path, Path]:
    """Return the corpus, dev split directory and its perfect prediction run."""
    corpus, split_dir = make_split(tmp_path)
    run_dir = tmp_path / "run"
    write_run(run_dir, corpus)
    return corpus, split_dir, run_dir


def load_json(path: Path) -> dict:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    """Replace a JSON file in place."""
    path.write_text(json.dumps(payload), encoding="utf-8")


def rewrite_ground_truth_digest(
    split_dir: Path, document_id: str, ground_truth: dict
) -> None:
    """Update a manifest digest after deliberately editing ground truth."""
    manifest_path = split_dir / "manifest.json"
    manifest = load_json(manifest_path)
    entry = next(
        row for row in manifest["documents"] if row["document_id"] == document_id
    )
    entry["ground_truth_sha256"] = canonical_digest(ground_truth)
    write_json(manifest_path, manifest)


def rewrite_label_digest(
    split_dir: Path, document_id: str, variant: Variant, log: list[dict]
) -> None:
    """Update a manifest digest after deliberately editing a label log."""
    manifest_path = split_dir / "manifest.json"
    manifest = load_json(manifest_path)
    entry = next(
        row for row in manifest["documents"] if row["document_id"] == document_id
    )
    entry[f"{variant.value}_fields_sha256"] = field_log_digest(log)
    write_json(manifest_path, manifest)


def variant_report(report, variant: Variant):
    """Return one variant's report row."""
    return next(row for row in report.variants if row.variant is variant)


def field_row(report, variant: Variant, resource_type: ResourceType, path: str):
    """Return one field's summary inside a variant report."""
    row = variant_report(report, variant)
    return next(
        field
        for field in row.fields
        if field.resource_type == resource_type and field.field_path == path
    )


def test_perfect_run_scores_one_and_writes_both_reports(tmp_path: Path) -> None:
    """A correct run reads cached artifacts, scores 1.0 and emits JSON + markdown."""
    _, split_dir, run_dir = perfect_run(tmp_path)

    report = evaluate(split_dir, run_dir)

    assert report.split is SplitName.DEV
    assert [row.variant for row in report.variants] == [
        Variant.CLEAN,
        Variant.DEGRADED,
    ]
    for row in report.variants:
        assert row.documents_expected == 4
        assert row.documents_scored == 4
        assert row.documents_missing == []
        assert row.summary.gt_stated > 0
        assert row.summary.correct == row.summary.gt_stated
        assert row.summary.f1 == 1.0
        assert row.summary.presence_accuracy == 1.0
        assert row.summary.critical_miss == 0.0
        assert all(value == 0.0 for value in row.summary.weighted_miss.values())
        assert row.summary.grounded_fraction == 1.0
        assert row.summary.unsupported_claims == 0
        assert row.summary.unsupported_claim_rate == 0.0
        assert row.summary.unreadable == 0
        assert row.summary.conflict == 0
        assert row.summary.negated_expected == 0
        assert row.macro.f1 == 1.0
    assert {row.language for row in report.variants[0].languages} == {
        Language.ES,
        Language.EN,
    }

    out = tmp_path / "reports"
    json_path, markdown_path = write_report(report, out)
    payload = load_json(json_path)
    assert payload["run_id"] == RUN_ID
    assert payload["regime"] == "replay"
    assert payload["split"] == "dev"
    assert payload["variants"][0]["macro"]["f1"] == 1.0
    text = markdown_path.read_text(encoding="utf-8")
    assert text.startswith("# Eval report — dev")
    assert "## Per field" in text
    assert "## Missing documents" in text
    assert "None." in text


def test_wrong_values_and_extra_fields_change_precision_and_recall(
    tmp_path: Path,
) -> None:
    """Precision falls on fabricated values; recall falls on dropped fields."""
    corpus, split_dir, run_dir = perfect_run(tmp_path)
    document = next(
        built
        for built in corpus.documents[SplitName.DEV]
        if built.language is Language.ES
    )
    path = run_dir / Variant.CLEAN.value / f"{document.document_id}.json"
    payload = load_json(path)

    # Drop the medication dose: a missed field, nothing fabricated.
    payload["fields"] = [
        entry
        for entry in payload["fields"]
        if not (
            entry["resource_type"] == ResourceType.MEDICATION_REQUEST.value
            and entry["field_path"] == "dosageInstruction.doseAndRate.doseQuantity"
        )
    ]

    # Turn the absent onset into a fabricated value, citing an unrelated span.
    name_span = next(
        field.span for field in document.clean.fields if field.field_path == "name"
    )
    for entry in payload["fields"]:
        if (
            entry["resource_type"] == ResourceType.CONDITION.value
            and entry["field_path"] == "onsetDateTime"
            and entry["occurrence_index"] == 1
        ):
            entry["presence"] = Presence.PRESENT.value
            entry["value"] = "2020"
            entry["evidence"] = {
                "text": name_span.text,
                "start": name_span.start,
                "end": name_span.end,
            }
    write_json(path, payload)

    report = evaluate(split_dir, run_dir)

    dose = field_row(
        report,
        Variant.CLEAN,
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
    )
    assert dose.summary.missed == 1
    assert dose.summary.fabricated == 0
    assert dose.summary.f1 < 1.0

    onset = field_row(report, Variant.CLEAN, ResourceType.CONDITION, "onsetDateTime")
    assert onset.summary.fabricated == 1
    assert onset.summary.correct == onset.summary.gt_present
    assert onset.summary.precision < 1.0
    assert onset.summary.recall == 1.0


def test_wrong_value_with_unrelated_evidence_is_ungrounded(tmp_path: Path) -> None:
    """Grounding checks the cited span, not the value's plausibility."""
    corpus, split_dir, run_dir = perfect_run(tmp_path)
    document = next(
        built
        for built in corpus.documents[SplitName.DEV]
        if built.language is Language.ES
    )
    path = run_dir / Variant.CLEAN.value / f"{document.document_id}.json"
    payload = load_json(path)
    name_span = next(
        field.span for field in document.clean.fields if field.field_path == "name"
    )
    for entry in payload["fields"]:
        if entry["field_path"] == ("dosageInstruction.doseAndRate.doseQuantity"):
            entry["value"] = "999 mg"
            entry["evidence"] = {
                "text": name_span.text,
                "start": name_span.start,
                "end": name_span.end,
            }
    write_json(path, payload)

    report = evaluate(split_dir, run_dir)

    dose = field_row(
        report,
        Variant.CLEAN,
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
    )
    assert dose.summary.missed == 1
    assert dose.summary.fabricated == 1
    assert dose.summary.grounded == dose.summary.grounded_claims - 1
    assert dose.summary.grounded_fraction is not None
    assert dose.summary.grounded_fraction < 1.0
    assert dose.summary.unsupported_claims == 1
    assert dose.summary.unsupported_claim_rate is not None
    assert dose.summary.unsupported_claim_rate > 0.0


def test_report_prints_unsupported_claims_beside_accuracy(tmp_path: Path) -> None:
    """Grounding is reported next to accuracy, never instead of it."""
    _, split_dir, run_dir = perfect_run(tmp_path)

    report = evaluate(split_dir, run_dir)
    markdown = render_markdown(report)

    assert "| Variant | Documents | Missing | Fields | Macro F1 |" in markdown
    assert "Weighted miss (clinical) | Grounded | Unsupported claims |" in markdown
    assert "| F1 | Grounded | Unsupported |" in markdown
    assert "Grounded | Unsupported claims |" in markdown
    assert "| unsupported_claim_rate | lower is better |" in markdown


def test_degraded_run_is_scored_on_degraded_text(tmp_path: Path) -> None:
    """A degraded prediction cites spans in the degraded note, not the clean one."""
    corpus, split_dir = make_split(
        tmp_path,
        DegradationConfig(
            seed=SEED,
            capture=CaptureConfig(rate=0.5, unreadable_share=0.5),
        ),
    )
    run_dir = tmp_path / "run"
    write_run(run_dir, corpus)

    report = evaluate(split_dir, run_dir)

    clean = variant_report(report, Variant.CLEAN)
    degraded = variant_report(report, Variant.DEGRADED)
    assert degraded.documents_missing == []
    # An oracle extractor reads every label, so label changes are not errors.
    assert degraded.summary.correct == degraded.summary.gt_stated
    assert degraded.summary.missed == 0
    assert degraded.summary.unreadable > 0
    assert (
        degraded.summary.gt_stated
        + degraded.summary.unreadable
        + degraded.summary.structural_absent
        == clean.summary.gt_stated
    )


def test_structural_loss_is_absent_not_a_miss(tmp_path: Path) -> None:
    """A section drop changes the label to absent; reporting absence is correct."""
    corpus, split_dir = make_split(
        tmp_path,
        only(
            structural_loss=StructuralLossConfig(
                drop_rate=1.0, truncate_rate=0.0, reorder_rate=0.0
            )
        ),
    )
    run_dir = tmp_path / "run"
    write_run(run_dir, corpus)

    report = evaluate(split_dir, run_dir)

    clean = variant_report(report, Variant.CLEAN)
    degraded = variant_report(report, Variant.DEGRADED)
    assert degraded.summary.structural_absent > 0
    assert degraded.summary.missed == 0
    assert degraded.summary.correct == degraded.summary.gt_stated
    assert degraded.summary.gt_stated < clean.summary.gt_stated
    assert degraded.macro.f1 == 1.0


def test_negation_label_is_scored_and_reported(tmp_path: Path) -> None:
    """A negated field must come back negated; un-negating it is an error."""
    corpus, split_dir = make_split(
        tmp_path,
        only(
            negation=NegationConfig(rate=1.0, uncertainty_share=0.0),
        ),
    )
    run_dir = tmp_path / "run"
    write_run(run_dir, corpus)

    report = evaluate(split_dir, run_dir)
    degraded = variant_report(report, Variant.DEGRADED)
    assert degraded.summary.negated_expected > 0
    assert degraded.summary.negated_correct == degraded.summary.negated_expected
    assert degraded.summary.negated_accuracy == 1.0
    assert degraded.summary.missed == 0

    # Return one negated finding un-negated: the critical error of §3.
    path = next((run_dir / Variant.DEGRADED.value).glob("*.json"))
    payload = load_json(path)
    for entry in payload["fields"]:
        if entry["presence"] == Presence.NEGATED.value:
            entry["presence"] = Presence.PRESENT.value
            break
    write_json(path, payload)

    broken = variant_report(evaluate(split_dir, run_dir), Variant.DEGRADED)
    assert broken.summary.negated_correct < broken.summary.negated_expected
    assert broken.summary.missed >= 1
    assert broken.summary.fabricated >= 1


def test_missing_document_is_reported_and_counted_as_missed(
    tmp_path: Path,
) -> None:
    """A skipped document stays in the denominator and is named in the report."""
    corpus, split_dir, run_dir = perfect_run(tmp_path)
    missing = corpus.documents[SplitName.DEV][0].document_id
    (run_dir / Variant.CLEAN.value / f"{missing}.json").unlink()

    report = evaluate(split_dir, run_dir)

    clean = variant_report(report, Variant.CLEAN)
    assert missing in clean.documents_missing
    assert clean.documents_scored == 3
    assert clean.documents_expected == 4
    assert clean.summary.missed > 0
    assert clean.macro.f1 < 1.0


def test_clean_only_run_has_no_deltas(tmp_path: Path) -> None:
    """A declared clean-only run is reported as such, never padded."""
    corpus, split_dir = make_split(tmp_path)
    run_dir = tmp_path / "run"
    write_run(run_dir, corpus, variants=(Variant.CLEAN,))

    report = evaluate(split_dir, run_dir)

    assert [row.variant for row in report.variants] == [Variant.CLEAN]
    assert report.deltas == []


def test_scoring_needs_no_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The acceptance criterion: the harness runs offline."""
    _, split_dir, run_dir = perfect_run(tmp_path)

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("the harness attempted network access")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)

    report = evaluate(split_dir, run_dir)
    write_report(report, tmp_path / "reports")

    assert report.variants


def test_reports_are_deterministic(tmp_path: Path) -> None:
    """Same inputs produce byte-identical reports, with no timestamp."""
    _, split_dir, run_dir = perfect_run(tmp_path)

    first = write_report(evaluate(split_dir, run_dir), tmp_path / "first")
    second = write_report(evaluate(split_dir, run_dir), tmp_path / "second")

    for first_path, second_path in zip(first, second, strict=True):
        assert first_path.read_bytes() == second_path.read_bytes()


def test_missing_manifest_fails_loudly(tmp_path: Path) -> None:
    """No manifest means no run, not an empty score."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    (run_dir / "manifest.json").unlink()

    with pytest.raises(PredictionError, match="manifest not found"):
        evaluate(split_dir, run_dir)


def test_invalid_manifest_json_fails_loudly(tmp_path: Path) -> None:
    """A truncated manifest is a named error."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    (run_dir / "manifest.json").write_text("{", encoding="utf-8")

    with pytest.raises(PredictionError, match="not valid JSON"):
        evaluate(split_dir, run_dir)


def test_run_for_another_split_fails_loudly(tmp_path: Path) -> None:
    """A golden run cannot be scored against dev ground truth."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    manifest = load_json(run_dir / "manifest.json")
    manifest["split"] = SplitName.GOLDEN.value
    write_json(run_dir / "manifest.json", manifest)

    with pytest.raises(HarnessError, match="targets split"):
        evaluate(split_dir, run_dir)


def test_prediction_outside_the_split_fails_loudly(tmp_path: Path) -> None:
    """An unknown document is not silently ignored."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    unknown = {
        "document_id": "syn-es-unknown",
        "language": "es",
        "fields": [],
    }
    write_json(run_dir / Variant.CLEAN.value / "syn-es-unknown.json", unknown)

    with pytest.raises(PredictionError, match="outside"):
        evaluate(split_dir, run_dir)


def test_unknown_field_instance_is_scored_as_fabricated(tmp_path: Path) -> None:
    """A claim at an instance the labels omit costs precision, not a crash."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    path = next((run_dir / Variant.CLEAN.value).glob("*.json"))
    payload = load_json(path)
    payload["fields"][0]["occurrence_index"] = 99
    write_json(path, payload)

    report = evaluate(split_dir, run_dir)

    clean = next(row for row in report.variants if row.variant is Variant.CLEAN)
    assert clean.summary.fabricated >= 1
    assert clean.summary.precision is not None
    assert clean.summary.precision < 1.0


def test_variant_tallies_narrows_the_population(tmp_path: Path) -> None:
    """A partial run can be measured on exactly the documents it attempted."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    ground_truth = load_split_ground_truth(split_dir)
    entries = ground_truth.manifest.documents
    predictions = {
        entry.document_id: load_extraction(
            document_path(run_dir, Variant.CLEAN, entry.document_id),
            document_id=entry.document_id,
            variant=Variant.CLEAN,
        )
        for entry in entries
    }

    def gt_instances(tallies) -> int:
        return sum(tally.gt_instances for tally in tallies.values())

    full = variant_tallies(ground_truth, predictions, Variant.CLEAN)
    narrowed = variant_tallies(
        ground_truth, predictions, Variant.CLEAN, documents=entries[:1]
    )

    assert gt_instances(full) > gt_instances(narrowed)
    first = expected_fields(
        ground_truth.documents[entries[0].document_id],
        ground_truth.labels[entries[0].document_id][Variant.CLEAN],
    )
    assert gt_instances(narrowed) == sum(1 for field in first if not field.unreadable)


def test_bad_evidence_offsets_fail_loudly(tmp_path: Path) -> None:
    """A span that does not sit at its offsets is malformed input."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    path = next((run_dir / Variant.CLEAN.value).glob("*.json"))
    payload = load_json(path)
    present = next(
        entry for entry in payload["fields"] if entry["presence"] == "present"
    )
    present["evidence"]["end"] += 1
    write_json(path, payload)

    with pytest.raises(HarnessError, match="evidence span"):
        evaluate(split_dir, run_dir)


def test_language_mismatch_fails_loudly(tmp_path: Path) -> None:
    """A prediction filed under the wrong language is not comparable."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    path = next((run_dir / Variant.CLEAN.value).glob("syn-es-*.json"))
    payload = load_json(path)
    payload["language"] = Language.EN.value
    write_json(path, payload)

    with pytest.raises(PredictionError, match="split says"):
        evaluate(split_dir, run_dir)


def test_tampered_document_text_fails_loudly(tmp_path: Path) -> None:
    """The manifest digest proves the artifact the harness reads is the split's."""
    _, split_dir, _ = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    payload = load_json(artifact)
    payload["clean_text"] += "\n"
    write_json(artifact, payload)

    with pytest.raises(HarnessError, match="digest"):
        evaluate(split_dir, tmp_path / "run")


def test_malformed_ground_truth_fails_loudly(tmp_path: Path) -> None:
    """Ground truth that does not validate is a named error."""
    _, split_dir, _ = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    payload = load_json(artifact)
    payload["ground_truth"] = {"document_id": "x"}
    payload["ground_truth"]["fields"] = [{"resource_type": "Nope"}]
    write_json(artifact, payload)
    rewrite_ground_truth_digest(
        split_dir, payload["document_id"], payload["ground_truth"]
    )

    with pytest.raises(HarnessError, match="malformed ground truth"):
        evaluate(split_dir, tmp_path / "run")


def test_missing_document_artifact_fails_loudly(tmp_path: Path) -> None:
    """A split whose artifact is gone cannot be scored partially."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    next((split_dir / "documents").glob("*.json")).unlink()

    with pytest.raises(HarnessError, match="artifact not found"):
        evaluate(split_dir, run_dir)


def test_binary_document_artifact_fails_loudly(tmp_path: Path) -> None:
    """A non-UTF-8 artifact is a named error, not a raw decode traceback."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    artifact.write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(HarnessError, match="not UTF-8"):
        evaluate(split_dir, run_dir)


def test_binary_prediction_fails_loudly(tmp_path: Path) -> None:
    """A non-UTF-8 prediction file is a named error, not a raw traceback."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    path = next((run_dir / Variant.CLEAN.value).glob("*.json"))
    path.write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(PredictionError, match="not UTF-8"):
        evaluate(split_dir, run_dir)


def test_binary_prediction_manifest_fails_loudly(tmp_path: Path) -> None:
    """A non-UTF-8 run manifest is a named error, not a raw traceback."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    (run_dir / "manifest.json").write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(PredictionError, match="not UTF-8"):
        evaluate(split_dir, run_dir)


def test_split_ground_truth_indexes_document_languages(tmp_path: Path) -> None:
    """``language_of`` answers from a one-time index, not a manifest scan."""
    _, split_dir = make_split(tmp_path)

    ground_truth = load_split_ground_truth(split_dir)

    for entry in ground_truth.manifest.documents:
        assert ground_truth.language_of(entry.document_id) is entry.language
    with pytest.raises(KeyError):
        ground_truth.language_of("syn-xx-missing")


def test_declared_variant_without_predictions_fails_loudly(tmp_path: Path) -> None:
    """Declaring a variant and producing nothing is a contradiction."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    for path in (run_dir / Variant.DEGRADED.value).glob("*.json"):
        path.unlink()

    with pytest.raises(PredictionError, match="holds no predictions"):
        evaluate(split_dir, run_dir)


def test_unexpected_file_in_variant_fails_loudly(tmp_path: Path) -> None:
    """A stray file is not a document id."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    (run_dir / Variant.CLEAN.value / "notes.txt").write_text("x", encoding="utf-8")

    with pytest.raises(PredictionError, match="unexpected entry"):
        evaluate(split_dir, run_dir)


def test_empty_ground_truth_fails_loudly(tmp_path: Path) -> None:
    """A zero-field ground truth is a truncated artifact, not a valid document."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    payload = load_json(artifact)
    document_id = payload["ground_truth"]["document_id"]
    payload["ground_truth"] = {"document_id": document_id, "fields": []}
    write_json(artifact, payload)
    rewrite_ground_truth_digest(
        split_dir, payload["document_id"], payload["ground_truth"]
    )

    with pytest.raises(HarnessError, match="empty ground truth"):
        evaluate(split_dir, run_dir)


def test_tampered_ground_truth_value_fails_loudly(tmp_path: Path) -> None:
    """A cached value edited without a manifest update cannot change a metric."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    payload = load_json(artifact)
    present = next(
        row
        for row in payload["ground_truth"]["fields"]
        if row["presence"] == Presence.PRESENT.value
    )
    present["value"] = "tampered"
    write_json(artifact, payload)

    with pytest.raises(HarnessError, match="manifest digest"):
        evaluate(split_dir, run_dir)


def test_prediction_without_fields_fails_loudly(tmp_path: Path) -> None:
    """A missing fields list is malformed; an empty list would be a claim."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    path = next((run_dir / Variant.CLEAN.value).glob("*.json"))
    payload = load_json(path)
    payload.pop("fields")
    write_json(path, payload)

    with pytest.raises(PredictionError, match="no 'fields' list"):
        evaluate(split_dir, run_dir)


def test_artifact_without_label_logs_fails_loudly(tmp_path: Path) -> None:
    """Artifacts from before the label logs cannot be scored soundly."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    payload = load_json(artifact)
    payload.pop("clean_fields")
    write_json(artifact, payload)

    with pytest.raises(HarnessError, match="clean_fields"):
        evaluate(split_dir, run_dir)


def test_tampered_label_log_fails_loudly(tmp_path: Path) -> None:
    """A label log edited without its manifest digest is rejected."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    payload = load_json(artifact)
    payload["clean_fields"][0]["presence"] = Presence.ABSENT.value
    payload["clean_fields"][0]["span"] = None
    write_json(artifact, payload)

    with pytest.raises(HarnessError, match="manifest digest"):
        evaluate(split_dir, run_dir)


def test_label_span_must_match_the_note_text(tmp_path: Path) -> None:
    """Even a digest-consistent log cannot point at text it does not match."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    payload = load_json(artifact)
    label = payload["clean_fields"][0]
    label["span"]["text"] = "not in the note"
    write_json(artifact, payload)
    rewrite_label_digest(
        split_dir,
        payload["document_id"],
        Variant.CLEAN,
        payload["clean_fields"],
    )

    with pytest.raises(HarnessError, match="label span"):
        evaluate(split_dir, run_dir)


def test_clean_label_must_be_unflagged_present(tmp_path: Path) -> None:
    """Clean notes have no negation, conflict, uncertainty or OCR damage."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    artifact = next((split_dir / "documents").glob("*.json"))
    payload = load_json(artifact)
    payload["clean_fields"][0]["presence"] = Presence.NEGATED.value
    write_json(artifact, payload)
    rewrite_label_digest(
        split_dir,
        payload["document_id"],
        Variant.CLEAN,
        payload["clean_fields"],
    )

    with pytest.raises(HarnessError, match="unflagged present"):
        evaluate(split_dir, run_dir)


def test_cli_writes_reports_and_fails_on_bad_input(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``eval score`` is the command FC-11 and CI will call."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    out = tmp_path / "reports"

    code = main(
        [
            "score",
            "--split-dir",
            str(split_dir),
            "--predictions",
            str(run_dir),
            "--out",
            str(out),
            "--no-track",
            "--log-level",
            "ERROR",
        ]
    )
    assert code == 0
    assert (out / "report.json").exists()
    assert (out / "report.md").exists()

    caplog.set_level(logging.ERROR)
    (run_dir / "manifest.json").unlink()
    code = main(
        [
            "score",
            "--split-dir",
            str(split_dir),
            "--predictions",
            str(run_dir),
            "--out",
            str(out),
            "--no-track",
            "--log-level",
            "ERROR",
        ]
    )
    assert code == 1
    assert "manifest not found" in caplog.text


def test_markdown_table_escapes_pipes_and_line_breaks() -> None:
    """A free-form value cannot split a table row or add a column."""
    lines = _table(("Item", "Value"), [("a|b", "c\nd")])

    assert lines[2] == "| a\\|b | c d |"


def test_markdown_keeps_free_form_manifest_text_on_one_line(
    tmp_path: Path,
) -> None:
    """Predictor and metadata may be free text; the report still parses."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    manifest = load_json(run_dir / "manifest.json")
    manifest["predictor"] = "b0 | archive\nspill"
    manifest["metadata"] = {"prompt": "v1 | retry\ntwice", "model": "m\n2"}
    write_json(run_dir / "manifest.json", manifest)

    markdown = render_markdown(evaluate(split_dir, run_dir))

    assert "- Predictor: `b0 | archive spill`\n" in markdown
    assert "- Metadata: `model=m 2`, `prompt=v1 | retry twice`\n" in markdown


@pytest.mark.parametrize("delta", [0.0, 0.0004, -0.0004])
def test_near_zero_delta_reads_as_unchanged_without_a_sign(delta: float) -> None:
    """A rounded-to-zero change must not render as '+0.0'."""
    row = MetricDelta(
        metric="macro_f1",
        higher_is_better=True,
        clean=0.5,
        degraded=0.5 + delta,
        delta=delta,
    )

    assert _format_delta(row) == "0.0 pp unchanged"


def test_condition_code_scores_printed_display_term_not_snomed_code(
    tmp_path: Path,
) -> None:
    """Extraction scoring expects the printed diagnosis display term (D30/FE-03)."""
    from cdi.ingest import GroundTruthDocument, GroundTruthField

    snomed_doc = GroundTruthDocument(
        document_id="syn-doc",
        fields=[
            GroundTruthField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                presence=Presence.PRESENT,
                value="59621000",
                display="Essential hypertension",
            )
        ],
    )
    label_log = [
        {
            "resource_type": ResourceType.CONDITION,
            "field_path": "code",
            "occurrence_index": 0,
            "presence": Presence.PRESENT,
            "span": {"text": "x", "start": 0, "end": 1},
        }
    ]
    from cdi.eval.harness import VariantField

    labels = [VariantField.model_validate(item) for item in label_log]
    assert (
        expected_fields(snomed_doc, labels, language=Language.ES)[0].value
        == "hipertensión arterial esencial"
    )
    assert (
        expected_fields(snomed_doc, labels, language=Language.EN)[0].value
        == "Essential hypertension"
    )

    corpus, split_dir, run_dir = perfect_run(tmp_path)
    es_doc = next(
        built
        for built in corpus.documents[SplitName.DEV]
        if built.language is Language.ES
    )
    # Replacing the predicted display term with the code is a miss at
    # the extraction stage (coding lives in cdi.eval.coding).
    path = run_dir / Variant.CLEAN.value / f"{es_doc.document_id}.json"
    payload = load_json(path)
    for entry in payload["fields"]:
        if (
            entry["resource_type"] == ResourceType.CONDITION.value
            and entry["field_path"] == "code"
        ):
            entry["value"] = "I10"
            break
    write_json(path, payload)

    report = evaluate(split_dir, run_dir)
    condition_row = field_row(report, Variant.CLEAN, ResourceType.CONDITION, "code")
    assert condition_row.summary.missed == 1
    assert condition_row.summary.fabricated == 1
