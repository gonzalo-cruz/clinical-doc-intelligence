"""Tests for B0, the deterministic regex/template extractor (FC-11).

The baseline has one hard contract: every instance it emits must exist in the
ground truth, because the harness rejects invented fields. The first test pins
that contract on a clean note and shows the baseline is exact on everything
except the condition code, which the note never prints. The degradation tests
pin the two behaviours noise depends on — negation flips presence, and a
duplicated or stale section adds no instance — and the table test pins the
duplicated vocabulary to the renderer and the degradation engine.
"""

from __future__ import annotations

import json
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
    TransformKind,
    degrade,
)
from cdi.degrade import tables as degrade_tables
from cdi.eval.baseline import write_b0_run
from cdi.eval.cli import _ensure_split, main
from cdi.eval.copy_code import CopyCodeCheck, check_copy_code
from cdi.eval.gate import GATE_THRESHOLD_PP, build_gate_check, check_gate1
from cdi.eval.harness import load_split_ground_truth
from cdi.eval.predictions import Variant
from cdi.eval.report import EvalReport
from cdi.eval.splits import SplitError, SplitName, build_split_corpus
from cdi.eval.tracking import build_metrics
from cdi.extract import (
    ClinicalRecord,
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
    b0,
)
from cdi.extract.b0 import extract_document
from cdi.ingest import GroundTruthDocument, GroundTruthField, flatten_record
from cdi.render import render_document
from cdi.render import templates as render_templates

FIXTURES = Path(__file__).parent / "fixtures"
DOCUMENT_ID = "syn-es-000123"
SEED = 20260101
LANGUAGES = (Language.ES, Language.EN)
VARIANTS = (Variant.CLEAN, Variant.DEGRADED)


def load_record() -> ClinicalRecord:
    """Load the hand-written discharge-episode record."""
    payload = json.loads(
        (FIXTURES / "clinical_record.json").read_text(encoding="utf-8")
    )
    return ClinicalRecord.model_validate(payload)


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


def instance_of(field: ExtractedField) -> tuple[ResourceType, str, int]:
    """Return the scored identity of one extracted field."""
    return (field.resource_type, field.field_path, field.occurrence_index)


def test_clean_note_recovers_every_field_except_the_code() -> None:
    """B0 is exact on a clean note; the code is copied and stays wrong."""
    ground_truth = flatten_record(load_record(), DOCUMENT_ID)
    expected = {
        (row.resource_type, row.field_path, row.occurrence_index): row.value
        for row in ground_truth.fields
        if row.presence is Presence.PRESENT
    }

    for language in LANGUAGES:
        note = render_document(ground_truth, language, seed=SEED)
        extraction = extract_document(DOCUMENT_ID, language, note.text)

        assert {instance_of(field) for field in extraction.fields} == set(expected)
        for field in extraction.fields:
            assert field.evidence is not None
            span = field.evidence
            assert note.text[span.start : span.end] == span.text
            key = instance_of(field)
            if key[:2] == (ResourceType.CONDITION, "code"):
                # The note prints a label, never the code: B0's copy is wrong.
                assert field.presence is Presence.PRESENT
                assert field.value != expected[key]
            else:
                assert field.presence is Presence.PRESENT
                assert field.value == expected[key]


def test_negation_flips_presence_and_stays_outside_the_span() -> None:
    """A cue the engine inserts flips presence; the span still quotes the value."""
    ground_truth = flatten_record(load_record(), DOCUMENT_ID)
    note = render_document(ground_truth, Language.ES, seed=SEED)
    degraded = degrade(
        note,
        only(negation=NegationConfig(enabled=True, rate=1.0, uncertainty_share=0.0)),
    )

    extraction = extract_document(DOCUMENT_ID, Language.ES, degraded.text)
    negated = [
        field
        for field in extraction.fields
        if field.resource_type is ResourceType.CONDITION
        and field.field_path == "code"
        and field.presence is Presence.NEGATED
    ]
    assert negated
    for field in negated:
        assert field.evidence is not None
        assert degraded.text[field.evidence.start : field.evidence.end] == (
            field.evidence.text
        )
        assert field.evidence.text == field.value


def test_uncertainty_cue_keeps_the_field_present() -> None:
    """An uncertainty cue is not a negation: the field stays present.

    The cue must also stay outside the evidence span: comparing the value and
    span text with the clean extraction fails if ``_strip_cue`` ever leaves the
    cue inside the mention, which ``evidence.text == value`` alone would not.
    """
    ground_truth = flatten_record(load_record(), DOCUMENT_ID)
    for language in LANGUAGES:
        note = render_document(ground_truth, language, seed=SEED)
        degraded = degrade(
            note,
            only(
                negation=NegationConfig(enabled=True, rate=1.0, uncertainty_share=1.0)
            ),
        )

        cues = {
            item.target.key: item
            for item in degraded.manifest.transforms
            if item.kind is TransformKind.UNCERTAINTY_CUE and item.target is not None
        }
        condition_codes = {
            key for key in cues if key[0] == ResourceType.CONDITION and key[1] == "code"
        }
        assert condition_codes

        clean = extract_document(DOCUMENT_ID, language, note.text)
        clean_by_key = {instance_of(field): field for field in clean.fields}
        extraction = extract_document(DOCUMENT_ID, language, degraded.text)
        by_key = {instance_of(field): field for field in extraction.fields}
        for key in condition_codes:
            field = by_key[key]
            expected = clean_by_key[key]
            assert field.presence is Presence.PRESENT
            assert expected.evidence is not None
            assert field.value == expected.value
            assert field.evidence is not None
            assert field.evidence.text == expected.evidence.text
            assert degraded.text[field.evidence.start : field.evidence.end] == (
                field.evidence.text
            )
            assert cues[key].end <= field.evidence.start


def test_duplicated_and_stale_sections_add_no_instance() -> None:
    """Duplication and stale copies never make B0 invent a field instance."""
    ground_truth = flatten_record(load_record(), DOCUMENT_ID)
    known = {
        (row.resource_type, row.field_path, row.occurrence_index)
        for row in ground_truth.fields
    }
    config = only(
        redundancy=RedundancyConfig(
            enabled=True, duplication_rate=1.0, conflict_rate=1.0
        )
    )

    for language in LANGUAGES:
        note = render_document(ground_truth, language, seed=SEED)
        degraded = degrade(note, config)
        extraction = extract_document(DOCUMENT_ID, language, degraded.text)
        assert {instance_of(field) for field in extraction.fields} <= known


def test_vocabulary_matches_its_sources() -> None:
    """The duplicated tables cannot drift from the renderer or the engine."""
    for language in LANGUAGES:
        variants = render_templates._WORDING_VARIANTS[language]
        assert b0._SECTION_HEADINGS["conditions"][language] == variants["diagnoses"]
        assert b0._SECTION_HEADINGS["allergies"][language] == variants["allergies"]
        assert b0._SECTION_HEADINGS["medications"][language] == variants["treatment"]
        assert b0._TITLES[language] == variants["title"]
        assert b0._PATIENT_LABELS["birthDate"][language] == variants["birth_date"]
        lexicon = render_templates._LEXICONS[language]
        assert b0._PATIENT_LABELS["name"][language] == (lexicon.patient,)
        assert b0._PATIENT_LABELS["gender"][language] == (lexicon.sex,)

        negation = {cue for cue, item in b0._NEGATION_CUES if item is language}
        uncertainty = {cue for cue, item in b0._UNCERTAINTY_CUES if item is language}
        assert negation == set(degrade_tables.NEGATION_CUES[language])
        assert uncertainty == set(degrade_tables.UNCERTAINTY_CUES[language])


def code_only_document(code: str) -> GroundTruthDocument:
    """Return a one-field ground truth whose condition states ``code``."""
    return GroundTruthDocument(
        document_id="doc-1",
        fields=[
            GroundTruthField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                presence=Presence.PRESENT,
                value=code,
            )
        ],
    )


def code_claim(value: str, text: str) -> DocumentExtraction:
    """Return an extraction that claims ``value`` against the whole text."""
    return DocumentExtraction(
        document_id="doc-1",
        language=Language.ES,
        fields=[
            ExtractedField(
                resource_type=ResourceType.CONDITION,
                field_path="code",
                presence=Presence.PRESENT,
                value=value,
                evidence=EvidenceSpan(text=text, start=0, end=len(text)),
            )
        ],
    )


def check_against(text: str) -> CopyCodeCheck:
    """Return the check for one note repeated in both variants."""
    code = "59621000"
    document = code_only_document(code)
    return check_copy_code(
        {document.document_id: document},
        {document.document_id: dict.fromkeys(VARIANTS, text)},
        {
            variant: {document.document_id: code_claim(code, text)}
            for variant in VARIANTS
        },
    )


def test_copy_code_check_flags_a_printed_code() -> None:
    """A correct code claim taken from the text is reported as a copy."""
    check = check_against("Diagnóstico: 59621000 (activo)")

    assert check.codes_in_text == 2
    assert check.correct == 2
    assert check.copied_correct == 2
    assert check.copy_share == 1.0
    assert not check.passed


def test_copy_code_check_accepts_a_note_that_does_not_print_the_code() -> None:
    """A correct code claim with no code in the text is coding, not copying."""
    check = check_against("Diagnóstico: hipertensión arterial esencial (activo)")

    assert check.codes_in_text == 0
    assert check.correct == 2
    assert check.copied_correct == 0
    assert check.copy_share == 0.0
    assert check.passed


def build_small_split(tmp_path: Path) -> Path:
    """Write a tiny dev split built from the fixture and return its directory."""
    record = load_record()
    records = {f"pat-{index:06d}": record for index in range(6)}
    corpus = build_split_corpus(
        records,
        seed=SEED,
        generator="tietai-synthea",
        generator_version="1.5.0",
        sizes={SplitName.DEV: 2, SplitName.CALIBRATION: 2, SplitName.GOLDEN: 1},
        degradation=only(),
    )
    corpus.write(tmp_path / "splits")
    return tmp_path / "splits" / SplitName.DEV.value


def test_eval_baseline_b0_produces_the_report_and_the_check(
    tmp_path: Path,
) -> None:
    """``eval --baseline b0`` writes the full report and the copy-code check."""
    split_dir = build_small_split(tmp_path)
    out = tmp_path / "reports"

    code = main(
        [
            "--baseline",
            "b0",
            "--split-dir",
            str(split_dir),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--out",
            str(out),
            "--no-track",
            "--log-level",
            "WARNING",
        ]
    )

    assert code == 0
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert "## Per field" in markdown
    assert "## Copy-code check" in markdown
    assert "## Gate 1" in markdown
    assert "PASS" in markdown
    payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert payload["copy_code"]["passed"] is True
    assert payload["copy_code"]["instances"] > 0
    # The fixture split runs no degradation, so its clean and degraded halves
    # are identical and the gate must not pass.
    assert payload["gate"]["delta_pp"] == 0.0
    assert payload["gate"]["passed"] is False
    assert f"ΔF1 ≥ {GATE_THRESHOLD_PP:.1f} pp" in markdown
    # D36: the tracked metrics come from the report, so the gate travels too.
    tracked = build_metrics(EvalReport.model_validate(payload))
    assert tracked["gate.passed"] == 0.0
    assert tracked["gate.delta_pp"] == 0.0


def test_gate_check_takes_both_conditions_at_the_stated_threshold() -> None:
    """The verdict needs the drop at or above 10 pp and a CI above zero."""
    clears = build_gate_check(
        0.12, [0.11, 0.12, 0.13], resamples=3, seed=1, documents=2
    )
    assert clears.delta_passed and clears.ci_passed and clears.passed

    just_under = build_gate_check(
        0.091, [0.09, 0.091, 0.092], resamples=3, seed=1, documents=2
    )
    assert not just_under.delta_passed
    assert just_under.ci_passed
    assert not just_under.passed

    noisy = build_gate_check(
        0.12, [-0.01, 0.12, 0.25], resamples=3, seed=1, documents=2
    )
    assert noisy.delta_passed
    assert not noisy.ci_passed
    assert not noisy.passed


def test_gate_check_interval_brackets_the_observed_drop() -> None:
    """The CI is the percentile paired bootstrap sample, not a point guess."""
    sampled = [0.08 + 0.001 * index for index in range(21)]
    check = build_gate_check(0.09, sampled, resamples=21, seed=1, documents=2)

    assert check.ci_low_pp < check.delta_pp < check.ci_high_pp
    assert check.ci_low_pp >= sampled[0] * 100
    assert check.ci_high_pp <= sampled[-1] * 100


def test_gate_check_is_deterministic_on_the_same_split(
    tmp_path: Path,
) -> None:
    """The bootstrap seed is fixed, so the report replays byte for byte."""
    ground_truth = load_split_ground_truth(build_small_split(tmp_path))
    predictions = write_b0_run(ground_truth, tmp_path / "runs")

    first = check_gate1(ground_truth, predictions, resamples=100)
    second = check_gate1(ground_truth, predictions, resamples=100)

    assert first == second
    assert first.documents == len(ground_truth.manifest.documents)
    # With degradation disabled the twins score identically: zero drop, CI at
    # zero, fail.
    assert first.delta_pp == 0.0
    assert first.ci_low_pp == 0.0
    assert first.ci_high_pp == 0.0
    assert not first.passed


def test_gate_check_refuses_a_run_without_both_variants(tmp_path: Path) -> None:
    """A clean-only run cannot be compared with itself."""
    ground_truth = load_split_ground_truth(build_small_split(tmp_path))
    predictions = write_b0_run(ground_truth, tmp_path / "runs")

    with pytest.raises(ValueError, match="degraded"):
        check_gate1(ground_truth, {Variant.CLEAN: predictions[Variant.CLEAN]})


def test_gate_delta_matches_the_report_delta_sign(tmp_path: Path) -> None:
    """The gate's drop is the report's clean → degraded macro-F1 delta negated."""
    split_dir = build_small_split(tmp_path)
    out = tmp_path / "reports"
    code = main(
        [
            "--baseline",
            "b0",
            "--split-dir",
            str(split_dir),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--out",
            str(out),
            "--no-track",
            "--log-level",
            "WARNING",
        ]
    )

    assert code == 0
    payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
    macro = next(row for row in payload["deltas"] if row["metric"] == "macro_f1")
    assert payload["gate"]["delta_pp"] == pytest.approx(-macro["delta"] * 100)


def test_score_run_does_not_recompute_the_gate(tmp_path: Path) -> None:
    """``eval score`` reports what it scored; Gate 1 stays a baseline section."""
    split_dir = build_small_split(tmp_path)
    run_dir = tmp_path / "runs" / "b0-dev"
    write_b0_run(load_split_ground_truth(split_dir), run_dir)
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
            "WARNING",
        ]
    )

    assert code == 0
    markdown = (out / "report.md").read_text(encoding="utf-8")
    payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert payload["gate"] is None
    assert "## Gate 1" not in markdown


def test_baseline_flag_is_refused_alongside_a_subcommand(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--baseline`` runs a whole baseline; it never silently wins a subcommand."""
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "--baseline",
                "b0",
                "score",
                "--split-dir",
                "data/splits/dev",
                "--predictions",
                "data/runs/none",
            ]
        )

    assert exit_info.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_missing_split_beside_existing_siblings_is_refused(
    tmp_path: Path,
) -> None:
    """A missing split is not rebuilt from defaults next to foreign siblings."""
    root = tmp_path / "splits"
    (root / "golden").mkdir(parents=True)
    (root / "golden" / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(SplitError, match="golden"):
        _ensure_split(root / "dev", tmp_path / "corpus")


def test_write_b0_run_covers_every_document_and_is_deterministic(
    tmp_path: Path,
) -> None:
    """The run writes both variants for every document, byte for byte."""
    ground_truth = load_split_ground_truth(build_small_split(tmp_path))
    first = write_b0_run(ground_truth, tmp_path / "run-a")
    second = write_b0_run(ground_truth, tmp_path / "run-b")

    expected = {entry.document_id for entry in ground_truth.manifest.documents}
    for variant in VARIANTS:
        assert set(first[variant]) == expected
        assert set(second[variant]) == expected
        for document_id in first[variant]:
            assert first[variant][document_id].model_dump(mode="json") == second[
                variant
            ][document_id].model_dump(mode="json")
            path = tmp_path / "run-a" / variant.value / f"{document_id}.json"
            assert path.is_file()


def test_gender_surface_maps_back_to_the_canonical_value() -> None:
    """Patient words invert to the FHIR administrative sex."""
    ground_truth = flatten_record(load_record(), DOCUMENT_ID)
    surfaces = {Language.ES: "mujer", Language.EN: "female"}
    for language in LANGUAGES:
        note = render_document(ground_truth, language, seed=SEED)
        extraction = extract_document(DOCUMENT_ID, language, note.text)
        gender = next(
            field for field in extraction.fields if field.field_path == "gender"
        )
        assert gender.value == "female"
        assert gender.evidence is not None
        assert gender.evidence.text == surfaces[language]


def test_dates_and_timing_invert_to_the_canonical_form() -> None:
    """Rendered ES dates and timing prose come back as ISO and ``f/p unit``."""
    ground_truth = flatten_record(load_record(), DOCUMENT_ID)
    note = render_document(ground_truth, Language.ES, seed=SEED)
    extraction = extract_document(DOCUMENT_ID, Language.ES, note.text)
    values = {
        (field.resource_type, field.field_path): field.value
        for field in extraction.fields
    }

    assert values[(ResourceType.PATIENT, "birthDate")] == "1962-03-14"
    assert (
        values[
            (
                ResourceType.MEDICATION_REQUEST,
                "dosageInstruction.timing",
            )
        ]
        == "1/1 d"
    )
    assert (
        values[
            (
                ResourceType.MEDICATION_REQUEST,
                "dosageInstruction.doseAndRate.doseQuantity",
            )
        ]
        == "5 mg"
    )
    assert "cada 24 h" in note.text


def test_repeated_extras_parts_keep_distinct_offsets() -> None:
    """Each extras part is placed by position, not by first occurrence."""
    segment = "Hipertensión arterial (activo, activo)"
    mention, start, status, onset = b0._condition_extras(segment, 0, Language.ES)

    assert mention == "Hipertensión arterial"
    assert start == 0
    assert onset is None
    expected = segment.rindex("activo")
    assert status == ("active", expected, expected + len("activo"))


def note_with_timing(language: Language, surface: str) -> str:
    """Return a minimal note whose treatment line ends in one timing surface."""
    title = "Informe de alta" if language is Language.ES else "Discharge Summary"
    heading = (
        "Tratamiento al alta" if language is Language.ES else "Treatment at discharge"
    )
    return f"{title}\n\n{heading}:\n- drug 1 {surface}\n"


def test_timing_surfaces_invert_to_the_canonical_timing() -> None:
    """Prose, shorthand and spelled-out counts invert to ``f/p unit``."""
    expected = {
        Language.ES: {
            "cada 24 h": "1/1 d",
            "c/6h": "1/6 h",
            "cada 3 días": "1/3 d",
            "dos veces al día": "2/1 d",
            "4 v/d": "4/1 d",
            "3 veces cada 2 días": "3/2 d",
        },
        Language.EN: {
            "every 24 hours": "1/1 d",
            "q8h": "1/8 h",
            "twice daily": "2/1 d",
            "3 times every 2 weeks": "3/2 wk",
            "BID": "2/1 d",
        },
    }
    for language, surfaces in expected.items():
        for surface, canonical in surfaces.items():
            extraction = extract_document(
                DOCUMENT_ID, language, note_with_timing(language, surface)
            )
            timing = next(
                field
                for field in extraction.fields
                if field.field_path == "dosageInstruction.timing"
            )
            assert timing.value == canonical, surface
