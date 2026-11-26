"""Tests for the synthetic-vs-CodiEsp realism-gap study.

The study itself needs the 11 MB CodiEsp archive and the generated corpus, so
these tests cover the deterministic pieces: feature counting, sample selection,
digest stability, archive verification and table rendering.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import realism_gap
from realism_gap import (
    DocStats,
    RealismGapError,
    Sample,
    build_rows,
    document_metrics,
    load_synthetic_samples,
    render_markdown,
    sample_digest,
    select_sample,
    summarise,
    synthetic_structure,
    verify_archive,
)


def _stats(
    *,
    tokens: int = 100,
    lines: int = 10,
    bullet_lines: int = 0,
    has_long_line: bool = False,
    sentence_ends: int = 5,
    ttr_window: float = 0.5,
    ttr_eligible: bool = True,
    long_codes: int = 0,
    negation_cues: int = 0,
    measurements: int = 0,
    english_pharmacy: int = 0,
    abbreviations: int = 0,
) -> DocStats:
    """Build a document with explicit counts for aggregation tests."""
    return DocStats(
        tokens=tokens,
        lines=lines,
        bullet_lines=bullet_lines,
        has_long_line=has_long_line,
        sentence_ends=sentence_ends,
        ttr_window=ttr_window,
        ttr_eligible=ttr_eligible,
        long_codes=long_codes,
        negation_cues=negation_cues,
        measurements=measurements,
        english_pharmacy=english_pharmacy,
        abbreviations=abbreviations,
    )


def test_document_metrics_counts_lists_codes_and_negation() -> None:
    """A bulleted, code-heavy line list is not mistaken for prose."""
    text = (
        "Informe de alta\n"
        "- 1234567 (activo, desde 01/01/2020)\n"
        "- 7654321 (resuelto)\n"
        "No presenta alergias.\n"
    )

    stats = document_metrics(text)

    assert stats.long_codes == 2
    assert stats.bullet_lines == 2
    assert stats.negation_cues == 1
    assert stats.has_long_line is False
    assert stats.sentence_ends == 1


def test_document_metrics_can_exclude_a_label_from_cue_counting() -> None:
    """A cue word inside a fixed diagnosis label is not narrative negation."""
    text = "revisión de medicación pendiente\nNo presenta dolor.\n"
    masked = "revisión de medicación          \nNo presenta dolor.\n"

    assert document_metrics(text).negation_cues == 2
    assert document_metrics(text, masked).negation_cues == 1


def test_document_metrics_detects_a_long_prose_line() -> None:
    """A long sentence on one line is the signal the synthetic corpus lacks."""
    sentence = " ".join(["paciente"] * 45) + "."

    stats = document_metrics(sentence)

    assert stats.has_long_line is True
    assert stats.bullet_lines == 0
    assert stats.sentence_ends == 1


def test_type_token_ratio_is_capped_at_the_first_100_words() -> None:
    """The diversity window keeps long notes from mechanically lowering TTR."""
    unique = [f"z{'a' * index}" for index in range(100)]
    repeated = [unique[0]] * 300

    stats = document_metrics(" ".join(unique + repeated))

    assert stats.ttr_window == 1.0
    assert stats.ttr_eligible is True


def test_short_document_is_not_eligible_for_ttr() -> None:
    """A short note cannot enter the fixed 100-word diversity window."""
    stats = document_metrics(" ".join(["paciente"] * 50))

    assert stats.ttr_eligible is False
    assert stats.ttr_window == 0.0


def test_sentence_end_ignores_abbreviation_dots() -> None:
    """Dots in ``Tto.`` and ``F.`` are not sentence boundaries."""
    stats = document_metrics("Tto. al alta. F. nacimiento.")

    assert stats.sentence_ends == 2


def test_percentage_counts_as_a_measurement() -> None:
    """``95%`` has no word boundary after the sign and used to be dropped."""
    stats = document_metrics("Saturación 95%, dosis 5 mg.")

    assert stats.measurements == 2


def test_select_sample_is_deterministic_and_bounded(tmp_path: Path) -> None:
    """Selection depends on names, not directory order, and respects the size."""
    paths = []
    for name in ["d.txt", "a.txt", "c.txt", "b.txt"]:
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        paths.append(path)

    first = select_sample(paths, 2)
    second = select_sample(list(reversed(paths)), 2)

    assert first == second
    assert len(first) == 2
    assert all(path.name.endswith(".txt") for path in first)
    with pytest.raises(RealismGapError, match="only 4 exist"):
        select_sample(paths, 5)
    with pytest.raises(RealismGapError, match="positive"):
        select_sample(paths, 0)


def test_sample_digest_tracks_names_and_text() -> None:
    """The digest changes when either the selection or the text changes."""
    base = [Sample(name="a.txt", text="hola"), Sample(name="b.txt", text="adios")]
    same = [Sample(name="a.txt", text="hola"), Sample(name="b.txt", text="adios")]
    changed_text = [
        Sample(name="a.txt", text="hola "),
        Sample(name="b.txt", text="adios"),
    ]
    changed_name = [
        Sample(name="a.txt", text="hola"),
        Sample(name="c.txt", text="adios"),
    ]

    assert sample_digest(base) == sample_digest(same)
    assert sample_digest(base) != sample_digest(changed_text)
    assert sample_digest(base) != sample_digest(changed_name)
    assert len(sample_digest(base)) == 64


def test_verify_archive_checks_both_published_digests(tmp_path: Path) -> None:
    """A byte-level change fails even when only one digest is supplied."""
    archive = tmp_path / "codiesp.zip"
    archive.write_bytes(b"synthetic test payload")
    sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    md5 = hashlib.md5(archive.read_bytes()).hexdigest()

    observed = verify_archive(archive, sha256, md5)

    assert observed == {"sha256": sha256, "md5": md5}
    with pytest.raises(RealismGapError, match="SHA-256"):
        verify_archive(archive, "0" * 64, md5)
    with pytest.raises(RealismGapError, match="MD5"):
        verify_archive(archive, sha256, "0" * 32)
    with pytest.raises(RealismGapError, match="does not exist"):
        verify_archive(tmp_path / "missing.zip", sha256, md5)


def test_summarise_pools_rates_and_keeps_per_document_medians() -> None:
    """Long documents do not dominate the pooled rates."""
    short = _stats(
        tokens=100,
        lines=10,
        bullet_lines=1,
        sentence_ends=5,
        negation_cues=1,
        long_codes=1,
    )
    long = _stats(
        tokens=300,
        lines=30,
        bullet_lines=3,
        sentence_ends=3,
        negation_cues=0,
        long_codes=0,
    )

    summary = summarise([short, long])

    assert summary["documents"] == 2
    assert summary["tokens_median"] == 200
    assert summary["tokens_per_line_median"] == 10
    assert summary["bullet_line_pct"] == 10
    assert summary["sentence_end_per_100"] == 2
    assert summary["negation_doc_pct"] == 50
    assert summary["long_code_per_1k"] == 2.5


def test_summarise_handles_one_document() -> None:
    """A one-document sample still reports quartiles instead of raising."""
    summary = summarise([_stats(tokens=80, lines=8)])

    assert summary["tokens_median"] == 80
    assert summary["tokens_p25"] == 80
    assert summary["tokens_p75"] == 80


def _patient() -> dict:
    """Build the single Patient a bundle needs for record construction."""
    return {
        "resourceType": "Patient",
        "id": "pat",
        "name": [{"family": "García"}],
    }


def _active_condition(
    code: str, onset: str | None = None, display: str | None = None
) -> dict:
    """Build an active Condition as the episode filter keeps it."""
    coding: dict[str, str] = {"code": code}
    if display is not None:
        coding["display"] = display
    condition = {
        "resourceType": "Condition",
        "id": f"cond-{code}",
        "clinicalStatus": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/"
                    "condition-clinical",
                    "code": "active",
                }
            ]
        },
        "code": {"coding": [coding]},
        "subject": {"reference": "Patient/pat"},
    }
    if onset is not None:
        condition["onsetDateTime"] = onset
    return condition


def test_synthetic_samples_mask_labels_for_the_cue_count(tmp_path: Path) -> None:
    """The rendered note keeps its labels; only negative counting is masked."""
    path = tmp_path / "patient.json"
    path.write_text(
        json.dumps(
            {
                "resourceType": "Bundle",
                "entry": [
                    {"resource": _patient()},
                    {
                        "resource": _active_condition(
                            "314529007", display="Medication review due (situation)"
                        )
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    sample = load_synthetic_samples([path], seed=1)[0]

    assert "revisión de medicación pendiente" in sample.text
    assert "revisión de medicación pendiente" not in sample.negation_text
    assert "pendiente" not in sample.negation_text
    assert document_metrics(sample.text).negation_cues == 1
    assert document_metrics(sample.text, sample.negation_text).negation_cues == 0


def test_synthetic_structure_counts_the_discharge_episode(
    tmp_path: Path,
) -> None:
    """The structural counts explain what the rendered note carries."""
    first = tmp_path / "first.json"
    first.write_text(
        json.dumps(
            {
                "resourceType": "Bundle",
                "entry": [
                    {"resource": _patient()},
                    {"resource": _active_condition("A", "2000-01-01")},
                    {"resource": _active_condition("B", "2010-01-01")},
                    {
                        "resource": {
                            "resourceType": "MedicationRequest",
                            "id": "med",
                            "status": "active",
                            "intent": "order",
                            "subject": {"reference": "Patient/pat"},
                            "medicationCodeableConcept": {"coding": [{"code": "M1"}]},
                        }
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    second = tmp_path / "second.json"
    second.write_text(
        json.dumps(
            {
                "resourceType": "Bundle",
                "entry": [
                    {"resource": _patient()},
                    {"resource": _active_condition("A", "1990-01-01")},
                    {"resource": _active_condition("C", "2020-01-01")},
                    {"resource": _active_condition("D")},
                ],
            }
        ),
        encoding="utf-8",
    )

    structure = synthetic_structure([first, second])

    assert structure["conditions_median"] == 2.5
    assert structure["distinct_condition_codes_median"] == 2.5
    assert structure["medication_requests_median"] == 0.5
    assert structure["history_span_years_median"] == 20


def test_summarise_ttr_uses_only_eligible_documents() -> None:
    """The diversity median reports the documents that met the window."""
    summary = summarise(
        [
            _stats(ttr_window=0.5, ttr_eligible=True),
            _stats(ttr_window=0.0, ttr_eligible=False),
            _stats(ttr_window=0.7, ttr_eligible=True),
        ]
    )

    assert summary["ttr100_median"] == 0.6
    assert summary["ttr_documents"] == 2


def test_zero_baseline_gap_names_the_missing_side() -> None:
    """A zero baseline does not produce a meaningless '0x more'."""
    real = summarise([_stats(negation_cues=1, sentence_ends=1)])
    synthetic = summarise(
        [_stats(negation_cues=0, english_pharmacy=1, sentence_ends=0)]
    )

    rows = {row["metric"]: row for row in build_rows(real, synthetic)}

    assert rows["Negation / uncertainty cues per 1,000"]["gap"] == "absent in synthetic"
    assert rows["English pharmacy terms per 1,000"]["gap"] == "absent in CodiEsp"
    assert (
        rows["Sentence-ending punctuation per 100 tokens"]["gap"]
        == "absent in synthetic"
    )


def test_gap_names_the_larger_side_without_assuming_direction() -> None:
    """The note-length and abbreviation rows follow whichever side is larger."""
    real = summarise([_stats(tokens=300, lines=10, abbreviations=1)])
    synthetic = summarise([_stats(tokens=100, lines=10, abbreviations=3)])

    rows = {row["metric"]: row for row in build_rows(real, synthetic)}

    assert rows["Tokens per note, median [IQR]"]["gap"] == "CodiEsp 3.0× longer"
    assert rows["Clinical abbreviations per 1,000"]["gap"] == "synthetic 9.0× more"


def test_a_single_stray_token_is_effectively_absent() -> None:
    """One cue in 200 notes is not reported as a tiny multiple."""
    real = summarise([_stats(tokens=1000, negation_cues=100)])
    synthetic = summarise([_stats(tokens=2000, negation_cues=1)])

    rows = {row["metric"]: row for row in build_rows(real, synthetic)}

    assert (
        rows["Negation / uncertainty cues per 1,000"]["gap"]
        == "effectively absent in synthetic"
    )


def test_build_rows_and_markdown_name_both_corpora() -> None:
    """The table has one row per metric and both sample columns."""
    real = summarise([_stats(tokens=100, lines=10, sentence_ends=5)])
    synthetic = summarise([_stats(tokens=200, lines=40, sentence_ends=0)])

    rows = build_rows(real, synthetic)
    table = render_markdown(rows, 1)

    assert len(rows) == 12
    assert all(set(row) == {"metric", "codiesp", "synthetic", "gap"} for row in rows)
    assert "CodiEsp (n=1)" in table
    assert "Synthetic ES (n=1)" in table
    assert "| Metric |" in table
    assert table.count("\n") == len(rows) + 1
    assert realism_gap.DEFAULT_SAMPLE_SIZE == 200
