"""Tests for the human review queue (F3-03).

The acceptance case is a document that never belonged to a split: one text
file, one extraction, a fitted calibration and a decisions file go through the
CLI and produce an auditable ``review.json``/``review.md``. Unit tests pin the
policy partition, the three verdicts, the grounding rule for edits, and the
strict one-verdict-per-escalated-field contract.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from cdi.conformal.calibration import MondrianCalibration, StratumCalibration
from cdi.conformal.quality import QUALITY_PROXY_VERSION, QualityBucket
from cdi.conformal.scores import SCORE_VERSION
from cdi.eval.cli import main
from cdi.extract import CriticalityStratum, Presence
from cdi.review import (
    DecisionInput,
    ReviewAction,
    ReviewedDocument,
    ReviewedItem,
    ReviewError,
    apply_decisions,
    build_queue,
    build_queue_with_signals,
    load_calibration,
    load_decisions,
    load_document,
    load_extraction,
    render_markdown,
    write_review,
)
from cdi.review import queue as review_queue

FIXTURES = Path(__file__).parent / "fixtures"
NOTE = FIXTURES / "discharge_summary_es.txt"
EXTRACTION = FIXTURES / "extraction_es.json"
STRANGER_ID = "stranger-es-001"


def _calibration(*, threshold: float | None = 0.0) -> MondrianCalibration:
    """Build a four-stratum calibration with one threshold per stratum."""
    strata = tuple(
        StratumCalibration(
            quality=quality,
            criticality=criticality,
            fields=10,
            allowed_errors=0,
            accepted=0,
            errors=0,
            threshold=threshold,
        )
        for quality in QualityBucket
        for criticality in CriticalityStratum
    )
    return MondrianCalibration(
        alpha=0.1,
        quality_threshold=0.5,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=SCORE_VERSION,
        calibration_split="calibration",
        calibration_run="test-run",
        calibration_documents=10,
        calibration_fields=40,
        strata=strata,
    )


def _queue(threshold: float | None = 0.0):
    """Build the fixture's queue under the supplied threshold."""
    return build_queue(
        load_document(NOTE),
        load_extraction(EXTRACTION),
        _calibration(threshold=threshold),
    )


def _all_decisions(queue, *, actions: dict | None = None) -> list[dict]:
    """Accept every escalated field, overriding the supplied instances."""
    overrides = actions or {}
    payload = []
    for item in queue.escalated:
        decision = {
            "resource_type": item.claim.resource_type.value,
            "field_path": item.claim.field_path,
            "occurrence_index": item.claim.occurrence_index,
            "action": "accept",
        }
        decision.update(overrides.get(item.instance, {}))
        payload.append(decision)
    return payload


def _find(queue, resource_type: str, field_path: str, index: int = 0):
    """Return the escalated item of one field instance."""
    for item in queue.escalated:
        claim = item.claim
        if (
            claim.resource_type.value == resource_type
            and claim.field_path == field_path
            and claim.occurrence_index == index
        ):
            return item
    raise AssertionError(f"{resource_type}.{field_path}[{index}] was not escalated")


def test_queue_with_signals_segments_the_note_once(monkeypatch) -> None:
    """The serving layer reuses the queue's measurement, not a second one."""
    calls: list[str] = []
    real = review_queue.quality_signals

    def counting(text, language):
        calls.append(text)
        return real(text, language)

    monkeypatch.setattr("cdi.review.queue.quality_signals", counting)

    queue, signals = build_queue_with_signals(
        load_document(NOTE),
        load_extraction(EXTRACTION),
        _calibration(threshold=0.25),
    )

    assert len(calls) == 1
    assert signals.score == queue.quality_score
    assert 0.0 <= signals.ocr_noise <= 1.0
    assert 0.0 <= signals.character_noise <= 1.0
    assert 0.0 <= signals.perplexity <= 1.0


def test_build_queue_partitions_on_the_calibrated_threshold() -> None:
    """A field is escalated by the F3-01 policy, not by a second rule."""
    queue = _queue(threshold=0.25)

    assert queue.quality_bucket is QualityBucket.HIGH
    assert queue.escalated and queue.auto_accepted
    assert all(item.escalated for item in queue.escalated)
    assert all(not item.escalated for item in queue.auto_accepted)
    assert all(item.score > 0.25 for item in queue.escalated)
    assert all(item.score <= 0.25 for item in queue.auto_accepted)
    assert queue.document_sha256 == hashlib.sha256(NOTE.read_bytes()).hexdigest()
    assert queue.review_volume == len(queue.escalated) / queue.fields


def test_escalated_fields_are_ordered_critical_first_then_by_score() -> None:
    """A reviewer sees the risky critical fields before the rest."""
    queue = _queue()
    order = [
        (0 if item.criticality is CriticalityStratum.CRITICAL else 1, -item.score)
        for item in queue.escalated
    ]

    assert order == sorted(order)


def test_uncalibrated_stratum_escalates_every_field() -> None:
    """A stratum with no threshold sends all of its fields to review."""
    calibration = _calibration(threshold=1.0)
    rows = []
    for row in calibration.strata:
        if (
            row.quality is QualityBucket.HIGH
            and row.criticality is CriticalityStratum.CRITICAL
        ):
            row = row.model_copy(update={"threshold": None})
        rows.append(row)
    queue = build_queue(
        load_document(NOTE),
        load_extraction(EXTRACTION),
        calibration.model_copy(update={"strata": tuple(rows)}),
    )

    critical = [
        item
        for item in queue.escalated + queue.auto_accepted
        if item.criticality is CriticalityStratum.CRITICAL
    ]
    assert critical
    assert all(item.escalated for item in critical)


def test_accept_edit_reject_end_to_end(tmp_path: Path) -> None:
    """The three verdicts produce final values and ACI labels."""
    queue = _queue()
    decisions = _all_decisions(
        queue,
        actions={
            _find(queue, "AllergyIntolerance", "code").instance: {"action": "accept"},
            _find(queue, "AllergyIntolerance", "reaction.manifestation").instance: {
                "action": "reject"
            },
            _find(queue, "Condition", "code").instance: {
                "action": "edit",
                "presence": "present",
                "value": "diabetes mellitus tipo 2",
                "evidence": "diabetes mellitus tipo 2 (E11)",
                "note": "wrong condition",
            },
        },
    )

    review = apply_decisions(
        queue,
        tuple(DecisionInput.model_validate(item) for item in decisions),
        load_document(NOTE),
        reviewer="tester",
        review_id="stranger-review",
    )

    assert review.summary.accepted == len(queue.escalated) - 2
    assert review.summary.edited == 1
    assert review.summary.rejected == 1
    assert len(review.labels) == len(queue.escalated)
    by_instance = {
        (label.resource_type, label.field_path, label.occurrence_index): label.correct
        for label in review.labels
    }
    assert by_instance[("AllergyIntolerance", "code", 0)]
    assert not by_instance[("AllergyIntolerance", "reaction.manifestation", 0)]
    assert not by_instance[("Condition", "code", 0)]

    final = {
        (field.resource_type, field.field_path, field.occurrence_index): field
        for field in review.final_fields
    }
    assert ("AllergyIntolerance", "reaction.manifestation", 0) not in final
    edited = final[("Condition", "code", 0)]
    assert edited.value == "diabetes mellitus tipo 2"

    json_path, markdown_path = write_review(review, tmp_path)
    stored = ReviewedDocument.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert stored.summary == review.summary
    assert "| Condition.code[0] | present: hipertensión arterial esencial |" in (
        markdown_path.read_text(encoding="utf-8")
    )
    assert markdown_path.read_text(encoding="utf-8").endswith("\n")


def test_edit_can_correct_a_false_positive_to_absent() -> None:
    """An edit is not only a value change; it can remove a fabricated field."""
    queue = _queue()
    target = _find(queue, "Patient", "name")
    decisions = _all_decisions(
        queue,
        actions={
            target.instance: {
                "action": "edit",
                "presence": "absent",
            }
        },
    )

    review = apply_decisions(
        queue,
        tuple(DecisionInput.model_validate(item) for item in decisions),
        load_document(NOTE),
        reviewer="tester",
        review_id="false-positive",
    )

    corrected = next(item.corrected for item in review.escalated if item.corrected)
    assert corrected.presence is Presence.ABSENT
    assert corrected.value is None
    final = {
        (field.resource_type.value, field.field_path): field
        for field in review.final_fields
    }
    assert final[("Patient", "name")].presence is Presence.ABSENT


def test_a_stated_edit_must_be_grounded_in_the_note() -> None:
    """A correction that is not in the document is refused, not invented."""
    queue = _queue()
    target = _find(queue, "Condition", "code")
    decisions = _all_decisions(
        queue,
        actions={
            target.instance: {
                "action": "edit",
                "presence": "present",
                "value": "un diagnóstico inventado",
            }
        },
    )

    with pytest.raises(ReviewError, match="is not in the document"):
        apply_decisions(
            queue,
            tuple(DecisionInput.model_validate(item) for item in decisions),
            load_document(NOTE),
            reviewer="tester",
            review_id="ungrounded",
        )


def test_an_evidence_span_must_match_the_document() -> None:
    """Offsets copied from another note are rejected."""
    queue = _queue()
    target = _find(queue, "Condition", "code")
    decisions = _all_decisions(
        queue,
        actions={
            target.instance: {
                "action": "edit",
                "presence": "present",
                "value": "diabetes mellitus tipo 2",
                "evidence": {
                    "text": "diabetes mellitus tipo 2",
                    "start": 0,
                    "end": 26,
                },
            }
        },
    )

    with pytest.raises(ReviewError, match="does not sit at its offsets"):
        apply_decisions(
            queue,
            tuple(DecisionInput.model_validate(item) for item in decisions),
            load_document(NOTE),
            reviewer="tester",
            review_id="bad-span",
        )


def test_decisions_must_cover_every_escalated_field_exactly_once() -> None:
    """A partial or duplicated review cannot be written as complete."""
    queue = _queue()
    complete = _all_decisions(queue)
    text = load_document(NOTE)

    with pytest.raises(ReviewError, match="no decision"):
        apply_decisions(
            queue,
            tuple(DecisionInput.model_validate(item) for item in complete[:-1]),
            text,
            reviewer="tester",
            review_id="missing",
        )

    duplicated = complete + [complete[0]]
    with pytest.raises(ReviewError, match="duplicate decision"):
        apply_decisions(
            queue,
            tuple(DecisionInput.model_validate(item) for item in duplicated),
            text,
            reviewer="tester",
            review_id="duplicate",
        )

    unknown = complete + [
        {
            "resource_type": "Patient",
            "field_path": "name",
            "occurrence_index": 99,
            "action": "accept",
        }
    ]
    with pytest.raises(ReviewError, match="not escalated"):
        apply_decisions(
            queue,
            tuple(DecisionInput.model_validate(item) for item in unknown),
            text,
            reviewer="tester",
            review_id="unknown",
        )


def test_decisions_file_accepts_a_bare_list_and_an_object(tmp_path: Path) -> None:
    """Both documented decisions-file forms load."""
    queue = _queue()
    payload = _all_decisions(queue)
    bare = tmp_path / "bare.json"
    wrapped = tmp_path / "wrapped.json"
    bare.write_text(json.dumps(payload), encoding="utf-8")
    wrapped.write_text(json.dumps({"decisions": payload}), encoding="utf-8")

    assert load_decisions(bare) == load_decisions(wrapped)


def test_calibration_loads_from_a_conformal_report(tmp_path: Path) -> None:
    """The existing report is a valid calibration source."""
    calibration = _calibration()
    report = tmp_path / "conformal.json"
    report.write_text(
        json.dumps({"calibration": calibration.model_dump(mode="json")}),
        encoding="utf-8",
    )
    standalone = tmp_path / "calibration.json"
    standalone.write_text(calibration.model_dump_json(), encoding="utf-8")

    assert load_calibration(report) == calibration
    assert load_calibration(standalone) == calibration


def test_build_queue_rejects_evidence_that_does_not_match_the_note() -> None:
    """A stale extraction stops the queue instead of showing wrong quotes."""
    with pytest.raises(ReviewError, match="evidence does not match"):
        build_queue(
            load_document(NOTE)[:100],
            load_extraction(EXTRACTION),
            _calibration(),
        )


def test_build_queue_rejects_a_calibration_from_another_score() -> None:
    """Thresholds are only valid for the score and proxy that fitted them."""
    text = load_document(NOTE)
    extraction = load_extraction(EXTRACTION)
    for field in ("quality_proxy", "score_version"):
        calibration = _calibration().model_copy(update={field: "other-version"})
        with pytest.raises(ReviewError, match="does not match"):
            build_queue(text, extraction, calibration)


def test_apply_decisions_rejects_text_from_another_document() -> None:
    """Reviewer corrections cannot be grounded in a different note."""
    queue = _queue()
    decisions = tuple(
        DecisionInput.model_validate(item) for item in _all_decisions(queue)
    )

    with pytest.raises(ReviewError, match="does not match the document"):
        apply_decisions(
            queue,
            decisions,
            load_document(NOTE) + " ",
            reviewer="tester",
            review_id="wrong-note",
        )


def test_edit_rejects_an_ambiguous_evidence_quote() -> None:
    """A repeated quote is not silently resolved to its first occurrence."""
    queue = _queue()
    target = _find(queue, "Condition", "code")
    decisions = _all_decisions(
        queue,
        actions={
            target.instance: {
                "action": "edit",
                "presence": "present",
                "value": "de",
                "evidence": "de",
            }
        },
    )

    with pytest.raises(ReviewError, match="appears"):
        apply_decisions(
            queue,
            tuple(DecisionInput.model_validate(item) for item in decisions),
            load_document(NOTE),
            reviewer="tester",
            review_id="ambiguous",
        )


def test_render_markdown_lists_every_field() -> None:
    """The human record keeps one row per escalated field."""
    queue = _queue()
    review = apply_decisions(
        queue,
        tuple(DecisionInput.model_validate(item) for item in _all_decisions(queue)),
        load_document(NOTE),
        reviewer="tester",
        review_id="markdown",
    )

    markdown = render_markdown(review)

    assert markdown.count("| AllergyIntolerance.code[0] |") == 1
    assert "## Auto-accepted fields" in markdown
    assert markdown.endswith("\n")


def _write_stranger_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Copy the fixture into a document id no split knows."""
    text = NOTE.read_text(encoding="utf-8")
    payload = json.loads(EXTRACTION.read_text(encoding="utf-8"))
    payload["document_id"] = STRANGER_ID

    document = tmp_path / "stranger.txt"
    extraction = tmp_path / "stranger.json"
    calibration = tmp_path / "calibration.json"
    document.write_text(text, encoding="utf-8")
    extraction.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    calibration.write_text(_calibration().model_dump_json(), encoding="utf-8")
    return document, extraction, calibration


def test_a_strangers_document_goes_through_the_queue_end_to_end(
    tmp_path: Path,
) -> None:
    """One text file, one extraction and a calibration go through the CLI."""
    document, extraction, calibration = _write_stranger_inputs(tmp_path)
    queue = build_queue(
        document.read_text(encoding="utf-8"),
        load_extraction(extraction),
        load_calibration(calibration),
    )
    decisions = tmp_path / "decisions.json"
    decisions.write_text(
        json.dumps(_all_decisions(queue), ensure_ascii=False), encoding="utf-8"
    )
    out_dir = tmp_path / "review"

    code = main(
        [
            "review",
            "--document",
            str(document),
            "--extraction",
            str(extraction),
            "--calibration",
            str(calibration),
            "--reviewer",
            "a-stranger",
            "--decisions",
            str(decisions),
            "--review-id",
            "stranger",
            "--out",
            str(out_dir),
        ]
    )

    assert code == 0
    review = ReviewedDocument.model_validate_json(
        (out_dir / "review.json").read_text(encoding="utf-8")
    )
    assert review.document_id == STRANGER_ID
    assert review.reviewer == "a-stranger"
    assert review.summary.escalated == len(queue.escalated)
    assert review.summary.accepted == len(queue.escalated)
    assert (out_dir / "review.md").exists()
    payload = json.loads((out_dir / "review.json").read_text(encoding="utf-8"))
    assert "final_fields" in payload
    assert len(review.final_fields) == queue.fields


def test_cli_requires_a_decisions_file_without_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-interactive run cannot silently leave fields undecided."""
    document, extraction, calibration = _write_stranger_inputs(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    code = main(
        [
            "review",
            "--document",
            str(document),
            "--extraction",
            str(extraction),
            "--calibration",
            str(calibration),
            "--reviewer",
            "tester",
            "--out",
            str(tmp_path / "review"),
        ]
    )

    assert code == 1
    assert not (tmp_path / "review" / "review.json").exists()


def test_cli_completes_a_document_with_no_escalated_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fully auto-accepted note needs no decisions file."""
    document, extraction, _ = _write_stranger_inputs(tmp_path)
    calibration = tmp_path / "all-accepted.json"
    calibration.write_text(
        _calibration(threshold=1.0).model_dump_json(), encoding="utf-8"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    out_dir = tmp_path / "review"

    code = main(
        [
            "review",
            "--document",
            str(document),
            "--extraction",
            str(extraction),
            "--calibration",
            str(calibration),
            "--reviewer",
            "tester",
            "--out",
            str(out_dir),
        ]
    )

    assert code == 0
    review = ReviewedDocument.model_validate_json(
        (out_dir / "review.json").read_text(encoding="utf-8")
    )
    assert review.summary.escalated == 0
    assert review.summary.auto_accepted == review.summary.fields
    assert review.summary.review_volume == 0.0


def test_interactive_review_accepts_every_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The interactive path builds the same decisions as a file."""
    document, extraction, calibration = _write_stranger_inputs(tmp_path)
    queue = build_queue(
        document.read_text(encoding="utf-8"),
        load_extraction(extraction),
        load_calibration(calibration),
    )
    monkeypatch.setattr(sys, "stdin", _TTY())
    monkeypatch.setattr("builtins.input", lambda prompt="": "a")

    code = main(
        [
            "review",
            "--document",
            str(document),
            "--extraction",
            str(extraction),
            "--calibration",
            str(calibration),
            "--reviewer",
            "interactive",
            "--out",
            str(tmp_path / "review"),
        ]
    )

    assert code == 0
    review = ReviewedDocument.model_validate_json(
        (tmp_path / "review" / "review.json").read_text(encoding="utf-8")
    )
    assert review.summary.accepted == len(queue.escalated)
    assert review.summary.edited == 0
    assert review.summary.rejected == 0


def test_running_the_same_review_twice_requires_force(tmp_path: Path) -> None:
    """An existing artifact is not silently replaced."""
    queue = _queue()
    decisions = tuple(
        DecisionInput.model_validate(item) for item in _all_decisions(queue)
    )
    review = apply_decisions(
        queue,
        decisions,
        load_document(NOTE),
        reviewer="tester",
        review_id="twice",
    )
    write_review(review, tmp_path)

    with pytest.raises(ReviewError, match="already exists"):
        write_review(review, tmp_path)
    assert write_review(review, tmp_path, force=True)[0].exists()


class _TTY(io.StringIO):
    """A stdin stand-in that reports itself as a terminal."""

    def isatty(self) -> bool:
        """Pretend an operator is present."""
        return True


def test_decision_input_rejects_a_value_on_accept() -> None:
    """Only an edit carries a correction."""
    with pytest.raises(ValidationError, match="only an edit"):
        DecisionInput.model_validate(
            {
                "resource_type": "Patient",
                "field_path": "name",
                "action": "accept",
                "value": "someone",
            }
        )


def test_decision_input_requires_a_value_for_a_stated_edit() -> None:
    """A stated correction without a value is incomplete."""
    with pytest.raises(ValidationError, match="requires a value"):
        DecisionInput.model_validate(
            {
                "resource_type": "Patient",
                "field_path": "name",
                "action": "edit",
                "presence": "present",
            }
        )


def test_a_correction_cannot_move_to_another_field() -> None:
    """A correction keeps the field identity it was reviewed under."""
    queue = _queue()
    item = _find(queue, "Condition", "code", 0)
    other = _find(queue, "Patient", "name").claim

    with pytest.raises(ValidationError, match="identity"):
        ReviewedItem(
            **item.model_dump(),
            action=ReviewAction.EDIT,
            reviewer="tester",
            decided_at=datetime.now(UTC),
            corrected=other,
        )
