"""Tests for the FO-09 deploy fixture and entrypoint contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from replay_telemetry import MODEL_ID, load_fixture
from smoke_deploy import assert_evidence_spans, assert_fhir_resources

from cdi.extract.cache import cache_key
from cdi.extract.fields import Language
from cdi.extract.llm import SCHEMA_NAME, build_messages, extraction_json_schema
from cdi.observe.registry import read_bundle
from cdi.review import build_queue_with_signals
from cdi.serve.state import calibration_from_bundle

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = ROOT / "evals" / "deploy"
FIXTURE = DEPLOY_DIR / "fixture.json"
BUNDLE = DEPLOY_DIR / "bundle.json"
CACHE = DEPLOY_DIR / "cache" / "llm"
NOTES = DEPLOY_DIR / "notes"
MANIFEST = ROOT / "infra" / "azure" / "containerapp.yaml"


def test_deploy_fixture_has_one_degraded_note_per_language() -> None:
    """The public demo carries exactly one ES and one EN note."""
    documents = load_fixture(FIXTURE)

    assert [document.language for document in documents] == ["es", "en"]
    for document in documents:
        assert document.text
        assert document.truth
        assert document.prediction.fields
        assert (NOTES / f"degraded_{document.language}.txt").read_text(
            encoding="utf-8"
        ) == document.text


def test_deploy_cache_matches_the_current_prompt_and_schema() -> None:
    """A prompt edit changes every key, so the committed cache must still hit."""
    documents = load_fixture(FIXTURE)

    for document in documents:
        key = cache_key(
            model=MODEL_ID,
            messages=build_messages(document.text, Language(document.language)),
            response_schema=extraction_json_schema(),
            schema_name=SCHEMA_NAME,
            temperature=0.0,
        )
        entry = CACHE / key.key[:2] / f"{key.key}.json"
        assert entry.is_file(), (
            f"deploy cache entry {entry} is missing; run "
            "scripts/prepare_deploy_fixture.py"
        )
        payload = json.loads(entry.read_text(encoding="utf-8"))
        assert payload["model"] == MODEL_ID
        assert payload["response"]


def test_deploy_bundle_is_calibrated_and_matches_the_recorded_model() -> None:
    """The deploy bundle must serve the model the cache was recorded under."""
    artifact = read_bundle(BUNDLE)

    assert artifact.bundle.model_id == MODEL_ID
    assert any(
        row.threshold is not None for row in artifact.bundle.mondrian_quantiles.strata
    ), "the deploy bundle must auto-accept some strata"


def test_each_deploy_note_exercises_review_and_aci() -> None:
    """Both notes need an escalation and an auto-accepted field to audit."""
    artifact = read_bundle(BUNDLE)
    calibration = calibration_from_bundle(artifact.bundle)

    for document in load_fixture(FIXTURE):
        queue, _ = build_queue_with_signals(
            document.text, document.prediction, calibration
        )
        assert queue.escalated, f"{document.document_id} opens no review ticket"
        assert queue.auto_accepted, f"{document.document_id} audits no accepted field"


def test_present_fields_carry_source_spans() -> None:
    """Every present field in the committed extraction cites its source text."""
    for document in load_fixture(FIXTURE):
        for field in document.prediction.fields:
            if field.presence.value == "absent":
                continue
            assert field.evidence is not None
            assert document.text[field.evidence.start : field.evidence.end] == (
                field.evidence.text
            )


def test_smoke_rejects_a_span_that_does_not_map_to_the_note() -> None:
    """The smoke checks offsets, not just that an evidence object exists."""
    text = "Paciente: Ana"
    extraction = {
        "fields": [
            {
                "resource_type": "Patient",
                "field_path": "name",
                "presence": "present",
                "evidence": {"text": "Ana", "start": 10, "end": 13},
            }
        ]
    }

    assert assert_evidence_spans(text, extraction) == 1
    extraction["fields"][0]["evidence"]["start"] = 9
    with pytest.raises(RuntimeError, match="does not map back"):
        assert_evidence_spans(text, extraction)


def test_smoke_requires_a_patient_and_a_clinical_resource() -> None:
    """A FHIR payload with no clinical resource is not a deploy success."""
    fhir = {
        "patient": {"resourceType": "Patient"},
        "conditions": [{"resourceType": "Condition"}],
    }

    assert assert_fhir_resources(fhir) == 2
    with pytest.raises(RuntimeError, match="no Condition"):
        assert_fhir_resources({"patient": {"resourceType": "Patient"}})


def test_azure_manifest_is_free_and_replay_safe() -> None:
    """The manifest must scale to zero, replay, and probe readiness."""
    manifest = MANIFEST.read_text(encoding="utf-8")

    assert "minReplicas: 0" in manifest
    assert "maxReplicas: 1" in manifest
    assert "CDI_DEMO_MODE" in manifest
    assert "value: replay" in manifest
    assert "path: /health/ready" in manifest
    assert "path: /health/live" in manifest
    assert "ghcr-token" in manifest
