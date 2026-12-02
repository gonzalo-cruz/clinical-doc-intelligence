"""Tests for Extraction v0 (LiteLLM + JSON-schema output)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cdi.degrade import DegradationConfig
from cdi.eval.extraction import (
    CORRECTIONS_FILE,
    VALIDITY_FILE,
    ExtractionInput,
    default_run_id,
    extraction_inputs,
    run_extraction,
    write_llm_run,
)
from cdi.eval.harness import SplitGroundTruth
from cdi.eval.predictions import Variant
from cdi.eval.splits import SplitDocument, SplitManifest, SplitName
from cdi.extract import DocumentExtraction, Language, Presence
from cdi.extract.llm import (
    DEFAULT_MODEL,
    ExtractionError,
    LiteLlmClient,
    build_extraction,
    build_messages,
    extract_document,
    extraction_json_schema,
    parse_payload,
    resolve_evidence,
)
from cdi.ingest import GroundTruthDocument

FIXTURES = Path(__file__).parent / "fixtures"
TEXT = (FIXTURES / "discharge_summary_es.txt").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _offline_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep LiteLLM's import from fetching a model-cost map in tests."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def fixture_extraction() -> dict[str, Any]:
    """Load the hand-written extraction used as a provider response."""
    payload = json.loads((FIXTURES / "extraction_es.json").read_text(encoding="utf-8"))
    payload.pop("document_id")
    payload.pop("language")
    return payload


def provider_payload() -> dict[str, Any]:
    """Convert the fixture extraction into the provider's flat payload."""
    fields = []
    for field in fixture_extraction()["fields"]:
        evidence = field["evidence"]
        fields.append(
            {
                "resource_type": field["resource_type"],
                "field_path": field["field_path"],
                "occurrence_index": field["occurrence_index"],
                "presence": field["presence"],
                "value": field["value"],
                "evidence_text": evidence["text"] if evidence else None,
            }
        )
    return {"fields": fields}


class FakeClient:
    """Scripted completion client that never touches a provider."""

    model = "fake/structured"

    def __init__(self, responses: Sequence[str]) -> None:
        """Store the scripted responses and an empty call log."""
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Return the next scripted response and record the request."""
        self.calls.append(
            {
                "messages": list(messages),
                "response_schema": dict(response_schema),
                "schema_name": schema_name,
            }
        )
        return self.responses.pop(0)


def test_schema_is_flat_and_names_the_catalogue() -> None:
    """The provider schema uses no references or unions it cannot resolve."""
    schema = extraction_json_schema()

    encoded = json.dumps(schema)
    assert "$ref" not in encoded
    assert "anyOf" not in encoded
    item = schema["properties"]["fields"]["items"]
    assert item["properties"]["field_path"]["enum"] == sorted(
        set(item["properties"]["field_path"]["enum"])
    )
    assert "code" in item["properties"]["field_path"]["enum"]
    assert "dosageInstruction.timing" in item["properties"]["field_path"]["enum"]
    assert item["properties"]["value"]["nullable"] is True
    assert item["properties"]["evidence_text"]["nullable"] is True


def test_messages_carry_the_note_and_language() -> None:
    """The user message fences the note; the system prompt states the field rules."""
    messages = build_messages(TEXT, Language.ES)

    assert messages[0]["role"] == "system"
    assert "Condition.code is the diagnosis display term" in messages[0]["content"]
    assert "does not make a field negated" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "Language: es" in messages[1]["content"]
    assert TEXT in messages[1]["content"]


def test_parse_payload_strips_a_markdown_fence() -> None:
    """A fenced JSON object is accepted; the payload is the same."""
    raw = "```json\n" + json.dumps(provider_payload()) + "\n```"

    payload = parse_payload(raw)

    assert len(payload.fields) == 11


def test_parse_payload_rejects_non_json() -> None:
    """A prose answer is a loud extraction failure, not an empty document."""
    with pytest.raises(ExtractionError, match="not valid JSON"):
        parse_payload("I found three conditions.")


def test_build_extraction_grounds_every_present_field() -> None:
    """Every cited span slices back to the quote in the source."""
    payload = parse_payload(json.dumps(provider_payload()))

    extraction = build_extraction("doc-1", Language.ES, TEXT, payload)

    assert isinstance(extraction, DocumentExtraction)
    for field in extraction.fields:
        if field.evidence is not None:
            assert TEXT[field.evidence.start : field.evidence.end] == (
                field.evidence.text
            )


def test_resolve_evidence_folds_accents_only_to_locate() -> None:
    """A model quote without accents still returns the original source span."""
    span = resolve_evidence(TEXT, "hipertension arterial esencial", None)

    assert span is not None
    assert span.text == "hipertensión arterial esencial"
    assert TEXT[span.start : span.end] == span.text


def test_resolve_evidence_falls_back_to_the_value() -> None:
    """A missing quote may be recovered when the canonical value is verbatim."""
    span = resolve_evidence(TEXT, None, "ramipril")

    assert span is not None
    assert span.text == "ramipril"


def test_resolve_evidence_relocates_a_quote_that_names_only_the_code() -> None:
    """A condition cites its display term, never the code beside it (D30)."""
    span = resolve_evidence(
        TEXT,
        "I10",
        "hipertensión arterial esencial",
        surface_form="hipertensión arterial esencial",
    )

    assert span is not None
    assert span.text == "hipertensión arterial esencial"
    assert "I10" not in span.text


def test_resolve_evidence_rejects_a_code_when_the_term_is_damaged() -> None:
    """A damaged display term does not let a code-only citation through."""
    text = "Juicio: hipertens1ón arterial esencial (I10)."

    assert (
        resolve_evidence(
            text,
            "I10",
            "hipertensión arterial esencial",
            surface_form="hipertensión arterial esencial",
        )
        is None
    )


def test_resolve_evidence_accepts_a_damaged_copy_of_the_term() -> None:
    """OCR damage to the term still grounds the field it names."""
    text = "Juicio: hipertens1ón arterial esencial."

    span = resolve_evidence(
        text,
        "hipertens1ón arterial esencial",
        "hipertensión arterial esencial",
        surface_form="hipertensión arterial esencial",
    )

    assert span is not None
    assert span.text == "hipertens1ón arterial esencial"


def test_resolve_evidence_accepts_an_unaccented_copy_of_the_term() -> None:
    """Accent loss is normalisation, not an ungrounded quote."""
    span = resolve_evidence(
        TEXT,
        "hipertension arterial esencial",
        "hipertension arterial esencial",
        surface_form="hipertension arterial esencial",
    )

    assert span is not None
    assert span.text == "hipertensión arterial esencial"


def test_resolve_evidence_rejects_a_close_but_different_diagnosis() -> None:
    """A similar term with a different number is not an OCR-damaged copy."""
    text = "Diagnósticos: diabetes mellitus tipo 1."

    assert (
        resolve_evidence(
            text,
            "diabetes mellitus tipo 1",
            "diabetes mellitus tipo 2",
            surface_form="diabetes mellitus tipo 2",
        )
        is None
    )


def test_resolve_evidence_widens_a_negated_span_to_its_cue() -> None:
    """A bare value is not evidence that the note denies it."""
    text = "Alergias. Niega alergia a penicilina. Sin otras."

    span = resolve_evidence(
        text,
        "penicilina",
        "penicilina",
        surface_form="penicilina",
        presence=Presence.NEGATED,
        language=Language.ES,
    )

    assert span is not None
    assert "Niega" in span.text
    assert "penicilina" in span.text


def test_resolve_evidence_does_not_lend_a_cue_across_a_contrast() -> None:
    """Denying one finding does not deny the one after "pero" (D30)."""
    text = "Niega asma, pero confirma alergia a penicilina."

    assert (
        resolve_evidence(
            text,
            "penicilina",
            "penicilina",
            surface_form="penicilina",
            presence=Presence.NEGATED,
            language=Language.ES,
        )
        is None
    )


def test_resolve_evidence_rejects_a_negation_without_a_cue() -> None:
    """A sentence with no negation cue cannot support a negated field."""
    text = "Alergias: penicilina."

    assert (
        resolve_evidence(
            text,
            "penicilina",
            "penicilina",
            surface_form="penicilina",
            presence=Presence.NEGATED,
            language=Language.ES,
        )
        is None
    )


def test_resolve_evidence_uses_the_occurrence_index_for_a_repeated_value() -> None:
    """Relocating a value must not jump to another resource's identical term."""
    text = "Diagnósticos: asma. Diagnósticos: asma."

    span = resolve_evidence(text, None, "asma", occurrence_index=1)

    assert span is not None
    assert span.start == text.rindex("asma")


def test_resolve_evidence_rejects_an_occurrence_the_note_does_not_have() -> None:
    """One mention cannot stand in for a second resource the model invented."""
    assert resolve_evidence(
        "Diagnósticos: asma.", None, "asma", occurrence_index=1
    ) is (None)


def test_resolve_evidence_joins_a_quote_broken_across_a_line_break() -> None:
    """Formatting differences do not make a correct quote ungrounded."""
    text = "Juicio clínico:\nhipertensión arterial esencial. Tratamiento."

    span = resolve_evidence(
        text,
        "clínico: hipertensión arterial esencial",
        "hipertensión arterial esencial",
    )

    assert span is not None
    assert text[span.start : span.end] == span.text
    assert "hipertensión arterial esencial" in span.text


def test_build_extraction_cites_the_display_term_not_the_code() -> None:
    """A model that quotes the code gets a span the term supports, not the code."""
    payload = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "hipertensión arterial esencial",
                        "evidence_text": "(I10)",
                    }
                ]
            }
        )
    )

    extraction = build_extraction("doc-1", Language.ES, TEXT, payload)

    evidence = extraction.fields[0].evidence
    assert evidence is not None
    assert evidence.text == "hipertensión arterial esencial"
    assert TEXT[evidence.start : evidence.end] == evidence.text


def test_build_extraction_rejects_ungrounded_evidence() -> None:
    """An invented quote fails the document instead of shifting the offsets."""
    payload = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "UNGROUNDED",
                        "evidence_text": "a sentence that is not in the note",
                    }
                ]
            }
        )
    )

    with pytest.raises(ExtractionError, match="has no evidence"):
        build_extraction("doc-1", Language.ES, TEXT, payload)


def test_build_extraction_rejects_an_empty_payload() -> None:
    """An empty object is not a valid extraction of a clinical note."""
    payload = parse_payload('{"fields": []}')

    with pytest.raises(ExtractionError, match="no fields"):
        build_extraction("doc-1", Language.ES, TEXT, payload)


def test_build_extraction_clears_absent_rows() -> None:
    """An absent row cannot smuggle a value or a quote into the schema."""
    payload = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "AllergyIntolerance",
                        "field_path": "reaction.manifestation",
                        "occurrence_index": 0,
                        "presence": "absent",
                        "value": "rash",
                        "evidence_text": "rash",
                    }
                ]
            }
        )
    )

    extraction = build_extraction("doc-1", Language.ES, TEXT, payload)

    assert extraction.fields[0].value is None
    assert extraction.fields[0].evidence is None


def test_build_extraction_drops_a_path_from_the_wrong_resource() -> None:
    """A valid path under the wrong resource cannot be represented."""
    payload = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "Condition",
                        "field_path": "code",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "hipertensión",
                        "evidence_text": "hipertensión",
                    },
                    {
                        "resource_type": "AllergyIntolerance",
                        "field_path": "clinicalStatus",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "active",
                        "evidence_text": "activo",
                    },
                ]
            }
        )
    )

    extraction = build_extraction("doc-1", Language.ES, TEXT, payload)

    assert len(extraction.fields) == 1
    assert extraction.fields[0].field_path == "code"


def test_build_extraction_rejects_an_unknown_path() -> None:
    """A payload with no catalogue field is not a valid extraction."""
    payload = parse_payload(
        json.dumps(
            {
                "fields": [
                    {
                        "resource_type": "Condition",
                        "field_path": "severity",
                        "occurrence_index": 0,
                        "presence": "present",
                        "value": "severe",
                        "evidence_text": "hipertensión",
                    }
                ]
            }
        )
    )

    with pytest.raises(ExtractionError, match="no catalogue fields"):
        build_extraction("doc-1", Language.ES, TEXT, payload)


def test_resolve_evidence_recovers_a_quote_damaged_by_ocr() -> None:
    """One damaged character does not discard an otherwise correct quote."""
    span = resolve_evidence(TEXT, "hipertens1ón arterial esencial", None)

    assert span is not None
    assert TEXT[span.start : span.end] == span.text
    assert "hipertensión arterial esencial" in span.text


def test_extract_document_passes_the_schema_to_the_client() -> None:
    """The client receives the exact structured-output request."""
    client = FakeClient([json.dumps(provider_payload())])

    extraction = extract_document("doc-1", Language.ES, TEXT, client=client)

    assert extraction.document_id == "doc-1"
    assert client.calls[0]["schema_name"] == "clinical_document_extraction"
    assert client.calls[0]["response_schema"] == extraction_json_schema()


def test_litellm_client_refuses_a_gemini_model_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI fails with a sentence instead of a provider stack trace."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ExtractionError, match="GEMINI_API_KEY"):
        LiteLlmClient(model="gemini/gemini-2.5-flash")


def test_litellm_client_refuses_a_mistral_model_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mistral gets the same fail-fast check as the other hosted providers."""
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    with pytest.raises(ExtractionError, match="MISTRAL_API_KEY"):
        LiteLlmClient(model="mistral/mistral-medium-latest")


def test_litellm_client_uses_the_model_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``CDI_MODEL`` is the default when no model is passed."""
    monkeypatch.setenv("CDI_MODEL", "ollama/qwen2.5:3b")

    client = LiteLlmClient()
    explicit_empty = LiteLlmClient(model="")

    assert client.model == "ollama/qwen2.5:3b"
    assert explicit_empty.model == "ollama/qwen2.5:3b"


def test_litellm_client_passes_a_json_schema_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The production adapter asks LiteLLM for structured output."""
    import litellm

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    captured: dict[str, Any] = {}
    raw = json.dumps(provider_payload())

    def fake_completion(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=raw)),
            ]
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    client = LiteLlmClient(model="gemini/gemini-2.5-flash")

    content = client.complete(
        messages=[{"role": "user", "content": "note"}],
        response_schema=extraction_json_schema(),
        schema_name="clinical_document_extraction",
    )

    assert content == raw
    response_format = captured["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "clinical_document_extraction"
    assert response_format["json_schema"]["schema"] == extraction_json_schema()
    assert captured["temperature"] == 0.0


def test_litellm_client_wraps_a_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider exception becomes one named extraction failure."""
    import litellm

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def fake_completion(**kwargs: Any) -> Any:
        raise RuntimeError("quota exhausted")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    client = LiteLlmClient(model="gemini/gemini-2.5-flash")

    with pytest.raises(ExtractionError, match="quota exhausted"):
        client.complete(
            messages=[{"role": "user", "content": "note"}],
            response_schema=extraction_json_schema(),
            schema_name="clinical_document_extraction",
        )


def test_default_model_is_gemini() -> None:
    """The documented primary model stays the fallback."""
    assert DEFAULT_MODEL.startswith("gemini/")


def test_default_run_id_is_directory_safe() -> None:
    """A provider slash cannot leak into the prediction-run id."""
    assert default_run_id("dev", "gemini/gemini-2.5-flash") == (
        "llm-dev-gemini-gemini-2.5-flash"
    )


def _ground_truth() -> SplitGroundTruth:
    """Build one-document ground truth without touching the corpus."""
    document_id = "syn-es-test"
    digest = "0" * 64
    manifest = SplitManifest(
        split=SplitName.DEV,
        generator="test",
        generator_version="1",
        seed=1,
        split_seed=1,
        render_seed=1,
        degradation_seed=1,
        languages=(Language.ES,),
        degradation=DegradationConfig(seed=1),
        patient_ids=["patient-1"],
        documents=[
            SplitDocument(
                document_id=document_id,
                patient_id="patient-1",
                language=Language.ES,
                render_seed=1,
                clean_sha256=digest,
                degraded_sha256=digest,
                ground_truth_sha256=digest,
                clean_fields_sha256=digest,
                degraded_fields_sha256=digest,
                artifact="documents/syn-es-test.json",
            )
        ],
    )
    return SplitGroundTruth(
        manifest=manifest,
        documents={document_id: GroundTruthDocument(document_id=document_id)},
        texts={document_id: {Variant.CLEAN: TEXT, Variant.DEGRADED: TEXT}},
        labels={document_id: {Variant.CLEAN: (), Variant.DEGRADED: ()}},
        languages={document_id: Language.ES},
    )


def test_extraction_inputs_repeat_each_variant() -> None:
    """Both variants of one document are requested by default."""
    inputs = extraction_inputs(_ground_truth())

    assert [item.variant for item in inputs] == [Variant.CLEAN, Variant.DEGRADED]
    assert {item.document_id for item in inputs} == {"syn-es-test"}


def test_extraction_inputs_reject_a_non_positive_limit() -> None:
    """A zero limit would make an empty run look valid."""
    with pytest.raises(ValueError, match="positive"):
        extraction_inputs(_ground_truth(), limit=0)


def test_run_extraction_counts_failures() -> None:
    """One bad response does not hide the good document beside it."""
    documents = [
        ExtractionInput("doc-a", Language.ES, Variant.CLEAN, TEXT),
        ExtractionInput("doc-b", Language.ES, Variant.CLEAN, TEXT),
    ]
    client = FakeClient([json.dumps(provider_payload()), "not json"])

    predictions, report, corrections = run_extraction(documents, client, max_retries=0)

    assert set(predictions[Variant.CLEAN]) == {"doc-a"}
    assert report.documents == 2
    assert report.valid == 1
    assert report.rate == 0.5
    assert report.failures[0].document_id == "doc-b"
    assert [item.document_id for item in corrections.failed] == ["doc-b"]
    assert corrections.calls == 2


def test_write_llm_run_writes_valid_documents_and_validity(
    tmp_path: Path,
) -> None:
    """A run carries the manifest, the valid extraction and both reports."""
    client = FakeClient(
        [json.dumps(provider_payload()), json.dumps(provider_payload())]
    )

    report, corrections = write_llm_run(
        _ground_truth(), tmp_path / "run", client, limit=1
    )

    assert report.documents == 2
    assert report.valid == 2
    assert corrections.valid_first_attempt == 2
    assert (tmp_path / "run" / "manifest.json").is_file()
    assert (tmp_path / "run" / "clean" / "syn-es-test.json").is_file()
    assert (tmp_path / "run" / VALIDITY_FILE).is_file()
    validity = json.loads((tmp_path / "run" / VALIDITY_FILE).read_text("utf-8"))
    assert validity["valid"] == 2
    assert validity["passed"] is True
    corrections_payload = json.loads(
        (tmp_path / "run" / CORRECTIONS_FILE).read_text("utf-8")
    )
    assert corrections_payload["recovered_by_round"] == [0, 0]
    assert corrections_payload["cost"]["retry_calls"] == 0


def test_write_llm_run_refuses_a_non_empty_destination(
    tmp_path: Path,
) -> None:
    """A stale document must not sit beside a new run's failure."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "stale.json").write_text("{}", encoding="utf-8")
    client = FakeClient([json.dumps(provider_payload())])

    with pytest.raises(ExtractionError, match="not empty"):
        write_llm_run(_ground_truth(), run_dir, client, limit=1)
