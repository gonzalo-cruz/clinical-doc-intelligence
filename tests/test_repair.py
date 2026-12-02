"""Tests for the bounded self-correction loop (FE-05)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from cdi.eval.extraction import ExtractionInput, run_extraction
from cdi.eval.predictions import Variant
from cdi.extract import Language
from cdi.extract.llm import (
    MAX_FEEDBACK_ISSUES,
    ExtractionError,
    build_repair_messages,
)
from cdi.observe.cost import CallLedger, CallUsage
from cdi.validate import (
    DEFAULT_MAX_RETRIES,
    MAX_RETRIES,
    extract_with_correction,
)

FIXTURES = Path(__file__).parent / "fixtures"
TEXT = (FIXTURES / "discharge_summary_es.txt").read_text(encoding="utf-8")
DOCUMENT_ID = "syn-es-000123"


def provider_payload() -> dict[str, Any]:
    """Convert the hand-written extraction into the provider's flat payload."""
    extraction = json.loads(
        (FIXTURES / "extraction_es.json").read_text(encoding="utf-8")
    )
    fields = []
    for field in extraction["fields"]:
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


def with_value(field_path: str, value: str) -> dict[str, Any]:
    """Return the valid payload with one field's value replaced."""
    payload = provider_payload()
    for field in payload["fields"]:
        if field["field_path"] == field_path:
            field["value"] = value
            return payload
    raise AssertionError(f"{field_path} is missing from the fixture")


def valid_response() -> str:
    """Return the accepted provider response."""
    return json.dumps(provider_payload())


def invalid_timing_response() -> str:
    """Return a response whose canonical timing is not a timing."""
    return json.dumps(with_value("dosageInstruction.timing", "cada 24 h"))


class FakeClient:
    """Scripted completion client that returns or raises each response in turn."""

    model = "fake/structured"

    def __init__(self, responses: Sequence[str | Exception]) -> None:
        """Store the scripted responses, an empty call log and an empty ledger."""
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.ledger = CallLedger()

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Return the next scripted response, or raise the scripted error."""
        self.calls.append({"messages": list(messages)})
        self.ledger.record(CallUsage(model=self.model, milliseconds=0.0))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_a_valid_first_attempt_buys_nothing() -> None:
    """The loop records attempt 0 as valid instead of claiming a gain."""
    client = FakeClient([valid_response()])

    outcome = extract_with_correction(DOCUMENT_ID, Language.ES, TEXT, client=client)

    assert outcome.succeeded
    assert outcome.recovered_at == 0
    assert len(outcome.attempts) == 1
    assert outcome.failure is None
    assert outcome.record is not None
    assert len(client.calls) == 1


def test_retry_recovers_a_document_and_names_the_issue() -> None:
    """A canonical-value failure is sent back with the named field."""
    client = FakeClient([invalid_timing_response(), valid_response()])

    outcome = extract_with_correction(DOCUMENT_ID, Language.ES, TEXT, client=client)

    assert outcome.succeeded
    assert outcome.recovered_at == 1
    assert len(outcome.attempts) == 2
    assert not outcome.attempts[0].ok
    assert "dosageInstruction.timing" in outcome.attempts[0].issues[0]
    assert len(client.calls) == 2
    retry = client.calls[1]["messages"]
    assert retry[-2] == {
        "role": "assistant",
        "content": invalid_timing_response(),
    }
    assert "dosageInstruction.timing" in retry[-1]["content"]
    assert "complete corrected JSON object" in retry[-1]["content"]
    assert len(client.ledger.calls) == 2


def test_retry_after_malformed_json() -> None:
    """A prose answer is correctable, so it earns the same feedback."""
    client = FakeClient(["I found three conditions.", valid_response()])

    outcome = extract_with_correction(DOCUMENT_ID, Language.ES, TEXT, client=client)

    assert outcome.succeeded
    assert outcome.recovered_at == 1
    assert "not valid JSON" in outcome.attempts[0].issues[0]


def test_one_retry_sees_every_failing_field() -> None:
    """Validation collects issues, so the retry prompt is not one field deep."""
    payload = with_value("dosageInstruction.timing", "cada 24 h")
    for field in payload["fields"]:
        if field["field_path"] == "gender":
            field["value"] = "M"
    client = FakeClient([json.dumps(payload)])

    outcome = extract_with_correction(
        DOCUMENT_ID, Language.ES, TEXT, client=client, max_retries=0
    )

    assert not outcome.succeeded
    issues = outcome.attempts[0].issues
    assert any("dosageInstruction.timing" in issue for issue in issues)
    assert any("Patient[0].gender" in issue for issue in issues)


def test_a_document_failing_at_the_cap_is_marked_failed() -> None:
    """The cap is final and the failure keeps its id and last issues."""
    client = FakeClient([invalid_timing_response()] * (DEFAULT_MAX_RETRIES + 1))

    outcome = extract_with_correction(DOCUMENT_ID, Language.ES, TEXT, client=client)

    assert not outcome.succeeded
    assert outcome.extraction is None
    assert outcome.record is None
    assert outcome.recovered_at is None
    assert len(outcome.attempts) == DEFAULT_MAX_RETRIES + 1
    assert outcome.failure is not None
    assert "dosageInstruction.timing" in outcome.failure
    assert len(client.calls) == DEFAULT_MAX_RETRIES + 1


def test_zero_retries_reproduce_the_single_call() -> None:
    """The loop can be switched off without changing the extraction path."""
    client = FakeClient([invalid_timing_response()])

    outcome = extract_with_correction(
        DOCUMENT_ID, Language.ES, TEXT, client=client, max_retries=0
    )

    assert not outcome.succeeded
    assert len(outcome.attempts) == 1
    assert len(client.calls) == 1


def test_a_provider_failure_does_not_burn_the_retry_budget() -> None:
    """There is no model output to correct, so the document fails at once."""
    client = FakeClient([ExtractionError("quota exhausted"), valid_response()])

    outcome = extract_with_correction(DOCUMENT_ID, Language.ES, TEXT, client=client)

    assert not outcome.succeeded
    assert len(outcome.attempts) == 1
    assert outcome.failure == "quota exhausted"
    assert len(client.calls) == 1
    assert len(client.ledger.calls) == 1


def test_an_unfixable_document_id_ends_the_loop() -> None:
    """The model cannot repair an id that came from the split manifest."""
    client = FakeClient([valid_response(), valid_response(), valid_response()])

    outcome = extract_with_correction("not a fhir id", Language.ES, TEXT, client=client)

    assert not outcome.succeeded
    assert len(outcome.attempts) == 1
    assert outcome.failure is not None
    assert "not a valid FHIR id" in outcome.failure
    assert len(client.calls) == 1


def test_an_unfixable_id_with_a_fixable_field_does_not_retry() -> None:
    """A mixed failure can never validate, so it must not spend the cap."""
    client = FakeClient([invalid_timing_response()] * (DEFAULT_MAX_RETRIES + 1))

    outcome = extract_with_correction("not a fhir id", Language.ES, TEXT, client=client)

    assert not outcome.succeeded
    assert len(outcome.attempts) == 1
    assert len(client.calls) == 1
    assert outcome.failure is not None
    assert "not a valid FHIR id" in outcome.failure
    assert "dosageInstruction.timing" in outcome.failure


@pytest.mark.parametrize("max_retries", [-1, MAX_RETRIES + 1])
def test_retry_cap_is_enforced(max_retries: int) -> None:
    """An unbounded or negative loop is a configuration error."""
    with pytest.raises(ValueError, match="max_retries"):
        extract_with_correction(
            DOCUMENT_ID,
            Language.ES,
            TEXT,
            client=FakeClient([]),
            max_retries=max_retries,
        )


def test_repair_prompt_caps_a_pathological_issue_list() -> None:
    """Feedback lists the first issues and says how many were omitted."""
    issues = [f"Condition[0].field{index}: broken" for index in range(25)]

    messages = build_repair_messages(TEXT, Language.ES, '{"fields": []}', issues)

    feedback = messages[-1]["content"]
    assert messages[-2] == {"role": "assistant", "content": '{"fields": []}'}
    assert messages[-1]["role"] == "user"
    assert feedback.count("- Condition[0].field") == MAX_FEEDBACK_ISSUES
    assert "5 more issue(s)" in feedback
    assert "character for character" in feedback


def test_run_extraction_reports_gain_and_cost() -> None:
    """One recovered document and one failure are both in the run reports."""
    documents = [
        ExtractionInput("doc-a", Language.ES, Variant.CLEAN, TEXT),
        ExtractionInput("doc-b", Language.ES, Variant.CLEAN, TEXT),
    ]
    client = FakeClient(
        [
            invalid_timing_response(),
            valid_response(),
            invalid_timing_response(),
            invalid_timing_response(),
            invalid_timing_response(),
        ]
    )

    predictions, validity, corrections = run_extraction(documents, client)

    assert set(predictions[Variant.CLEAN]) == {"doc-a"}
    assert validity.valid == 1
    assert [failure.document_id for failure in validity.failures] == ["doc-b"]
    assert corrections.valid_first_attempt == 0
    assert corrections.recovered_by_round() == (1, 0)
    assert [item.document_id for item in corrections.failed] == ["doc-b"]
    assert corrections.calls == 5
    assert corrections.retry_calls == 3

    payload = corrections.as_payload()
    assert payload["recovered"] == [
        {"document_id": "doc-a", "variant": "clean", "attempt": 1}
    ]
    assert payload["failed"][0]["attempts"] == 3
    assert "dosageInstruction.timing" in payload["failed"][0]["reason"]
    assert payload["cost"]["calls"] == 5
    assert payload["cost"]["retry_calls"] == 3
