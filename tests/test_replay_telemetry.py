"""Tests for the FO-07 replay fixture (FO-07).

The fixture is committed so the acceptance replay works on a fresh clone. These
tests read it and build the cache in a temporary directory: no Docker, no
provider and no synthetic corpus are involved.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from replay_telemetry import (
    DOCUMENT_LIMIT,
    FIXTURE,
    MODEL_ID,
    load_fixture,
    prepare_cache,
    select_documents,
)

from cdi.observe.registry import read_bundle

BUNDLE = FIXTURE.parent / "bundle.json"


def test_the_committed_fixture_carries_the_full_replay() -> None:
    """Fifty notes with distinct ids, labels and a recorded prediction each."""
    documents = load_fixture()

    assert len(documents) == DOCUMENT_LIMIT
    assert len({document.document_id for document in documents}) == DOCUMENT_LIMIT
    for document in documents:
        assert document.text
        assert document.truth
        assert document.prediction.fields
        assert document.prediction.document_id == document.document_id


def test_fixture_and_bundle_serve_the_same_model() -> None:
    """The cache key is model-scoped, so the bundle must serve the fixture model."""
    assert read_bundle(BUNDLE).bundle.model_id == MODEL_ID


def test_preparing_the_cache_writes_one_entry_per_note(tmp_path: Path) -> None:
    """Every note lands in the sharded cache under the model the bundle serves."""
    documents = select_documents(load_fixture())

    written = prepare_cache(documents, cache_dir=tmp_path)

    assert written == DOCUMENT_LIMIT
    entries = list(tmp_path.glob("*/*.json"))
    assert len(entries) == DOCUMENT_LIMIT
    payload = json.loads(entries[0].read_text(encoding="utf-8"))
    assert payload["model"] == MODEL_ID
    assert payload["response"]


def test_select_documents_refuses_a_partial_fixture() -> None:
    """A fixture smaller than the acceptance run must not pass silently."""
    with pytest.raises(RuntimeError, match="carries 1 of the 50 notes"):
        select_documents(load_fixture()[:1])


def test_load_fixture_refuses_another_model(tmp_path: Path) -> None:
    """A cache key is model-scoped; a fixture from another model is unusable."""
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    payload["model_id"] = "another/model"
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="another/model"):
        load_fixture(path)
