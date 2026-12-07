"""Tests for the deterministic replay cache (FE-09).

Acceptance: a second run reads the cache and is bit-for-bit identical. These
tests pin the key (model, prompt hash, schema and inputs), the miss-then-hit
path with no second provider call, the loud failure on a corrupt entry, and an
end-to-end replay whose prediction files are byte-equal to the first run's while
its live spend is zero.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from cdi.degrade import DegradationConfig
from cdi.eval.extraction import COSTS_FILE, TRACES_FILE, write_llm_run
from cdi.eval.harness import SplitGroundTruth
from cdi.eval.predictions import Variant
from cdi.eval.splits import SplitDocument, SplitManifest, SplitName
from cdi.extract import Language
from cdi.extract.cache import (
    CACHE_DIR_ENV,
    CachedClient,
    CacheError,
    ReplayCache,
    cache_dir_from_env,
    cache_key,
)
from cdi.ingest import GroundTruthDocument
from cdi.observe.cost import CallLedger, CallUsage

FIXTURES = Path(__file__).parent / "fixtures"
TEXT = (FIXTURES / "discharge_summary_es.txt").read_text(encoding="utf-8")
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


class ScriptedClient:
    """A completion client that returns scripted responses and logs its calls."""

    def __init__(self, responses: Sequence[str], *, model: str = "fake/model") -> None:
        """Store the responses and start an empty ledger and call log."""
        self.responses = list(responses)
        self.model = model
        self.calls: list[dict[str, Any]] = []
        self.ledger = CallLedger()

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Return the next scripted response and record a live call."""
        self.calls.append(
            {
                "messages": list(messages),
                "response_schema": dict(response_schema),
                "schema_name": schema_name,
            }
        )
        self.ledger.record(CallUsage(model=self.model, milliseconds=1.0))
        return self.responses.pop(0)


class FailingClient:
    """A client that must never be called; used to prove a full cache hit."""

    model = "fake/model"

    def __init__(self) -> None:
        """Start the ledger a real client would own."""
        self.ledger = CallLedger()

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, Any],
        schema_name: str,
    ) -> str:
        """Fail the test if a replay reaches the provider."""
        raise AssertionError("a fully cached call must not reach the provider")


def fixture_payload() -> dict[str, Any]:
    """Return the fixture extraction in the provider's flat payload shape."""
    extraction = json.loads(
        (FIXTURES / "extraction_es.json").read_text(encoding="utf-8")
    )
    fields = [
        {
            "resource_type": field["resource_type"],
            "field_path": field["field_path"],
            "occurrence_index": field["occurrence_index"],
            "presence": field["presence"],
            "value": field["value"],
            "evidence_text": (field["evidence"]["text"] if field["evidence"] else None),
        }
        for field in extraction["fields"]
    ]
    return {"fields": fields}


def ground_truth() -> SplitGroundTruth:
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


def _key(**overrides: Any):
    """Build a request key with optional overrides."""
    values: dict[str, Any] = {
        "model": "fake/model",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "note"},
        ],
        "response_schema": SCHEMA,
        "schema_name": "clinical_document_extraction",
        "temperature": None,
    }
    values.update(overrides)
    return cache_key(**values)


def test_cache_key_is_stable_and_covers_every_input() -> None:
    """Equal requests share a key; model, prompt, schema and sampling do not."""
    base = _key()

    assert base == _key()
    assert base.prompt_sha256 == _key().prompt_sha256
    assert base.key != _key(model="groq/llama").key
    assert base.key != _key(schema_name="other").key
    assert base.key != _key(response_schema={"type": "object"}).key
    assert base.key != _key(temperature=0.7).key
    # A non-default reasoning setting is part of the identity; the default keeps
    # the key it had before reasoning controls existed.
    assert base.key != _key(reasoning="off").key
    assert base.key != _key(reasoning="low").key
    assert _key(reasoning="off").key != _key(reasoning="low").key
    changed_prompt = _key(
        messages=[
            {"role": "system", "content": "system"},
            {"role": "user", "content": "a different note"},
        ]
    )
    assert base.key != changed_prompt.key
    assert base.prompt_sha256 != changed_prompt.prompt_sha256


def test_a_miss_writes_the_entry_and_a_hit_skips_the_provider(
    tmp_path: Path,
) -> None:
    """The second client reads the stored text without calling its provider."""
    cache = ReplayCache(tmp_path / "cache")
    first = CachedClient(ScriptedClient(["recorded response"]), cache)

    assert (
        first.complete(
            messages=[{"role": "user", "content": "note"}],
            response_schema=SCHEMA,
            schema_name="clinical_document_extraction",
        )
        == "recorded response"
    )
    assert (first.hits, first.misses) == (0, 1)
    entry = cache.path_for(_key(messages=[{"role": "user", "content": "note"}]))
    assert entry.exists()
    assert json.loads(entry.read_text(encoding="utf-8"))["response"] == (
        "recorded response"
    )

    replay = CachedClient(FailingClient(), cache)
    assert (
        replay.complete(
            messages=[{"role": "user", "content": "note"}],
            response_schema=SCHEMA,
            schema_name="clinical_document_extraction",
        )
        == "recorded response"
    )
    assert (replay.hits, replay.misses) == (1, 0)
    assert len(replay.ledger.calls) == 1
    assert replay.ledger.calls[0].cache_hit is True


def test_a_different_model_is_a_miss(tmp_path: Path) -> None:
    """A cache entry belongs to one model; switching models asks the provider."""
    cache = ReplayCache(tmp_path / "cache")
    requests = {
        "messages": [{"role": "user", "content": "note"}],
        "response_schema": SCHEMA,
        "schema_name": "clinical_document_extraction",
    }

    CachedClient(ScriptedClient(["from a"], model="provider/a"), cache).complete(
        **requests
    )
    other = ScriptedClient(["from b"], model="provider/b")

    assert CachedClient(other, cache).complete(**requests) == "from b"
    assert len(other.calls) == 1


def test_a_corrupt_entry_fails_loudly_instead_of_calling_the_provider(
    tmp_path: Path,
) -> None:
    """A damaged entry is a bug, not a cache miss."""
    cache = ReplayCache(tmp_path / "cache")
    key = _key()
    path = cache.path_for(key)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(CacheError, match="unreadable"):
        cache.read(key)


def test_cache_dir_is_read_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty variable keeps the default; a value wins."""
    monkeypatch.delenv(CACHE_DIR_ENV, raising=False)
    assert cache_dir_from_env() == Path("data/cache/llm")

    monkeypatch.setenv(CACHE_DIR_ENV, "")
    assert cache_dir_from_env() == Path("data/cache/llm")

    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path / "elsewhere"))
    assert cache_dir_from_env() == tmp_path / "elsewhere"


def test_a_replay_run_is_byte_identical_and_costs_nothing(tmp_path: Path) -> None:
    """Acceptance: run 2 serves the cache, matches run 1 and has no live spend."""
    cache = ReplayCache(tmp_path / "cache")
    response = json.dumps(fixture_payload())
    first_dir = tmp_path / "run-1"
    replay_dir = tmp_path / "run-2"

    write_llm_run(
        ground_truth(),
        first_dir,
        CachedClient(ScriptedClient([response]), cache),
        variants=(Variant.CLEAN,),
        limit=1,
        max_retries=0,
    )

    replay = CachedClient(FailingClient(), cache)
    write_llm_run(
        ground_truth(),
        replay_dir,
        replay,
        variants=(Variant.CLEAN,),
        limit=1,
        max_retries=0,
    )

    assert (replay.hits, replay.misses) == (1, 0)
    assert sorted(
        (path.relative_to(first_dir), path.read_bytes())
        for path in (first_dir / Variant.CLEAN.value).rglob("*.json")
    ) == sorted(
        (path.relative_to(replay_dir), path.read_bytes())
        for path in (replay_dir / Variant.CLEAN.value).rglob("*.json")
    )

    costs = json.loads((replay_dir / COSTS_FILE).read_text(encoding="utf-8"))
    assert costs["totals"]["calls"] == 1
    assert costs["totals"]["live_calls"] == 0
    assert costs["totals"]["cache_hit_calls"] == 1
    assert costs["totals"]["cost_usd"] is None
    assert costs["calls"][0]["cache_hit"] is True

    traces = json.loads((replay_dir / TRACES_FILE).read_text(encoding="utf-8"))
    assert traces["reconciliation"]["ok"] is True
    assert traces["totals"]["cache_hit_calls"] == 1
    assert all(trace["cache_hit"] for trace in traces["traces"])

    manifest = json.loads((replay_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["metadata"]["cache_hit"] == "true"
