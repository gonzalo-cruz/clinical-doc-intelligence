"""Acceptance checks for the self-hosted split run (FR-04).

The harness only reads the documents a run wrote, so a run that silently
omitted one would still score. FR-04's acceptance criterion is stronger: every
document in the split must appear as either a prediction or a recorded failure.
:func:`check_run_coverage` reconciles the split manifest with the run's variant
directories and ``schema_validity.json``.

FR-04 also has to be the *same* run as the frontier one: same split, same
variants, same prompt version and the same correction cap. The model id is the
one field that must differ. :func:`compare_run_contract` checks the rest, so
FR-05 starts from two runs that are comparable by construction.

Both functions are readers. They never write into the split or the run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from cdi.eval.predictions import (
    PredictionError,
    PredictionRun,
    Variant,
    list_variant_documents,
    load_prediction_run,
)
from cdi.eval.splits import SplitManifest, SplitName

VALIDITY_FILE = "schema_validity.json"
CONTRACT_KEYS: tuple[str, ...] = (
    "prompt_version",
    "extractor",
    "max_retries",
    "self_correction",
)


class LocalRunError(RuntimeError):
    """A local run or split cannot be checked as given."""


@dataclass(frozen=True, slots=True)
class RunCoverage:
    """How a run accounts for every document variant in its split.

    ``missing`` variants are the ones neither predicted nor recorded as a
    failure. ``unknown`` variants are on disk but not in the split, and
    ``overlap`` variants are both predicted and failed; either would make the
    acceptance claim false, so ``complete`` requires all three to be empty.
    """

    split: SplitName
    run_id: str
    expected: int
    predicted: int
    failed: int
    missing: tuple[tuple[str, str], ...]
    unknown: tuple[tuple[str, str], ...]
    overlap: tuple[tuple[str, str], ...]

    @property
    def complete(self) -> bool:
        """Return whether the run accounts for every expected variant."""
        return not (self.missing or self.unknown or self.overlap)

    def as_payload(self) -> dict[str, Any]:
        """Return the deterministic JSON payload written by the checker."""
        return {
            "split": self.split.value,
            "run_id": self.run_id,
            "expected": self.expected,
            "predicted": self.predicted,
            "failed": self.failed,
            "missing": [list(item) for item in self.missing],
            "unknown": [list(item) for item in self.unknown],
            "overlap": [list(item) for item in self.overlap],
            "complete": self.complete,
        }


@dataclass(frozen=True, slots=True)
class ContractMismatch:
    """One field on which the local run and the frontier run disagree."""

    field: str
    local: Any
    frontier: Any

    def as_payload(self) -> dict[str, Any]:
        """Return the mismatch as a JSON-serialisable row."""
        return {
            "field": self.field,
            "local": self.local,
            "frontier": self.frontier,
        }


@dataclass(frozen=True, slots=True)
class RunContract:
    """The comparable identity of two runs and any field that differs."""

    local_run_id: str
    frontier_run_id: str
    mismatches: tuple[ContractMismatch, ...]

    @property
    def matches(self) -> bool:
        """Return whether the two runs share the comparable contract."""
        return not self.mismatches

    def as_payload(self) -> dict[str, Any]:
        """Return the deterministic JSON payload written by the checker."""
        return {
            "local_run_id": self.local_run_id,
            "frontier_run_id": self.frontier_run_id,
            "mismatches": [item.as_payload() for item in self.mismatches],
            "matches": self.matches,
        }


def _read_json(path: Path) -> Any:
    """Read one JSON file, raising :class:`LocalRunError` on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise LocalRunError(f"missing file: {path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LocalRunError(f"{path} is not readable JSON: {exc}") from exc


def load_split_manifest(split_dir: Path) -> SplitManifest:
    """Validate a split manifest without reading every document artifact.

    The coverage check only needs document ids, so it does not pay for the
    per-document text and label logs. The manifest itself is still validated:
    a malformed split must not produce a green coverage report.
    """
    payload = _read_json(split_dir / "manifest.json")
    try:
        return SplitManifest.model_validate(payload)
    except ValidationError as exc:
        raise LocalRunError(f"{split_dir / 'manifest.json'} is invalid: {exc}") from exc


def _failures(run_dir: Path) -> set[tuple[str, str]]:
    """Return the (document id, variant) pairs the run recorded as failed."""
    payload = _read_json(run_dir / VALIDITY_FILE)
    failures = payload.get("failures") if isinstance(payload, dict) else None
    if not isinstance(failures, list):
        raise LocalRunError(f"{run_dir / VALIDITY_FILE} has no failures list")
    recorded: set[tuple[str, str]] = set()
    for failure in failures:
        if not isinstance(failure, dict):
            raise LocalRunError(f"{run_dir / VALIDITY_FILE} has a malformed failure")
        document_id = failure.get("document_id")
        variant = failure.get("variant")
        if not isinstance(document_id, str) or not isinstance(variant, str):
            raise LocalRunError(f"{run_dir / VALIDITY_FILE} has a malformed failure")
        if variant not in {item.value for item in Variant}:
            raise LocalRunError(
                f"{run_dir / VALIDITY_FILE} has an unknown variant {variant!r}"
            )
        recorded.add((document_id, variant))
    return recorded


def check_run_coverage(split_dir: Path, run_dir: Path) -> RunCoverage:
    """Reconcile a split's documents with a prediction run.

    Args:
        split_dir: One split directory, e.g. ``data/splits/dev``.
        run_dir: Prediction run written by ``eval extract``.

    Returns:
        The coverage report. ``complete`` is true only when every expected
        document variant is either predicted or recorded as a failure, with no
        unknown or overlapping entries.

    Raises:
        LocalRunError: If the split, the run manifest or the validity file is
            missing or malformed.
    """
    manifest = load_split_manifest(split_dir)
    try:
        run: PredictionRun = load_prediction_run(run_dir)
        predicted = {
            (document_id, variant.value)
            for variant in run.variants
            for document_id in list_variant_documents(run_dir, variant)
        }
    except (PredictionError, OSError, ValidationError) as exc:
        raise LocalRunError(str(exc)) from exc

    expected = {
        (document.document_id, variant.value)
        for document in manifest.documents
        for variant in Variant
    }
    failed = _failures(run_dir)
    produced = predicted | failed
    return RunCoverage(
        split=manifest.split,
        run_id=run.run_id,
        expected=len(expected),
        predicted=len(predicted),
        failed=len(failed),
        missing=tuple(sorted(expected - produced)),
        unknown=tuple(sorted(produced - expected)),
        overlap=tuple(sorted(predicted & failed)),
    )


def compare_run_contract(local_run_dir: Path, frontier_run_dir: Path) -> RunContract:
    """Compare the fields that make two runs comparable.

    Different models are the point of FR-05, so the model id is not compared.
    The split, the variants, the prompt version, the extractor and the
    correction settings must match; anything else would change the task the
    two models were given.
    """
    try:
        local = load_prediction_run(local_run_dir)
        frontier = load_prediction_run(frontier_run_dir)
    except (PredictionError, OSError, ValidationError) as exc:
        raise LocalRunError(str(exc)) from exc

    mismatches: list[ContractMismatch] = []
    if local.split != frontier.split:
        mismatches.append(
            ContractMismatch("split", local.split.value, frontier.split.value)
        )
    if tuple(local.variants) != tuple(frontier.variants):
        mismatches.append(
            ContractMismatch(
                "variants",
                [variant.value for variant in local.variants],
                [variant.value for variant in frontier.variants],
            )
        )
    for key in CONTRACT_KEYS:
        local_value = local.metadata.get(key)
        frontier_value = frontier.metadata.get(key)
        if local_value != frontier_value:
            mismatches.append(ContractMismatch(key, local_value, frontier_value))
    return RunContract(
        local_run_id=local.run_id,
        frontier_run_id=frontier.run_id,
        mismatches=tuple(mismatches),
    )


__all__ = [
    "CONTRACT_KEYS",
    "LocalRunError",
    "ContractMismatch",
    "RunContract",
    "RunCoverage",
    "check_run_coverage",
    "compare_run_contract",
    "load_split_manifest",
]
