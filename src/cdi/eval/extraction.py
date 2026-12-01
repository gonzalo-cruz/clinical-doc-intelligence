"""Run Extraction v0 over a split and count schema-valid documents (FE-02).

A document is *schema-valid* when the provider response survives
:func:`cdi.extract.llm.extract_document`: the flat payload parses, every field
names a catalogue path, every present or negated field carries a value and an
evidence span that slices out of the note, and the whole document validates as
a :class:`~cdi.extract.fields.DocumentExtraction`. That is stricter than
checking the provider's JSON schema, and it is the number Gate 2 will report.

Invalid documents are not written into the prediction run. Their ids go into
``schema_validity.json`` beside the manifest, so the harness reports them as
missing instead of scoring a half-valid file, and the acceptance rate is
reproducible from the run directory.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cdi import __version__
from cdi.eval.harness import SplitGroundTruth
from cdi.eval.predictions import PredictionRun, Regime, Variant
from cdi.extract import DocumentExtraction, Language
from cdi.extract.llm import (
    PROMPT_VERSION,
    CompletionClient,
    ExtractionError,
    extract_document,
)

VALIDITY_FILE = "schema_validity.json"


@dataclass(frozen=True, slots=True)
class ExtractionInput:
    """One document variant to extract."""

    document_id: str
    language: Language
    variant: Variant
    text: str


@dataclass(frozen=True, slots=True)
class ExtractionFailure:
    """One document that failed the extraction or validation contract."""

    document_id: str
    variant: Variant
    reason: str


@dataclass(frozen=True, slots=True)
class SchemaValidityReport:
    """How many documents of a run came back as valid extractions."""

    documents: int
    valid: int
    failures: tuple[ExtractionFailure, ...]

    @property
    def rate(self) -> float | None:
        """Return the valid fraction, or ``None`` for an empty request."""
        if self.documents == 0:
            return None
        return self.valid / self.documents

    def meets(self, minimum: float) -> bool:
        """Return whether the run reaches an acceptance threshold."""
        rate = self.rate
        return rate is not None and rate >= minimum

    def as_payload(self, minimum: float) -> dict[str, Any]:
        """Return the deterministic JSON payload written beside the run."""
        return {
            "documents": self.documents,
            "valid": self.valid,
            "valid_rate": self.rate,
            "minimum_rate": minimum,
            "passed": self.meets(minimum),
            "failures": [
                {
                    "document_id": failure.document_id,
                    "variant": failure.variant.value,
                    "reason": failure.reason,
                }
                for failure in self.failures
            ],
        }


def extraction_inputs(
    ground_truth: SplitGroundTruth,
    *,
    variants: Sequence[Variant] = (Variant.CLEAN, Variant.DEGRADED),
    limit: int | None = None,
) -> list[ExtractionInput]:
    """Return the document variants to extract, in manifest order.

    Args:
        ground_truth: The split's documents and variant texts.
        variants: Variant directories to read; defaults to both.
        limit: Maximum documents per variant, for a smoke run.

    Returns:
        One input per document and variant.

    Raises:
        ValueError: If ``limit`` is not a positive integer.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")
    entries = ground_truth.manifest.documents
    if limit is not None:
        entries = entries[:limit]
    return [
        ExtractionInput(
            document_id=entry.document_id,
            language=entry.language,
            variant=variant,
            text=ground_truth.texts[entry.document_id][variant],
        )
        for variant in variants
        for entry in entries
    ]


def run_extraction(
    documents: Iterable[ExtractionInput],
    client: CompletionClient,
) -> tuple[
    dict[Variant, dict[str, DocumentExtraction]],
    SchemaValidityReport,
]:
    """Extract every input and collect valid documents and failures.

    Args:
        documents: Document variants to extract.
        client: Provider adapter, or a test double.

    Returns:
        Valid extractions keyed by variant then document id, and the validity
        report covering every requested input.
    """
    predictions: dict[Variant, dict[str, DocumentExtraction]] = {
        variant: {} for variant in Variant
    }
    failures: list[ExtractionFailure] = []
    total = 0
    for item in documents:
        total += 1
        try:
            extraction = extract_document(
                item.document_id,
                item.language,
                item.text,
                client=client,
            )
        except ExtractionError as exc:
            failures.append(
                ExtractionFailure(
                    document_id=item.document_id,
                    variant=item.variant,
                    reason=str(exc),
                )
            )
            continue
        predictions[item.variant][item.document_id] = extraction

    valid = sum(len(items) for items in predictions.values())
    return predictions, SchemaValidityReport(
        documents=total,
        valid=valid,
        failures=tuple(failures),
    )


def default_run_id(split: str, model: str) -> str:
    """Return a prediction-run id that is safe as a directory name."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "model"
    return f"llm-{split}-{slug}"


def write_llm_run(
    ground_truth: SplitGroundTruth,
    run_dir: Path,
    client: CompletionClient,
    *,
    variants: Sequence[Variant] = (Variant.CLEAN, Variant.DEGRADED),
    limit: int | None = None,
    run_id: str | None = None,
    minimum_rate: float = 0.9,
) -> SchemaValidityReport:
    """Extract a split, write valid predictions and the validity report.

    Args:
        ground_truth: The split's manifests, texts and labels.
        run_dir: Destination directory. It must not already hold files: a
            stale valid document beside a new failure would make the run lie.
        client: Provider adapter, or a test double.
        variants: Variant directories to extract; defaults to both.
        limit: Maximum documents per variant, for a smoke run.
        run_id: Prediction-run id; defaults to ``llm-<split>-<model>``.
        minimum_rate: Acceptance threshold recorded in the validity report.

    Returns:
        The schema-validity report.

    Raises:
        ExtractionError: If the destination is not empty.
        ValueError: If ``variants`` is empty or repeats.
        OSError: If a prediction file cannot be written.
    """
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("variants must be a non-empty list without repeats")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ExtractionError(
            f"{run_dir} is not empty; choose a new --out rather than mixing runs"
        )

    split = ground_truth.manifest.split.value
    predictions, report = run_extraction(
        extraction_inputs(ground_truth, variants=variants, limit=limit),
        client,
    )
    run = PredictionRun(
        run_id=run_id or default_run_id(split, client.model),
        split=ground_truth.manifest.split,
        regime=Regime.SAMPLING,
        predictor=f"litellm:{client.model}",
        variants=tuple(variants),
        metadata={
            "extractor": "llm-v0",
            "prompt_version": PROMPT_VERSION,
            "model": client.model,
            "package_version": __version__,
        },
    )

    for variant, items in predictions.items():
        if variant not in variants:
            continue
        for document_id, extraction in items.items():
            _write_json(
                run_dir / variant.value / f"{document_id}.json",
                extraction.model_dump(mode="json"),
            )
    _write_json(run_dir / "manifest.json", run.model_dump(mode="json"))
    _write_json(run_dir / VALIDITY_FILE, report.as_payload(minimum_rate))
    return report


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic JSON: sorted keys, two-space indent, final newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


__all__ = [
    "VALIDITY_FILE",
    "ExtractionFailure",
    "ExtractionInput",
    "SchemaValidityReport",
    "default_run_id",
    "extraction_inputs",
    "run_extraction",
    "write_llm_run",
]
