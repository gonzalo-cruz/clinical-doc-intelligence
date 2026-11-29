"""The prediction-run contract: what a system produces and the harness reads.

A run is a directory with a ``manifest.json`` and one sub-directory per
scored variant::

    runs/b0-dev/
      manifest.json
      clean/syn-es-pat-000001.json
      clean/syn-en-pat-000001.json
      degraded/syn-es-pat-000001.json
      ...

The manifest names the split, the predictor and the non-determinism regime so
a report can never be read without knowing whether its numbers came from the
replay cache or from an uncached sampling run (``docs/08-evaluation-design.md``
§6). Each document file is a ``DocumentExtraction``; the variant comes from the
directory, which is the only way to tell a clean note from its degraded twin,
because both share one document id (D26).

The loader validates everything it reads and raises ``PredictionError`` with
the offending path: a malformed run must stop the harness instead of silently
scoring a subset.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from cdi.eval.splits import SplitName
from cdi.extract import DocumentExtraction

MANIFEST_NAME = "manifest.json"


class Variant(StrEnum):
    """Which half of the clean/degraded pair a document file belongs to."""

    CLEAN = "clean"
    DEGRADED = "degraded"


class Regime(StrEnum):
    """How the predictions were produced (``docs/08-evaluation-design.md`` §6)."""

    REPLAY = "replay"
    SAMPLING = "sampling"


class PredictionError(RuntimeError):
    """A prediction run is missing, malformed or inconsistent with its split."""


class PredictionRun(BaseModel):
    """Identity and coverage declaration of one prediction run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description="Stable run identifier; also the default report directory.",
    )
    split: SplitName
    regime: Regime
    predictor: str = Field(
        min_length=1,
        description=(
            "What produced the predictions, e.g. ``b0`` or a model plus prompt "
            "version. Free text, recorded in the report."
        ),
    )
    variants: tuple[Variant, ...] = Field(
        min_length=1,
        description=(
            "Variants present under the run directory. A clean-only run is "
            "valid and is reported as clean-only; it is never silently scored "
            "against the missing variant."
        ),
    )
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Free-form run facts the report carries verbatim, e.g. model id "
            "and prompt hash. FO-01 logs them for lineage."
        ),
    )

    @field_validator("variants")
    @classmethod
    def _check_variants(cls, values: tuple[Variant, ...]) -> tuple[Variant, ...]:
        """Reject duplicate variant declarations."""
        if len(set(values)) != len(values):
            raise ValueError("variants must not repeat")
        return values


def run_manifest_path(run_dir: Path) -> Path:
    """Return the manifest path of a prediction run."""
    return run_dir / MANIFEST_NAME


def load_prediction_run(run_dir: Path) -> PredictionRun:
    """Read and validate a prediction run's manifest.

    Args:
        run_dir: Directory holding ``manifest.json``.

    Returns:
        The validated manifest.

    Raises:
        PredictionError: If the manifest is missing, is not valid JSON or does
            not describe a valid run.
    """
    path = run_manifest_path(run_dir)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PredictionError(f"prediction manifest not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise PredictionError(f"{path} is not UTF-8 text: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PredictionError(f"{path} is not valid JSON: {exc}") from exc

    try:
        return PredictionRun.model_validate(payload)
    except ValidationError as exc:
        raise PredictionError(f"{path} is not a valid prediction run: {exc}") from exc


def document_path(run_dir: Path, variant: Variant, document_id: str) -> Path:
    """Return the prediction file of one document variant."""
    return run_dir / variant.value / f"{document_id}.json"


def load_extraction(
    path: Path,
    *,
    document_id: str,
    variant: Variant,
) -> DocumentExtraction:
    """Load one prediction file and prove it names the document it sits under.

    Args:
        path: Prediction file.
        document_id: Document id from the split manifest.
        variant: Variant directory the file came from.

    Returns:
        The validated extraction.

    Raises:
        PredictionError: If the file is missing, is not valid JSON, does not
            match the extraction schema or names another document.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PredictionError(f"missing {variant} prediction: {path}") from exc
    except UnicodeDecodeError as exc:
        raise PredictionError(f"{path} is not UTF-8 text: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PredictionError(f"{path} is not valid JSON: {exc}") from exc

    if "fields" not in payload:
        raise PredictionError(f"{path} has no 'fields' list")

    try:
        extraction = DocumentExtraction.model_validate(payload)
    except ValidationError as exc:
        raise PredictionError(f"{path} is not a valid extraction: {exc}") from exc

    if extraction.document_id != document_id:
        raise PredictionError(
            f"{path} names document {extraction.document_id!r}, "
            f"expected {document_id!r}"
        )
    return extraction


def list_variant_documents(run_dir: Path, variant: Variant) -> list[str]:
    """Return the document ids present in one variant directory.

    Args:
        run_dir: Root of the prediction run.
        variant: Variant directory to list.

    Returns:
        Sorted document ids, taken from file stems.

    Raises:
        PredictionError: If the variant directory is missing or holds a file
            that is not a per-document JSON extraction.
    """
    directory = run_dir / variant.value
    if not directory.is_dir():
        raise PredictionError(
            f"run declares variant {variant.value!r} but {directory} is not a directory"
        )

    document_ids: list[str] = []
    for path in sorted(directory.iterdir()):
        if path.is_dir() or path.suffix != ".json" or not path.stem:
            raise PredictionError(
                f"unexpected entry in {directory}: {path.name}; "
                "expected one <document-id>.json per document"
            )
        document_ids.append(path.stem)
    return document_ids
