"""Run baseline B0 and write its prediction run (FC-11).

A baseline is just a predictor: it reads the split's variant texts and writes
one ``DocumentExtraction`` per document into the standard prediction-run
layout, so the same harness scores it and the same report is produced. B0 is
deterministic, so its run is declared ``replay``: the same split always yields
the same bytes, with no provider involved.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from cdi import __version__
from cdi.eval.harness import SplitGroundTruth
from cdi.eval.predictions import PredictionRun, Regime, Variant
from cdi.extract import DocumentExtraction
from cdi.extract.b0 import extract_document

B0_PREDICTOR = "b0-regex-template"
B0_METHOD = "regex-template"


def run_id_for(split: str) -> str:
    """Return the stable prediction-run id of B0 on one split."""
    return f"b0-{split}"


def write_b0_run(
    ground_truth: SplitGroundTruth, run_dir: Path
) -> dict[Variant, dict[str, DocumentExtraction]]:
    """Extract every document of a split and write a prediction run.

    Args:
        ground_truth: The split's manifests, texts and labels.
        run_dir: Destination directory. An existing run there is replaced:
            it is a generated artifact, never an input.

    Returns:
        The extractions per variant and document id, so the caller can run
        checks on exactly what was written without reading it back.
    """
    split = ground_truth.manifest.split
    run = PredictionRun(
        run_id=run_id_for(split.value),
        split=split,
        regime=Regime.REPLAY,
        predictor=B0_PREDICTOR,
        variants=(Variant.CLEAN, Variant.DEGRADED),
        metadata={
            "extractor": "b0",
            "method": B0_METHOD,
            "package_version": __version__,
        },
    )

    if run_dir.is_dir():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    predictions: dict[Variant, dict[str, DocumentExtraction]] = {}
    for variant in run.variants:
        predictions[variant] = {}
        for entry in ground_truth.manifest.documents:
            extraction = extract_document(
                entry.document_id,
                entry.language,
                ground_truth.texts[entry.document_id][variant],
            )
            predictions[variant][entry.document_id] = extraction
            _write_json(
                run_dir / variant.value / f"{entry.document_id}.json",
                extraction.model_dump(mode="json"),
            )

    _write_json(run_dir / "manifest.json", run.model_dump(mode="json"))
    return predictions


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic JSON: sorted keys, two-space indent, final newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


__all__ = [
    "B0_METHOD",
    "B0_PREDICTOR",
    "run_id_for",
    "write_b0_run",
]
