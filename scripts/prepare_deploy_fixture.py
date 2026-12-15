"""Build the two-note Azure deploy fixture (FO-09).

The live Container App serves a frozen, visibly degraded Spanish and English
discharge summary in ``CDI_DEMO_MODE=replay``. Committing the note text, the
current extraction predictions and the replay cache keeps the deployed image
self-contained and the public demo free (no provider call, no corpus mount).

The bundle is the benchmark-calibrated ``evals/replay/bundle.json``: unlike the
all-escalate smoke bundle, it auto-accepts most fields and escalates the ones
the calibrated policy cannot cover. That mix is what lets the deploy smoke show
a review ticket and an ACI update from audited auto-accepted fields.

Usage::

    uv run python scripts/prepare_deploy_fixture.py

This is a maintenance command. It reads the gitignored dev split and recorded
predictions under ``data/``; the generated ``evals/deploy/`` files are what the
image and the smoke test consume, so a fresh clone needs neither.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from replay_telemetry import (
    FIXTURE_FORMAT,
    MODEL_ID,
    ReplayDocument,
    load_fixture,
    prepare_cache,
)

from cdi.observe.registry import read_bundle

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = ROOT / "evals" / "deploy"
DEPLOY_FIXTURE = DEPLOY_DIR / "fixture.json"
DEPLOY_BUNDLE = DEPLOY_DIR / "bundle.json"
DEPLOY_CACHE = DEPLOY_DIR / "cache" / "llm"
DEPLOY_NOTES = DEPLOY_DIR / "notes"
SOURCE_BUNDLE = ROOT / "evals" / "replay" / "bundle.json"
DOCUMENTS_DIR = ROOT / "data" / "splits" / "dev" / "documents"
PREDICTIONS_DIR = ROOT / "data" / "runs" / "llm-dev-deepseek-flash-v1" / "degraded"
PROSE_DOCUMENTS_DIR = ROOT / "data" / "splits" / "dev-prose" / "documents"
PROSE_PREDICTIONS_DIR = (
    ROOT / "data" / "runs" / "llm-dev-prose-deepseek-flash-v2" / "clean"
)
PROSE_DOCUMENT_ID = "syn-es-75fd98466ed5040b"

# One ES/EN twin pair with OCR-ish damage in names, dates and diagnoses. Both
# notes auto-accept most fields and escalate several under the benchmark bundle,
# so the smoke exercises review and ACI in one short run.
DEPLOY_DOCUMENTS: tuple[tuple[str, str], ...] = (
    ("es", "syn-es-75fd98466ed5040b"),
    ("en", "syn-en-0bd7893c26e1ca8a"),
)
TRUTH_KEYS = (
    "resource_type",
    "field_path",
    "occurrence_index",
    "presence",
    "value",
    "display",
)


def _document_row(language: str, document_id: str) -> dict[str, Any]:
    """Return one fixture row from the dev split and its recorded prediction.

    Args:
        language: Expected ISO language of the note.
        document_id: Document to capture.

    Returns:
        A fixture row in the shape ``replay_telemetry.load_fixture`` reads.

    Raises:
        RuntimeError: If the split or prediction is missing, or the language
            disagrees with the requested pair.
    """
    document_path = DOCUMENTS_DIR / f"{document_id}.json"
    prediction_path = PREDICTIONS_DIR / f"{document_id}.json"
    for path in (document_path, prediction_path):
        if not path.exists():
            raise RuntimeError(
                f"{path} is missing; this maintenance command needs the local "
                "dev split and the recorded DeepSeek run"
            )
    payload = json.loads(document_path.read_text(encoding="utf-8"))
    if payload["language"] != language:
        raise RuntimeError(
            f"{document_id} is {payload['language']}, expected {language}"
        )
    truth = [
        {key: row.get(key) for key in TRUTH_KEYS}
        for row in payload["ground_truth"].get("fields", ())
    ]
    return {
        "document_id": document_id,
        "language": language,
        "text": payload["degraded_text"],
        "truth": truth,
        "prediction": json.loads(prediction_path.read_text(encoding="utf-8")),
    }


def build_deploy_fixture(
    *,
    deploy_dir: Path = DEPLOY_DIR,
    source_bundle: Path = SOURCE_BUNDLE,
) -> list[ReplayDocument]:
    """Write the deploy fixture, notes, bundle and replay cache.

    Args:
        deploy_dir: Destination directory (defaults to ``evals/deploy``).
        source_bundle: Calibrated bundle copied into the deploy directory.

    Returns:
        The two deploy notes, ready for the smoke test.

    Raises:
        RuntimeError: If the source bundle serves a different model than the
            recorded predictions, or a source artifact is missing.
    """
    artifact = read_bundle(source_bundle)
    if artifact.bundle.model_id != MODEL_ID:
        raise RuntimeError(
            f"{source_bundle} serves {artifact.bundle.model_id!r}, but the "
            f"recorded predictions are keyed under {MODEL_ID!r}"
        )

    rows = [
        _document_row(language, document_id)
        for language, document_id in DEPLOY_DOCUMENTS
    ]
    fixture = {"format": FIXTURE_FORMAT, "model_id": MODEL_ID, "documents": rows}

    deploy_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = deploy_dir / "fixture.json"
    fixture_path.write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    notes_dir = deploy_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        (notes_dir / f"degraded_{row['language']}.txt").write_text(
            row["text"], encoding="utf-8"
        )

    shutil.copyfile(source_bundle, deploy_dir / "bundle.json")

    cache_dir = deploy_dir / "cache" / "llm"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    documents = load_fixture(fixture_path)
    written = prepare_cache(documents, cache_dir=cache_dir)
    if written != len(rows):
        raise RuntimeError(f"wrote {written} cache entries, expected {len(rows)}")
    clean_path = deploy_dir / "clean_fixture.json"
    if clean_path.is_file():
        prepare_cache(load_fixture(clean_path), cache_dir=cache_dir)
    return documents


def build_prose_fixture(
    *,
    deploy_dir: Path = DEPLOY_DIR,
    prose_documents_dir: Path = PROSE_DOCUMENTS_DIR,
    prose_predictions_dir: Path = PROSE_PREDICTIONS_DIR,
    document_id: str = PROSE_DOCUMENT_ID,
) -> list[ReplayDocument]:
    """Write ``prose_fixture.json`` and its replay cache entry from V2-08/V2-10."""
    doc_path = prose_documents_dir / f"{document_id}.json"
    pred_path = prose_predictions_dir / f"{document_id}.json"
    for path in (doc_path, pred_path):
        if not path.exists():
            raise RuntimeError(
                f"{path} is missing; run V2-10 prose extraction in the main "
                "checkout before exporting the prose deploy fixture"
            )
    payload = json.loads(doc_path.read_text(encoding="utf-8"))
    truth = [
        {key: row.get(key) for key in TRUTH_KEYS}
        for row in payload["ground_truth"].get("fields", ())
    ]
    prose_id = f"{document_id}-prose"
    prediction = json.loads(pred_path.read_text(encoding="utf-8"))
    prediction["document_id"] = prose_id
    row = {
        "document_id": prose_id,
        "language": payload["language"],
        "text": payload["clean_text"],
        "truth": truth,
        "prediction": prediction,
    }
    fixture = {"format": FIXTURE_FORMAT, "model_id": MODEL_ID, "documents": [row]}
    fixture_path = deploy_dir / "prose_fixture.json"
    fixture_path.write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    documents = load_fixture(fixture_path)
    cache_dir = deploy_dir / "cache" / "llm"
    written = prepare_cache(documents, cache_dir=cache_dir)
    if written != 1:
        raise RuntimeError(f"wrote {written} prose cache entries, expected 1")
    return documents


def main(argv: list[str] | None = None) -> int:
    """Run the fixture builder as a command.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv``.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deploy-dir",
        type=Path,
        default=DEPLOY_DIR,
        help="Destination directory (default evals/deploy).",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=SOURCE_BUNDLE,
        help="Calibrated bundle to copy (default evals/replay/bundle.json).",
    )
    parser.add_argument(
        "--include-prose",
        action="store_true",
        help="Also export the V2-08 Spanish prose / AEMPS-CIMA fixture and cache.",
    )
    args = parser.parse_args(argv)
    try:
        documents = build_deploy_fixture(
            deploy_dir=args.deploy_dir,
            source_bundle=args.bundle,
        )
        if args.include_prose:
            documents.extend(build_prose_fixture(deploy_dir=args.deploy_dir))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"deploy fixture failed: {exc}")
        return 1
    print(
        json.dumps(
            {
                "deploy_dir": str(args.deploy_dir),
                "documents": [
                    {
                        "document_id": document.document_id,
                        "language": document.language,
                        "chars": len(document.text),
                        "fields": len(document.prediction.fields),
                    }
                    for document in documents
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
