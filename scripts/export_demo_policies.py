"""Export calibrated demo policies and clean synthetic twins for the workbench.

Generates two committed, zero-pickle artifacts under ``evals/deploy/``:

- ``policies.json`` — the fitted 5-fold L2 logistic scorer (``calibrated-lr-v1``,
  OOF AUC 0.921 over 69 one-hot features) plus exact calibration thresholds for
  ``calibrated-mondrian-decoupled`` (``alpha_crit=0.0075, alpha_non=0.10``),
  ``calibrated-mondrian`` (``alpha=0.10``), ``calibrated-global`` (``alpha=0.10``),
  and ``heuristic-mondrian`` (``alpha=0.10``).
- ``clean_fixture.json`` — clean synthetic ES/EN twins matching the two deploy
  degraded notes, plus their recorded replay-cache entries under
  ``evals/deploy/cache/llm/`` (without modifying ``evals/deploy/fixture.json``).

Usage::

    uv run python scripts/export_demo_policies.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from prepare_deploy_fixture import DEPLOY_DOCUMENTS, TRUTH_KEYS
from replay_telemetry import (
    FIXTURE_FORMAT,
    MODEL_ID,
    load_fixture,
    prepare_cache,
)

from cdi.conformal.calibrated import (
    CALIBRATED_SCORE_VERSION,
    export_calibrated_weights,
    fit_calibrated_from_run,
)
from cdi.conformal.calibration import (
    MondrianCalibration,
    StratumCalibration,
    calibrate,
    error_budget,
    risk_controlled_threshold,
)
from cdi.conformal.fit import load_run
from cdi.conformal.quality import QUALITY_PROXY_VERSION, QualityBucket
from cdi.extract import CriticalityStratum
from cdi.observe.registry import read_bundle
from cdi.serve.state import calibration_from_bundle

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = ROOT / "evals" / "deploy"
CALIBRATION_SPLIT = ROOT / "data" / "splits" / "calibration"
CALIBRATION_RUN = ROOT / "data" / "runs" / "llm-calibration-deepseek-flash-v1"
DEV_DOCUMENTS = ROOT / "data" / "splits" / "dev" / "documents"
CLEAN_PREDICTIONS = ROOT / "data" / "runs" / "llm-dev-deepseek-flash-v1" / "clean"

POLICIES_FORMAT = "cdi-demo-policies-v1"
DECOUPLED_CRITICAL_ALPHA = 0.0075
UNIFORM_ALPHA = 0.10


def _global_calibration(
    samples_by_stratum: dict[Any, list[Any]],
    *,
    alpha: float,
    quality_threshold: float,
    calibration_documents: int,
) -> MondrianCalibration:
    """Build a MondrianCalibration carrying one pooled global threshold."""
    pooled = [row for rows in samples_by_stratum.values() for row in rows]
    global_threshold = risk_controlled_threshold(pooled, alpha=alpha)
    rows: list[StratumCalibration] = []
    for quality in QualityBucket:
        for criticality in CriticalityStratum:
            matched = next(
                (
                    s_rows
                    for stratum, s_rows in samples_by_stratum.items()
                    if stratum.quality is quality and stratum.criticality is criticality
                ),
                [],
            )
            allowed = max(error_budget(len(matched), alpha), 0)
            rows.append(
                StratumCalibration(
                    quality=quality,
                    criticality=criticality,
                    fields=len(matched),
                    allowed_errors=allowed,
                    accepted=0,
                    errors=0,
                    threshold=global_threshold,
                )
            )
    return MondrianCalibration(
        alpha=alpha,
        non_critical_alpha=None,
        quality_threshold=quality_threshold,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=CALIBRATED_SCORE_VERSION,
        calibration_split="calibration",
        calibration_run="llm-calibration-deepseek-flash-v1",
        calibration_documents=calibration_documents,
        calibration_fields=len(pooled),
        strata=tuple(rows),
    )


def _canonical_sha256(payload: dict[str, Any]) -> str:
    """Return the canonical SHA-256 hex digest of a policy payload."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def export_policies(*, deploy_dir: Path = DEPLOY_DIR) -> dict[str, Any]:
    """Fit calibrated weights and write sealed ``policies.json``."""
    bundle_artifact = read_bundle(deploy_dir / "bundle.json")
    bundle = bundle_artifact.bundle
    quality_threshold = bundle.mondrian_quantiles.quality_threshold

    ground_truth, _run, predictions = load_run(CALIBRATION_SPLIT, CALIBRATION_RUN)
    calibration_docs = len(ground_truth.documents)
    scorer, samples = fit_calibrated_from_run(
        ground_truth,
        predictions,
        quality_threshold=quality_threshold,
    )
    weights = export_calibrated_weights(scorer)

    cal_decoupled = calibrate(
        samples,
        alpha=DECOUPLED_CRITICAL_ALPHA,
        non_critical_alpha=UNIFORM_ALPHA,
        quality_threshold=quality_threshold,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=CALIBRATED_SCORE_VERSION,
        calibration_split="calibration",
        calibration_run="llm-calibration-deepseek-flash-v1",
        calibration_documents=calibration_docs,
    )
    cal_uniform = calibrate(
        samples,
        alpha=UNIFORM_ALPHA,
        quality_threshold=quality_threshold,
        quality_proxy=QUALITY_PROXY_VERSION,
        score_version=CALIBRATED_SCORE_VERSION,
        calibration_split="calibration",
        calibration_run="llm-calibration-deepseek-flash-v1",
        calibration_documents=calibration_docs,
    )
    cal_global = _global_calibration(
        samples,
        alpha=UNIFORM_ALPHA,
        quality_threshold=quality_threshold,
        calibration_documents=calibration_docs,
    )
    cal_heuristic = calibration_from_bundle(bundle)

    body = {
        "model_id": bundle.model_id,
        "calibrated_scorer": weights.model_dump(mode="json"),
        "calibrations": {
            "calibrated-mondrian-decoupled": cal_decoupled.model_dump(mode="json"),
            "calibrated-mondrian": cal_uniform.model_dump(mode="json"),
            "calibrated-global": cal_global.model_dump(mode="json"),
            "heuristic-mondrian": cal_heuristic.model_dump(mode="json"),
        },
    }
    envelope = {
        "format": POLICIES_FORMAT,
        "sha256": _canonical_sha256(body),
        "policies": body,
    }
    out_path = deploy_dir / "policies.json"
    out_path.write_text(
        json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "oof_auc": round(weights.artifact.auc, 4),
        "oof_brier": round(weights.artifact.brier, 4),
        "decoupled_thresholds": {
            row.label: row.threshold for row in cal_decoupled.strata
        },
        "uniform_thresholds": {row.label: row.threshold for row in cal_uniform.strata},
        "global_threshold": cal_global.strata[0].threshold,
    }


def export_clean_twins(*, deploy_dir: Path = DEPLOY_DIR) -> dict[str, Any]:
    """Write ``clean_fixture.json`` and add its replay entries to the deploy cache."""
    rows: list[dict[str, Any]] = []
    for language, document_id in DEPLOY_DOCUMENTS:
        doc_path = DEV_DOCUMENTS / f"{document_id}.json"
        pred_path = CLEAN_PREDICTIONS / f"{document_id}.json"
        payload = json.loads(doc_path.read_text(encoding="utf-8"))
        truth = [
            {key: row.get(key) for key in TRUTH_KEYS}
            for row in payload["ground_truth"].get("fields", ())
        ]
        prediction = json.loads(pred_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "document_id": f"{document_id}-clean",
                "language": language,
                "text": payload["clean_text"],
                "truth": truth,
                "prediction": {
                    **prediction,
                    "document_id": f"{document_id}-clean",
                },
            }
        )

    fixture_path = deploy_dir / "clean_fixture.json"
    fixture_path.write_text(
        json.dumps(
            {"format": FIXTURE_FORMAT, "model_id": MODEL_ID, "documents": rows},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    documents = load_fixture(fixture_path)
    cache_dir = deploy_dir / "cache" / "llm"
    written = prepare_cache(documents, cache_dir=cache_dir)
    return {
        "path": str(fixture_path),
        "documents": [doc.document_id for doc in documents],
        "cache_entries_written": written,
    }


def main(argv: list[str] | None = None) -> int:
    """Export demo policies and clean synthetic fixtures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deploy-dir",
        type=Path,
        default=DEPLOY_DIR,
        help="Destination directory (default evals/deploy).",
    )
    args = parser.parse_args(argv)
    summary = {
        "policies": export_policies(deploy_dir=args.deploy_dir),
        "clean_twins": export_clean_twins(deploy_dir=args.deploy_dir),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
