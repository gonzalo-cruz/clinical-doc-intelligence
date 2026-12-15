r"""Build the calibration drift reference the monitoring gauges compare against.

FO-08 compares the rolling inference window with the calibration split. The
reference is committed as package data (``src/cdi/observe/drift_reference.json``)
so the API image needs no corpus and the monitoring starts on a fresh clone.

The reference is the split's **degraded** variant: that is the serving regime
the corpus models and the one the 50-note replay serves. Mixing in clean notes
would move the reference away from the traffic the demo actually produces and
turn every nominal replay into a drift alert. The script records the corpus
digest, the proxy version and the quality threshold so a rebuild after a corpus
or calibration change is traceable.

Usage::

    uv run python scripts/build_drift_reference.py
    uv run python scripts/build_drift_reference.py --split-dir data/splits/calibration
    uv run python scripts/build_drift_reference.py \\
        --traffic-out evals/monitoring/traffic.json

The optional ``--traffic-out`` writes the acceptance sample the FO-08 test
replays as nominal traffic: a language-balanced slice of the **dev** split, so
it is a held-out sample of the same generator rather than the reference itself.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

from cdi.conformal.quality import QUALITY_PROXY_VERSION, quality_signals
from cdi.extract import Language
from cdi.observe.drift import (
    FEATURES,
    REFERENCE_FORMAT,
    DriftReference,
    observable_features,
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits" / "calibration"
TRAFFIC_SPLIT_DIR = ROOT / "data" / "splits" / "dev"
CORPUS_CHECKSUM = ROOT / "data" / "corpus-checksum.json"
OUTPUT = ROOT / "src" / "cdi" / "observe" / "drift_reference.json"
TRAFFIC_FORMAT = "cdi-drift-traffic-v1"
TRAFFIC_LIMIT = 20
TRAFFIC_SEED = 20261211
# The deployed bundle's cutoff (evals/replay/bundle.json). The reference and
# the bundle ship together; a recalibration bumps both.
QUALITY_THRESHOLD = 0.8881042171739846

logger = logging.getLogger("cdi.build_drift_reference")


def _documents(split_dir: Path) -> list[dict[str, Any]]:
    """Load the split's note payloads in stable id order."""
    paths = sorted((split_dir / "documents").glob("*.json"))
    if not paths:
        raise SystemExit(f"no documents under {split_dir / 'documents'}")
    payloads: list[dict[str, Any]] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        payloads.append(payload)
    return payloads


def _corpus_digest(split_dir: Path) -> str:
    """Return the corpus digest recorded with the split."""
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    digest = manifest.get("corpus_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        fallback = json.loads(CORPUS_CHECKSUM.read_text(encoding="utf-8"))
        digest = fallback.get("corpus_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise SystemExit("the split carries no corpus_sha256")
    return digest


def build(
    split_dir: Path,
    *,
    variant: str = "degraded",
    quality_threshold: float = QUALITY_THRESHOLD,
) -> DriftReference:
    """Measure every feature on each document variant in the split."""
    samples: dict[str, list[float]] = {feature: [] for feature in FEATURES}
    for payload in _documents(split_dir):
        text = payload[f"{variant}_text"]
        language = Language(payload["language"])
        signals = quality_signals(text, language)
        features = observable_features(
            text=text,
            language=language.value,
            quality_score=signals.score,
            ocr_noise=signals.ocr_noise,
            character_noise=signals.character_noise,
            perplexity=signals.perplexity,
            quality_threshold=quality_threshold,
        )
        for name, value in features.values().items():
            samples[name].append(value)
    return DriftReference(
        format=REFERENCE_FORMAT,
        source_split=split_dir.name,
        variant=variant,
        corpus_sha256=_corpus_digest(split_dir),
        quality_proxy=QUALITY_PROXY_VERSION,
        quality_threshold=quality_threshold,
        documents=len(samples["quality_score"]),
        features={name: tuple(values) for name, values in samples.items()},
    )


def render(reference: DriftReference) -> str:
    """Render the reference deterministically, one feature per line."""
    payload = reference.model_dump()
    payload["features"] = {
        name: list(values) for name, values in reference.features.items()
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def build_traffic(
    split_dir: Path,
    *,
    per_language: int = TRAFFIC_LIMIT,
    seed: int = TRAFFIC_SEED,
    variant: str = "degraded",
) -> dict[str, Any]:
    """Sample a language-balanced slice of a split as nominal traffic.

    Args:
        split_dir: Split to sample.
        per_language: Notes to draw from each language.
        seed: Sampling seed, so the committed fixture is reproducible.
        variant: Document variant the notes carry.

    Returns:
        The traffic fixture payload.

    Raises:
        SystemExit: If the split cannot supply ``per_language`` per language.
    """
    documents = _documents(split_dir)
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for language in ("es", "en"):
        pool = [doc for doc in documents if doc["language"] == language]
        if len(pool) < per_language:
            raise SystemExit(
                f"{split_dir} holds {len(pool)} {language} notes, {per_language} needed"
            )
        chosen.extend(rng.sample(pool, per_language))
    chosen.sort(key=lambda doc: doc["document_id"])
    return {
        "format": TRAFFIC_FORMAT,
        "source_split": split_dir.name,
        "variant": variant,
        "documents": [
            {
                "document_id": doc["document_id"],
                "language": doc["language"],
                "text": doc[f"{variant}_text"],
            }
            for doc in chosen
        ],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: measure the split and write the packaged reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=SPLIT_DIR,
        help="Calibration split directory (default data/splits/calibration).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT,
        help="Destination JSON (default the packaged reference).",
    )
    parser.add_argument(
        "--variant",
        choices=("clean", "degraded"),
        default="degraded",
        help="Document variant to measure (default degraded).",
    )
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=QUALITY_THRESHOLD,
        help="Bucket cutoff recorded with the reference.",
    )
    parser.add_argument(
        "--traffic-out",
        type=Path,
        default=None,
        help="Also write the acceptance traffic fixture to this path.",
    )
    parser.add_argument(
        "--traffic-split-dir",
        type=Path,
        default=TRAFFIC_SPLIT_DIR,
        help="Split the acceptance traffic is sampled from (default dev).",
    )
    parser.add_argument(
        "--traffic-per-language",
        type=int,
        default=TRAFFIC_LIMIT,
        help="Notes per language in the traffic fixture.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    reference = build(
        args.split_dir,
        variant=args.variant,
        quality_threshold=args.quality_threshold,
    )
    args.out.write_text(render(reference), encoding="utf-8")
    logger.info(
        "wrote %s (%d documents, %d features)",
        args.out,
        reference.documents,
        len(reference.features),
    )
    if args.traffic_out is not None:
        traffic = build_traffic(
            args.traffic_split_dir,
            per_language=args.traffic_per_language,
            variant=args.variant,
        )
        args.traffic_out.parent.mkdir(parents=True, exist_ok=True)
        args.traffic_out.write_text(
            json.dumps(traffic, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.info(
            "wrote %s (%d documents)",
            args.traffic_out,
            len(traffic["documents"]),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
