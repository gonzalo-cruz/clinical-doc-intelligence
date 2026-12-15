"""Build the dense retrieval matrix over the CIE-10-ES diagnosis table.

The 74k descriptions are embedded once with the chosen multilingual model and
cached under ``data/cache/coding-dense`` keyed by model name and table digest.
The cache is gitignored; retrieval loads it in milliseconds. Requires the
optional dense dependencies (``uv pip install -r requirements-dense.txt``).

Usage:
    uv run python scripts/build_coding_embeddings.py
    uv run python scripts/build_coding_embeddings.py --model intfloat/multilingual-e5-small
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cdi.code import DEFAULT_INDEX_PATH, load_artifact
from cdi.code.dense import DEFAULT_DENSE_MODEL, DenseIndex, FastEmbedEncoder


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--model", default=DEFAULT_DENSE_MODEL)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache/coding-dense"),
    )
    parser.add_argument(
        "--model-cache-dir",
        type=Path,
        default=Path("data/cache/coding-models"),
    )
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    terminology = load_artifact(args.index)
    encoder = FastEmbedEncoder(
        args.model,
        cache_dir=args.model_cache_dir,
        threads=args.threads,
    )
    index = DenseIndex.build(
        terminology,
        encoder,
        cache_dir=args.cache_dir,
    )
    print(
        f"dense index ready: {index.size} codes x {index.dimension} dims "
        f"({index.model_name})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
