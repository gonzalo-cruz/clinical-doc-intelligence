"""Download the official CIE-10-ES table and build the retrieval index.

The Ministerio de Sanidad publishes the CIE-10-ES diagnostics reference table
as an XLSX workbook. Coding v0 retrieves from it, so the file and its checksum
are the provenance of every code the system can return. The workbook is large
and not ours to redistribute: it lives under ``data/external/`` (gitignored),
the compact JSON index is built from it, and both are recorded in a manifest.

The URL and SHA-256 are pinned. A publisher update changes the bytes, and the
build then fails loudly: accepting new terminology silently would move every
coding number without a version bump.

Usage:
    uv run python scripts/build_coding_index.py --download
    uv run python scripts/build_coding_index.py --xlsx data/external/cie10es/cie10es-2026.xlsx
    uv run python scripts/build_coding_index.py --check

The ``--check`` mode re-reads the workbook and proves the index is a subset of
the official table — the acceptance check for FE-06.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import sys
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from cdi.code import (
    DEFAULT_INDEX_PATH,
    DEFAULT_SHEET,
    CodeEntry,
    TableSource,
    Terminology,
    TerminologyError,
    load_artifact,
    read_official_table,
    write_artifact,
)

OFFICIAL_NAME = "CIE-10-ES. Diagnósticos"
OFFICIAL_EDITION = "6.ª edición, enero 2026"
OFFICIAL_URL = (
    "https://www.sanidad.gob.es/estadEstudios/estadisticas/normalizacion/CIE10/"
    "2026/Diagnosticos_Tabla_Referencia_CIE10ES_2026.xlsx"
)
OFFICIAL_SHA256 = "3695159d8f9a5a77e7ecdcee29657debbee4ed74b470a6d6143e99c80a5782fc"
OFFICIAL_LICENSE = (
    "Ministerio de Sanidad reference table; downloaded and checksummed, "
    "not redistributed"
)
DEFAULT_DIR = DEFAULT_INDEX_PATH.parent
DEFAULT_XLSX = DEFAULT_DIR / "cie10es-2026.xlsx"
DEFAULT_MANIFEST = DEFAULT_DIR / "manifest.json"

logger = logging.getLogger("build_coding_index")


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(destination: Path, *, force: bool = False) -> Path:
    """Download the official workbook and verify its pinned checksum.

    Args:
        destination: Where the workbook is stored.
        force: Re-download even when a file with the pinned checksum exists.

    Returns:
        The verified workbook path.

    Raises:
        TerminologyError: If the download fails or does not match the pin.
    """
    if destination.is_file() and not force:
        digest = _sha256(destination)
        if digest == OFFICIAL_SHA256:
            logger.info("using verified workbook at %s", destination)
            return destination
        raise TerminologyError(
            f"{destination} has checksum {digest}, expected {OFFICIAL_SHA256}; "
            "delete it and rerun with --download, or update the pin after "
            "reviewing the publisher's new edition"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.part")
    logger.info("downloading %s", OFFICIAL_URL)
    request = urllib.request.Request(
        OFFICIAL_URL,
        headers={"User-Agent": "clinical-doc-intelligence/0.1 (terminology build)"},
    )
    try:
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            temporary.open("wb") as handle,
        ):
            while block := response.read(1 << 20):
                handle.write(block)
        digest = _sha256(temporary)
        if digest != OFFICIAL_SHA256:
            raise TerminologyError(
                f"downloaded workbook has checksum {digest}, expected "
                f"{OFFICIAL_SHA256}; the publisher may have updated the table"
            )
        temporary.replace(destination)
    except OSError as error:
        raise TerminologyError(f"download failed: {error}") from error
    finally:
        # A checksum mismatch raises inside the try block, before the rename,
        # so clean the partial download here instead of in the OSError branch.
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
    logger.info("downloaded and verified %s", destination)
    return destination


def source_for(workbook_sha256: str) -> TableSource:
    """Return the provenance recorded in the index artifact."""
    return TableSource(
        name=OFFICIAL_NAME,
        edition=OFFICIAL_EDITION,
        url=OFFICIAL_URL,
        sha256=workbook_sha256,
        sheet=DEFAULT_SHEET,
        license=OFFICIAL_LICENSE,
    )


def build(workbook: Path, destination: Path, manifest: Path) -> Terminology:
    """Parse the workbook, write the index and record its manifest.

    Args:
        workbook: Verified official XLSX file.
        destination: Index artifact to write.
        manifest: Manifest path to write.

    Returns:
        The terminology that was written.

    Raises:
        TerminologyError: If the workbook checksum or contents are invalid.
    """
    digest = _sha256(workbook)
    if digest != OFFICIAL_SHA256:
        raise TerminologyError(
            f"{workbook} has checksum {digest}, expected {OFFICIAL_SHA256}"
        )
    entries: list[CodeEntry] = read_official_table(workbook)
    terminology = Terminology(entries, source_for(digest))
    write_artifact(terminology, destination)
    payload = {
        "source": {
            "name": OFFICIAL_NAME,
            "edition": OFFICIAL_EDITION,
            "url": OFFICIAL_URL,
            "sha256": OFFICIAL_SHA256,
            "sheet": DEFAULT_SHEET,
            "license": OFFICIAL_LICENSE,
        },
        "workbook": {"path": str(workbook), "sha256": digest},
        "index": {"path": str(destination), "sha256": _sha256(destination)},
        "codes": len(terminology),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("wrote %d codes to %s", len(terminology), destination)
    return terminology


def check(workbook: Path, destination: Path) -> int:
    """Prove the index is a subset of the freshly parsed official table.

    The workbook is verified against the build's own pin and the comparison
    covers descriptions, not only codes. Without both, a swapped workbook
    would validate the index against itself and a stale label on a valid code
    would pass unnoticed.

    Args:
        workbook: Official XLSX file.
        destination: Index artifact to verify.

    Returns:
        0 when the index matches the table, 2 otherwise.
    """
    if not workbook.is_file():
        logger.error("official table not found: %s", workbook)
        return 2
    digest = _sha256(workbook)
    if digest != OFFICIAL_SHA256:
        logger.error(
            "%s has checksum %s, expected %s; refusing to validate the index "
            "against an unverified workbook",
            workbook,
            digest,
            OFFICIAL_SHA256,
        )
        return 2
    terminology = load_artifact(destination)
    if terminology.source.sha256 != OFFICIAL_SHA256:
        logger.error(
            "%s records workbook checksum %s, expected %s",
            destination,
            terminology.source.sha256,
            OFFICIAL_SHA256,
        )
        return 2
    official = {
        entry.code: entry.description for entry in read_official_table(workbook)
    }
    indexed = terminology.codes
    missing_from_official = sorted(indexed - official.keys())
    if missing_from_official:
        logger.error(
            "%d index codes are not in the official table: %s",
            len(missing_from_official),
            missing_from_official[:10],
        )
        return 2
    stale = sorted(
        code for code in indexed if official[code] != terminology.description(code)
    )
    if stale:
        logger.error(
            "%d index descriptions differ from the official table: %s",
            len(stale),
            stale[:10],
        )
        return 2
    not_indexed = len(official.keys() - indexed)
    print(
        f"OK: {len(indexed)} index codes, all present in the official table "
        f"({len(official)} final codes; {not_indexed} table codes not indexed)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        A parser for the download/build/check modes.
    """
    parser = argparse.ArgumentParser(
        prog="build_coding_index",
        description=(
            "Download the official CIE-10-ES diagnostics table and build the "
            "JSON index used by cdi.code."
        ),
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the pinned workbook if it is not already verified.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even when a verified workbook exists.",
    )
    parser.add_argument(
        "--xlsx",
        type=Path,
        default=DEFAULT_XLSX,
        help=f"Official workbook path (default {DEFAULT_XLSX}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Index artifact path (default {DEFAULT_INDEX_PATH}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Manifest path (default {DEFAULT_MANIFEST}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing index against the official table and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the download, build or check mode.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.check:
            return check(args.xlsx, args.out)
        workbook = args.xlsx
        if args.download or args.force:
            workbook = download(workbook, force=args.force)
        elif not workbook.is_file():
            raise TerminologyError(f"{workbook} is missing; rerun with --download")
        build(workbook, args.out, args.manifest)
    except TerminologyError as error:
        logger.error("%s", error)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
