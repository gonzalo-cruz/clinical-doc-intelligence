"""Build the committed CIE-10-ES 2020/2026 retired-code crosswalk artifact.

The official Ministerio de Sanidad conversion workbook lists every code
introduced in an edition together with the code(s) it replaced. Reversing those
rows gives a factual retired-code crosswalk: an old code maps to the active
2026 code(s) that superseded it (transitively through 2022/2024 additions).
The artifact stores only code pairs and provenance; descriptions stay in the
downloaded reference workbook, which is never redistributed (D27).

Usage:
    uv run python scripts/build_crosswalk.py --download
    uv run python scripts/build_crosswalk.py --source /path/to/conversion.xlsx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from cdi.code.crosswalk import (
    ARTIFACT_VERSION,
    CONVERSION_URL,
    DEFAULT_CROSSWALK_PATH,
    DEFAULT_SOURCE_PATH,
)

_SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_OFFICE_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_CODE = re.compile(r"^[A-Z](?=.*[0-9])[A-Z0-9.]{1,9}$")
_YEAR = re.compile(r"(\d{4})")


def _column(reference: str) -> str:
    match = re.match(r"[A-Z]+", reference)
    return match.group() if match else ""


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    return [
        "".join(t.text or "" for t in item.iter(f"{_SHEET_NS}t"))
        for item in root
        if item.tag == f"{_SHEET_NS}si"
    ]


def _first_sheet_path(archive: zipfile.ZipFile) -> str:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    targets = {
        rel.get("Id"): rel.get("Target")
        for rel in relationships
        if rel.tag == f"{_REL_NS}Relationship"
    }
    sheet = next(iter(workbook.iter(f"{_SHEET_NS}sheet")))
    target = targets[sheet.get(f"{_OFFICE_REL_NS}id")] or ""
    cleaned = target.lstrip("/")
    return cleaned if cleaned.startswith("xl/") else f"xl/{cleaned}"


def read_conversion_rows(path: Path) -> list[tuple[str, str, int]]:
    """Read ``(new_code, old_code, effective_year)`` rows from the workbook."""
    with zipfile.ZipFile(path) as archive:
        shared = _shared_strings(archive)
        target = _first_sheet_path(archive)
        rows: list[tuple[str, str, int]] = []
        with archive.open(target) as handle:
            for _, element in ET.iterparse(handle, events=("end",)):
                if element.tag != f"{_SHEET_NS}row":
                    continue
                values: dict[str, str] = {}
                for cell in element:
                    if cell.tag != f"{_SHEET_NS}c":
                        continue
                    column = _column(cell.get("r", ""))
                    value = cell.find(f"{_SHEET_NS}v")
                    if cell.get("t") == "s" and value is not None and value.text:
                        text = shared[int(value.text)]
                    elif cell.get("t") == "inlineStr":
                        text = "".join(
                            node.text or "" for node in cell.iter(f"{_SHEET_NS}t")
                        )
                    else:
                        text = value.text if value is not None and value.text else ""
                    if column:
                        values[column] = text
                new = values.get("A", "").strip().upper()
                effective = values.get("B", "").strip()
                old = values.get("C", "").strip().upper()
                year_match = _YEAR.search(effective)
                if (
                    year_match is not None
                    and _CODE.fullmatch(new)
                    and _CODE.fullmatch(old)
                    and new != old
                ):
                    rows.append((new, old, int(year_match.group(1))))
                element.clear()
        return rows


def build_mappings(rows: list[tuple[str, str, int]]) -> dict[str, list[str]]:
    """Return old code -> sorted new codes, excluding identity pairs."""
    mapping: dict[str, set[str]] = defaultdict(set)
    for new, old, _ in rows:
        mapping[old].add(new)
    return {old: sorted(news) for old, news in sorted(mapping.items())}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact(
    source_path: Path,
    out_path: Path = DEFAULT_CROSSWALK_PATH,
) -> Path:
    """Parse the conversion workbook and write the compact JSON artifact."""
    rows = read_conversion_rows(source_path)
    if not rows:
        raise SystemExit(f"{source_path} has no conversion rows")
    payload: dict[str, Any] = {
        "version": ARTIFACT_VERSION,
        "source": {
            "name": "CIE-10-ES. Tabla de Conversión diagnósticos",
            "edition": "6.ª edición, enero 2026",
            "url": CONVERSION_URL,
            "sha256": _sha256(source_path),
            "license": (
                "Ministerio de Sanidad conversion table; downloaded and "
                "checksummed, not redistributed"
            ),
        },
        "mappings": build_mappings(rows),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_path


def download(source_path: Path = DEFAULT_SOURCE_PATH) -> Path:
    """Download the official conversion workbook without overwriting blindly."""
    if source_path.is_file():
        return source_path
    source_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = source_path.with_name(f"{source_path.name}.tmp")
    with urllib.request.urlopen(CONVERSION_URL, timeout=60) as response:
        temporary.write_bytes(response.read())
    temporary.replace(source_path)
    return source_path


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_CROSSWALK_PATH)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    source = download(args.source) if args.download else args.source
    path = write_artifact(source, args.out)
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(
        f"wrote {path} with {len(payload['mappings'])} retired codes "
        f"(source sha256 {payload['source']['sha256']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
