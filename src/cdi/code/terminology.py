"""The CIE-10-ES diagnosis table and the compact index built from it.

Coding is retrieval over a controlled vocabulary, so the first thing the coding
step needs is the vocabulary itself and a guarantee that every code it returns
is a real one. This module owns both: it reads the Ministerio de Sanidad's
reference workbook (``ES2026 Finales`` sheet), canonicalises the codes and
serialises a compact JSON index with its provenance.

The workbook is **downloaded and checksummed, never redistributed** (the same
rule as CodiEsp, D27): ``scripts/build_coding_index.py`` writes it under
``data/external/``, which git ignores. Tests use a hand-built workbook fixture,
so they run without the 11 MB official file; the code-validity check runs only
where the file exists.

Only final nodes are kept. A table row marked ``Nodo_Final = 0`` is a category
or block header (``A00``, ``A00-A09``), not a code a coder may assign, so it
would be an invalid retrieval answer. The workbook also carries marker columns
(``Manifestación``, ``Poa_Exento``, …); v0 keeps code and description and drops
the rest, because a marker only changes payment rules, not the coding decision.

The table is an external artifact, so a missing or changed file is an error,
not a silent empty vocabulary. ``--check`` re-verifies the workbook checksum,
re-reads it and proves the index's codes and descriptions match it.
"""

from __future__ import annotations

import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

ARTIFACT_VERSION: Final = 1
DEFAULT_SHEET: Final = "ES2026 Finales"
DEFAULT_INDEX_PATH: Final = Path("data/external/cie10es/cie10es-2026-index.json")

# CIE-10-ES diagnostics codes are a letter, a digit-led base and an optional
# extension: I10, E11.9, C4A.0, C44.1021. The table's longest code is 8 chars.
CODE_PATTERN: Final = re.compile(r"^[A-Z][A-Z0-9]{1,5}(?:\.[A-Z0-9]{1,4})?$")
MAX_CODE_LENGTH: Final = 8

_SHEET_NS: Final = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_NS: Final = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_OFFICE_REL_NS: Final = (
    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
)

# Header labels we understand, accent-folded and case-folded.
_CODE_HEADERS: Final = frozenset({"codigo"})
_DESCRIPTION_HEADERS: Final = frozenset({"descripcion"})
_FINAL_HEADERS: Final = frozenset({"nodo_final"})
_TRUTHY: Final = frozenset({"1", "si", "sí", "true", "verdadero"})


class TerminologyError(RuntimeError):
    """The terminology source or artifact is missing, malformed or inconsistent."""


class InvalidCodeError(ValueError):
    """A string is not a canonical CIE-10-ES diagnostics code."""


@dataclass(frozen=True, slots=True)
class CodeEntry:
    """One assignable diagnosis in the official table."""

    code: str
    description: str


@dataclass(frozen=True, slots=True)
class TableSource:
    """Where an index came from, so a run can be reproduced or audited."""

    name: str
    edition: str
    url: str
    sha256: str
    sheet: str
    license: str


class Terminology:
    """An immutable code -> description table with provenance.

    Codes are canonical uppercase strings (``E11.9``). Construction rejects a
    duplicate code with two different descriptions: one of them would silently
    win, and retrieval would then depend on row order.
    """

    __slots__ = ("_entries", "_source")

    def __init__(self, entries: Iterable[CodeEntry], source: TableSource) -> None:
        """Build the table.

        Args:
            entries: Assignable codes and their official descriptions.
            source: Provenance of the table the entries came from.

        Raises:
            TerminologyError: If the table is empty, holds an invalid code, or
                repeats a code with a different description.
        """
        table: dict[str, CodeEntry] = {}
        for entry in entries:
            code = canonical_code(entry.code)
            if code != entry.code:
                entry = CodeEntry(code=code, description=entry.description)
            if not entry.description.strip():
                raise TerminologyError(f"code {code} has an empty description")
            previous = table.get(code)
            if previous is not None and previous.description != entry.description:
                raise TerminologyError(
                    f"code {code} has two descriptions: "
                    f"{previous.description!r} and {entry.description!r}"
                )
            table[code] = entry
        if not table:
            raise TerminologyError("the terminology table is empty")
        self._entries: Mapping[str, CodeEntry] = MappingProxyType(table)
        self._source = source

    def __len__(self) -> int:
        """Return the number of assignable codes."""
        return len(self._entries)

    def __iter__(self) -> Iterator[CodeEntry]:
        """Iterate over entries in the source table's order."""
        return iter(self._entries.values())

    def __contains__(self, code: object) -> bool:
        """Return whether a code exists in the table (canonicalising it first)."""
        if not isinstance(code, str):
            return False
        try:
            return canonical_code(code) in self._entries
        except InvalidCodeError:
            return False

    @property
    def source(self) -> TableSource:
        """Return the provenance recorded when the table was built."""
        return self._source

    @property
    def codes(self) -> frozenset[str]:
        """Return every assignable code as a set."""
        return frozenset(self._entries)

    def require(self, code: str) -> CodeEntry:
        """Return the entry for a code.

        Args:
            code: Code in any case; it is canonicalised before lookup.

        Returns:
            The official entry.

        Raises:
            TerminologyError: If the code is not in the official table.
        """
        canonical = canonical_code(code)
        try:
            return self._entries[canonical]
        except KeyError:
            raise TerminologyError(
                f"code {canonical} is not in the official table"
            ) from None

    def description(self, code: str) -> str:
        """Return the official description for a code."""
        return self.require(code).description


def canonical_code(raw: str) -> str:
    """Return the canonical form of a CIE-10-ES diagnostics code.

    Args:
        raw: Code as written in a table, note or prediction.

    Returns:
        Uppercase code with surrounding and internal whitespace removed.

    Raises:
        InvalidCodeError: If the string is not a well-formed diagnostics code.
    """
    code = "".join(raw.split()).upper()
    if not code:
        raise InvalidCodeError("empty code")
    if len(code) > MAX_CODE_LENGTH or CODE_PATTERN.fullmatch(code) is None:
        raise InvalidCodeError(f"not a CIE-10-ES diagnostics code: {raw!r}")
    return code


def read_official_table(
    path: Path,
    *,
    sheet: str = DEFAULT_SHEET,
) -> list[CodeEntry]:
    """Read final diagnosis codes from the official XLSX workbook.

    The reader is deliberately narrow: it finds the sheet by name, locates the
    code/description/final columns from the header row, and keeps only rows
    whose ``Nodo_Final`` is truthy. Anything that does not look like a code is
    an error rather than a row silently skipped — a dropped official row would
    make retrieval answers wrong in a way no test would notice.

    Args:
        path: The downloaded ``.xlsx`` workbook.
        sheet: Sheet name holding the complete diagnostics table.

    Returns:
        Entries in workbook order.

    Raises:
        TerminologyError: If the file is not an XLSX workbook, the sheet or a
            required column is missing, or a row is malformed.
    """
    if not path.is_file():
        raise TerminologyError(f"official table not found: {path}")
    try:
        with zipfile.ZipFile(path) as archive:
            shared = _read_shared_strings(archive)
            target = _sheet_target(archive, sheet)
            return list(_iter_entries(archive, target, shared, path))
    except zipfile.BadZipFile as error:
        raise TerminologyError(f"{path} is not an XLSX workbook") from error


def write_artifact(terminology: Terminology, path: Path) -> None:
    """Write a compact, versioned JSON index.

    Args:
        terminology: Table to serialise.
        path: Destination path; parent directories are created.
    """
    payload = {
        "version": ARTIFACT_VERSION,
        "source": asdict(terminology.source),
        "codes": [
            {"code": entry.code, "description": entry.description}
            for entry in terminology
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_artifact(path: Path) -> Terminology:
    """Load and validate a JSON index written by :func:`write_artifact`.

    Args:
        path: Index artifact path.

    Returns:
        The terminology with its recorded provenance.

    Raises:
        TerminologyError: If the artifact is missing, not JSON, has an unknown
            version, or does not match the artifact schema.
    """
    if not path.is_file():
        raise TerminologyError(
            f"coding index not found: {path}; run "
            "`uv run python scripts/build_coding_index.py --download`"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise TerminologyError(f"{path} is not valid JSON") from error
    if not isinstance(payload, dict):
        raise TerminologyError(f"{path} does not hold a JSON object")
    if payload.get("version") != ARTIFACT_VERSION:
        raise TerminologyError(
            f"{path} has version {payload.get('version')!r}; "
            f"expected {ARTIFACT_VERSION}"
        )
    source = _read_source(payload.get("source"), path)
    raw_codes = payload.get("codes")
    if not isinstance(raw_codes, list):
        raise TerminologyError(f"{path} has no code list")
    entries = [_read_entry(item, path) for item in raw_codes]
    return Terminology(entries, source)


def _read_source(raw: Any, path: Path) -> TableSource:
    """Validate the provenance block of an artifact."""
    fields = ("name", "edition", "url", "sha256", "sheet", "license")
    if not isinstance(raw, dict):
        raise TerminologyError(f"{path} has no source block")
    if any(not isinstance(raw.get(field), str) or not raw[field] for field in fields):
        raise TerminologyError(f"{path} has an incomplete source block")
    return TableSource(**{field: raw[field] for field in fields})


def _read_entry(raw: Any, path: Path) -> CodeEntry:
    """Validate one entry of an artifact."""
    if not isinstance(raw, dict):
        raise TerminologyError(f"{path} has a non-object code entry")
    code, description = raw.get("code"), raw.get("description")
    if not isinstance(code, str) or not isinstance(description, str):
        raise TerminologyError(f"{path} has an entry without code/description")
    try:
        canonical = canonical_code(code)
    except InvalidCodeError as error:
        raise TerminologyError(f"{path}: {error}") from error
    if canonical != code:
        raise TerminologyError(f"{path} holds a non-canonical code {code!r}")
    return CodeEntry(code=code, description=description)


def _read_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    """Return the workbook's shared string table, if it has one."""
    try:
        raw = archive.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    root = ET.fromstring(raw)
    return [
        "".join(node.text or "" for node in item.iter() if node.tag == f"{_SHEET_NS}t")
        for item in root
        if item.tag == f"{_SHEET_NS}si"
    ]


def _sheet_target(archive: zipfile.ZipFile, sheet: str) -> str:
    """Resolve a sheet name to its worksheet path inside the archive."""
    try:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    except KeyError as error:
        raise TerminologyError("the workbook is missing its sheet manifest") from error
    targets = {
        relationship.get("Id"): relationship.get("Target")
        for relationship in relationships
        if relationship.tag == f"{_REL_NS}Relationship"
    }
    for node in workbook.iter(f"{_SHEET_NS}sheet"):
        if node.get("name") != sheet:
            continue
        relationship_id = node.get(f"{_OFFICE_REL_NS}id")
        target = targets.get(relationship_id)
        if not target:
            raise TerminologyError(f"sheet {sheet!r} has no worksheet file")
        cleaned = target.lstrip("/")
        return cleaned if cleaned.startswith("xl/") else f"xl/{cleaned}"
    raise TerminologyError(f"sheet {sheet!r} is not in the workbook")


def _iter_entries(
    archive: zipfile.ZipFile,
    target: str,
    shared: list[str],
    path: Path,
) -> Iterator[CodeEntry]:
    """Yield final-node entries from one worksheet, row by row."""
    with archive.open(target) as handle:
        columns: dict[str, str] | None = None
        for _, element in ET.iterparse(handle, events=("end",)):
            if element.tag != f"{_SHEET_NS}row":
                continue
            cells = _row_values(element, shared)
            if columns is None:
                columns = _header_columns(cells, path)
                element.clear()
                continue
            entry = _entry_from_row(cells, columns, path)
            element.clear()
            if entry is not None:
                yield entry
    if columns is None:
        raise TerminologyError(f"{path} has no header row in {target}")


def _row_values(row: ET.Element, shared: list[str]) -> dict[str, str]:
    """Map column letters to cell text for one worksheet row."""
    values: dict[str, str] = {}
    for cell in row:
        if cell.tag != f"{_SHEET_NS}c":
            continue
        reference = cell.get("r", "")
        column = re.match(r"[A-Z]+", reference)
        if column is None:
            continue
        values[column.group()] = _cell_text(cell, shared)
    return values


def _cell_text(cell: ET.Element, shared: list[str]) -> str:
    """Return a cell's visible text, resolving shared and inline strings.

    A shared-string index that points outside the table means the workbook is
    malformed. Surface it as :class:`TerminologyError` instead of leaking the
    parser's ``ValueError``/``IndexError``, so every workbook failure has the
    same type.
    """
    cell_type = cell.get("t")
    value = cell.find(f"{_SHEET_NS}v")
    if cell_type == "s" and value is not None and value.text is not None:
        try:
            index = int(value.text)
            if index < 0:
                raise ValueError("negative index")
            return shared[index]
        except (ValueError, IndexError) as error:
            raise TerminologyError(
                f"cell {cell.get('r', '?')} points at shared string "
                f"{value.text!r}, which is not in the table"
            ) from error
    if cell_type == "inlineStr":
        inline = cell.find(f"{_SHEET_NS}is")
        if inline is not None:
            return "".join(
                node.text or "" for node in inline.iter() if node.tag == f"{_SHEET_NS}t"
            )
    return value.text if value is not None and value.text is not None else ""


def _fold(text: str) -> str:
    """Return accent- and case-insensitive text for header matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return " ".join(stripped.casefold().split())


def _header_columns(cells: Mapping[str, str], path: Path) -> dict[str, str]:
    """Find the code/description/final columns in a header row.

    ``Nodo_Final`` is required, not optional: without it the reader cannot tell
    a category (``A00``) from an assignable code, and a valid-looking category
    would silently enter the table. A workbook without the column is a
    different workbook, so it fails loudly.
    """
    columns: dict[str, str] = {}
    for column, label in cells.items():
        folded = _fold(label)
        if folded in _CODE_HEADERS:
            columns["code"] = column
        elif folded in _DESCRIPTION_HEADERS:
            columns["description"] = column
        elif folded in _FINAL_HEADERS:
            columns["final"] = column
    missing = {"code", "description", "final"} - columns.keys()
    if missing:
        raise TerminologyError(f"{path} header is missing columns: {sorted(missing)}")
    return columns


def _entry_from_row(
    cells: Mapping[str, str],
    columns: Mapping[str, str],
    path: Path,
) -> CodeEntry | None:
    """Convert one data row to an entry, or skip a non-final row."""
    final_column = columns.get("final")
    if final_column is not None:
        final = _fold(cells.get(final_column, ""))
        if final not in _TRUTHY:
            return None
    raw_code = cells.get(columns["code"], "")
    if not raw_code.strip():
        return None
    try:
        code = canonical_code(raw_code)
    except InvalidCodeError as error:
        raise TerminologyError(f"{path}: {error}") from error
    description = " ".join(cells.get(columns["description"], "").split())
    if not description:
        raise TerminologyError(f"{path}: code {code} has an empty description")
    return CodeEntry(code=code, description=description)


__all__ = [
    "ARTIFACT_VERSION",
    "CODE_PATTERN",
    "DEFAULT_INDEX_PATH",
    "DEFAULT_SHEET",
    "CodeEntry",
    "InvalidCodeError",
    "TableSource",
    "Terminology",
    "TerminologyError",
    "canonical_code",
    "load_artifact",
    "read_official_table",
    "write_artifact",
]
