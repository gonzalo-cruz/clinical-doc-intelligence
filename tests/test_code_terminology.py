"""Tests for the official CIE-10-ES table reader and index artifact.

The official workbook is an external download, so the reader is exercised on a
hand-built XLSX fixture with the same shape: a header row, final and non-final
rows, shared strings, and a named sheet. The fixture lives only in the test, so
no official terminology is committed. A local-only test parses the real
workbook when it has been downloaded.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import escape

import build_coding_index
import pytest
from build_coding_index import OFFICIAL_SHA256

from cdi.code import (
    ARTIFACT_VERSION,
    DEFAULT_INDEX_PATH,
    CodeEntry,
    InvalidCodeError,
    TableSource,
    Terminology,
    TerminologyError,
    canonical_code,
    load_artifact,
    read_official_table,
    write_artifact,
)
from cdi.code.terminology import DEFAULT_SHEET

SOURCE = TableSource(
    name="test table",
    edition="test",
    url="https://example.test/table.xlsx",
    sha256="0" * 64,
    sheet=DEFAULT_SHEET,
    license="test fixture",
)
OFFICIAL_XLSX = Path("data/external/cie10es/cie10es-2026.xlsx")


def _column(index: int) -> str:
    """Return a spreadsheet column letter for a zero-based index."""
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def _write_workbook(
    path: Path,
    rows: Sequence[Sequence[str]],
    *,
    sheet: str = DEFAULT_SHEET,
) -> Path:
    """Write a minimal XLSX workbook whose cells are all shared strings."""
    shared: list[str] = []
    sheet_rows: list[str] = []
    for row_number, row in enumerate(rows, start=1):
        cells = []
        for column, value in enumerate(row):
            shared.append(value)
            cells.append(
                f'<c r="{_column(column)}{row_number}" t="s">'
                f"<v>{len(shared) - 1}</v></c>"
            )
        sheet_rows.append(f'<row r="{row_number}">{"".join(cells)}</row>')
    shared_xml = "".join(f"<si><t>{escape(value)}</t></si>" for value in shared)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/'
            '2006/main" xmlns:r="http://schemas.openxmlformats.org/'
            'officeDocument/2006/relationships"><sheets>'
            f'<sheet name="{escape(sheet)}" sheetId="1" r:id="rId1"/>'
            "</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/'
            'package/2006/relationships"><Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            'relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/'
            f'2006/main">{shared_xml}</sst>',
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/'
            f'2006/main"><sheetData>{"".join(sheet_rows)}</sheetData></worksheet>',
        )
    return path


def _fixture_rows() -> list[list[str]]:
    """Return a table with a header, a category and three final codes."""
    return [
        ["Código", "Descripción", "Nodo_Final"],
        ["A00-A09", "ENFERMEDADES INFECCIOSAS INTESTINALES", "0"],
        ["A00", "Cólera", "0"],
        ["a00.0", "Cólera debido a Vibrio cholerae 01", "1"],
        ["I10", "Hipertensión esencial (primaria)", "1"],
        ["E11.9", "Diabetes mellitus tipo 2, sin complicaciones", "1"],
    ]


def _corrupt_shared_reference(path: Path, *, index: str = "999") -> None:
    """Point the first cell at a shared string the workbook does not have."""
    with zipfile.ZipFile(path) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    sheet = entries["xl/worksheets/sheet1.xml"].decode("utf-8")
    entries["xl/worksheets/sheet1.xml"] = sheet.replace(
        "<v>0</v>", f"<v>{index}</v>", 1
    ).encode("utf-8")
    with zipfile.ZipFile(path, "w") as target:
        for name, payload in entries.items():
            target.writestr(name, payload)


def test_reader_keeps_only_final_codes(tmp_path: Path) -> None:
    """Categories and blocks are not assignable, so they never enter the table."""
    workbook = _write_workbook(tmp_path / "table.xlsx", _fixture_rows())
    entries = read_official_table(workbook)
    assert [entry.code for entry in entries] == ["A00.0", "I10", "E11.9"]
    assert entries[0].description == "Cólera debido a Vibrio cholerae 01"


def test_reader_finds_columns_by_header(tmp_path: Path) -> None:
    """Column order is read from the header, not assumed to start at A."""
    rows = [
        ["Descripción", "Nodo_Final", "Código"],
        ["Hipertensión esencial (primaria)", "1", "I10"],
    ]
    workbook = _write_workbook(tmp_path / "table.xlsx", rows)
    assert read_official_table(workbook) == [
        CodeEntry("I10", "Hipertensión esencial (primaria)")
    ]


def test_missing_sheet_is_loud(tmp_path: Path) -> None:
    """A renamed sheet must fail instead of producing an empty vocabulary."""
    workbook = _write_workbook(
        tmp_path / "table.xlsx", _fixture_rows(), sheet="Otra hoja"
    )
    with pytest.raises(TerminologyError, match="is not in the workbook"):
        read_official_table(workbook)


def test_missing_required_column_is_loud(tmp_path: Path) -> None:
    """Without a description column the table is unusable."""
    rows = [["Código", "Nodo_Final"], ["I10", "1"]]
    workbook = _write_workbook(tmp_path / "table.xlsx", rows)
    with pytest.raises(TerminologyError, match="missing columns"):
        read_official_table(workbook)


def test_missing_final_column_is_loud(tmp_path: Path) -> None:
    """Without Nodo_Final a category row would pass as an assignable code."""
    rows = [
        ["Código", "Descripción"],
        ["A00", "Cólera"],
    ]
    workbook = _write_workbook(tmp_path / "table.xlsx", rows)
    with pytest.raises(TerminologyError, match="final"):
        read_official_table(workbook)


def test_unresolvable_shared_string_is_loud(tmp_path: Path) -> None:
    """A shared-string pointer outside the table is a workbook error, not a crash."""
    workbook = _write_workbook(tmp_path / "table.xlsx", _fixture_rows())
    _corrupt_shared_reference(workbook)
    with pytest.raises(TerminologyError, match="shared string"):
        read_official_table(workbook)


def test_negative_shared_string_index_is_loud(tmp_path: Path) -> None:
    """Python would happily resolve -1 to the last string; the reader must not."""
    workbook = _write_workbook(tmp_path / "table.xlsx", _fixture_rows())
    _corrupt_shared_reference(workbook, index="-1")
    with pytest.raises(TerminologyError, match="shared string"):
        read_official_table(workbook)


def test_malformed_code_is_loud(tmp_path: Path) -> None:
    """A dropped official row would be an invisible retrieval bug."""
    rows = [
        ["Código", "Descripción", "Nodo_Final"],
        ["I10", "Hipertensión esencial (primaria)", "1"],
        ["no es un código", "Fila rota", "1"],
    ]
    workbook = _write_workbook(tmp_path / "table.xlsx", rows)
    with pytest.raises(TerminologyError, match="not a CIE-10-ES"):
        read_official_table(workbook)


def test_duplicate_code_with_conflicting_description_is_loud() -> None:
    """One code, two labels: row order would silently decide the answer."""
    entries = [
        CodeEntry("I10", "Hipertensión esencial (primaria)"),
        CodeEntry("I10", "Hipertensión arterial"),
    ]
    with pytest.raises(TerminologyError, match="two descriptions"):
        Terminology(entries, SOURCE)


def test_empty_table_is_loud() -> None:
    """An empty vocabulary cannot answer anything; refuse to build one."""
    with pytest.raises(TerminologyError, match="empty"):
        Terminology([], SOURCE)


def test_require_rejects_unknown_code() -> None:
    """A code outside the table is not assignable."""
    terminology = Terminology([CodeEntry("I10", "Hipertensión esencial")], SOURCE)
    assert "i10" in terminology
    assert "I50.9" not in terminology
    assert terminology.description("i10") == "Hipertensión esencial"
    with pytest.raises(TerminologyError, match="not in the official table"):
        terminology.require("I50.9")


def test_canonical_code_normalises_and_validates() -> None:
    """Codes are uppercase and whitespace-free; anything else is rejected."""
    assert canonical_code(" e11.9 ") == "E11.9"
    assert canonical_code("c4a.0") == "C4A.0"
    for invalid in ("", "11", "I10.", "C44.10211", "A00-A09"):
        with pytest.raises(InvalidCodeError):
            canonical_code(invalid)


def test_artifact_round_trip(tmp_path: Path) -> None:
    """The index keeps every code, its description and its provenance."""
    terminology = Terminology(
        [
            CodeEntry("I10", "Hipertensión esencial (primaria)"),
            CodeEntry("E11.9", "Diabetes mellitus tipo 2, sin complicaciones"),
        ],
        SOURCE,
    )
    path = tmp_path / "index.json"
    write_artifact(terminology, path)
    loaded = load_artifact(path)
    assert loaded.codes == terminology.codes
    assert loaded.source == SOURCE
    assert loaded.description("E11.9") == terminology.description("E11.9")


def test_artifact_version_mismatch_is_loud(tmp_path: Path) -> None:
    """A future artifact format is not silently read as this one."""
    path = tmp_path / "index.json"
    path.write_text(
        json.dumps(
            {
                "version": ARTIFACT_VERSION + 1,
                "source": {
                    "name": "x",
                    "edition": "x",
                    "url": "x",
                    "sha256": "x",
                    "sheet": "x",
                    "license": "x",
                },
                "codes": [{"code": "I10", "description": "x"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TerminologyError, match="version"):
        load_artifact(path)


def test_missing_artifact_names_the_build_command(tmp_path: Path) -> None:
    """The error tells the operator how to produce the index."""
    with pytest.raises(TerminologyError, match="build_coding_index"):
        load_artifact(tmp_path / "absent.json")


def test_checksum_mismatch_leaves_no_partial_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected download must not leave a .part file behind."""
    destination = tmp_path / "table.xlsx"
    monkeypatch.setattr(
        build_coding_index.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(b"not the workbook"),
    )
    with pytest.raises(TerminologyError, match="checksum"):
        build_coding_index.download(destination)
    assert not destination.exists()
    assert not destination.with_name(f"{destination.name}.part").exists()


def test_check_rejects_an_unverified_workbook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The index must not be validated against bytes the build never pinned."""
    workbook = _write_workbook(tmp_path / "table.xlsx", _fixture_rows())
    index = tmp_path / "index.json"
    monkeypatch.setattr(build_coding_index, "OFFICIAL_SHA256", "0" * 64)
    assert build_coding_index.check(workbook, index) == 2


def test_check_rejects_a_stale_description(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid code with a wrong label must fail, not pass on the code set."""
    workbook = _write_workbook(tmp_path / "table.xlsx", _fixture_rows())
    digest = build_coding_index._sha256(workbook)
    monkeypatch.setattr(build_coding_index, "OFFICIAL_SHA256", digest)
    index = tmp_path / "index.json"
    write_artifact(
        Terminology(
            [CodeEntry("I10", "Etiqueta antigua")],
            build_coding_index.source_for(digest),
        ),
        index,
    )
    assert build_coding_index.check(workbook, index) == 2


@pytest.mark.skipif(not OFFICIAL_XLSX.is_file(), reason="official table not downloaded")
def test_official_table_has_unique_assignable_codes() -> None:
    """The real workbook parses to a large, duplicate-free code set."""
    entries = read_official_table(OFFICIAL_XLSX)
    codes = [entry.code for entry in entries]
    assert len(codes) > 20_000
    assert len(set(codes)) == len(codes)
    assert all(entry.description for entry in entries)


@pytest.mark.skipif(not DEFAULT_INDEX_PATH.is_file(), reason="coding index not built")
def test_built_index_records_pinned_source() -> None:
    """The artifact is complete and points at the same workbook the build pins."""
    terminology = load_artifact(DEFAULT_INDEX_PATH)
    assert len(terminology) > 20_000
    assert terminology.source.sha256 == OFFICIAL_SHA256
    assert terminology.source.sheet == DEFAULT_SHEET
