"""Tests for the annotated CodiEsp diagnosis-split loader.

The real corpus is an external 11 MB download, so the loader is exercised on a
tiny archive with the published layout: one ``D.tsv`` per split, Spanish text
files, and the procedure, translation and background members it must ignore.
A local-only test checks the real archive when it has been downloaded.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest

from cdi.eval import (
    CodiEspError,
    CodiEspSplit,
    load_codiesp_corpus,
    verify_codesp_archive,
)
from cdi.eval.codiesp import ARCHIVE_ROOT, DEFAULT_ARCHIVE, DEFAULT_CHECKSUM_FILE

# Codes are lowercase in the published TSV; article ids are deliberately
# out of order, and T-1 repeats I10 so canonicalisation and de-duplication
# both matter.
CASES: Final[Mapping[str, Mapping[str, tuple[str, tuple[str, ...]]]]] = {
    "train": {
        "T-2": ("Nota de train dos: niño con fiebre.", ("r07.9",)),
        "T-1": ("Nota de train uno.", ("i10", "e11.9", "i10")),
    },
    "dev": {"D-1": ("Nota de dev.", ("n18.3",))},
    "test": {"X-1": ("Nota de test.", ("s22.49xa",))},
}


def _write_raw_archive(path: Path, members: Mapping[str, bytes | str]) -> Path:
    """Write a zip whose members are exactly the given ones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


def _write_checksum(
    path: Path,
    archive: Path,
    *,
    sha256: str | None = None,
    md5: str | None = None,
) -> None:
    """Write the committed provenance record for a fixture archive."""
    digest_sha256 = sha256 or hashlib.sha256(archive.read_bytes()).hexdigest()
    digest_md5 = (
        md5 or hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
    )
    payload = {
        "corpus": "CodiEsp — CLEF eHealth 2020",
        "doi": "10.5281/zenodo.3837305",
        "citation": "Miranda-Escalada A, et al. CodiEsp, CLEF eHealth 2020.",
        "license": "CC-BY-4.0",
        "redistributed": False,
        "archive": {
            "file": archive.name,
            "sha256": digest_sha256,
            "md5": digest_md5,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_codesp_archive(
    path: Path,
    cases: Mapping[str, Mapping[str, tuple[str, tuple[str, ...]]]] = CASES,
) -> Path:
    """Write a miniature CodiEsp archive with every member the loader meets."""
    members: dict[str, str] = {}
    for split, split_cases in cases.items():
        rows: list[str] = []
        for article_id, (text, codes) in split_cases.items():
            rows.extend(f"{article_id}\t{code}" for code in codes)
            text_member = f"{ARCHIVE_ROOT}/{split}/text_files/{article_id}.txt"
            members[text_member] = text
            members[f"{ARCHIVE_ROOT}/{split}/text_files_en/{article_id}.txt"] = (
                "translated text that must not be read"
            )
        members[f"{ARCHIVE_ROOT}/{split}/{split}D.tsv"] = "\r\n".join(rows) + "\r\n"
        members[f"{ARCHIVE_ROOT}/{split}/{split}P.tsv"] = "T-1\tnot-a-procedure"
        members[f"{ARCHIVE_ROOT}/{split}/{split}X.tsv"] = "T-1\tnot-a-no-code"
    members[f"{ARCHIVE_ROOT}/background/text_files/U-1.txt"] = "unannotated"
    return _write_raw_archive(path, members)


def _fixture(
    root: Path,
    cases: Mapping[str, Mapping[str, tuple[str, tuple[str, ...]]]] = CASES,
) -> tuple[Path, Path]:
    """Build one archive plus its provenance record."""
    root.mkdir(parents=True, exist_ok=True)
    archive = _write_codesp_archive(root / "codiesp.zip", cases)
    checksum = root / "codiesp-checksum.json"
    _write_checksum(checksum, archive)
    return archive, checksum


def _raw_fixture(root: Path, members: Mapping[str, bytes | str]) -> tuple[Path, Path]:
    """Build an arbitrary archive plus its matching provenance record."""
    root.mkdir(parents=True, exist_ok=True)
    archive = _write_raw_archive(root / "codiesp.zip", members)
    checksum = root / "codiesp-checksum.json"
    _write_checksum(checksum, archive)
    return archive, checksum


def test_loader_reads_only_annotated_diagnosis_cases(tmp_path: Path) -> None:
    """Procedure, translation and background members are ignored."""
    corpus = load_codiesp_corpus(*_fixture(tmp_path))

    assert len(corpus) == 4
    assert [(case.article_id, case.split) for case in corpus] == [
        ("T-1", CodiEspSplit.TRAIN),
        ("T-2", CodiEspSplit.TRAIN),
        ("D-1", CodiEspSplit.DEV),
        ("X-1", CodiEspSplit.TEST),
    ]
    assert dict(corpus.counts) == {
        CodiEspSplit.TRAIN: 2,
        CodiEspSplit.DEV: 1,
        CodiEspSplit.TEST: 1,
    }
    assert corpus.cases[0].codes == ("E11.9", "I10")
    assert corpus.cases[0].text == "Nota de train uno."
    assert corpus.cases[1].text == "Nota de train dos: niño con fiebre."


def test_split_selection_is_order_independent(tmp_path: Path) -> None:
    """Requested splits come back in the corpus order, not argument order."""
    archive, checksum = _fixture(tmp_path)

    corpus = load_codiesp_corpus(archive, checksum, splits=("test", "dev"))

    assert [case.article_id for case in corpus] == ["D-1", "X-1"]
    assert dict(corpus.counts) == {
        CodiEspSplit.DEV: 1,
        CodiEspSplit.TEST: 1,
    }
    assert [case.article_id for case in corpus.for_split("dev")] == ["D-1"]
    with pytest.raises(CodiEspError, match="at least one"):
        load_codiesp_corpus(archive, checksum, splits=())
    with pytest.raises(CodiEspError, match="unknown CodiEsp split"):
        load_codiesp_corpus(archive, checksum, splits=("validation",))
    with pytest.raises(CodiEspError, match="unknown CodiEsp split"):
        corpus.for_split("validation")


def test_loader_extracts_nothing_and_leaves_the_directory_untouched(
    tmp_path: Path,
) -> None:
    """The archive is read in place, so no corpus text lands in the repo."""
    archive, checksum = _fixture(tmp_path)
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))

    load_codiesp_corpus(archive, checksum)

    after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    assert after == before


def test_digest_is_stable_and_tracks_text_and_codes(tmp_path: Path) -> None:
    """The same archive gives the same digest; any case change breaks it."""
    archive, checksum = _fixture(tmp_path / "base")
    first = load_codiesp_corpus(archive, checksum).digest()
    second = load_codiesp_corpus(archive, checksum).digest()

    changed_text = {
        split: {article: (text, codes) for article, (text, codes) in cases.items()}
        for split, cases in CASES.items()
    }
    changed_text["train"]["T-1"] = ("Otra nota.", ("i10", "e11.9"))
    text_archive, text_checksum = _fixture(tmp_path / "text", changed_text)

    changed_codes = {
        split: {article: (text, codes) for article, (text, codes) in cases.items()}
        for split, cases in CASES.items()
    }
    changed_codes["dev"]["D-1"] = ("Nota de dev.", ("n18.4",))
    code_archive, code_checksum = _fixture(tmp_path / "codes", changed_codes)

    assert first == second
    assert len(first) == 64
    assert load_codiesp_corpus(text_archive, text_checksum).digest() != first
    assert load_codiesp_corpus(code_archive, code_checksum).digest() != first


def test_verification_returns_the_published_provenance(tmp_path: Path) -> None:
    """A matching record exposes the digests and the CC-BY-4.0 licence."""
    archive, checksum = _fixture(tmp_path)

    provenance = verify_codesp_archive(archive, checksum)

    assert provenance.sha256 == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert (
        provenance.md5
        == hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
    )
    assert provenance.license == "CC-BY-4.0"
    assert provenance.doi == "10.5281/zenodo.3837305"
    assert provenance.citation == (
        "Miranda-Escalada A, et al. CodiEsp, CLEF eHealth 2020."
    )


def test_provenance_must_name_the_licence_and_citation(tmp_path: Path) -> None:
    """An emptied record cannot silently report an assumed licence."""
    archive, checksum = _fixture(tmp_path)
    payload = json.loads(checksum.read_text(encoding="utf-8"))
    del payload["license"]
    checksum.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CodiEspError, match="'license'"):
        load_codiesp_corpus(archive, checksum)


def test_a_tampered_archive_fails_verification(tmp_path: Path) -> None:
    """Appending one byte invalidates the SHA-256 check."""
    archive, checksum = _fixture(tmp_path)
    archive.write_bytes(archive.read_bytes() + b"x")

    with pytest.raises(CodiEspError, match="SHA-256"):
        load_codiesp_corpus(archive, checksum)


def test_each_recorded_digest_is_enforced(tmp_path: Path) -> None:
    """A record with the wrong MD5 fails even when the SHA-256 matches."""
    archive, checksum = _fixture(tmp_path)
    observed_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    _write_checksum(checksum, archive, sha256=observed_sha256, md5="0" * 32)

    with pytest.raises(CodiEspError, match="MD5"):
        load_codiesp_corpus(archive, checksum)


def test_missing_archive_or_record_is_an_error(tmp_path: Path) -> None:
    """A missing external artifact is an error, not an empty corpus."""
    with pytest.raises(CodiEspError, match="download it once"):
        load_codiesp_corpus(tmp_path / "missing.zip", tmp_path / "missing.json")

    archive, _ = _fixture(tmp_path)
    with pytest.raises(CodiEspError, match="provenance record"):
        load_codiesp_corpus(archive, tmp_path / "missing.json")


def test_a_non_zip_archive_is_an_error(tmp_path: Path) -> None:
    """A correctly checksummed file still has to be a readable zip."""
    archive = tmp_path / "codiesp.zip"
    archive.write_bytes(b"not a zip")
    checksum = tmp_path / "codiesp-checksum.json"
    _write_checksum(checksum, archive)

    with pytest.raises(CodiEspError, match="not a readable zip"):
        load_codiesp_corpus(archive, checksum)


def test_a_missing_annotation_member_is_an_error(tmp_path: Path) -> None:
    """An archive without trainD.tsv cannot be a partial corpus."""
    archive, checksum = _raw_fixture(
        tmp_path,
        {f"{ARCHIVE_ROOT}/train/text_files/T-1.txt": "Nota."},
    )

    with pytest.raises(CodiEspError, match="trainD.tsv is missing"):
        load_codiesp_corpus(archive, checksum)


def test_an_annotation_without_its_text_is_an_error(tmp_path: Path) -> None:
    """A gold row whose note is absent would silently drop a case."""
    archive, checksum = _raw_fixture(
        tmp_path,
        {f"{ARCHIVE_ROOT}/train/trainD.tsv": "T-9\ti10\n"},
    )

    with pytest.raises(CodiEspError, match="text_files/T-9.txt is missing"):
        load_codiesp_corpus(archive, checksum)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("T-1\ti10\textra\n", "expected 2"),
        ("\ti10\n", "empty article id"),
        ("T-1\tnot a code\n", "not a CIE-10-ES"),
        ("\n", "no diagnosis annotations"),
    ],
)
def test_malformed_annotation_rows_are_rejected(
    tmp_path: Path, payload: str, message: str
) -> None:
    """Malformed TSV rows fail loudly instead of yielding a quiet subset."""
    archive, checksum = _raw_fixture(
        tmp_path,
        {
            f"{ARCHIVE_ROOT}/train/trainD.tsv": payload,
            f"{ARCHIVE_ROOT}/train/text_files/T-1.txt": "Nota.",
        },
    )

    with pytest.raises(CodiEspError, match=message):
        load_codiesp_corpus(archive, checksum)


def test_an_article_repeated_across_splits_is_an_error(tmp_path: Path) -> None:
    """Patient cases cannot silently appear in two evaluation splits."""
    archive, checksum = _raw_fixture(
        tmp_path,
        {
            f"{ARCHIVE_ROOT}/train/trainD.tsv": "SAME\ti10\n",
            f"{ARCHIVE_ROOT}/train/text_files/SAME.txt": "Nota uno.",
            f"{ARCHIVE_ROOT}/dev/devD.tsv": "SAME\te11.9\n",
            f"{ARCHIVE_ROOT}/dev/text_files/SAME.txt": "Nota dos.",
        },
    )

    with pytest.raises(CodiEspError, match="repeats across CodiEsp splits"):
        load_codiesp_corpus(archive, checksum)


@pytest.mark.skipif(
    not DEFAULT_ARCHIVE.is_file() or not DEFAULT_CHECKSUM_FILE.is_file(),
    reason="CodiEsp archive not downloaded",
)
def test_the_verified_archive_loads_the_published_splits() -> None:
    """The real archive reproduces 500/250/250 cases and one fixed digest."""
    corpus = load_codiesp_corpus()

    assert dict(corpus.counts) == {
        CodiEspSplit.TRAIN: 500,
        CodiEspSplit.DEV: 250,
        CodiEspSplit.TEST: 250,
    }
    # Per-document unique codes: scoring is set-based, not row-based.
    assert sum(len(case.codes) for case in corpus) == 11158
    assert len({case.article_id for case in corpus}) == 1000
    assert all(case.codes for case in corpus)
    assert corpus.archive.license == "CC-BY-4.0"
    assert corpus.digest() == (
        "100c9f16dfcd9bd4a549bf9bc369f5232acea6d736ea8ce9f6421c1e4d3693ba"
    )
