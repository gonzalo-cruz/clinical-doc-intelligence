"""Load the annotated CodiEsp diagnosis splits from the checksummed archive.

CodiEsp (CLEF eHealth 2020) is the project's real-text, out-of-distribution
coding corpus. This loader exposes only what the coding evaluation needs: the
clinical note and its gold diagnosis codes, for the ``train``, ``dev`` and
``test`` splits. CodiEsp-D is ICD-10-CM in its Spanish CIE10 form and carries
the corpus's 2020 vintage, not the ES2026 table the retriever is built from, so
FR-02 must report gold-code coverage of that index beside accuracy. The
procedure sub-track and the X track (no code needed) are ignored, and the
machine-translated English texts are never read.

The archive is downloaded and checksummed by ``scripts/realism_gap.py`` and
lives under ``data/external/``, which git ignores; ``data/codiesp-checksum.json``
is the committed provenance record. The loader reads members straight out of
the zip and writes nothing, so the corpus is never extracted into the
repository or redistributed (D27). Verification is not optional: a missing or
altered archive raises instead of silently yielding a partial corpus.

Cases are ordered by split and then article id, and their codes are canonical,
sorted and de-duplicated. Two loads of the same archive therefore produce the
same digest, which is what makes an evaluation run reproducible.
"""

from __future__ import annotations

import hashlib
import json
import logging
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from cdi.code.terminology import InvalidCodeError, canonical_code

CODIESP_DOI: Final = "10.5281/zenodo.3837305"
CODIESP_LICENSE: Final = "CC-BY-4.0"
CODIESP_CITATION: Final = (
    "Miranda-Escalada A, Gonzalez-Agirre A, Armengol-Estapé J, Krallinger M. "
    "Overview of automatic clinical coding at CodiEsp, CLEF eHealth 2020."
)
ARCHIVE_ROOT: Final = "final_dataset_v4_to_publish"
DEFAULT_ARCHIVE: Final = Path("data/external/codiesp/codiesp.zip")
DEFAULT_CHECKSUM_FILE: Final = Path("data/codiesp-checksum.json")

logger = logging.getLogger("cdi.eval.codiesp")


class CodiEspError(RuntimeError):
    """The archive or its provenance record is missing, altered or malformed."""


class CodiEspSplit(StrEnum):
    """The annotated splits; ``background`` carries no gold codes."""

    TRAIN = "train"
    DEV = "dev"
    TEST = "test"


CODIESP_SPLIT_ORDER: Final = (
    CodiEspSplit.TRAIN,
    CodiEspSplit.DEV,
    CodiEspSplit.TEST,
)


@dataclass(frozen=True, slots=True)
class CodiEspArchive:
    """Verified provenance of the archive a corpus was read from."""

    path: Path
    sha256: str
    md5: str
    doi: str
    license: str
    citation: str


@dataclass(frozen=True, slots=True)
class CodiEspCase:
    """One clinical case with its annotated Spanish CIE10 (2020) diagnosis codes."""

    article_id: str
    split: CodiEspSplit
    text: str
    codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CodiEspCorpus:
    """The loaded cases and the verified archive that produced them."""

    cases: tuple[CodiEspCase, ...]
    archive: CodiEspArchive

    def __len__(self) -> int:
        """Return the number of loaded cases."""
        return len(self.cases)

    def __iter__(self) -> Iterator[CodiEspCase]:
        """Iterate over cases in split then article-id order."""
        return iter(self.cases)

    def for_split(self, split: CodiEspSplit | str) -> tuple[CodiEspCase, ...]:
        """Return the cases of one split, in article-id order."""
        try:
            name = CodiEspSplit(split)
        except ValueError as exc:
            raise CodiEspError(f"unknown CodiEsp split: {exc}") from exc
        return tuple(case for case in self.cases if case.split == name)

    @property
    def counts(self) -> Mapping[CodiEspSplit, int]:
        """Return how many cases were loaded per split."""
        tally = Counter(case.split for case in self.cases)
        return MappingProxyType(
            {
                split: tally[split]
                for split in CODIESP_SPLIT_ORDER
                if tally.get(split, 0)
            }
        )

    def digest(self) -> str:
        """Return a SHA-256 over the ordered ids, codes and text contents."""
        digest = hashlib.sha256()
        for case in self.cases:
            text_sha256 = hashlib.sha256(case.text.encode("utf-8")).hexdigest()
            digest.update(case.split.value.encode("utf-8"))
            digest.update(b"\0")
            digest.update(case.article_id.encode("utf-8"))
            digest.update(b"\0")
            digest.update("\t".join(case.codes).encode("utf-8"))
            digest.update(b"\0")
            digest.update(text_sha256.encode("ascii"))
            digest.update(b"\n")
        return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_checksum_record(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise CodiEspError(
            f"{path} does not exist; it is the committed CodiEsp provenance record"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CodiEspError(f"{path} is not readable JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CodiEspError(f"{path} must hold a JSON object")
    return payload


def _expected_digest(record: Mapping[str, Any], key: str, length: int) -> str:
    archive = record.get("archive")
    if not isinstance(archive, dict):
        raise CodiEspError("the provenance record has no 'archive' object")
    value = archive.get(key)
    if not isinstance(value, str) or len(value) != length:
        raise CodiEspError(
            f"the provenance record needs a {length}-character archive {key}"
        )
    return value.lower()


def _required_text(record: Mapping[str, Any], key: str) -> str:
    """Return a required provenance string instead of inventing a default."""
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CodiEspError(f"the provenance record needs a non-empty {key!r} field")
    return value


def verify_codesp_archive(
    archive: Path = DEFAULT_ARCHIVE,
    checksum_file: Path = DEFAULT_CHECKSUM_FILE,
) -> CodiEspArchive:
    """Verify the archive against the committed provenance record.

    Args:
        archive: Downloaded ``codiesp.zip``; it is never modified.
        checksum_file: JSON record with the expected SHA-256 and MD5.

    Returns:
        The observed digests and the archive's provenance.

    Raises:
        CodiEspError: If the archive or record is missing, the record is
            malformed, or either digest differs.
    """
    if not archive.is_file():
        raise CodiEspError(
            f"{archive} does not exist; download it once with "
            "`uv run python scripts/realism_gap.py --download`"
        )
    record = _read_checksum_record(checksum_file)
    expected_sha256 = _expected_digest(record, "sha256", 64)
    expected_md5 = _expected_digest(record, "md5", 32)

    sha256 = _sha256_file(archive)
    md5 = _md5_file(archive)
    if sha256 != expected_sha256:
        raise CodiEspError(
            f"{archive} has SHA-256 {sha256}, expected {expected_sha256} "
            f"from {checksum_file}"
        )
    if md5 != expected_md5:
        raise CodiEspError(
            f"{archive} has MD5 {md5}, expected {expected_md5} from {checksum_file}"
        )
    return CodiEspArchive(
        path=archive,
        sha256=sha256,
        md5=md5,
        doi=_required_text(record, "doi"),
        license=_required_text(record, "license"),
        citation=_required_text(record, "citation"),
    )


def _decode(payload: bytes, member: str) -> str:
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CodiEspError(f"{member} is not UTF-8: {exc}") from exc


def _read_diagnosis_rows(
    bundle: zipfile.ZipFile, split: CodiEspSplit
) -> dict[str, list[str]]:
    """Read one diagnosis TSV as article id -> raw codes, in file order."""
    member = f"{ARCHIVE_ROOT}/{split.value}/{split.value}D.tsv"
    try:
        payload = bundle.read(member)
    except KeyError as exc:
        raise CodiEspError(f"{member} is missing from the archive") from exc

    rows: dict[str, list[str]] = {}
    for number, line in enumerate(_decode(payload, member).splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 2:
            raise CodiEspError(
                f"{member}:{number} has {len(fields)} fields, expected 2"
            )
        article_id, raw_code = (field.strip() for field in fields)
        if not article_id:
            raise CodiEspError(f"{member}:{number} has an empty article id")
        try:
            code = canonical_code(raw_code)
        except InvalidCodeError as exc:
            raise CodiEspError(f"{member}:{number}: {exc}") from exc
        rows.setdefault(article_id, []).append(code)
    if not rows:
        raise CodiEspError(f"{member} has no diagnosis annotations")
    return rows


def _read_case(
    bundle: zipfile.ZipFile,
    split: CodiEspSplit,
    article_id: str,
    codes: Sequence[str],
) -> CodiEspCase:
    member = f"{ARCHIVE_ROOT}/{split.value}/text_files/{article_id}.txt"
    try:
        payload = bundle.read(member)
    except KeyError as exc:
        raise CodiEspError(
            f"{member} is missing; {split.value}D.tsv annotates it"
        ) from exc
    text = _decode(payload, member)
    if not text.strip():
        raise CodiEspError(f"{member} is empty")
    return CodiEspCase(
        article_id=article_id,
        split=split,
        text=text,
        codes=tuple(sorted(set(codes))),
    )


def _ordered_splits(
    splits: Iterable[CodiEspSplit | str],
) -> tuple[CodiEspSplit, ...]:
    try:
        requested = {CodiEspSplit(split) for split in splits}
    except ValueError as exc:
        raise CodiEspError(f"unknown CodiEsp split: {exc}") from exc
    if not requested:
        raise CodiEspError("at least one CodiEsp split is required")
    return tuple(split for split in CODIESP_SPLIT_ORDER if split in requested)


def load_codiesp_corpus(
    archive: Path = DEFAULT_ARCHIVE,
    checksum_file: Path = DEFAULT_CHECKSUM_FILE,
    splits: Iterable[CodiEspSplit | str] = CODIESP_SPLIT_ORDER,
) -> CodiEspCorpus:
    """Load annotated diagnosis cases from the verified CodiEsp archive.

    Args:
        archive: Downloaded ``codiesp.zip``; it is read in place and never
            extracted.
        checksum_file: Committed provenance record with the expected digests.
        splits: Splits to load; defaults to train, dev and test.

    Returns:
        Cases ordered by split (train, dev, test) and then article id, with
        canonical, sorted and de-duplicated diagnosis codes.

    Raises:
        CodiEspError: If the archive fails verification, a member is missing
            or malformed, or an article id repeats across splits.
    """
    provenance = verify_codesp_archive(archive, checksum_file)
    cases: list[CodiEspCase] = []
    seen: set[str] = set()
    try:
        with zipfile.ZipFile(archive) as bundle:
            for split in _ordered_splits(splits):
                annotations = _read_diagnosis_rows(bundle, split)
                for article_id in sorted(annotations):
                    if article_id in seen:
                        raise CodiEspError(
                            f"article {article_id} repeats across CodiEsp splits"
                        )
                    seen.add(article_id)
                    cases.append(
                        _read_case(
                            bundle,
                            split,
                            article_id,
                            annotations[article_id],
                        )
                    )
    except zipfile.BadZipFile as exc:
        raise CodiEspError(f"{archive} is not a readable zip archive") from exc

    corpus = CodiEspCorpus(cases=tuple(cases), archive=provenance)
    logger.info(
        "loaded %d CodiEsp diagnosis cases %s (digest %s)",
        len(corpus),
        dict(corpus.counts),
        corpus.digest(),
    )
    return corpus
