"""Measure the realism gap between rendered synthetic notes and CodiEsp.

The study compares surface statistics of two Spanish text samples:

- **CodiEsp**, the public CLEF eHealth 2020 clinical-coding corpus. Only the
  unannotated ``background`` split is used, so no labels enter the comparison.
  The archive is downloaded, checksummed and kept out of git; it is never
  redistributed.
- **Synthetic**, the current ES renderer over the seeded FHIR corpus. The
  default ``--style prose`` is the V2-08 free-prose paragraph renderer; pass
  ``--style template`` to measure the legacy bullet layout.

The metrics describe *how the text is written* (prose vs list, lexical
diversity, code density, negation cues, measurement density, language mixing),
not extraction quality. The written decision lives in
``docs/10-realism-gap.md``; this script produces the numbers behind it.

Usage:
    uv run python scripts/realism_gap.py --download
    uv run python scripts/realism_gap.py --print-json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cdi.extract import ClinicalRecord, Language, ResourceType
from cdi.ingest import (
    EpisodeError,
    flatten_record,
    select_episode,
)
from cdi.ingest import (
    record_from_bundle as _episode_record,
)
from cdi.render import RenderedNote, RenderStyle, render_document

CODIESP_DOI = "10.5281/zenodo.3837305"
CODIESP_URL = "https://zenodo.org/records/3837305/files/codiesp.zip?download=1"
CODIESP_SHA256 = "52b290233906a2eb589ac7b1d9429adeac88f6a9cae8b0d3c180504afbe61688"
CODIESP_MD5 = "0642277ab2e7234f7053316b57c5e28c"
CODIESP_LICENSE = "CC-BY-4.0"
CODIESP_CITATION = (
    "Miranda-Escalada A, Gonzalez-Agirre A, Armengol-Estapé J, Krallinger M. "
    "Overview of automatic clinical coding at CodiEsp, CLEF eHealth 2020."
)
TEXT_MEMBER_PREFIX = "final_dataset_v4_to_publish/background/text_files/"

DEFAULT_EXTERNAL_DIR = Path("data/external/codiesp")
DEFAULT_SYNTHETIC_DIR = Path("data/synthetic/fhir")
DEFAULT_CHECKSUM_FILE = Path("data/codiesp-checksum.json")
DEFAULT_METRICS_FILE = Path("data/realism-gap-metrics.json")
DEFAULT_CORPUS_CHECKSUM = Path("data/corpus-checksum.json")
DEFAULT_SAMPLE_SIZE = 200
DEFAULT_SEED = 20260101

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
ALPHABETIC = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCE_END = re.compile(r"[.!?](?=\s+[A-ZÁÉÍÓÚÜÑ¿¡]|$)")
BULLET = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s")
LONG_CODE = re.compile(r"\b\d{6,}\b")
ABBREVIATION = re.compile(
    r"\b(?:TAC|UCI|RM|HTA|ECO|EPOC|NPT|TA|FR|SNG|FC|Rx|SatO2|DM2|IAM|"
    r"AVC|TEP|ICC|IRC|BQ|IQ|Dx|Tto|EF)\b|s/p|c/"
)
NEGATION = re.compile(
    r"\b(?:no|ni|sin|niega|negativo|posible|probable|sospecha|descartar|"
    r"descarta|pendiente|dudoso|aparentemente|ausencia)\b",
    re.IGNORECASE,
)
MEASUREMENT = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?"
    r"(?:mg|g|ml|mcg|µg|ui|mmol|mmhg|cm|mm|kg|lpm|dl|µl|ul)\b"
    r"|\b\d+(?:[.,]\d+)?\s?%",
    re.IGNORECASE,
)
ENGLISH_PHARMACY = re.compile(
    r"\b(?:tablet|capsule|inhaler|inhalation|solution|suspension|pack|"
    r"hydrochloride|chewable|extended release|injection|cream|ointment|patch|"
    r"syrup|dry powder|actuat)\b",
    re.IGNORECASE,
)

LONG_LINE_TOKENS = 40
TTR_WINDOW = 100
YEAR = re.compile(r"^(\d{4})")

logger = logging.getLogger("realism_gap")


class RealismGapError(RuntimeError):
    """The study could not download, verify or measure a sample."""


@dataclass(frozen=True, slots=True)
class Sample:
    """One text document and the name that identifies it in a digest.

    ``negation_text`` lets a synthetic sample count cues outside rendered
    diagnosis labels: those labels are a fixed vocabulary, not narrative, so a
    word such as "pendiente" is not a negation the renderer added. ``None``
    means the full text is counted.
    """

    name: str
    text: str
    negation_text: str | None = None


@dataclass(frozen=True, slots=True)
class DocStats:
    """Surface counts for one document, before corpus-level aggregation."""

    tokens: int
    lines: int
    bullet_lines: int
    has_long_line: bool
    sentence_ends: int
    ttr_window: float
    ttr_eligible: bool
    long_codes: int
    negation_cues: int
    measurements: int
    english_pharmacy: int
    abbreviations: int


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path) -> str:
    """Return the MD5 hex digest of a file, for the Zenodo record check."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(
    path: Path,
    expected_sha256: str = CODIESP_SHA256,
    expected_md5: str = CODIESP_MD5,
) -> dict[str, str]:
    """Verify the CodiEsp archive against the published hashes.

    Args:
        path: Downloaded ``codiesp.zip``.
        expected_sha256: Expected SHA-256 hex digest.
        expected_md5: Expected MD5 hex digest, as published by Zenodo.

    Returns:
        The observed digests, keyed ``sha256`` and ``md5``.

    Raises:
        RealismGapError: If the file is missing or either digest differs.
    """
    if not path.is_file():
        raise RealismGapError(f"{path} does not exist")
    observed = {"sha256": sha256_file(path), "md5": md5_file(path)}
    if observed["sha256"] != expected_sha256:
        raise RealismGapError(
            f"{path} has SHA-256 {observed['sha256']}, expected {expected_sha256}"
        )
    if observed["md5"] != expected_md5:
        raise RealismGapError(
            f"{path} has MD5 {observed['md5']}, expected {expected_md5}"
        )
    return observed


def download_archive(dest: Path, url: str = CODIESP_URL) -> Path:
    """Download the CodiEsp archive atomically.

    The download lands in ``dest.with_suffix('.part')`` and is renamed only
    after it completes, so an interrupted run cannot leave a usable-looking
    archive behind.

    Args:
        dest: Target path for ``codiesp.zip``.
        url: Zenodo file URL.

    Returns:
        The downloaded path, not yet verified.

    Raises:
        RealismGapError: If the download fails.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    logger.info("downloading %s", url)
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            partial.open("wb") as handle,
        ):
            while chunk := response.read(1 << 20):
                handle.write(chunk)
        partial.replace(dest)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise RealismGapError(f"could not download {url}: {exc}") from exc
    return dest


def extract_codiesp_texts(archive: Path, dest: Path) -> list[Path]:
    """Extract only the unannotated Spanish text files from the archive.

    Args:
        archive: Verified ``codiesp.zip``.
        dest: Directory that receives the ``.txt`` files.

    Returns:
        Every extracted text path, sorted by name.

    Raises:
        RealismGapError: If the archive has no background text files.
    """
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir() or not member.filename.startswith(TEXT_MEMBER_PREFIX):
                continue
            if not member.filename.endswith(".txt"):
                continue
            name = Path(member.filename).name
            target = dest / name
            target.write_bytes(bundle.read(member))
            written.append(target)
    if not written:
        raise RealismGapError(f"{archive} carries no background text files")
    return sorted(written)


def select_sample(paths: Sequence[Path], size: int) -> list[Path]:
    """Pick a deterministic sample, ordered by SHA-256 of the file name.

    Hashing the name keeps the selection independent of directory order and
    of the archive's layout.

    Args:
        paths: Candidate files.
        size: Number of files to keep.

    Returns:
        At most ``size`` paths, in digest order.

    Raises:
        RealismGapError: If ``size`` is not positive or exceeds the corpus.
    """
    if size <= 0:
        raise RealismGapError("sample size must be positive")
    if size > len(paths):
        raise RealismGapError(f"asked for {size} files but only {len(paths)} exist")
    ordered = sorted(
        paths, key=lambda path: hashlib.sha256(path.name.encode()).digest()
    )
    return ordered[:size]


def load_codiesp_samples(paths: Sequence[Path]) -> list[Sample]:
    """Read CodiEsp text files as samples."""
    return [
        Sample(name=path.name, text=path.read_text(encoding="utf-8")) for path in paths
    ]


def record_from_bundle(bundle: dict[str, Any], source: Path) -> ClinicalRecord:
    """Build the validated record of one discharge episode from a bundle.

    The study renders the note a discharge summary describes, so the lifetime
    bundle is narrowed to the discharge encounter, the active problem list and
    the discharge medication before flattening (D28).

    Raises:
        RealismGapError: If the bundle has no Patient or the resources do not
            validate.
    """
    try:
        return _episode_record(bundle)
    except EpisodeError as exc:
        raise RealismGapError(f"{source}: {exc}") from exc


def mask_condition_labels(note: RenderedNote) -> str:
    """Blank diagnosis-label spans so cue counting sees narrative, not labels.

    The label table is a fixed vocabulary (FC-14) and two clinically faithful
    terms contain cue words ("pendiente", "sin aura"). Counting them as
    clean-text negation would measure the table, not the renderer. CodiEsp has
    no label spans to mask; the adjustment touches only the synthetic side and
    is declared in ``docs/10-realism-gap.md``.
    """
    characters = list(note.text)
    for field in note.fields:
        if field.resource_type is ResourceType.CONDITION and field.field_path == "code":
            start, end = field.span.start, field.span.end
            characters[start:end] = " " * (end - start)
    return "".join(characters)


def load_synthetic_samples(
    paths: Sequence[Path],
    seed: int,
    language: Language = Language.ES,
    style: RenderStyle | str = RenderStyle.PROSE,
) -> list[Sample]:
    """Render one synthetic note per bundle with the current ES renderer."""
    samples: list[Sample] = []
    for path in paths:
        bundle = json.loads(path.read_text(encoding="utf-8"))
        record = record_from_bundle(bundle, path)
        note = render_document(
            flatten_record(record, path.stem),
            language,
            seed=seed,
            style=style,
        )
        samples.append(
            Sample(
                name=path.name,
                text=note.text,
                negation_text=mask_condition_labels(note),
            )
        )
    return samples


def synthetic_structure(paths: Sequence[Path]) -> dict[str, float]:
    """Describe what the episode filter puts into one synthetic note.

    These counts explain the surface metrics: the renderer writes the discharge
    problem list and medication, not the patient's lifetime history (FC-13).
    """
    condition_counts: list[int] = []
    distinct_code_counts: list[int] = []
    medication_counts: list[int] = []
    history_spans: list[int] = []
    for path in paths:
        bundle = json.loads(path.read_text(encoding="utf-8"))
        episode = select_episode(bundle)
        condition_counts.append(len(episode.conditions))
        medication_counts.append(len(episode.medication_requests))
        codes = {
            coding.get("code")
            for condition in episode.conditions
            for coding in (condition.get("code") or {}).get("coding") or []
            if coding.get("code")
        }
        distinct_code_counts.append(len(codes))
        years = [
            int(match.group(1))
            for condition in episode.conditions
            if (match := YEAR.match(str(condition.get("onsetDateTime", ""))))
        ]
        if years:
            history_spans.append(max(years) - min(years))
    if not condition_counts:
        raise RealismGapError("cannot describe an empty synthetic sample")
    return {
        "conditions_median": _median(condition_counts),
        "distinct_condition_codes_median": _median(distinct_code_counts),
        "medication_requests_median": _median(medication_counts),
        "history_span_years_median": _median(history_spans),
    }


def sample_digest(samples: Sequence[Sample]) -> str:
    """Hash the sample names and text contents in selection order."""
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(sample.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(sample.text.encode("utf-8")).hexdigest().encode())
        digest.update(b"\n")
    return digest.hexdigest()


def document_metrics(text: str, negation_text: str | None = None) -> DocStats:
    """Count the surface features of one document.

    Args:
        text: The document as written; every metric except cue counting uses it.
        negation_text: Optional variant with rendered diagnosis labels blanked,
            so a fixed label vocabulary is not counted as narrative negation.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    tokens = TOKEN.findall(text)
    token_count = len(tokens)
    alphabetic = [token.lower() for token in tokens if ALPHABETIC.fullmatch(token)]
    eligible = len(alphabetic) >= TTR_WINDOW
    window = alphabetic[:TTR_WINDOW]
    return DocStats(
        tokens=token_count,
        lines=len(lines),
        bullet_lines=sum(1 for line in lines if BULLET.match(line)),
        has_long_line=any(
            len(TOKEN.findall(line)) >= LONG_LINE_TOKENS for line in lines
        ),
        sentence_ends=len(SENTENCE_END.findall(text)),
        ttr_window=len(set(window)) / len(window) if eligible else 0.0,
        ttr_eligible=eligible,
        long_codes=len(LONG_CODE.findall(text)),
        negation_cues=len(
            NEGATION.findall(text if negation_text is None else negation_text)
        ),
        measurements=len(MEASUREMENT.findall(text)),
        english_pharmacy=len(ENGLISH_PHARMACY.findall(text)),
        abbreviations=len(ABBREVIATION.findall(text)),
    )


def _median(values: Sequence[float]) -> float:
    """Return the median, or zero for an empty sequence."""
    return statistics.median(values) if values else 0.0


def _per_1k(count: int, total_tokens: int) -> float:
    """Convert a count to a rate per 1,000 tokens."""
    return 1000 * count / total_tokens if total_tokens else 0.0


def summarise(stats: Sequence[DocStats]) -> dict[str, float]:
    """Aggregate per-document counts into the study's corpus-level metrics.

    Medians describe per-document length and diversity; rates are pooled over
    every token in the sample, so they are token-weighted rather than an
    average of per-document rates.
    """
    if not stats:
        raise RealismGapError("cannot summarise an empty sample")
    tokens = [item.tokens for item in stats]
    if len(tokens) == 1:
        quartiles = [tokens[0], tokens[0], tokens[0]]
    else:
        quartiles = statistics.quantiles(tokens, n=4, method="inclusive")
    total_tokens = sum(tokens)
    total_lines = sum(item.lines for item in stats)
    ttr_eligible = [item for item in stats if item.ttr_eligible]
    return {
        "documents": float(len(stats)),
        "tokens_median": statistics.median(tokens),
        "tokens_p25": quartiles[0],
        "tokens_p75": quartiles[2],
        "tokens_per_line_median": _median(
            [item.tokens / item.lines for item in stats if item.lines]
        ),
        "long_line_pct": 100 * sum(item.has_long_line for item in stats) / len(stats),
        "sentence_end_per_100": 100
        * sum(item.sentence_ends for item in stats)
        / total_tokens
        if total_tokens
        else 0.0,
        "bullet_line_pct": 100 * sum(item.bullet_lines for item in stats) / total_lines
        if total_lines
        else 0.0,
        "ttr100_median": _median([item.ttr_window for item in ttr_eligible]),
        "ttr_documents": float(len(ttr_eligible)),
        "long_code_per_1k": _per_1k(
            sum(item.long_codes for item in stats), total_tokens
        ),
        "negation_per_1k": _per_1k(
            sum(item.negation_cues for item in stats), total_tokens
        ),
        "negation_doc_pct": 100
        * sum(item.negation_cues > 0 for item in stats)
        / len(stats),
        "measurement_per_1k": _per_1k(
            sum(item.measurements for item in stats), total_tokens
        ),
        "english_pharmacy_per_1k": _per_1k(
            sum(item.english_pharmacy for item in stats), total_tokens
        ),
        "abbreviation_per_1k": _per_1k(
            sum(item.abbreviations for item in stats), total_tokens
        ),
    }


def _ratio(numerator: float, denominator: float) -> float:
    """Return a safe ratio."""
    return numerator / denominator if denominator else 0.0


def _larger(real: float, synthetic: float, adjective: str) -> str:
    """Describe the larger side, naming it instead of assuming a direction.

    Zero is absent. A count below one per 1,000 that is also under a tenth of
    the other side is reported as effectively absent: a single stray token in
    200 notes is not a multiple worth printing.
    """
    if abs(synthetic) <= 1e-9:
        return "absent in synthetic" if abs(real) > 1e-9 else "absent in both"
    if abs(real) <= 1e-9:
        return "absent in CodiEsp"
    if synthetic >= real:
        return f"synthetic {synthetic / real:,.1f}× {adjective}"
    if synthetic <= 0.1 * real and abs(synthetic) < 1.0:
        return "effectively absent in synthetic"
    return f"CodiEsp {real / synthetic:,.1f}× {adjective}"


def _row(label: str, real: str, synthetic: str, gap: str) -> dict[str, str]:
    """Build one table row."""
    return {
        "metric": label,
        "codiesp": real,
        "synthetic": synthetic,
        "gap": gap,
    }


def build_rows(
    real: dict[str, float], synthetic: dict[str, float]
) -> list[dict[str, str]]:
    """Turn the two summaries into the comparison table."""
    diversity = _ratio(real["ttr100_median"], synthetic["ttr100_median"])
    if abs(synthetic["ttr100_median"]) <= 1e-9:
        ttr_gap = "absent in synthetic"
    elif diversity >= 1:
        ttr_gap = f"synthetic {diversity:.1f}× less diverse"
    else:
        ttr_gap = f"synthetic {1 / diversity:.1f}× more diverse"
    return [
        _row(
            "Tokens per note, median [IQR]",
            f"{real['tokens_median']:.0f} [{real['tokens_p25']:.0f}–"
            f"{real['tokens_p75']:.0f}]",
            f"{synthetic['tokens_median']:.0f} [{synthetic['tokens_p25']:.0f}–"
            f"{synthetic['tokens_p75']:.0f}]",
            _larger(real["tokens_median"], synthetic["tokens_median"], "longer"),
        ),
        _row(
            "Tokens per non-empty line, median",
            f"{real['tokens_per_line_median']:.1f}",
            f"{synthetic['tokens_per_line_median']:.1f}",
            _larger(
                real["tokens_per_line_median"],
                synthetic["tokens_per_line_median"],
                "longer lines",
            ),
        ),
        _row(
            "Notes with a ≥40-token line",
            f"{real['long_line_pct']:.0f}%",
            f"{synthetic['long_line_pct']:.0f}%",
            f"{real['long_line_pct']:.0f}% → {synthetic['long_line_pct']:.0f}%",
        ),
        _row(
            "Sentence-ending punctuation per 100 tokens",
            f"{real['sentence_end_per_100']:.2f}",
            f"{synthetic['sentence_end_per_100']:.2f}",
            _larger(
                real["sentence_end_per_100"],
                synthetic["sentence_end_per_100"],
                "more",
            ),
        ),
        _row(
            "Bullet-list lines",
            f"{real['bullet_line_pct']:.1f}%",
            f"{synthetic['bullet_line_pct']:.1f}%",
            _larger(real["bullet_line_pct"], synthetic["bullet_line_pct"], "more"),
        ),
        _row(
            "Type–token ratio, first 100 words, median",
            f"{real['ttr100_median']:.2f} (n={real['ttr_documents']:.0f})",
            f"{synthetic['ttr100_median']:.2f} (n={synthetic['ttr_documents']:.0f})",
            ttr_gap,
        ),
        _row(
            "6+ digit code tokens per 1,000",
            f"{real['long_code_per_1k']:.2f}",
            f"{synthetic['long_code_per_1k']:.1f}",
            _larger(real["long_code_per_1k"], synthetic["long_code_per_1k"], "more"),
        ),
        _row(
            "Negation / uncertainty cues per 1,000",
            f"{real['negation_per_1k']:.1f}",
            f"{synthetic['negation_per_1k']:.1f}",
            _larger(real["negation_per_1k"], synthetic["negation_per_1k"], "more"),
        ),
        _row(
            "Notes with ≥1 negation cue",
            f"{real['negation_doc_pct']:.0f}%",
            f"{synthetic['negation_doc_pct']:.0f}%",
            _larger(real["negation_doc_pct"], synthetic["negation_doc_pct"], "more"),
        ),
        _row(
            "Measurement tokens per 1,000",
            f"{real['measurement_per_1k']:.1f}",
            f"{synthetic['measurement_per_1k']:.1f}",
            _larger(
                real["measurement_per_1k"], synthetic["measurement_per_1k"], "more"
            ),
        ),
        _row(
            "English pharmacy terms per 1,000",
            f"{real['english_pharmacy_per_1k']:.1f}",
            f"{synthetic['english_pharmacy_per_1k']:.1f}",
            _larger(
                real["english_pharmacy_per_1k"],
                synthetic["english_pharmacy_per_1k"],
                "more",
            ),
        ),
        _row(
            "Clinical abbreviations per 1,000",
            f"{real['abbreviation_per_1k']:.1f}",
            f"{synthetic['abbreviation_per_1k']:.1f}",
            _larger(
                real["abbreviation_per_1k"],
                synthetic["abbreviation_per_1k"],
                "more",
            ),
        ),
    ]


def render_markdown(rows: Sequence[dict[str, str]], sample_size: int) -> str:
    """Render the comparison table as Markdown."""
    lines = [
        f"| Metric | CodiEsp (n={sample_size}) | Synthetic ES (n={sample_size}) | Gap |",
        "|---|---:|---:|---|",
    ]
    lines.extend(
        f"| {row['metric']} | {row['codiesp']} | {row['synthetic']} | {row['gap']} |"
        for row in rows
    )
    return "\n".join(lines)


def write_checksum_record(
    path: Path,
    digests: dict[str, str],
    sample: Sequence[Sample],
) -> dict[str, Any]:
    """Write the committed provenance record for the CodiEsp sample."""
    record = {
        "corpus": "CodiEsp — CLEF eHealth 2020",
        "doi": CODIESP_DOI,
        "citation": CODIESP_CITATION,
        "license": CODIESP_LICENSE,
        "url": CODIESP_URL,
        "redistributed": False,
        "archive": {
            "file": "codiesp.zip",
            "sha256": digests["sha256"],
            "md5": digests["md5"],
        },
        "text_sample": {
            "source": TEXT_MEMBER_PREFIX,
            "annotation_used": False,
            "documents": len(sample),
            "selection": "first N by SHA-256 of file name",
            "sha256": sample_digest(sample),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return record


def read_corpus_checksum(path: Path) -> str | None:
    """Return the recorded synthetic-corpus digest, when the file exists."""
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = payload.get("corpus_sha256")
    return str(value) if value else None


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare the current synthetic Spanish notes with the CodiEsp "
            "unannotated background split."
        )
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download the CodiEsp archive when it is missing (never committed)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f"documents per corpus (default {DEFAULT_SAMPLE_SIZE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"synthetic render seed (default {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=DEFAULT_EXTERNAL_DIR,
        help=f"gitignored CodiEsp cache (default {DEFAULT_EXTERNAL_DIR})",
    )
    parser.add_argument(
        "--synthetic-dir",
        type=Path,
        default=DEFAULT_SYNTHETIC_DIR,
        help=f"FHIR corpus directory (default {DEFAULT_SYNTHETIC_DIR})",
    )
    parser.add_argument(
        "--checksum-file",
        type=Path,
        default=DEFAULT_CHECKSUM_FILE,
        help=f"provenance record (default {DEFAULT_CHECKSUM_FILE})",
    )
    parser.add_argument(
        "--metrics-file",
        type=Path,
        default=DEFAULT_METRICS_FILE,
        help=f"metrics record (default {DEFAULT_METRICS_FILE})",
    )
    parser.add_argument(
        "--corpus-checksum",
        type=Path,
        default=DEFAULT_CORPUS_CHECKSUM,
        help=f"synthetic corpus digest (default {DEFAULT_CORPUS_CHECKSUM})",
    )
    parser.add_argument(
        "--style",
        choices=tuple(style.value for style in RenderStyle),
        default=RenderStyle.PROSE.value,
        help=(
            "synthetic renderer layout: free prose or legacy bullet templates "
            f"(default {RenderStyle.PROSE.value})"
        ),
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="print the metrics JSON instead of the Markdown table",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the study and write the committed records."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)

    archive = args.external_dir / "codiesp.zip"
    text_dir = args.external_dir / "text"
    if not archive.is_file():
        if not args.download:
            logger.error(
                "%s is missing; run again with --download (once, at ~11 MB)",
                archive,
            )
            return 2
        download_archive(archive)
    digests = verify_archive(archive)
    logger.info("verified CodiEsp archive: sha256=%s", digests["sha256"])

    codiesp_paths = select_sample(
        extract_codiesp_texts(archive, text_dir), args.sample_size
    )
    synthetic_paths = select_sample(
        sorted(args.synthetic_dir.glob("*.json")), args.sample_size
    )

    codiesp_samples = load_codiesp_samples(codiesp_paths)
    synthetic_samples = load_synthetic_samples(
        synthetic_paths, args.seed, style=args.style
    )

    real = summarise([document_metrics(sample.text) for sample in codiesp_samples])
    synthetic = summarise(
        [document_metrics(sample.text) for sample in synthetic_samples]
    )
    synthetic_excluding_labels = summarise(
        [
            document_metrics(sample.text, sample.negation_text)
            for sample in synthetic_samples
        ]
    )
    rows = build_rows(real, synthetic)

    checksum = write_checksum_record(args.checksum_file, digests, codiesp_samples)
    payload = {
        "study": "realism-gap",
        "sample_size": args.sample_size,
        "synthetic_seed": args.seed,
        "synthetic_style": args.style,
        "codiesp": {
            "archive_sha256": digests["sha256"],
            "sample_sha256": checksum["text_sample"]["sha256"],
            "summary": real,
        },
        "synthetic": {
            "corpus_sha256": read_corpus_checksum(args.corpus_checksum),
            "sample_sha256": sample_digest(synthetic_samples),
            "structure": synthetic_structure(synthetic_paths),
            "summary": synthetic,
            "summary_excluding_labels": synthetic_excluding_labels,
        },
        "rows": rows,
    }
    args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_file.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if args.print_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(render_markdown(rows, args.sample_size))
    logger.info("wrote %s and %s", args.checksum_file, args.metrics_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
