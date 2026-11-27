"""Deterministic dev, calibration, golden and pool splits.

``docs/08-evaluation-design.md`` §1 fixes four splits and four rules that this
module implements:

- assignment is by **patient**, never by document or language variant, so no
  patient can land in two splits;
- every split carries a manifest with its patient ids, document type, render
  and degradation seeds, generator provenance and every recorded transform;
- every document has a clean and a degraded variant, rendered from the same
  source record;
- all splits share one degradation config and seed. A document's degradation is
  derived from its own id, language and class, so the split label never enters
  the noise model.

Sizes follow the design table: dev 200, calibration 300, golden 60 and the
remainder in the pool. The assignment is a seeded hash ordering of the patient
ids, which makes it independent of file order and stable for a fixed patient
set. Adding or removing patients can move a boundary; that is a corpus version
change, not a silent reshuffle.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.degrade import (
    DegradationConfig,
    DegradedNote,
    Transform,
    degrade,
)
from cdi.extract import ClinicalRecord, Language
from cdi.ingest import GroundTruthDocument, flatten_record
from cdi.render import RenderedField, RenderedNote, render_document

DOCUMENT_TYPE = "Discharge Summary"
DEFAULT_LANGUAGES: tuple[Language, ...] = (Language.ES, Language.EN)

logger = logging.getLogger("cdi.eval.splits")


class SplitName(StrEnum):
    """The four corpus splits of the evaluation design."""

    DEV = "dev"
    CALIBRATION = "calibration"
    GOLDEN = "golden"
    POOL = "pool"


SPLIT_ORDER: tuple[SplitName, ...] = (
    SplitName.DEV,
    SplitName.CALIBRATION,
    SplitName.GOLDEN,
    SplitName.POOL,
)

# Only the three reported splits have a fixed size; the pool takes the rest.
DEFAULT_SPLIT_SIZES: Mapping[SplitName, int] = MappingProxyType(
    {
        SplitName.DEV: 200,
        SplitName.CALIBRATION: 300,
        SplitName.GOLDEN: 60,
    }
)


class SplitError(RuntimeError):
    """A corpus cannot be partitioned or built under the split contract."""


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of a UTF-8 string.

    Args:
        text: Note text to hash.

    Returns:
        Lower-case hex digest.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_digest(payload: Any) -> str:
    """Return the SHA-256 of a payload's canonical JSON.

    Canonical JSON (sorted keys, UTF-8, no ASCII escapes) makes the digest
    independent of file formatting, so the manifest can bind artifact contents
    byte-for-byte at the value level.

    Args:
        payload: JSON-serialisable object.

    Returns:
        Lower-case hex digest.
    """
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def field_log_digest(payloads: Sequence[Mapping[str, Any]]) -> str:
    """Return the SHA-256 of one variant's label log.

    The manifest records this digest so a label log cannot be edited without
    the harness noticing.

    Args:
        payloads: Field-label dictionaries in document order.

    Returns:
        Lower-case hex digest.
    """
    return canonical_digest(payloads)


def document_id_for(patient_id: str, language: Language) -> str:
    """Return the corpus document id for one language variant.

    The patient id stays in the name so the manifest proves the split boundary
    is a patient, not a document.
    """
    return f"syn-{language.value}-{patient_id}"


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    """A patient partition and the seed that produced it."""

    seed: int
    patients: Mapping[SplitName, tuple[str, ...]]

    def split_for(self, patient_id: str) -> SplitName:
        """Return the split that owns a patient.

        Raises:
            KeyError: If the patient is not in the assignment.
        """
        for split in SPLIT_ORDER:
            if patient_id in self.patients[split]:
                return split
        raise KeyError(f"{patient_id!r} is not in the split assignment")

    def all_patients(self) -> tuple[str, ...]:
        """Return every assigned patient, in split order."""
        return tuple(
            patient for split in SPLIT_ORDER for patient in self.patients[split]
        )


def _normalise_sizes(
    sizes: Mapping[SplitName, int] | None,
) -> Mapping[SplitName, int]:
    """Validate the requested sizes and freeze them."""
    requested = dict(DEFAULT_SPLIT_SIZES if sizes is None else sizes)
    allowed = {SplitName.DEV, SplitName.CALIBRATION, SplitName.GOLDEN}
    unknown = set(requested) - allowed
    if unknown:
        names = ", ".join(sorted(split.value for split in unknown))
        raise SplitError(f"pool takes the remainder; remove explicit sizes: {names}")

    missing = allowed - set(requested)
    if missing:
        names = ", ".join(sorted(split.value for split in missing))
        raise SplitError(f"missing split size(s): {names}")

    for split, count in requested.items():
        if count < 0:
            raise SplitError(f"{split.value} size must not be negative")
    return MappingProxyType(requested)


def assign_splits(
    patient_ids: Iterable[str],
    *,
    seed: int,
    sizes: Mapping[SplitName, int] | None = None,
) -> SplitAssignment:
    """Partition patient ids into the four splits.

    Patients are ordered by ``SHA-256(split-seed:patient-id)`` and allocated in
    that order. Hashing instead of ``random.shuffle`` keeps the result stable
    across processes and independent of the input order.

    Args:
        patient_ids: All patient identifiers in the corpus.
        seed: Split seed. The corpus seed is a sensible default at the call
            site, but keeping it separate lets a corpus be re-split without
            re-generating it.
        sizes: Patient counts for dev, calibration and golden. Defaults to the
            evaluation design's 200/300/60.

    Returns:
        The partition, including the pool remainder.

    Raises:
        SplitError: On duplicate or empty ids, negative sizes, or too few
            patients to fill the fixed splits.
    """
    requested = _normalise_sizes(sizes)
    values = list(patient_ids)
    if any(not value for value in values):
        raise SplitError("patient ids must not be empty")

    counts = Counter(values)
    duplicates = sorted(value for value, count in counts.items() if count > 1)
    if duplicates:
        preview = ", ".join(duplicates[:5])
        raise SplitError(f"duplicate patient id(s): {preview}")

    required = sum(requested.values())
    if len(values) < required:
        raise SplitError(
            f"{len(values)} patients cannot fill dev/calibration/golden; "
            f"{required} are required"
        )

    ordered = sorted(
        values,
        key=lambda value: (
            hashlib.sha256(f"split:{seed}:{value}".encode()).hexdigest(),
            value,
        ),
    )
    partitions: dict[SplitName, tuple[str, ...]] = {}
    cursor = 0
    for split in (SplitName.DEV, SplitName.CALIBRATION, SplitName.GOLDEN):
        count = requested[split]
        partitions[split] = tuple(ordered[cursor : cursor + count])
        cursor += count
    partitions[SplitName.POOL] = tuple(ordered[cursor:])
    return SplitAssignment(seed=seed, patients=MappingProxyType(partitions))


class SplitDocument(BaseModel):
    """One document in a split manifest.

    The clean and degraded texts and their per-variant label logs are written
    beside the manifest; the four digests prove the split names the same bytes
    and the same labels. ``transforms`` is the degradation manifest's transform
    log, embedded so reading the manifest alone answers what noise a document
    carries.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    patient_id: str = Field(min_length=1)
    language: Language
    document_type: str = Field(default=DOCUMENT_TYPE, min_length=1)
    render_seed: int
    clean_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    degraded_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ground_truth_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the embedded ground truth.",
    )
    clean_fields_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the clean label log.",
    )
    degraded_fields_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the degraded label log.",
    )
    artifact: str = Field(min_length=1, description="Path relative to the split dir.")
    transforms: list[Transform] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_artifact(self) -> SplitDocument:
        """Keep the artifact path a plain relative file name."""
        path = Path(self.artifact)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("artifact must stay inside the split directory")
        return self


class SplitManifest(BaseModel):
    """One split's provenance, membership and per-document transform log."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: SplitName
    document_type: str = Field(default=DOCUMENT_TYPE, min_length=1)
    generator: str = Field(min_length=1)
    generator_version: str = Field(min_length=1)
    seed: int = Field(description="Corpus/generator seed.")
    split_seed: int = Field(description="Seed that ordered the patient ids.")
    render_seed: int = Field(description="Seed passed to the clean renderer.")
    degradation_seed: int = Field(description="Seed of the degradation config.")
    corpus_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Digest of the source FHIR corpus, when the caller has one.",
    )
    languages: tuple[Language, ...] = Field(min_length=1)
    degradation: DegradationConfig
    patient_ids: list[str] = Field(default_factory=list)
    documents: list[SplitDocument] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_membership(self) -> SplitManifest:
        """Reject duplicate ids and documents that leave their split."""
        if len(set(self.patient_ids)) != len(self.patient_ids):
            raise ValueError("duplicate patient id in the split manifest")
        if len({document.document_id for document in self.documents}) != len(
            self.documents
        ):
            raise ValueError("duplicate document id in the split manifest")

        patients = set(self.patient_ids)
        if self.patient_ids != sorted(self.patient_ids):
            raise ValueError("patient ids must be sorted")
        for document in self.documents:
            if document.patient_id not in patients:
                raise ValueError(
                    f"document {document.document_id} belongs to an unlisted patient"
                )
            if document.document_type != self.document_type:
                raise ValueError("document type does not match its manifest")
        if self.degradation.seed != self.degradation_seed:
            raise ValueError("degradation seed does not match its config")
        return self

    @property
    def patient_count(self) -> int:
        """Return the number of patients in the split."""
        return len(self.patient_ids)

    @property
    def document_count(self) -> int:
        """Return the number of document variants in the split."""
        return len(self.documents)


@dataclass(frozen=True, slots=True)
class BuiltDocument:
    """A clean note, its degraded twin and the ground truth they share."""

    patient_id: str
    clean: RenderedNote
    degraded: DegradedNote
    ground_truth: GroundTruthDocument

    @property
    def document_id(self) -> str:
        """Return the document id shared by both variants."""
        return self.clean.document_id

    @property
    def language(self) -> Language:
        """Return the variant's language."""
        return self.clean.language

    @property
    def artifact_path(self) -> str:
        """Return the document artifact path relative to its split directory."""
        return f"documents/{self.document_id}.json"


@dataclass(frozen=True, slots=True)
class SplitCorpus:
    """The four manifests plus the built documents that back them."""

    assignment: SplitAssignment
    manifests: Mapping[SplitName, SplitManifest]
    documents: Mapping[SplitName, tuple[BuiltDocument, ...]]

    def write(self, out_dir: Path, *, force: bool = False) -> None:
        """Write one directory per split: manifest plus per-document JSON.

        Args:
            out_dir: Destination root, e.g. ``data/splits``.
            force: Overwrite an existing split tree. Without it, an existing
                manifest is an error rather than a silent replacement.

        Raises:
            SplitError: If a split manifest already exists and ``force`` is off.
        """
        if not force:
            existing = [
                out_dir / split.value / "manifest.json"
                for split in SPLIT_ORDER
                if (out_dir / split.value / "manifest.json").exists()
            ]
            if existing:
                raise SplitError(
                    f"{existing[0]} already exists; pass force to replace it"
                )

        for split in SPLIT_ORDER:
            split_dir = out_dir / split.value
            manifest_path = split_dir / "manifest.json"
            documents_dir = split_dir / "documents"
            documents_dir.mkdir(parents=True, exist_ok=True)

            for built in self.documents[split]:
                _write_json(
                    documents_dir / f"{built.document_id}.json",
                    _document_payload(built),
                )
            _write_json(
                manifest_path,
                self.manifests[split].model_dump(mode="json"),
            )


def build_document(
    record: ClinicalRecord,
    patient_id: str,
    language: Language,
    *,
    render_seed: int,
    degradation: DegradationConfig,
) -> BuiltDocument:
    """Render and degrade one language variant of one patient record.

    The document id is derived from the patient id and language, never from
    the split label, so the same record gets the same noise wherever it lands.

    Args:
        record: Validated four-resource discharge episode.
        patient_id: Corpus patient identifier.
        language: Template language.
        render_seed: Seed for the clean renderer's scaffolding.
        degradation: Shared degradation config.

    Returns:
        The clean note, the degraded note and their ground truth.
    """
    document_id = document_id_for(patient_id, language)
    ground_truth = flatten_record(record, document_id)
    clean = render_document(ground_truth, language, seed=render_seed)
    degraded = degrade(clean, degradation)
    return BuiltDocument(
        patient_id=patient_id,
        clean=clean,
        degraded=degraded,
        ground_truth=ground_truth,
    )


def build_split_corpus(
    records: Mapping[str, ClinicalRecord],
    *,
    seed: int,
    generator: str,
    generator_version: str,
    split_seed: int | None = None,
    render_seed: int | None = None,
    languages: Sequence[Language] = DEFAULT_LANGUAGES,
    sizes: Mapping[SplitName, int] | None = None,
    degradation: DegradationConfig | None = None,
    corpus_sha256: str | None = None,
) -> SplitCorpus:
    """Assign patients and build every clean/degraded document.

    Args:
        records: Validated discharge episodes keyed by patient id.
        seed: Corpus/generator seed, recorded in every manifest.
        generator: Generator name, e.g. ``tietai-synthea``.
        generator_version: Pinned generator release.
        split_seed: Seed for the patient ordering. Defaults to ``seed``.
        render_seed: Seed for template variation. Defaults to ``seed``.
        languages: Languages to render for every patient.
        sizes: Patient counts for dev/calibration/golden.
        degradation: Shared degradation config. Defaults to ``seed`` with the
            engine's standard rates.
        corpus_sha256: Source corpus digest, when known.

    Returns:
        The assignment, one manifest per split and the built documents.

    Raises:
        SplitError: On duplicate languages, an empty language list or a split
            contract violation.
    """
    if not languages:
        raise SplitError("at least one language is required")
    if len(set(languages)) != len(languages):
        raise SplitError("languages must not repeat")

    chosen_split_seed = seed if split_seed is None else split_seed
    chosen_render_seed = seed if render_seed is None else render_seed
    chosen_degradation = degradation or DegradationConfig(seed=seed)

    assignment = assign_splits(records.keys(), seed=chosen_split_seed, sizes=sizes)
    manifests: dict[SplitName, SplitManifest] = {}
    documents: dict[SplitName, tuple[BuiltDocument, ...]] = {}

    for split in SPLIT_ORDER:
        built: list[BuiltDocument] = []
        for patient_id in assignment.patients[split]:
            record = records[patient_id]
            for language in languages:
                built.append(
                    build_document(
                        record,
                        patient_id,
                        language,
                        render_seed=chosen_render_seed,
                        degradation=chosen_degradation,
                    )
                )
        documents[split] = tuple(built)

        patient_ids = sorted(assignment.patients[split])
        index = [_index_document(item) for item in built]
        manifests[split] = SplitManifest(
            split=split,
            generator=generator,
            generator_version=generator_version,
            seed=seed,
            split_seed=chosen_split_seed,
            render_seed=chosen_render_seed,
            degradation_seed=chosen_degradation.seed,
            corpus_sha256=corpus_sha256,
            languages=tuple(languages),
            degradation=chosen_degradation,
            patient_ids=patient_ids,
            documents=index,
        )

    verify_splits(manifests)
    return SplitCorpus(
        assignment=assignment,
        manifests=MappingProxyType(manifests),
        documents=MappingProxyType(documents),
    )


def verify_splits(manifests: Mapping[SplitName, SplitManifest]) -> None:
    """Assert the cross-split invariants the evaluation design requires.

    Args:
        manifests: One manifest per split.

    Raises:
        SplitError: If a split is missing, a patient is in two splits, or the
            degradation configuration or provenance differs across splits.
    """
    missing = set(SPLIT_ORDER) - set(manifests)
    if missing:
        names = ", ".join(sorted(split.value for split in missing))
        raise SplitError(f"missing split manifest(s): {names}")

    seen: dict[str, SplitName] = {}
    first = manifests[SplitName.DEV]
    for split in SPLIT_ORDER:
        manifest = manifests[split]
        if manifest.split is not split:
            raise SplitError(f"manifest {split.value} names itself {manifest.split}")

        for patient_id in manifest.patient_ids:
            if patient_id in seen:
                raise SplitError(
                    f"patient {patient_id} is in both {seen[patient_id]} and {split}"
                )
            seen[patient_id] = split

        if manifest.seed != first.seed:
            raise SplitError("splits do not share the corpus seed")
        if manifest.split_seed != first.split_seed:
            raise SplitError("splits do not share the split seed")
        if manifest.render_seed != first.render_seed:
            raise SplitError("splits do not share the render seed")
        if manifest.degradation != first.degradation:
            raise SplitError("splits do not share one degradation config")
        if manifest.degradation_seed != first.degradation_seed:
            raise SplitError("splits do not share the degradation seed")
        if (manifest.generator, manifest.generator_version) != (
            first.generator,
            first.generator_version,
        ):
            raise SplitError("splits do not share generator provenance")
        if manifest.corpus_sha256 != first.corpus_sha256:
            raise SplitError("splits do not share the corpus digest")


def read_corpus_manifest(corpus_dir: Path) -> dict[str, Any]:
    """Read and minimally validate ``data/synthetic/manifest.json``.

    Args:
        corpus_dir: Directory written by ``scripts/generate_data.py``.

    Returns:
        The parsed manifest.

    Raises:
        SplitError: If the manifest is missing or lacks the provenance keys.
    """
    path = corpus_dir / "manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SplitError(f"corpus manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SplitError(f"{path} is not valid JSON: {exc}") from exc

    for key in ("generator", "version", "parameters", "corpus_sha256"):
        if key not in payload:
            raise SplitError(f"{path} has no {key!r}")
    if "seed" not in payload["parameters"]:
        raise SplitError(f"{path} has no corpus seed")
    return payload


def _field_logs(
    built: BuiltDocument,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the clean and degraded label logs of one document."""
    clean = [_clean_field_payload(field) for field in built.clean.fields]
    degraded = [field.model_dump(mode="json") for field in built.degraded.fields]
    return clean, degraded


def _index_document(built: BuiltDocument) -> SplitDocument:
    """Turn a built document into its manifest index row."""
    if built.clean.seed is None:
        raise SplitError("a split document must record its render seed")
    artifact = built.artifact_path
    clean_log, degraded_log = _field_logs(built)
    return SplitDocument(
        document_id=built.document_id,
        patient_id=built.patient_id,
        language=built.language,
        render_seed=built.clean.seed,
        clean_sha256=sha256_text(built.clean.text),
        degraded_sha256=sha256_text(built.degraded.text),
        ground_truth_sha256=canonical_digest(
            built.ground_truth.model_dump(mode="json")
        ),
        clean_fields_sha256=field_log_digest(clean_log),
        degraded_fields_sha256=field_log_digest(degraded_log),
        artifact=artifact,
        transforms=built.degraded.manifest.transforms,
    )


def _clean_field_payload(field: RenderedField) -> dict[str, Any]:
    """Return one clean-note field in the degraded field log's shape.

    Scoring needs one label per field *per variant*. Clean fields are always
    present and carry no degradation flag; writing them in the same shape as
    degraded fields keeps the harness from special-casing the clean log.
    """
    return {
        "resource_type": field.resource_type.value,
        "field_path": field.field_path,
        "occurrence_index": field.occurrence_index,
        "presence": "present",
        "span": field.span.model_dump(mode="json"),
        "uncertain": False,
        "conflict_present": False,
        "unreadable": False,
    }


def _document_payload(built: BuiltDocument) -> dict[str, Any]:
    """Return the JSON payload written for one clean/degraded document pair."""
    clean_log, degraded_log = _field_logs(built)
    return {
        "document_id": built.document_id,
        "patient_id": built.patient_id,
        "language": built.language.value,
        "document_type": DOCUMENT_TYPE,
        "clean_text": built.clean.text,
        "degraded_text": built.degraded.text,
        "clean_fields": clean_log,
        "degraded_fields": degraded_log,
        "ground_truth": built.ground_truth.model_dump(mode="json"),
        "degradation": built.degraded.manifest.model_dump(mode="json"),
    }


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic JSON: sorted keys, two-space indent, final newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


__all__ = [
    "DEFAULT_LANGUAGES",
    "DEFAULT_SPLIT_SIZES",
    "DOCUMENT_TYPE",
    "SPLIT_ORDER",
    "BuiltDocument",
    "SplitAssignment",
    "SplitCorpus",
    "SplitDocument",
    "SplitError",
    "SplitManifest",
    "SplitName",
    "assign_splits",
    "build_document",
    "canonical_digest",
    "build_split_corpus",
    "document_id_for",
    "field_log_digest",
    "read_corpus_manifest",
    "sha256_text",
    "verify_splits",
]
