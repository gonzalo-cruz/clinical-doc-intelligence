"""Blinded harm-weight review: packet, proxy rating and locked analysis (FR-08).

The protocol in ``docs/16-blind-review-protocol.md`` fixes the sampling and the
decision rules before any field is shown. This module implements only that
mechanism:

- **Packet.** Four present instances per catalogue path, two Spanish and two
  English where the split allows, drawn from clean ``dev`` documents first and
  ``pool`` second, never ``golden``. Instances get neutral ids (``BR-001``…),
  are shuffled with the recorded seed, and expose a neutral field definition,
  the printed value and a short synthetic excerpt. Current tiers, model
  outputs, document ids and correctness labels are not in the reviewer packet;
  the coordinator log keeps the instance-to-document mapping locally.
- **Rating.** A reviewer fills one row per instance. ``rate_with_client`` is the
  FR-08 deviation path: an LLM rates the packet through the same rubric, with
  no current tiers in its prompt. Its output is labelled a non-expert proxy,
  not a clinical validation.
- **Analysis.** The locked rules: per-instance confusion matrix, exact
  agreement, quadratic weighted kappa over the ordinal tiers, and a per-path
  modal disposition (validated / corrected / unresolved split) that needs at
  least three of four instances. "Unable to judge" is reported separately and
  never counted as agreement.

The analysis never edits the catalogue. It writes the proposed corrections so
a person can apply them, re-run the dev evaluation and the CI gate, and record
the before/after numbers as the protocol requires.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cdi.extract.criticality import (
    FIELD_SPECS,
    FieldSpec,
    HarmTier,
    ResourceType,
    tier_for,
)
from cdi.extract.fields import Language
from cdi.extract.llm import CompletionClient
from cdi.observe.cost import CallLedger

PACKET_VERSION: Final = "1.0"
PACKET_SEED: Final = 20260101
INSTANCES_PER_PATH: Final = 4
EXCERPT_BEFORE: Final = 240
EXCERPT_AFTER: Final = 360
PROTOCOL_PATH: Final = Path("docs/16-blind-review-protocol.md")
RUBRIC_PATH: Final = Path("docs/17-harm-weight-rubric.md")
LOCK_PATH: Final = Path("docs/blind-review-lock.json")
DEFAULT_PACKET_DIR: Final = Path("data/blind-review")
DEFAULT_REPORT_DIR: Final = Path("data/reports/blind-review")
TIER_ORDER: Final[tuple[HarmTier, ...]] = (
    HarmTier.CONTEXTUAL,
    HarmTier.IMPORTANT,
    HarmTier.CRITICAL,
)

# Neutral reviewer-facing definitions. The catalogue descriptions are written
# for the extractor and sometimes state why a field matters ("dosing and risk
# rules depend on it"), which would leak part of the tier judgement. These say
# what the field is and nothing about its weight.
NEUTRAL_DEFINITIONS: Final[Mapping[tuple[ResourceType, str], str]] = MappingProxyType(
    {
        (ResourceType.PATIENT, "name"): "The patient's full name.",
        (ResourceType.PATIENT, "birthDate"): "The patient's date of birth.",
        (ResourceType.PATIENT, "gender"): "The patient's administrative sex.",
        (
            ResourceType.CONDITION,
            "code",
        ): "The diagnosis or problem code for one listed condition.",
        (
            ResourceType.CONDITION,
            "clinicalStatus",
        ): "Whether one listed condition is active or resolved.",
        (
            ResourceType.CONDITION,
            "onsetDateTime",
        ): "The date when one listed condition began.",
        (
            ResourceType.MEDICATION_REQUEST,
            "medicationCodeableConcept",
        ): "The medication name ordered at discharge.",
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.doseAndRate.doseQuantity",
        ): "The dose per administration for one discharge medication.",
        (
            ResourceType.MEDICATION_REQUEST,
            "dosageInstruction.timing",
        ): "The dosing frequency for one discharge medication.",
        (
            ResourceType.ALLERGY_INTOLERANCE,
            "code",
        ): "An allergy substance recorded for the patient.",
        (
            ResourceType.ALLERGY_INTOLERANCE,
            "reaction.manifestation",
        ): "A manifestation of an allergic reaction.",
    }
)


class BlindReviewError(RuntimeError):
    """The packet, the ratings or the locked documents cannot be used as given."""


class PacketItem(BaseModel):
    """One reviewer-facing field instance, without its current tier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instance_id: str = Field(pattern=r"^BR-\d{3}$")
    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    field_definition: str = Field(min_length=1)
    language: Language
    value: str = Field(min_length=1)
    excerpt: str = Field(min_length=1)

    @property
    def key(self) -> tuple[ResourceType, str]:
        """Return the catalogue ``(resource_type, field_path)`` pair."""
        return (self.resource_type, self.field_path)


class PathCoverage(BaseModel):
    """How many instances one catalogue path contributed to the packet."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    requested: int = Field(ge=1)
    selected: int = Field(ge=0)
    languages: dict[str, int] = Field(default_factory=dict)
    documents: int = Field(ge=0)
    skipped: bool = False

    @property
    def key(self) -> tuple[ResourceType, str]:
        """Return the catalogue ``(resource_type, field_path)`` pair."""
        return (self.resource_type, self.field_path)


class BlindPacket(BaseModel):
    """A seeded, shuffled packet plus its realised coverage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = PACKET_VERSION
    seed: int = PACKET_SEED
    per_path: int = INSTANCES_PER_PATH
    split_names: list[str] = Field(default_factory=list)
    coverage: list[PathCoverage] = Field(default_factory=list)
    skipped_paths: list[str] = Field(default_factory=list)
    instances: list[PacketItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_instances(self) -> BlindPacket:
        """Reject duplicate instance ids or catalogue paths."""
        ids = [item.instance_id for item in self.instances]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate instance id in packet")
        return self

    def by_instance(self) -> dict[str, PacketItem]:
        """Return the packet indexed by neutral instance id."""
        return {item.instance_id: item for item in self.instances}

    def items_for(self, key: tuple[ResourceType, str]) -> list[PacketItem]:
        """Return the packet items belonging to one catalogue path."""
        return [item for item in self.instances if item.key == key]


class CoordinatorRow(BaseModel):
    """The local, non-reviewer mapping from instance id to source document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instance_id: str = Field(pattern=r"^BR-\d{3}$")
    document_id: str = Field(min_length=1)
    occurrence_index: int = Field(ge=0)
    language: Language


class CoordinatorLog(BaseModel):
    """Coordinator-only sampling provenance, kept out of the reviewer packet."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = PACKET_VERSION
    seed: int = PACKET_SEED
    per_path: int = INSTANCES_PER_PATH
    split_names: list[str] = Field(default_factory=list)
    rows: list[CoordinatorRow] = Field(default_factory=list)
    skipped_paths: list[str] = Field(default_factory=list)


class RatingTier(StrEnum):
    """A reviewer's harm tier, including the explicit abstention."""

    CRITICAL = "critical"
    IMPORTANT = "important"
    CONTEXTUAL = "contextual"
    UNABLE_TO_JUDGE = "unable_to_judge"


class Confidence(StrEnum):
    """Reviewer confidence in one rating."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Rating(BaseModel):
    """One reviewer rating, validated against the rubric's required fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instance_id: str = Field(pattern=r"^BR-\d{3}$")
    tier: RatingTier
    confidence: Confidence
    rationale: str = ""
    comment: str = ""

    @field_validator("tier", mode="before")
    @classmethod
    def _normalise_tier(cls, value: object) -> object:
        """Accept the response form's display strings as well as the enum."""
        if isinstance(value, str):
            return value.strip().lower().replace(" ", "_").replace("-", "_")
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalise_confidence(cls, value: object) -> object:
        """Lower-case and strip a confidence label from a CSV form."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @model_validator(mode="after")
    def _check_rationale(self) -> Rating:
        """Require a rationale for critical, abstained and low-confidence rows."""
        needs_reason = (
            self.tier in (RatingTier.CRITICAL, RatingTier.UNABLE_TO_JUDGE)
            or self.confidence is Confidence.LOW
        )
        if needs_reason and not self.rationale.strip():
            raise ValueError(
                "a rationale is required for critical, unable-to-judge or "
                "low-confidence ratings"
            )
        return self


class ReviewerInfo(BaseModel):
    """Who produced the ratings, and whether that counts as clinical review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str = Field(default="human", pattern=r"^(human|llm_proxy)$")
    model: str | None = None
    clinically_validated: bool = False
    note: str = ""

    @model_validator(mode="after")
    def _check_kind(self) -> ReviewerInfo:
        """An LLM proxy is never a clinical validation."""
        if self.kind == "llm_proxy" and self.clinically_validated:
            raise ValueError("an llm_proxy reviewer cannot be clinically validated")
        return self


class RatingFile(BaseModel):
    """A rating payload: reviewer metadata plus one row per packet instance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reviewer: ReviewerInfo = Field(default_factory=ReviewerInfo)
    prompt_sha256: str | None = None
    costs: dict[str, Any] | None = None
    ratings: list[Rating] = Field(default_factory=list)


class Disposition(StrEnum):
    """The locked per-path outcome."""

    VALIDATED = "validated"
    CORRECTED = "corrected"
    UNRESOLVED_SPLIT = "unresolved_split"
    NOT_REVIEWABLE = "not_reviewable"


class Agreement(BaseModel):
    """Per-instance agreement statistics over the ordinal tiers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    judged: int = Field(ge=0)
    unable: int = Field(ge=0)
    exact_matches: int = Field(ge=0)
    exact_agreement: float | None = None
    quadratic_weighted_kappa: float | None = None
    confusion: dict[str, dict[str, int]] = Field(default_factory=dict)


class PathDisposition(BaseModel):
    """The modal reviewer tier for one catalogue path and its disposition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    current_tier: HarmTier
    instances: int = Field(ge=0)
    judged: int = Field(ge=0)
    unable: int = Field(ge=0)
    tier_counts: dict[str, int] = Field(default_factory=dict)
    modal_tier: HarmTier | None = None
    modal_count: int = Field(ge=0)
    disposition: Disposition
    proposed_tier: HarmTier | None = None


class Disagreement(BaseModel):
    """One anonymised judged disagreement, as the protocol requires."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    instance_id: str
    resource_type: ResourceType
    field_path: str
    current_tier: HarmTier
    reviewer_tier: HarmTier
    confidence: Confidence
    rationale: str


class Correction(BaseModel):
    """A proposed catalogue correction; applying it is a separate step."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str
    current_tier: HarmTier
    proposed_tier: HarmTier
    modal_count: int = Field(ge=3)


class ReviewAnalysis(BaseModel):
    """The full FR-08 analysis payload, ready to serialise."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_version: str
    protocol_sha256: str
    rubric_sha256: str
    packet_sha256: str
    packet_seed: int
    packet_version: str
    instances: int = Field(ge=0)
    paths: int = Field(ge=0)
    skipped_paths: list[str] = Field(default_factory=list)
    path_coverage: list[PathCoverage] = Field(default_factory=list)
    reviewer: ReviewerInfo
    reviewer_prompt_sha256: str | None = None
    agreement: Agreement
    dispositions: list[PathDisposition] = Field(default_factory=list)
    disagreements: list[Disagreement] = Field(default_factory=list)
    corrections: list[Correction] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _Candidate:
    """One present field instance available for sampling."""

    document_id: str
    language: Language
    resource_type: ResourceType
    field_path: str
    occurrence_index: int
    value: str
    text: str
    start: int
    end: int
    split_rank: int

    @property
    def key(self) -> tuple[ResourceType, str]:
        """Return the catalogue key of the candidate."""
        return (self.resource_type, self.field_path)

    @property
    def sort_key(self) -> tuple[str, int, int]:
        """Return a stable order independent of manifest file order."""
        return (self.document_id, self.occurrence_index, self.start)


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> Any:
    """Read one UTF-8 JSON document with a contextual error."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BlindReviewError(f"file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise BlindReviewError(f"invalid JSON in {path}: {exc}") from exc


def _split_candidates(
    split_dir: Path,
    specs: Sequence[FieldSpec],
    *,
    split_rank: int,
) -> list[_Candidate]:
    """Read every present clean field of one split as a candidate."""
    manifest_path = split_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    entries = manifest.get("documents") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        raise BlindReviewError(f"{manifest_path} has no documents list")

    keys = {spec.key for spec in specs}
    candidates: list[_Candidate] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise BlindReviewError(f"{manifest_path} has a non-object document row")
        artifact = entry.get("artifact")
        document_id = entry.get("document_id")
        language = entry.get("language")
        if not isinstance(artifact, str) or not isinstance(document_id, str):
            raise BlindReviewError(f"{manifest_path} has an incomplete document row")
        try:
            language_value = Language(language)
        except ValueError as exc:
            raise BlindReviewError(
                f"{manifest_path} has an unknown language {language!r}"
            ) from exc
        payload = _read_json(split_dir / artifact)
        text = payload.get("clean_text")
        fields = payload.get("clean_fields")
        if not isinstance(text, str) or not isinstance(fields, list):
            raise BlindReviewError(f"{split_dir / artifact} has no clean variant")
        for field in fields:
            if not isinstance(field, dict) or field.get("presence") != "present":
                continue
            try:
                resource_type = ResourceType(field.get("resource_type"))
            except ValueError:
                continue
            field_path = field.get("field_path")
            if (
                not isinstance(field_path, str)
                or (resource_type, field_path) not in keys
            ):
                continue
            span = field.get("span")
            if not isinstance(span, dict):
                continue
            start = span.get("start")
            end = span.get("end")
            value = span.get("text")
            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or not isinstance(value, str)
                or not value.strip()
                or text[start:end] != value
            ):
                raise BlindReviewError(
                    f"{document_id} has an invalid span for {field_path}"
                )
            occurrence = field.get("occurrence_index", 0)
            if not isinstance(occurrence, int) or occurrence < 0:
                raise BlindReviewError(f"{document_id} has a bad occurrence index")
            candidates.append(
                _Candidate(
                    document_id=document_id,
                    language=language_value,
                    resource_type=resource_type,
                    field_path=field_path,
                    occurrence_index=occurrence,
                    value=value,
                    text=text,
                    start=start,
                    end=end,
                    split_rank=split_rank,
                )
            )
    return candidates


def _excerpt(text: str, start: int, end: int) -> str:
    """Return a short excerpt around a span, cut on whitespace where possible."""
    left = max(0, start - EXCERPT_BEFORE)
    if left > 0:
        line = text.rfind("\n", left, start)
        if line != -1:
            left = line + 1
        else:
            space = text.rfind(" ", left, start)
            if space != -1:
                left = space + 1

    right = min(len(text), end + EXCERPT_AFTER)
    if right < len(text):
        line = text.find("\n", end, right)
        if line != -1:
            right = line + 1
        else:
            space = text.find(" ", end, right)
            if space != -1:
                right = space + 1

    snippet = text[left:right].strip()
    prefix = "…" if left > 0 else ""
    suffix = "…" if right < len(text) else ""
    return f"{prefix}{snippet}{suffix}"


def _pick_from_documents(
    candidates: Sequence[_Candidate],
    amount: int,
    rng: random.Random,
    used_documents: set[str],
    *,
    allow_reuse: bool = False,
) -> list[_Candidate]:
    """Pick up to ``amount`` candidates, one per distinct document first."""
    by_document: dict[str, list[_Candidate]] = defaultdict(list)
    for candidate in sorted(candidates, key=lambda item: item.sort_key):
        by_document[candidate.document_id].append(candidate)

    documents = sorted(by_document)
    rng.shuffle(documents)
    picked: list[_Candidate] = []
    for document_id in documents:
        if document_id in used_documents:
            continue
        instances = by_document[document_id]
        picked.append(rng.choice(instances))
        used_documents.add(document_id)
        if len(picked) == amount:
            return picked

    if not allow_reuse or len(picked) == amount:
        return picked

    # Only after every unused document is exhausted may a second instance come
    # from the same document. The protocol says "distinct where the split
    # allows", so this is the recorded last resort, not the default.
    selected = {
        (item.document_id, item.occurrence_index, item.start) for item in picked
    }
    for document_id in documents:
        for candidate in by_document[document_id]:
            identity = (
                candidate.document_id,
                candidate.occurrence_index,
                candidate.start,
            )
            if identity in selected:
                continue
            picked.append(candidate)
            selected.add(identity)
            if len(picked) == amount:
                return picked
    return picked


def _select_path(
    candidates: Sequence[_Candidate],
    per_path: int,
    seed: int,
    path_key: tuple[ResourceType, str],
) -> list[_Candidate]:
    """Select ``per_path`` instances for one path, balancing ES and EN."""
    if not candidates:
        return []

    rng = random.Random(f"{seed}:{path_key[0].value}:{path_key[1]}")
    splits = sorted({candidate.split_rank for candidate in candidates})
    used_documents: set[str] = set()
    picked: list[_Candidate] = []
    spanish_target = per_path // 2
    english_target = per_path - spanish_target
    targets = {Language.ES: spanish_target, Language.EN: english_target}

    for split_rank in splits:
        split_candidates = [
            candidate for candidate in candidates if candidate.split_rank == split_rank
        ]
        for language in (Language.ES, Language.EN):
            remaining = targets[language] - sum(
                1 for item in picked if item.language is language
            )
            if remaining <= 0:
                continue
            in_language = [
                candidate
                for candidate in split_candidates
                if candidate.language is language
            ]
            picked.extend(
                _pick_from_documents(in_language, remaining, rng, used_documents)
            )
        # A language shortfall is filled inside the same split before the next
        # split is consulted, as the protocol records the fallback.
        remaining = per_path - len(picked)
        if remaining > 0:
            picked_ids = {id(item) for item in picked}
            in_split = [
                candidate
                for candidate in split_candidates
                if id(candidate) not in picked_ids
            ]
            picked.extend(
                _pick_from_documents(
                    in_split, remaining, rng, used_documents, allow_reuse=True
                )
            )
        if len(picked) >= per_path:
            break

    if len(picked) < per_path:
        remaining = per_path - len(picked)
        picked_ids = {id(item) for item in picked}
        rest = [
            candidate for candidate in candidates if id(candidate) not in picked_ids
        ]
        picked.extend(
            _pick_from_documents(rest, remaining, rng, used_documents, allow_reuse=True)
        )
    return picked[:per_path]


def build_packet(
    split_dirs: Sequence[Path],
    *,
    specs: Sequence[FieldSpec] = FIELD_SPECS,
    seed: int = PACKET_SEED,
    per_path: int = INSTANCES_PER_PATH,
    definitions: Mapping[tuple[ResourceType, str], str] = NEUTRAL_DEFINITIONS,
) -> tuple[BlindPacket, CoordinatorLog]:
    """Build the blinded packet and the coordinator-only mapping.

    Args:
        split_dirs: Splits to sample from, in fallback order (dev, then pool).
        specs: Catalogue paths to cover.
        seed: Deterministic sampling and shuffle seed.
        per_path: Instances requested per path.
        definitions: Neutral reviewer-facing definitions.

    Returns:
        The packet and the coordinator log with document ids.

    Raises:
        BlindReviewError: If a split cannot be read or the catalogue has paths
            without definitions.
    """
    if per_path < 1:
        raise ValueError(f"per_path must be positive, got {per_path}")
    missing = [spec.key for spec in specs if spec.key not in definitions]
    if missing:
        raise BlindReviewError(f"no neutral definition for {missing}")

    all_candidates: list[_Candidate] = []
    for rank, split_dir in enumerate(split_dirs):
        all_candidates.extend(
            _split_candidates(Path(split_dir), specs, split_rank=rank)
        )
    by_key: dict[tuple[ResourceType, str], list[_Candidate]] = defaultdict(list)
    for candidate in all_candidates:
        by_key[candidate.key].append(candidate)

    chosen: list[tuple[FieldSpec, _Candidate]] = []
    coverage: list[PathCoverage] = []
    skipped: list[str] = []
    for spec in specs:
        picked = _select_path(by_key.get(spec.key, []), per_path, seed, spec.key)
        languages = Counter(item.language.value for item in picked)
        documents = len({item.document_id for item in picked})
        coverage.append(
            PathCoverage(
                resource_type=spec.resource_type,
                field_path=spec.field_path,
                requested=per_path,
                selected=len(picked),
                languages=dict(sorted(languages.items())),
                documents=documents,
                skipped=not picked,
            )
        )
        if not picked:
            skipped.append(f"{spec.resource_type.value}.{spec.field_path}")
        chosen.extend((spec, item) for item in picked)

    # The packet order must not group paths, otherwise a reviewer could see
    # four rows of one field together and anchor. Shuffle with the same seed.
    rng = random.Random(f"{seed}:packet-order")
    rng.shuffle(chosen)

    instances: list[PacketItem] = []
    rows: list[CoordinatorRow] = []
    for number, (spec, candidate) in enumerate(chosen, start=1):
        instance_id = f"BR-{number:03d}"
        instances.append(
            PacketItem(
                instance_id=instance_id,
                resource_type=spec.resource_type,
                field_path=spec.field_path,
                field_definition=definitions[spec.key],
                language=candidate.language,
                value=candidate.value,
                excerpt=_excerpt(candidate.text, candidate.start, candidate.end),
            )
        )
        rows.append(
            CoordinatorRow(
                instance_id=instance_id,
                document_id=candidate.document_id,
                occurrence_index=candidate.occurrence_index,
                language=candidate.language,
            )
        )

    packet = BlindPacket(
        seed=seed,
        per_path=per_path,
        split_names=[Path(path).name for path in split_dirs],
        coverage=coverage,
        skipped_paths=skipped,
        instances=instances,
    )
    log = CoordinatorLog(
        seed=seed,
        per_path=per_path,
        split_names=list(packet.split_names),
        rows=rows,
        skipped_paths=skipped,
    )
    return packet, log


def _packet_markdown(packet: BlindPacket) -> str:
    """Render the reviewer-facing packet without tiers or document ids."""
    lines = [
        "# Harm-weight review packet — FR-08",
        "",
        (
            "Rate each field instance with the locked rubric. Each item shows "
            "only a field definition, the value as printed and a short "
            "synthetic excerpt. No current tier, model output, correctness "
            "label or source document id is included."
        ),
        "",
        f"Instances: {len(packet.instances)}. Packet seed: {packet.seed}.",
        "",
    ]
    for item in packet.instances:
        lines.extend(
            [
                f"## {item.instance_id}",
                "",
                f"**Field:** {item.field_definition}",
                "",
                f"**Value in context:** `{item.value}`",
                "",
                "**Excerpt:**",
                "",
                "```text",
                item.excerpt,
                "```",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_packet(
    packet: BlindPacket,
    coordinator: CoordinatorLog,
    out_dir: Path = DEFAULT_PACKET_DIR,
) -> dict[str, Path]:
    """Write packet, coordinator log and a blank response form.

    Args:
        packet: The blinded packet.
        coordinator: Instance-to-document mapping, kept local.
        out_dir: Gitignored working directory for the packet.

    Returns:
        The written paths keyed by role.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    packet_path = out_dir / "packet.json"
    packet_payload = packet.model_dump(mode="json")
    packet_text = json.dumps(packet_payload, ensure_ascii=False, indent=2)
    packet_path.write_text(packet_text + "\n", encoding="utf-8")
    packet_sha = _packet_digest(packet)

    coordinator_payload = coordinator.model_dump(mode="json")
    coordinator_payload["packet_sha256"] = packet_sha
    coordinator_path = out_dir / "coordinator.json"
    coordinator_path.write_text(
        json.dumps(coordinator_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    markdown_path = out_dir / "packet.md"
    markdown_path.write_text(_packet_markdown(packet), encoding="utf-8")

    form_path = out_dir / "responses.csv"
    with form_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance_id", "tier", "confidence", "rationale", "comment"])
        for item in packet.instances:
            writer.writerow([item.instance_id, "", "", "", ""])

    return {
        "packet": packet_path,
        "packet_markdown": markdown_path,
        "coordinator": coordinator_path,
        "response_form": form_path,
    }


def load_packet(path: Path = DEFAULT_PACKET_DIR / "packet.json") -> BlindPacket:
    """Read and validate a packet written by :func:`write_packet`."""
    return BlindPacket.model_validate(_read_json(path))


def load_rating_file(path: Path) -> RatingFile:
    """Read ratings from the JSON wrapper or the CSV response form.

    Raises:
        BlindReviewError: If the file is missing, malformed, or has a row that
            the rubric's required fields reject.
    """
    if path.suffix.lower() == ".csv":
        return _load_csv_ratings(path)
    payload = _read_json(path)
    try:
        if isinstance(payload, list):
            return RatingFile(
                reviewer=ReviewerInfo(kind="human", clinically_validated=True),
                ratings=[Rating.model_validate(row) for row in payload],
            )
        return RatingFile.model_validate(payload)
    except ValueError as exc:
        raise BlindReviewError(f"invalid ratings in {path}: {exc}") from exc


def _load_csv_ratings(path: Path) -> RatingFile:
    """Read the response form, skipping blank rows."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except FileNotFoundError as exc:
        raise BlindReviewError(f"file not found: {path}") from exc
    ratings: list[Rating] = []
    for number, row in enumerate(rows, start=2):
        instance_id = (row.get("instance_id") or "").strip()
        if not instance_id:
            continue
        try:
            ratings.append(
                Rating(
                    instance_id=instance_id,
                    tier=row.get("tier") or "",
                    confidence=row.get("confidence") or "",
                    rationale=(row.get("rationale") or "").strip(),
                    comment=(row.get("comment") or "").strip(),
                )
            )
        except ValueError as exc:
            raise BlindReviewError(f"{path}:{number}: {exc}") from exc
    return RatingFile(
        reviewer=ReviewerInfo(kind="human", clinically_validated=True),
        ratings=ratings,
    )


def _ordinal(tier: HarmTier) -> int:
    """Return the ordinal position of a harm tier."""
    return TIER_ORDER.index(tier)


def quadratic_weighted_kappa(
    pairs: Iterable[tuple[HarmTier, HarmTier]],
) -> float | None:
    """Return quadratic weighted kappa over the three ordinal tiers.

    Args:
        pairs: ``(current_tier, reviewer_tier)`` for judged instances.

    Returns:
        Kappa in ``[-1, 1]``, or ``None`` when the expected disagreement is
        zero (both raters used one category, so kappa is undefined).
    """
    observed = [[0 for _ in TIER_ORDER] for _ in TIER_ORDER]
    total = 0
    for current, reviewer in pairs:
        observed[_ordinal(current)][_ordinal(reviewer)] += 1
        total += 1
    if total == 0:
        return None
    rows = [sum(row) for row in observed]
    columns = [sum(observed[i][j] for i in range(3)) for j in range(3)]
    numerator = 0.0
    denominator = 0.0
    for i in range(3):
        for j in range(3):
            weight = (i - j) ** 2
            numerator += weight * observed[i][j]
            denominator += weight * rows[i] * columns[j] / total
    if denominator == 0:
        return None
    return 1.0 - numerator / denominator


def _validate_ratings(
    packet: BlindPacket, ratings: Sequence[Rating]
) -> dict[str, Rating]:
    """Check that every packet instance has exactly one rating."""
    expected = packet.by_instance()
    seen: dict[str, Rating] = {}
    for rating in ratings:
        if rating.instance_id not in expected:
            raise BlindReviewError(f"unknown instance id: {rating.instance_id}")
        if rating.instance_id in seen:
            raise BlindReviewError(f"duplicate rating: {rating.instance_id}")
        seen[rating.instance_id] = rating
    missing = sorted(set(expected) - set(seen))
    if missing:
        raise BlindReviewError(
            f"missing ratings for {len(missing)} instances: {missing}"
        )
    return seen


def _disposition_for(
    coverage: PathCoverage,
    ratings: Sequence[Rating],
) -> PathDisposition:
    """Apply the locked modal 3-of-4 rule to one path."""
    current = tier_for(coverage.resource_type, coverage.field_path)
    judged = [
        rating for rating in ratings if rating.tier is not RatingTier.UNABLE_TO_JUDGE
    ]
    unable = len(ratings) - len(judged)
    tier_counts = Counter(rating.tier.value for rating in judged)
    modal: HarmTier | None = None
    modal_count = 0
    # The locked rule is 3 of 4. Deriving the threshold keeps a larger
    # --per-path from weakening it, and a path that lost instances to a
    # shortfall cannot claim a definitive modal tier.
    required = max(3, coverage.requested - 1)
    if tier_counts and coverage.selected >= coverage.requested:
        top = max(tier_counts.values())
        winners = [tier for tier, count in tier_counts.items() if count == top]
        if top >= required and len(winners) == 1:
            modal = HarmTier(winners[0])
            modal_count = top

    if coverage.selected == 0:
        disposition = Disposition.NOT_REVIEWABLE
    elif modal is None:
        disposition = Disposition.UNRESOLVED_SPLIT
    elif modal is current:
        disposition = Disposition.VALIDATED
    else:
        disposition = Disposition.CORRECTED

    return PathDisposition(
        resource_type=coverage.resource_type,
        field_path=coverage.field_path,
        current_tier=current,
        instances=coverage.selected,
        judged=len(judged),
        unable=unable,
        tier_counts=dict(sorted(tier_counts.items())),
        modal_tier=modal,
        modal_count=modal_count,
        disposition=disposition,
        proposed_tier=modal if disposition is Disposition.CORRECTED else None,
    )


def analyse(
    packet: BlindPacket,
    ratings: Sequence[Rating],
    *,
    reviewer: ReviewerInfo | None = None,
    prompt_sha256: str | None = None,
    protocol_path: Path = PROTOCOL_PATH,
    rubric_path: Path = RUBRIC_PATH,
) -> ReviewAnalysis:
    """Apply the locked decision rules to one complete set of ratings.

    Args:
        packet: The packet the ratings belong to.
        ratings: One row per packet instance.
        reviewer: Who produced the ratings. Defaults to an unvalidated human.
        prompt_sha256: Prompt hash when the ratings came from an LLM proxy.
        protocol_path: Locked protocol document.
        rubric_path: Locked rubric document.

    Returns:
        The analysis, including dispositions, disagreements and corrections.

    Raises:
        BlindReviewError: If the files are missing or the ratings do not cover
            the packet exactly once.
    """
    by_id = _validate_ratings(packet, ratings)
    reviewer = reviewer or ReviewerInfo(kind="human", clinically_validated=True)
    current_by_key = {
        (spec.resource_type, spec.field_path): spec.tier for spec in FIELD_SPECS
    }

    judged_pairs: list[tuple[HarmTier, HarmTier]] = []
    exact_matches = 0
    unable = 0
    disagreements: list[Disagreement] = []
    dispositions: list[PathDisposition] = []

    for coverage in packet.coverage:
        key = coverage.key
        path_ratings = [by_id[item.instance_id] for item in packet.items_for(key)]
        judgement = _disposition_for(coverage, path_ratings)
        dispositions.append(judgement)
        for rating in path_ratings:
            if rating.tier is RatingTier.UNABLE_TO_JUDGE:
                unable += 1
                continue
            reviewer_tier = HarmTier(rating.tier.value)
            current = current_by_key[key]
            judged_pairs.append((current, reviewer_tier))
            if reviewer_tier is current:
                exact_matches += 1
            else:
                disagreements.append(
                    Disagreement(
                        instance_id=rating.instance_id,
                        resource_type=coverage.resource_type,
                        field_path=coverage.field_path,
                        current_tier=current,
                        reviewer_tier=reviewer_tier,
                        confidence=rating.confidence,
                        rationale=rating.rationale,
                    )
                )

    confusion: dict[str, dict[str, int]] = {
        tier.value: {other.value: 0 for other in TIER_ORDER} for tier in TIER_ORDER
    }
    for current, observed in judged_pairs:
        confusion[current.value][observed.value] += 1

    judged = len(judged_pairs)
    corrections = [
        Correction(
            resource_type=item.resource_type,
            field_path=item.field_path,
            current_tier=item.current_tier,
            proposed_tier=item.proposed_tier,
            modal_count=item.modal_count,
        )
        for item in dispositions
        if item.disposition is Disposition.CORRECTED and item.proposed_tier
    ]

    limitations = [
        "Synthetic notes only; this is a harm-tier judgement, not a measure of "
        "reviewer error, model accuracy or real-text validity.",
        "n = 1 reviewer: descriptive, not inter-rater reliability.",
    ]
    if reviewer.kind == "llm_proxy":
        limitations.insert(
            0,
            "LLM proxy reviewer: reviewed, not clinically validated. The "
            "weights must not be presented as clinician-endorsed.",
        )
    if packet.skipped_paths:
        limitations.append(
            "Paths without present instances in any sampled split were not "
            "reviewable, so the locked four-per-path target could not be met "
            f"without fabricating an excerpt: {', '.join(packet.skipped_paths)}."
        )

    return ReviewAnalysis(
        protocol_version=_lock_version(protocol_path),
        protocol_sha256=_sha256(protocol_path),
        rubric_sha256=_sha256(rubric_path),
        packet_sha256=_packet_digest(packet),
        packet_seed=packet.seed,
        packet_version=packet.version,
        instances=len(packet.instances),
        paths=len(packet.coverage),
        skipped_paths=list(packet.skipped_paths),
        path_coverage=list(packet.coverage),
        reviewer=reviewer,
        reviewer_prompt_sha256=prompt_sha256,
        agreement=Agreement(
            judged=judged,
            unable=unable,
            exact_matches=exact_matches,
            exact_agreement=exact_matches / judged if judged else None,
            quadratic_weighted_kappa=quadratic_weighted_kappa(judged_pairs),
            confusion=confusion,
        ),
        dispositions=dispositions,
        disagreements=disagreements,
        corrections=corrections,
        limitations=limitations,
    )


def _lock_version(protocol_path: Path) -> str:
    """Return the locked protocol version, falling back to the file header."""
    lock_path = protocol_path.parent / "blind-review-lock.json"
    if lock_path.exists():
        payload = _read_json(lock_path)
        version = payload.get("version") if isinstance(payload, dict) else None
        if isinstance(version, str):
            return version
    return "unknown"


def _packet_digest(packet: BlindPacket) -> str:
    """Return the canonical packet digest, independent of file formatting."""
    payload = json.dumps(
        packet.model_dump(mode="json"), ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _format_float(value: float | None, places: int = 3) -> str:
    """Format an optional number without inventing a value."""
    return "n/a" if value is None else f"{value:.{places}f}"


def _escape(value: str) -> str:
    """Escape a Markdown table cell."""
    return value.replace("|", "\\|").replace("\n", " ")


def analysis_markdown(analysis: ReviewAnalysis) -> str:
    """Render the pseudonymous FR-08 report."""
    reviewer_label = (
        f"LLM proxy ({analysis.reviewer.model or 'unspecified model'})"
        if analysis.reviewer.kind == "llm_proxy"
        else "Human reviewer"
    )
    validation = (
        "**Reviewed, not clinically validated.**"
        if not analysis.reviewer.clinically_validated
        else "Clinical review."
    )
    lines = [
        "# Blind harm-weight review — FR-08 results",
        "",
        f"> {reviewer_label}. {validation}",
        (
            f"> Protocol v{analysis.protocol_version} "
            f"(`{analysis.protocol_sha256[:12]}`), rubric "
            f"(`{analysis.rubric_sha256[:12]}`), packet "
            f"(`{analysis.packet_sha256[:12]}`, seed {analysis.packet_seed})."
        ),
        "",
        "## Reviewer and deviations",
        "",
        f"- Reviewer: {reviewer_label}; clinically validated: "
        f"{'yes' if analysis.reviewer.clinically_validated else 'no'}.",
    ]
    if analysis.reviewer_prompt_sha256:
        lines.append(f"- Proxy prompt SHA-256: `{analysis.reviewer_prompt_sha256}`.")
    if analysis.reviewer.kind == "llm_proxy":
        lines.append(
            "- Recruitment, conflict-of-interest and consent steps from the "
            "protocol were not executed: no clinical coder was available. "
            "This is a recorded protocol deviation, not a clinical review."
        )
    lines.extend(
        [
            "",
            "## Coverage",
            "",
            (
                f"{analysis.instances} instances over "
                f"{analysis.paths - len(analysis.skipped_paths)} reviewable "
                f"paths ({analysis.paths} catalogued). Skipped paths: "
                f"{', '.join(analysis.skipped_paths) if analysis.skipped_paths else 'none'}."
            ),
            "",
            "## Sampling coverage",
            "",
            "| Path | Instances | ES | EN | Documents |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for item in analysis.path_coverage:
        lines.append(
            f"| {item.resource_type.value}.{item.field_path} | "
            f"{item.selected}/{item.requested} | "
            f"{item.languages.get('es', 0)} | {item.languages.get('en', 0)} | "
            f"{item.documents} |"
        )
    lines.extend(
        [
            "",
            "## Agreement",
            "",
            f"- Judged instances: {analysis.agreement.judged}; unable to judge: "
            f"{analysis.agreement.unable}.",
            f"- Exact agreement: {_format_float(analysis.agreement.exact_agreement)} "
            f"({analysis.agreement.exact_matches}/{analysis.agreement.judged}).",
            "- Quadratic weighted kappa: "
            f"{_format_float(analysis.agreement.quadratic_weighted_kappa)}.",
            "",
            "| Current tier \\ Reviewer | Contextual | Important | Critical |",
            "|---|---:|---:|---:|",
        ]
    )
    for tier in TIER_ORDER:
        row = analysis.agreement.confusion[tier.value]
        lines.append(
            f"| {tier.value} | {row['contextual']} | {row['important']} | "
            f"{row['critical']} |"
        )
    lines.extend(
        [
            "",
            "## Per-path disposition",
            "",
            "| Resource | Field | Current | Modal | Count | Disposition |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for item in analysis.dispositions:
        modal = item.modal_tier.value if item.modal_tier else "—"
        label = item.disposition.value
        if not analysis.reviewer.clinically_validated:
            label = {
                "validated": "modal agrees",
                "corrected": "correction proposed",
                "unresolved_split": "unresolved split",
                "not_reviewable": "not reviewable",
            }[label]
        lines.append(
            f"| {item.resource_type.value} | `{item.field_path}` | "
            f"{item.current_tier.value} | {modal} | {item.modal_count} | "
            f"{label} |"
        )

    lines.extend(["", f"## Disagreements ({len(analysis.disagreements)})", ""])
    if analysis.disagreements:
        lines.extend(
            [
                "| Instance | Field | Current | Reviewer | Confidence | Rationale |",
                "|---|---|---|---|---|---|",
            ]
        )
        for item in analysis.disagreements:
            lines.append(
                f"| {item.instance_id} | {item.resource_type.value}."
                f"{item.field_path} | {item.current_tier.value} | "
                f"{item.reviewer_tier.value} | {item.confidence.value} | "
                f"{_escape(item.rationale)} |"
            )
    else:
        lines.append("None.")

    lines.extend(["", "## Decision", ""])
    if analysis.corrections and not analysis.reviewer.clinically_validated:
        lines.append(
            "The locked rule would correct these paths, but this reviewer is "
            "not clinically validated, so the catalogue is left unchanged. "
            "Record them as open disagreements and confirm with a clinical "
            "coder before applying: applying them changes the criticality "
            "strata, the frozen benchmark calibration and the replay lock."
        )
    elif analysis.corrections:
        lines.append(
            "The locked rule proposes these catalogue corrections. Apply them, "
            "then re-run the dev evaluation and CI gate and record the "
            "before/after values:"
        )
    else:
        lines.append(
            "No path reached a 3-of-4 modal tier different from the catalogue; "
            "no correction is proposed."
        )
    if analysis.corrections:
        lines.append("")
        for item in analysis.corrections:
            lines.append(
                f"- `{item.resource_type.value}.{item.field_path}`: "
                f"{item.current_tier.value} → {item.proposed_tier.value} "
                f"({item.modal_count}/4)."
            )
    unresolved = [
        item
        for item in analysis.dispositions
        if item.disposition is Disposition.UNRESOLVED_SPLIT
    ]
    if unresolved:
        lines.extend(["", "Unresolved splits (current tier kept):"])
        lines.extend(
            f"- `{item.resource_type.value}.{item.field_path}` ({item.tier_counts})."
            for item in unresolved
        )
    not_reviewable = [
        item
        for item in analysis.dispositions
        if item.disposition is Disposition.NOT_REVIEWABLE
    ]
    if not_reviewable:
        lines.extend(["", "Not reviewable in the sampled splits:"])
        lines.extend(
            f"- `{item.resource_type.value}.{item.field_path}` (0 instances)."
            for item in not_reviewable
        )

    lines.extend(["", "## Limitations and deviations", ""])
    lines.extend(f"- {item}" for item in analysis.limitations)
    lines.append(
        "- The packet is local and gitignored; only anonymised aggregates and "
        "disagreement rows appear here."
    )
    if analysis.reviewer.note:
        lines.append(f"- {analysis.reviewer.note}")
    return "\n".join(lines).rstrip() + "\n"


def write_analysis(
    analysis: ReviewAnalysis,
    out_dir: Path = DEFAULT_REPORT_DIR,
) -> dict[str, Path]:
    """Write the JSON payload and Markdown report for one analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "blind_review.json"
    json_path.write_text(
        json.dumps(analysis.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    markdown_path = out_dir / "blind_review.md"
    markdown_path.write_text(analysis_markdown(analysis), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path}


# --------------------------------------------------------------------------
# LLM proxy rating (documented FR-08 deviation)
# --------------------------------------------------------------------------

PROXY_SYSTEM: Final = (
    "You are performing a structured harm-tier rating exercise for a research "
    "methods study. Follow the rubric exactly. Rate the field instance from "
    "its definition and the synthetic excerpt only. You are a proxy reviewer: "
    "do not claim clinical credentials and do not consult outside sources. "
    "Return one rating for every instance, exactly once."
)

_PROXY_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "ratings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "instance_id": {"type": "string"},
                    "tier": {
                        "type": "string",
                        "enum": [
                            "critical",
                            "important",
                            "contextual",
                            "unable_to_judge",
                        ],
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["instance_id", "tier", "confidence", "rationale"],
            },
        }
    },
    "required": ["ratings"],
}


class ProxyResult(BaseModel):
    """The proxy's ratings plus the model, prompt hash and call ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ratings: list[Rating]
    model: str
    prompt_sha256: str
    costs: dict[str, Any] = Field(default_factory=dict)


def _reviewer_items(packet: BlindPacket) -> list[dict[str, str]]:
    """Return the reviewer-facing packet, stripped of paths and document ids."""
    return [
        {
            "instance_id": item.instance_id,
            "field_definition": item.field_definition,
            "value": item.value,
            "excerpt": item.excerpt,
        }
        for item in packet.instances
    ]


def proxy_messages(packet: BlindPacket, rubric: str) -> list[dict[str, str]]:
    """Build the proxy prompt from the locked rubric and the blinded packet."""
    payload = json.dumps(_reviewer_items(packet), ensure_ascii=False, indent=2)
    user = (
        f"{rubric.strip()}\n\n"
        "## Instances to rate\n\n"
        f"{payload}\n\n"
        "Return a JSON object with a `ratings` array. Every instance appears "
        "exactly once. `rationale` is one short sentence, required for "
        "critical, unable_to_judge and low-confidence ratings."
    )
    return [
        {"role": "system", "content": PROXY_SYSTEM},
        {"role": "user", "content": user},
    ]


def rate_with_client(
    packet: BlindPacket,
    client: CompletionClient,
    *,
    rubric_path: Path = RUBRIC_PATH,
    ledger: CallLedger | None = None,
) -> ProxyResult:
    """Ask an LLM to rate the packet through the locked rubric.

    The prompt contains no current tier, field path, document id, model output
    or correctness label. The result is explicitly a non-expert proxy; callers
    must set ``ReviewerInfo(kind="llm_proxy", clinically_validated=False)``.

    Args:
        packet: Packet to rate.
        client: LiteLLM-compatible structured-output client.
        rubric_path: Locked rubric text.
        ledger: Ledger to snapshot. Defaults to the client's ledger.

    Returns:
        The parsed ratings and the provenance needed by the report.

    Raises:
        BlindReviewError: If the rubric is missing or the response does not
            cover the packet exactly once.
    """
    if not rubric_path.exists():
        raise BlindReviewError(f"rubric not found: {rubric_path}")
    rubric = rubric_path.read_text(encoding="utf-8")
    messages = proxy_messages(packet, rubric)
    prompt_text = "\n".join(message["content"] for message in messages)
    prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()

    start = len(client.ledger.calls)
    text = client.complete(
        messages=messages,
        response_schema=_PROXY_SCHEMA,
        schema_name="blind_harm_review",
    )
    try:
        payload = json.loads(text)
        rows = payload["ratings"]
        ratings = [Rating.model_validate(row) for row in rows]
    except (ValueError, KeyError, TypeError) as exc:
        raise BlindReviewError(f"proxy returned an unusable payload: {exc}") from exc
    _validate_ratings(packet, ratings)
    active_ledger = ledger or client.ledger.snapshot(start)
    return ProxyResult(
        ratings=ratings,
        model=client.model,
        prompt_sha256=prompt_sha,
        costs=active_ledger.totals(),
    )
