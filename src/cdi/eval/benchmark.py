"""Frozen benchmark releases: build, verify and re-score the baseline table (F3-13).

A release is a directory that someone else can run with no API keys, no
calibration split and no provider cache:

``release.json``
    The manifest: benchmark version, metric configuration, provenance and the
    SHA-256 of every file in the release.
``split/<name>/``
    A deterministic slice of a split, with its clean/degraded texts, label logs
    and manifest intact.
``runs/b1/``, ``runs/b2/``
    The same sliced documents' B1 and B2 predictions.
``calibration.json``
    The fitted :class:`~cdi.conformal.MondrianCalibration`, so B3's thresholds
    need not be refitted from the 600-document calibration split.
``table.json``, ``table.md``
    The baseline table the release publishes. The evaluator rebuilds it and
    refuses to report if the bytes differ.

The slice is selected by patient id order, never by outcome, and the manifest
records the rule. Verification is strict: a changed, missing or extra file stops
the run instead of quietly scoring a different benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cdi import __version__
from cdi.conformal import MondrianCalibration, fit_calibration, load_run
from cdi.eval.baseline_table import (
    ALPHA,
    CONFIDENCE,
    RESAMPLES,
    SEED,
    build_table,
    render_markdown,
)
from cdi.eval.predictions import (
    PredictionError,
    PredictionRun,
    Variant,
    document_path,
    list_variant_documents,
    load_prediction_run,
)
from cdi.eval.splits import SplitManifest

RELEASE_MANIFEST = "release.json"
CALIBRATION_NAME = "calibration.json"
TABLE_JSON = "table.json"
TABLE_MD = "table.md"
DEFAULT_RELEASE_DIR = Path("evals/benchmark/v1.0")
DEFAULT_SPLIT_DIR = Path("data/splits/dev")
DEFAULT_CALIBRATION_SPLIT_DIR = Path("data/splits/calibration")
DEFAULT_B1_RUN = Path("data/runs/b1-dev-deepseek-flash-v1")
DEFAULT_B2_RUN = Path("data/runs/llm-dev-deepseek-flash-v1-replay")
DEFAULT_CALIBRATION_RUN = Path("data/runs/llm-calibration-deepseek-flash-v1")
DEFAULT_DATASET_CARD = Path("evals/benchmark/DATASET_CARD.md")
DEFAULT_LICENSE_FILE = Path("evals/benchmark/LICENSE")
DEFAULT_CITATION_FILE = Path("CITATION.cff")
_DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")

_SELECTION_RULE = "first N patient ids in the split manifest's sorted order"


class BenchmarkError(RuntimeError):
    """A release is missing, inconsistent or not the one it claims to be."""


class ReleaseEntry(BaseModel):
    """One file bound by the release manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1, description="POSIX path inside the release.")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_path(self) -> ReleaseEntry:
        """Keep every entry inside the release directory."""
        path = Path(self.path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("release paths must stay inside the release")
        return self


class ReleaseManifest(BaseModel):
    """Identity, provenance and integrity list of one benchmark release."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(ge=1)
    benchmark: str = Field(min_length=1)
    created: str = Field(min_length=1)
    description: str = Field(min_length=1)
    split: str = Field(min_length=1)
    patients: int = Field(ge=1)
    documents: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    confidence: float = Field(gt=0.0, lt=1.0)
    resamples: int = Field(ge=1)
    seed: int
    license: str | None = Field(default=None, min_length=1)
    doi: str | None = Field(default=None, min_length=1)
    dataset_card: str | None = Field(default=None, min_length=1)
    citation: str | None = Field(default=None, min_length=1)
    source: dict[str, str] = Field(default_factory=dict)
    files: tuple[ReleaseEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_files(self) -> ReleaseManifest:
        """Require unique paths and the artifacts the evaluator reads."""
        paths = [entry.path for entry in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("release file paths must not repeat")
        for required in (CALIBRATION_NAME, TABLE_JSON, TABLE_MD):
            if required not in paths:
                raise ValueError(f"release manifest does not list {required}")
        if self.doi is not None and not _DOI_PATTERN.fullmatch(self.doi):
            raise ValueError(f"doi is not a DOI identifier: {self.doi!r}")
        for name, relative in (
            ("dataset_card", self.dataset_card),
            ("citation", self.citation),
        ):
            if relative is not None and relative not in paths:
                raise ValueError(f"{name} is not listed in release files: {relative}")
        return self


@dataclass(frozen=True, slots=True)
class Release:
    """A verified release, with the paths the evaluator needs."""

    root: Path
    manifest: ReleaseManifest

    @property
    def split_dir(self) -> Path:
        """Return the sliced split directory."""
        return self.root / "split" / self.manifest.split

    @property
    def b1_run(self) -> Path:
        """Return the B1 prediction run."""
        return self.root / "runs" / "b1"

    @property
    def b2_run(self) -> Path:
        """Return the B2 prediction run."""
        return self.root / "runs" / "b2"

    @property
    def calibration_path(self) -> Path:
        """Return the fitted calibration artifact."""
        return self.root / CALIBRATION_NAME

    @property
    def table_path(self) -> Path:
        """Return the published table JSON."""
        return self.root / TABLE_JSON

    @property
    def table_md_path(self) -> Path:
        """Return the published table Markdown."""
        return self.root / TABLE_MD

    def calibration(self) -> MondrianCalibration:
        """Load and validate the release's calibration artifact."""
        try:
            return MondrianCalibration.model_validate_json(
                self.calibration_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError) as exc:
            raise BenchmarkError(
                f"{self.calibration_path} is not a Mondrian calibration: {exc}"
            ) from exc


@dataclass(frozen=True, slots=True)
class Evaluation:
    """A rebuilt table, its Markdown and the manifest that vouches for it."""

    table: dict[str, Any]
    markdown: str
    manifest: ReleaseManifest


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _entries(root: Path, skip: Iterable[str] = ()) -> list[ReleaseEntry]:
    """Return every file under ``root`` as a sorted manifest entry."""
    excluded = set(skip)
    entries: list[ReleaseEntry] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        entries.append(
            ReleaseEntry(
                path=relative,
                sha256=sha256_file(path),
                bytes=path.stat().st_size,
            )
        )
    return entries


def verify_release(root: Path) -> ReleaseManifest:
    """Read ``release.json`` and prove every file matches its digest.

    Args:
        root: Release directory.

    Returns:
        The validated manifest.

    Raises:
        BenchmarkError: If the manifest is missing, unreadable, invalid, lists a
            file that is absent or changed, or omits a file that is present.
    """
    path = root / RELEASE_MANIFEST
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BenchmarkError(f"release manifest not found: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"{path} is not valid JSON: {exc}") from exc
    try:
        manifest = ReleaseManifest.model_validate(payload)
    except ValidationError as exc:
        raise BenchmarkError(f"{path} is not a valid release: {exc}") from exc

    listed = {entry.path: entry for entry in manifest.files}
    for entry in manifest.files:
        target = root / entry.path
        if not target.is_file():
            raise BenchmarkError(f"release file is missing: {entry.path}")
        if target.stat().st_size != entry.bytes:
            raise BenchmarkError(
                f"release file changed size: {entry.path}"
                f" ({entry.bytes} -> {target.stat().st_size} bytes)"
            )
        observed = sha256_file(target)
        if observed != entry.sha256:
            raise BenchmarkError(
                f"release file does not match its digest: {entry.path}"
                f" (expected {entry.sha256}, got {observed})"
            )

    present = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    unlisted = sorted(present - set(listed) - {RELEASE_MANIFEST})
    if unlisted:
        raise BenchmarkError(
            "release has files its manifest does not list: " + ", ".join(unlisted[:5])
        )
    return manifest


def load_release(root: Path = DEFAULT_RELEASE_DIR) -> Release:
    """Verify a release and return its paths.

    Args:
        root: Release directory.

    Returns:
        The verified release.

    Raises:
        BenchmarkError: If verification fails or the split manifest disagrees
            with the release manifest.
    """
    manifest = verify_release(root)
    release = Release(root=root, manifest=manifest)
    try:
        split = SplitManifest.model_validate_json(
            (release.split_dir / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise BenchmarkError(f"{release.split_dir} is not a split: {exc}") from exc
    if split.split.value != manifest.split:
        raise BenchmarkError(
            f"split manifest says {split.split.value!r}, release says "
            f"{manifest.split!r}"
        )
    if split.document_count != manifest.documents:
        raise BenchmarkError(
            f"split holds {split.document_count} documents, release promises "
            f"{manifest.documents}"
        )
    if manifest.confidence != CONFIDENCE:
        raise BenchmarkError(
            f"release promises {manifest.confidence:.0%} intervals, the scorer "
            f"uses {CONFIDENCE:.0%}"
        )
    for name, run_dir in (("b1", release.b1_run), ("b2", release.b2_run)):
        try:
            run = load_prediction_run(run_dir)
        except PredictionError as exc:
            raise BenchmarkError(f"{name} run is not readable: {exc}") from exc
        if run.split.value != manifest.split:
            raise BenchmarkError(
                f"{name} run targets {run.split.value!r}, release says "
                f"{manifest.split!r}"
            )
        if set(run.variants) != {Variant.CLEAN, Variant.DEGRADED}:
            raise BenchmarkError(
                f"{name} run must carry both variants, not {list(run.variants)}"
            )
        for variant in run.variants:
            if not list_variant_documents(run_dir, variant):
                raise BenchmarkError(f"{name} run holds no {variant.value} predictions")
    return release


def _first_difference(expected: Any, observed: Any, path: str = "$") -> str | None:
    """Return the first structural difference between two JSON values."""
    if type(expected) is not type(observed):
        return (
            f"{path}: expected {type(expected).__name__}, got {type(observed).__name__}"
        )
    if isinstance(expected, dict):
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        if missing:
            return f"{path}: missing keys {missing}"
        if extra:
            return f"{path}: unexpected keys {extra}"
        for key in expected:
            difference = _first_difference(
                expected[key], observed[key], f"{path}.{key}"
            )
            if difference is not None:
                return difference
        return None
    if isinstance(expected, list):
        if len(expected) != len(observed):
            return f"{path}: expected {len(expected)} items, got {len(observed)}"
        for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
            difference = _first_difference(left, right, f"{path}[{index}]")
            if difference is not None:
                return difference
        return None
    if expected != observed:
        return f"{path}: expected {expected!r}, got {observed!r}"
    return None


def evaluate_release(root: Path = DEFAULT_RELEASE_DIR) -> Evaluation:
    """Re-score a verified release and compare it with the published artifacts.

    Args:
        root: Release directory.

    Returns:
        The rebuilt table, its Markdown and the verified manifest.

    Raises:
        BenchmarkError: If verification fails, or the rebuilt table or Markdown
            differs from the committed artifacts.
    """
    release = load_release(root)
    manifest = release.manifest
    try:
        table = build_table(
            release.split_dir,
            release.b1_run,
            release.b2_run,
            calibration_artifact=release.calibration(),
            alpha=manifest.alpha,
            resamples=manifest.resamples,
            seed=manifest.seed,
        )
    except ValueError as exc:
        raise BenchmarkError(f"the release cannot be scored: {exc}") from exc
    published = json.loads(release.table_path.read_text(encoding="utf-8"))
    difference = _first_difference(published, table)
    if difference is not None:
        raise BenchmarkError(
            "the rebuilt table does not match the published one: "
            f"{difference}. The scorer or an input changed; publish a new "
            "release instead of editing this one."
        )
    markdown = render_markdown(table)
    committed_markdown = release.table_md_path.read_text(encoding="utf-8")
    if markdown != committed_markdown:
        raise BenchmarkError(
            "the rebuilt Markdown does not match the published table.md; the "
            "renderer changed. Publish a new release instead of editing this one."
        )
    return Evaluation(table=table, markdown=markdown, manifest=manifest)


def _slice_split(source: Path, dest: Path, patients: int) -> SplitManifest:
    """Write the first ``patients`` patients of a split into ``dest``."""
    try:
        manifest = SplitManifest.model_validate_json(
            (source / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise BenchmarkError(f"{source} is not a split: {exc}") from exc
    if patients < 1 or patients > manifest.patient_count:
        raise BenchmarkError(
            f"cannot take {patients} patients from a split of {manifest.patient_count}"
        )

    selected = manifest.patient_ids[:patients]
    keep = set(selected)
    documents = [
        document for document in manifest.documents if document.patient_id in keep
    ]
    payload = manifest.model_dump(mode="json")
    payload["patient_ids"] = selected
    payload["documents"] = [document.model_dump(mode="json") for document in documents]
    sliced = SplitManifest.model_validate(payload)

    dest.mkdir(parents=True, exist_ok=False)
    for document in documents:
        target = dest / document.artifact
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / document.artifact, target)
    (dest / "manifest.json").write_text(
        json.dumps(sliced.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return sliced


def _slice_run(
    source: Path,
    dest: Path,
    document_ids: Sequence[str],
    *,
    run_id: str,
    release: str,
    patients: int,
) -> PredictionRun:
    """Write one prediction run's files for ``document_ids`` into ``dest``.

    The sliced run gets its own id so a table row can never be mistaken for the
    full-split run it was cut from; the source id stays in ``release.json``.
    """
    run = load_prediction_run(source)
    payload = run.model_dump(mode="json")
    payload["run_id"] = run_id
    metadata = dict(payload.get("metadata", {}))
    metadata["benchmark_release"] = release
    metadata["slice_patients"] = str(patients)
    payload["metadata"] = metadata
    sliced = PredictionRun.model_validate(payload)

    dest.mkdir(parents=True, exist_ok=False)
    copied = 0
    for variant in run.variants:
        (dest / variant.value).mkdir(parents=True, exist_ok=True)
        for document_id in document_ids:
            candidate = document_path(source, variant, document_id)
            if candidate.is_file():
                shutil.copyfile(candidate, document_path(dest, variant, document_id))
                copied += 1
    if not copied:
        raise BenchmarkError(f"{source} holds none of the split's documents")
    (dest / "manifest.json").write_text(
        json.dumps(sliced.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return sliced


def build_release(
    dest: Path,
    *,
    split_dir: Path = DEFAULT_SPLIT_DIR,
    b1_run: Path = DEFAULT_B1_RUN,
    b2_run: Path = DEFAULT_B2_RUN,
    calibration_split_dir: Path = DEFAULT_CALIBRATION_SPLIT_DIR,
    calibration_run: Path = DEFAULT_CALIBRATION_RUN,
    patients: int,
    alpha: float = ALPHA,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    benchmark: str = "0.1",
    description: str = "Baseline table release slice.",
    created: str | None = None,
    license_name: str | None = None,
    doi: str | None = None,
    metadata_files: Mapping[str, Path] | None = None,
    dataset_card: str | None = None,
    citation: str | None = None,
    force: bool = False,
) -> ReleaseManifest:
    """Assemble a benchmark release from local artifacts.

    The slice is chosen by sorted patient id, so it cannot depend on a metric.
    The calibration artifact is fitted on the full calibration split, which
    stays disjoint from the sliced evaluation split.

    Args:
        dest: Release directory to create.
        split_dir: Source split to slice.
        b1_run: Source B1 prediction run.
        b2_run: Source B2 prediction run.
        calibration_split_dir: Calibration split, used only for fitting.
        calibration_run: Calibration prediction run, used only for fitting.
        patients: Number of patients in the slice.
        alpha: Accepted-error budget.
        resamples: Bootstrap resamples over documents.
        seed: Bootstrap seed.
        benchmark: Benchmark version string.
        description: Human description stored in the manifest.
        created: UTC timestamp; defaults to now.
        license_name: SPDX licence for the released data, when published.
        doi: Minted DOI in ``10.prefix/suffix`` form, once deposited.
        metadata_files: Extra files to copy into the release, keyed by the
            POSIX path they should have inside the release directory.
        dataset_card: Release-relative path of the dataset card, when shipped.
        citation: Release-relative path of the citation file, when shipped.
        force: Replace an existing directory.

    Returns:
        The written release manifest.

    Raises:
        BenchmarkError: If an input is missing or the release cannot be built.
    """
    for path in (
        split_dir,
        b1_run,
        b2_run,
        calibration_split_dir,
        calibration_run,
    ):
        if not path.exists():
            raise BenchmarkError(f"{path} does not exist")
    if not 0.0 < alpha < 1.0:
        raise BenchmarkError("alpha must be within (0, 1)")
    if resamples < 1:
        raise BenchmarkError("resamples must be positive")
    if dest.exists():
        if not force:
            raise BenchmarkError(f"{dest} already exists; pass force to replace it")
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    split_name = SplitManifest.model_validate_json(
        (split_dir / "manifest.json").read_text(encoding="utf-8")
    ).split.value
    split = _slice_split(split_dir, dest / "split" / split_name, patients)
    document_ids = [document.document_id for document in split.documents]
    _slice_run(
        b1_run,
        dest / "runs" / "b1",
        document_ids,
        run_id=f"benchmark-{benchmark}-b1",
        release=benchmark,
        patients=patients,
    )
    _slice_run(
        b2_run,
        dest / "runs" / "b2",
        document_ids,
        run_id=f"benchmark-{benchmark}-b2",
        release=benchmark,
        patients=patients,
    )

    ground_truth, run, predictions = load_run(calibration_split_dir, calibration_run)
    calibration = fit_calibration(ground_truth, run, predictions, alpha=alpha)
    (dest / CALIBRATION_NAME).write_text(
        json.dumps(calibration.model_dump(mode="json"), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    table = build_table(
        dest / "split" / split_name,
        dest / "runs" / "b1",
        dest / "runs" / "b2",
        calibration_artifact=calibration,
        alpha=alpha,
        resamples=resamples,
        seed=seed,
    )
    markdown = render_markdown(table)
    (dest / TABLE_JSON).write_text(
        json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (dest / TABLE_MD).write_text(markdown, encoding="utf-8")

    for relative, source in (metadata_files or {}).items():
        target = Path(relative)
        if target.is_absolute() or ".." in target.parts:
            raise BenchmarkError(f"metadata path must stay in the release: {relative}")
        if not source.is_file():
            raise BenchmarkError(f"metadata file does not exist: {source}")
        destination = dest / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    manifest = ReleaseManifest(
        schema_version=1,
        benchmark=benchmark,
        created=created or datetime.now(UTC).isoformat(timespec="seconds"),
        description=description,
        split=split.split.value,
        patients=len(split.patient_ids),
        documents=len(split.documents),
        alpha=alpha,
        confidence=CONFIDENCE,
        resamples=resamples,
        seed=seed,
        license=license_name,
        doi=doi,
        dataset_card=dataset_card,
        citation=citation,
        source={
            "package_version": __version__,
            "corpus_sha256": split.corpus_sha256 or "",
            "source_split": split_dir.as_posix(),
            "selection": _SELECTION_RULE,
            "b1_run": load_prediction_run(b1_run).run_id,
            "b2_run": load_prediction_run(b2_run).run_id,
            "calibration_run": run.run_id,
            "calibration_split": run.split.value,
            "calibration_documents": str(ground_truth.manifest.document_count),
        },
        files=tuple(_entries(dest, skip=(RELEASE_MANIFEST,))),
    )
    (dest / RELEASE_MANIFEST).write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def evaluate_main(argv: Sequence[str] | None = None) -> int:
    """Run the release evaluator: verify, rebuild the table and compare it."""
    parser = argparse.ArgumentParser(
        description="Verify a benchmark release and reproduce its baseline table."
    )
    parser.add_argument(
        "release",
        nargs="?",
        type=Path,
        default=DEFAULT_RELEASE_DIR,
        help=f"Release directory (default: {DEFAULT_RELEASE_DIR}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the rebuilt table.json and table.md here.",
    )
    args = parser.parse_args(argv)

    try:
        evaluation = evaluate_release(args.release)
    except BenchmarkError as exc:
        parser.exit(1, f"benchmark: {exc}\n")
    manifest = evaluation.manifest
    print(
        f"verified benchmark {manifest.benchmark}: {len(manifest.files)} files, "
        f"{manifest.patients} patients, {manifest.documents} documents; "
        "rebuilt table and Markdown match the published artifacts",
        file=sys.stderr,
    )
    sys.stdout.write(evaluation.markdown)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / TABLE_JSON).write_text(
            json.dumps(evaluation.table, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (args.out / TABLE_MD).write_text(evaluation.markdown, encoding="utf-8")
        print(f"wrote {args.out / TABLE_JSON} and {args.out / TABLE_MD}")
    return 0


def build_main(argv: Sequence[str] | None = None) -> int:
    """Run the release builder against local artifacts."""
    parser = argparse.ArgumentParser(
        description="Build a benchmark release from local split and prediction runs."
    )
    parser.add_argument("--dest", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--b1-run", type=Path, default=DEFAULT_B1_RUN)
    parser.add_argument("--b2-run", type=Path, default=DEFAULT_B2_RUN)
    parser.add_argument(
        "--calibration-split-dir", type=Path, default=DEFAULT_CALIBRATION_SPLIT_DIR
    )
    parser.add_argument("--calibration-run", type=Path, default=DEFAULT_CALIBRATION_RUN)
    parser.add_argument("--patients", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--benchmark", default="1.0")
    parser.add_argument(
        "--description",
        default=(
            "Benchmark v1.0 full dev release: 200 patients with frozen "
            "B1/B2 predictions and the full-calibration Mondrian artifact."
        ),
    )
    parser.add_argument("--license-name", default="CC-BY-4.0")
    parser.add_argument("--license-file", type=Path, default=DEFAULT_LICENSE_FILE)
    parser.add_argument("--dataset-card", type=Path, default=DEFAULT_DATASET_CARD)
    parser.add_argument("--citation", type=Path, default=DEFAULT_CITATION_FILE)
    parser.add_argument("--doi", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    try:
        manifest = build_release(
            args.dest,
            split_dir=args.split_dir,
            b1_run=args.b1_run,
            b2_run=args.b2_run,
            calibration_split_dir=args.calibration_split_dir,
            calibration_run=args.calibration_run,
            patients=args.patients,
            alpha=args.alpha,
            resamples=args.resamples,
            seed=args.seed,
            benchmark=args.benchmark,
            description=args.description,
            license_name=args.license_name,
            doi=args.doi,
            metadata_files={
                "DATASET_CARD.md": args.dataset_card,
                "LICENSE": args.license_file,
                "CITATION.cff": args.citation,
            },
            dataset_card="DATASET_CARD.md",
            citation="CITATION.cff",
            force=args.force,
        )
    except BenchmarkError as exc:
        parser.exit(1, f"benchmark build: {exc}\n")
    print(
        f"built benchmark {manifest.benchmark} at {args.dest}: "
        f"{manifest.patients} patients, {manifest.documents} documents, "
        f"{len(manifest.files)} files"
    )
    return 0


__all__ = [
    "BenchmarkError",
    "Evaluation",
    "Release",
    "ReleaseEntry",
    "ReleaseManifest",
    "build_main",
    "build_release",
    "evaluate_main",
    "evaluate_release",
    "load_release",
    "sha256_file",
    "verify_release",
]
