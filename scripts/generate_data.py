"""Generate the synthetic FHIR corpus from a pinned, seeded PySynthea run.

The corpus is the generator's FHIR R4 output, re-keyed to one file per
patient (``fhir/<patient-id>.json``) and hashed. Two runs with the same seed
and reference date must produce byte-identical files; ``--verify-determinism``
proves it by generating the corpus twice and comparing the digests.

The reference date is pinned too: PySynthea defaults it to "today", which
would silently change every birth date and encounter in the corpus.

Usage:
    uv run python scripts/generate_data.py --seed 20260101 --population 620

The manifest (``manifest.json`` in the output directory) carries every
parameter plus a SHA-256 per file and one digest over the corpus. The same
digest is written to ``data/corpus-checksum.json`` so the corpus can be
verified without keeping the generated files in git.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from cdi.extract.resources import ClinicalRecord

GENERATOR = "tietai-synthea"
PINNED_VERSION = "1.5.0"
PATIENT_ID_SYSTEM = "https://github.com/TIET-AI/tietai-synthea"

DEFAULT_POPULATION = 620
DEFAULT_REFERENCE_DATE = "20260101"
DEFAULT_LOCALE = "es"
DEFAULT_PROFILE = "none"
DEFAULT_OUT = Path("data/synthetic")
DEFAULT_CHECKSUM_FILE = Path("data/corpus-checksum.json")

IN_SCOPE_TYPES = (
    "Patient",
    "Condition",
    "MedicationRequest",
    "AllergyIntolerance",
)

_REFERENCE_DATE = re.compile(r"^\d{8}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

logger = logging.getLogger("generate_data")


class GenerationError(RuntimeError):
    """The corpus could not be generated or verified."""


@dataclass(frozen=True)
class GenerationOptions:
    """Parameters that fully determine the corpus."""

    seed: int
    population: int = DEFAULT_POPULATION
    reference_date: str = DEFAULT_REFERENCE_DATE
    locale: str = DEFAULT_LOCALE
    profile: str = DEFAULT_PROFILE
    threads: int = 1

    def as_dict(self) -> dict[str, Any]:
        """Return the parameters as a manifest-friendly mapping."""
        return {
            "seed": self.seed,
            "population": self.population,
            "reference_date": self.reference_date,
            "locale": self.locale,
            "profile": self.profile,
            "threads": self.threads,
        }


def installed_version() -> str:
    """Return the installed ``tietai-synthea`` version.

    Raises:
        GenerationError: If the pinned package is not installed.
    """
    try:
        return importlib.metadata.version(GENERATOR)
    except importlib.metadata.PackageNotFoundError as exc:
        raise GenerationError(
            f"{GENERATOR} is not installed; run `uv sync` first"
        ) from exc


def assert_pinned_version() -> str:
    """Fail unless the installed generator is the pinned release.

    ``tietai-synthea`` explicitly puts generated data outside its version
    contract, so a different release can change the corpus for a fixed seed.

    Raises:
        GenerationError: If the installed version differs from the pin.
    """
    version = installed_version()
    if version != PINNED_VERSION:
        raise GenerationError(
            f"{GENERATOR} {version} is installed but {PINNED_VERSION} is pinned; "
            "run `uv sync` to restore the lockfile"
        )
    return version


def run_synthea(options: GenerationOptions, target: Path) -> None:
    """Run the pinned generator into ``target``.

    Raises:
        GenerationError: If the generator exits non-zero.
    """
    command = [
        sys.executable,
        "-m",
        "synthea.cli",
        "generate",
        "--population",
        str(options.population),
        "--seed",
        str(options.seed),
        "--reference-date",
        options.reference_date,
        "--locale",
        options.locale,
        "--profile",
        options.profile,
        "--threads",
        str(options.threads),
        "--output-dir",
        str(target),
        "--log-level",
        "error",
    ]
    logger.info(
        "generating %d patients (seed %d, reference date %s, locale %s)",
        options.population,
        options.seed,
        options.reference_date,
        options.locale,
    )
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        output = (result.stderr or result.stdout).strip().splitlines()
        tail = "\n".join(output[-20:])
        raise GenerationError(
            f"synthea exited with {result.returncode}:\n{tail or '<no output>'}"
        )


def load_bundle(path: Path) -> dict[str, Any]:
    """Read one FHIR Bundle.

    Raises:
        GenerationError: If the file is not a JSON FHIR Bundle.
    """
    try:
        bundle = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GenerationError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
        raise GenerationError(f"{path} is not a FHIR Bundle")
    return bundle


def patient_id(bundle: dict[str, Any]) -> str:
    """Return the generator's stable patient identifier for a bundle.

    The identifier is the 16-hex value PySynthea mints per patient; it is
    ASCII and does not change with the locale's name spelling.

    Raises:
        GenerationError: If the bundle has no usable identifier.
    """
    patients = [
        entry["resource"]
        for entry in bundle.get("entry") or []
        if entry.get("resource", {}).get("resourceType") == "Patient"
    ]
    if len(patients) != 1:
        raise GenerationError(
            f"expected exactly one Patient in the bundle, found {len(patients)}"
        )
    patient = patients[0]
    for identifier in patient.get("identifier") or []:
        value = identifier.get("value")
        if identifier.get("system") == PATIENT_ID_SYSTEM and value:
            return _check_safe_id(str(value))
    if patient.get("id"):
        return _check_safe_id(str(patient["id"]))
    raise GenerationError("the Patient carries neither a synthetic id nor identifier")


def _check_safe_id(value: str) -> str:
    """Reject an identifier that cannot be used as a portable file name."""
    if not _SAFE_ID.fullmatch(value):
        raise GenerationError(f"unsafe patient id for a file name: {value!r}")
    return value


def validate_bundle(bundle: dict[str, Any], source: Path) -> Counter[str]:
    """Validate the in-scope resources and count every resource type.

    Args:
        bundle: Parsed FHIR Bundle.
        source: File the bundle came from, for error messages.

    Returns:
        Resource counts by type.

    Raises:
        GenerationError: If the four in-scope resources do not validate.
    """
    resources: dict[str, list[dict[str, Any]]] = {
        resource_type: [] for resource_type in IN_SCOPE_TYPES
    }
    counts: Counter[str] = Counter()
    for entry in bundle.get("entry") or []:
        resource = entry.get("resource") or {}
        resource_type = resource.get("resourceType")
        counts[resource_type] += 1
        if resource_type in resources:
            resources[resource_type].append(resource)

    if len(resources["Patient"]) != 1:
        raise GenerationError(
            f"{source} must contain exactly one Patient, "
            f"found {len(resources['Patient'])}"
        )
    try:
        ClinicalRecord(
            patient=resources["Patient"][0],
            conditions=resources["Condition"],
            medication_requests=resources["MedicationRequest"],
            allergy_intolerances=resources["AllergyIntolerance"],
        )
    except ValidationError as exc:
        raise GenerationError(
            f"{source} fails ClinicalRecord validation: {exc}"
        ) from exc
    return counts


def normalise_bundles(raw_dir: Path, fhir_dir: Path) -> Counter[str]:
    """Move the generated bundles into ``fhir_dir`` under their patient id.

    ``--profile none`` writes one bundle per patient; profiles that emit one
    document per type would collide here, so the collision is an error rather
    than a silently overwritten file.

    Returns:
        Totals of every resource type across the corpus.

    Raises:
        GenerationError: If a bundle is missing, malformed or duplicated.
    """
    sources = sorted((raw_dir / "fhir").rglob("*.json"))
    if not sources:
        raise GenerationError(f"the generator wrote no FHIR files under {raw_dir}")

    fhir_dir.mkdir(parents=True, exist_ok=True)
    totals: Counter[str] = Counter()
    seen: dict[str, Path] = {}
    for source in sources:
        bundle = load_bundle(source)
        identifier = patient_id(bundle)
        if identifier in seen:
            raise GenerationError(
                f"two bundles for patient {identifier}: {seen[identifier]} and "
                f"{source}; keep one bundle per patient (use --profile none)"
            )
        totals.update(validate_bundle(bundle, source))
        destination = fhir_dir / f"{identifier}.json"
        shutil.move(str(source), str(destination))
        seen[identifier] = destination
    return totals


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_corpus(fhir_dir: Path) -> tuple[dict[str, str], str]:
    """Hash every bundle and the corpus as a whole.

    The corpus digest is taken over sorted ``<file hash>  <file name>`` lines,
    so it covers the contents and the layout but nothing about the machine.

    Raises:
        GenerationError: If the corpus is empty.
    """
    bundles = sorted(fhir_dir.glob("*.json"))
    if not bundles:
        raise GenerationError(f"no bundles to hash under {fhir_dir}")
    documents = {path.name: sha256_file(path) for path in bundles}
    corpus = hashlib.sha256()
    for name, digest in documents.items():
        corpus.update(f"{digest}  {name}\n".encode())
    return documents, corpus.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a mapping deterministically: sorted keys, two-space indent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def generate(
    options: GenerationOptions, out_dir: Path, *, force: bool = False
) -> dict[str, Any]:
    """Generate, normalise, validate and hash the corpus.

    Args:
        options: Parameters that determine the corpus.
        out_dir: Destination; receives ``fhir/`` and ``manifest.json``.
        force: Replace an existing ``fhir/`` directory.

    Returns:
        The manifest.

    Raises:
        GenerationError: If generation, validation or hashing fails.
    """
    version = assert_pinned_version()
    if not _REFERENCE_DATE.fullmatch(options.reference_date):
        raise GenerationError(
            f"reference date must be YYYYMMDD, got {options.reference_date!r}"
        )
    if options.population < 1:
        raise GenerationError("population must be at least 1")

    fhir_dir = out_dir / "fhir"
    if fhir_dir.exists() and not force:
        raise GenerationError(
            f"{fhir_dir} already exists; pass --force to regenerate it"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    staging = Path(tempfile.mkdtemp(prefix=".synthea-", dir=out_dir))
    try:
        run_synthea(options, staging)
        if force:
            shutil.rmtree(fhir_dir, ignore_errors=True)
        totals = normalise_bundles(staging, fhir_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    documents, corpus_digest = hash_corpus(fhir_dir)
    if len(documents) != options.population:
        raise GenerationError(
            f"asked for {options.population} patients but got {len(documents)} bundles"
        )
    manifest = {
        "generator": GENERATOR,
        "version": version,
        "parameters": options.as_dict(),
        "patients": len(documents),
        "resources": dict(sorted(totals.items())),
        "documents": documents,
        "corpus_sha256": corpus_digest,
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def write_checksum_record(manifest: dict[str, Any], path: Path) -> dict[str, Any]:
    """Write the committed, compact record of a corpus build."""
    parameters = manifest["parameters"]
    record = {
        "generator": manifest["generator"],
        "version": manifest["version"],
        "seed": parameters["seed"],
        "population": parameters["population"],
        "reference_date": parameters["reference_date"],
        "locale": parameters["locale"],
        "profile": parameters["profile"],
        "patients": manifest["patients"],
        "corpus_sha256": manifest["corpus_sha256"],
    }
    write_json(path, record)
    return record


def verify_determinism(
    options: GenerationOptions, out_dir: Path, manifest: dict[str, Any]
) -> None:
    """Regenerate into a scratch directory and compare digests.

    Raises:
        GenerationError: If any file or the corpus digest differs.
    """
    scratch = Path(tempfile.mkdtemp(prefix=".verify-", dir=out_dir.parent))
    try:
        second = generate(options, scratch, force=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if second["documents"] != manifest["documents"]:
        raise GenerationError("the same seed produced different files")
    if second["corpus_sha256"] != manifest["corpus_sha256"]:
        raise GenerationError("the same seed produced a different corpus digest")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Generate the seeded synthetic FHIR corpus."
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Generator seed. Required: an unseeded corpus cannot be reproduced.",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=DEFAULT_POPULATION,
        help=f"Patients to generate (default {DEFAULT_POPULATION}).",
    )
    parser.add_argument(
        "--reference-date",
        default=DEFAULT_REFERENCE_DATE,
        help=f"Clinical timeline anchor, YYYYMMDD (default {DEFAULT_REFERENCE_DATE}).",
    )
    parser.add_argument(
        "--locale",
        default=DEFAULT_LOCALE,
        help=f"Synthea locale pack (default {DEFAULT_LOCALE}).",
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        choices=("none", "us-core", "ips", "ehds"),
        help="FHIR export profile; 'none' writes plain R4 (default).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Generator worker threads (default 1, the reproducible path).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory (default {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing output corpus.",
    )
    parser.add_argument(
        "--checksum-file",
        type=Path,
        default=DEFAULT_CHECKSUM_FILE,
        help=f"Committed checksum record (default {DEFAULT_CHECKSUM_FILE}).",
    )
    parser.add_argument(
        "--no-checksum-record",
        action="store_true",
        help="Keep the checksum in the manifest only.",
    )
    parser.add_argument(
        "--verify-determinism",
        action="store_true",
        help="Generate twice and compare every file hash (doubles the runtime).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the generator command.

    Args:
        argv: Arguments to parse. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(message)s")
    options = GenerationOptions(
        seed=args.seed,
        population=args.population,
        reference_date=args.reference_date,
        locale=args.locale,
        profile=args.profile,
        threads=args.threads,
    )
    try:
        manifest = generate(options, args.out, force=args.force)
        if args.verify_determinism:
            verify_determinism(options, args.out, manifest)
            logger.info("determinism verified: a second run is byte-identical")
        if not args.no_checksum_record:
            write_checksum_record(manifest, args.checksum_file)
    except GenerationError as exc:
        logger.error("%s", exc)
        return 1

    logger.info(
        "wrote %d bundles to %s (%s resources in scope)",
        manifest["patients"],
        args.out / "fhir",
        sum(
            count
            for name, count in manifest["resources"].items()
            if name in IN_SCOPE_TYPES
        ),
    )
    logger.info("corpus sha256: %s", manifest["corpus_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
