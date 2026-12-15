"""Immutable pipeline bundles in the MLflow Model Registry (FO-03).

An LLM plus a conformal policy is not one pickle. What production needs to
reproduce a decision is a small, typed record: which model, which prompt and
schema bytes, which terminology edition, which Mondrian thresholds and which
quality proxy. This module packages that record, registers it as an immutable
MLflow model version, and resolves it back by alias.

The moving part is the alias, never the code. ``@candidate`` names what is being
evaluated, ``@production`` what the service serves. Promoting or rolling back
is one registry call, and the service reads the same alias on its next load.

Two integrity rules make "immutable" more than a label:

- the bundle artifact carries a SHA-256 over its canonical JSON, checked on
  every load;
- registration never rewrites an existing version; a new bundle is a new
  version.

The default store is the same local SQLite database the eval tracker uses, so
the whole flow works offline. A shared tracking URI can be supplied instead.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from cdi import __version__
from cdi.conformal.calibration import MondrianCalibration
from cdi.conformal.quality import (
    QualityBucket,
    quality_proxy_config,
)
from cdi.conformal.quality import (
    QualityProxyConfig as QualityProxySettings,
)
from cdi.conformal.scores import SCORE_VERSION
from cdi.eval.tracking import TrackingTarget, resolve_target
from cdi.extract.criticality import CriticalityStratum
from cdi.extract.llm import SCHEMA_NAME, extraction_json_schema, prompt_hashes

if TYPE_CHECKING:
    from mlflow import MlflowClient

T = TypeVar("T")

DEFAULT_MODEL_NAME = "cdi-pipeline"
DEFAULT_BUNDLE_EXPERIMENT = "cdi-bundles"
CANDIDATE_ALIAS = "candidate"
PRODUCTION_ALIAS = "production"
ALIASES = (CANDIDATE_ALIAS, PRODUCTION_ALIAS)
BUNDLE_FORMAT = "cdi-pipeline-bundle-v1"
BUNDLE_FILE = "bundle.json"
BUNDLE_ARTIFACT_PATH = "bundle"
BUNDLE_ALIAS_ENV = "CDI_BUNDLE_ALIAS"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class BundleError(RuntimeError):
    """A bundle cannot be built, read, registered or loaded."""


class PromptHashes(BaseModel):
    """SHA-256 of each prompt template extraction sends."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    system: str = Field(pattern=r"^[0-9a-f]{64}$")
    repair: str = Field(pattern=r"^[0-9a-f]{64}$")


class QualityProxyConfig(BaseModel):
    """The quality-proxy identity and parameters a bundle was fitted with."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    threshold: float = Field(
        ge=0.0,
        le=1.0,
        description="Bucket cutoff chosen on the calibration split.",
    )
    ocr_weight: float = Field(ge=0.0, le=1.0)
    character_weight: float = Field(ge=0.0, le=1.0)
    perplexity_weight: float = Field(ge=0.0, le=1.0)
    duplicate_section_penalty: float = Field(ge=0.0, le=1.0)
    ocr_scale: float = Field(gt=0.0)
    character_scale: float = Field(gt=0.0)
    perplexity_base_bits: float = Field(ge=0.0)
    perplexity_span_bits: float = Field(gt=0.0)
    perplexity_min_chars: int = Field(ge=1)


class StratumQuantile(BaseModel):
    """One Mondrian stratum's calibrated auto-accept threshold."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality: QualityBucket
    criticality: CriticalityStratum
    threshold: float | None = Field(
        default=None,
        description=(
            "Largest certified threshold in ``[0, 1]``; ``None`` escalates "
            "every field in the stratum."
        ),
    )
    fields: int = Field(ge=0)

    @property
    def label(self) -> str:
        """Return the stable ``quality/criticality`` stratum name."""
        return f"{self.quality.value}/{self.criticality.value}"


class MondrianQuantiles(BaseModel):
    """The four calibrated thresholds and the quality cutoff they assume."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality_threshold: float = Field(ge=0.0, le=1.0)
    score_version: str = Field(min_length=1)
    strata: tuple[StratumQuantile, ...] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def _check_strata(self) -> MondrianQuantiles:
        """Require each of the four strata exactly once."""
        expected = {
            f"{quality.value}/{criticality.value}"
            for quality in QualityBucket
            for criticality in CriticalityStratum
        }
        if {row.label for row in self.strata} != expected:
            raise ValueError("bundle must carry each Mondrian stratum once")
        return self


class PipelineBundle(BaseModel):
    """Everything needed to reproduce a served extraction policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1)
    prompt_hashes: PromptHashes
    schema_version: str = Field(
        min_length=1,
        description="Content-addressed extraction schema identity.",
    )
    terminology_sha: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 of the CIE-10-ES workbook the index was built from.",
    )
    mondrian_quantiles: MondrianQuantiles
    conformal_alpha: float = Field(gt=0.0, lt=1.0)
    non_critical_alpha: float | None = Field(default=None, gt=0.0, lt=1.0)
    quality_proxy_config: QualityProxyConfig
    package_version: str = Field(min_length=1)
    calibration_run: str = Field(min_length=1)
    calibration_split: str = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class BundleArtifact:
    """A validated bundle payload and the digest that seals it."""

    bundle: PipelineBundle
    bundle_sha256: str


@dataclass(frozen=True, slots=True)
class LoadedBundle:
    """A bundle resolved through an alias, with its registry identity."""

    artifact: BundleArtifact
    version: str
    alias: str
    source: str
    run_id: str | None = None

    @property
    def bundle(self) -> PipelineBundle:
        """Return the validated bundle payload."""
        return self.artifact.bundle

    @property
    def bundle_sha256(self) -> str:
        """Return the digest sealed into the artifact."""
        return self.artifact.bundle_sha256

    @property
    def bundle_version(self) -> str:
        """Return the registry version the alias pointed at."""
        return self.version

    def stamp(self, response: Mapping[str, Any]) -> dict[str, Any]:
        """Return a copy of a service response carrying ``bundle_version``.

        Args:
            response: JSON-ready response body.

        Returns:
            The body with the active registry version added. An existing
            ``bundle_version`` is overwritten: the registry, not the caller,
            decides which bundle answered.
        """
        stamped = dict(response)
        stamped["bundle_version"] = self.version
        return stamped


def bundle_digest(bundle: PipelineBundle) -> str:
    """Return the SHA-256 over a bundle's canonical JSON."""
    payload = bundle.model_dump(mode="json")
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def encode_bundle(bundle: PipelineBundle) -> dict[str, Any]:
    """Return the on-disk/registry wrapper for a bundle.

    The wrapper separates the payload from its digest, so the digest covers
    only the bundle and cannot be circular.
    """
    return {
        "format": BUNDLE_FORMAT,
        "bundle_sha256": bundle_digest(bundle),
        "bundle": bundle.model_dump(mode="json"),
    }


def write_bundle(bundle: PipelineBundle, path: Path) -> Path:
    """Write a sealed bundle artifact, replacing the destination atomically.

    Args:
        bundle: The validated bundle.
        path: Destination JSON path; parent directories are created.

    Returns:
        The written path.
    """
    payload = encode_bundle(bundle)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(_payload_text(payload), encoding="utf-8")
    temporary.replace(path)
    return path


def read_bundle(path: Path) -> BundleArtifact:
    """Read a bundle artifact and verify its digest.

    Args:
        path: JSON file written by :func:`write_bundle` or registered in MLflow.

    Returns:
        The validated bundle and its digest.

    Raises:
        BundleError: If the file is missing, malformed, carries another format
            or fails its digest check.
    """
    payload = _read_json(path)
    if payload.get("format") != BUNDLE_FORMAT:
        raise BundleError(
            f"{path} is not a {BUNDLE_FORMAT} artifact "
            f"(format={payload.get('format')!r})"
        )
    try:
        bundle = PipelineBundle.model_validate(payload.get("bundle"))
    except ValidationError as exc:
        raise BundleError(f"{path} carries no valid pipeline bundle: {exc}") from exc
    recorded = payload.get("bundle_sha256")
    actual = bundle_digest(bundle)
    if recorded != actual:
        raise BundleError(
            f"{path} failed its integrity check: recorded sha256 {recorded!r}, "
            f"computed {actual}"
        )
    return BundleArtifact(bundle=bundle, bundle_sha256=actual)


def schema_fingerprint() -> str:
    """Return the extraction schema's content-addressed version.

    A hand-maintained version string drifts from the schema it names. Hashing
    the JSON schema actually sent to the provider means adding a field or
    changing an enum produces a new identity without a second edit.
    """
    canonical = json.dumps(
        extraction_json_schema(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{SCHEMA_NAME}@sha256:{digest}"


def build_bundle(
    calibration: MondrianCalibration,
    *,
    model_id: str,
    terminology_sha: str,
    package_version: str | None = None,
) -> PipelineBundle:
    """Build a pipeline bundle from a fitted calibration and its inputs.

    Args:
        calibration: The Mondrian calibration the served policy uses.
        model_id: Provider model identity, e.g. ``deepseek/deepseek-flash``.
        terminology_sha: SHA-256 of the terminology workbook.
        package_version: Package version to record; defaults to this build.

    Returns:
        The bundle, ready to be sealed and registered.

    Raises:
        BundleError: If the calibration was fitted with another proxy or score
            version than this code computes, or the terminology digest is
            malformed.
    """
    settings = quality_proxy_config()
    if calibration.quality_proxy != settings.version:
        raise BundleError(
            f"calibration uses quality proxy {calibration.quality_proxy!r}, "
            f"but this code computes {settings.version!r}"
        )
    if calibration.score_version != SCORE_VERSION:
        raise BundleError(
            f"calibration uses score version {calibration.score_version!r}, "
            f"but this code computes {SCORE_VERSION!r}"
        )
    digest = terminology_sha.strip().lower()
    if not _SHA256.fullmatch(digest):
        raise BundleError("terminology_sha must be 64 lowercase hex characters")
    return PipelineBundle(
        model_id=model_id,
        prompt_hashes=PromptHashes(**prompt_hashes()),
        schema_version=schema_fingerprint(),
        terminology_sha=digest,
        mondrian_quantiles=MondrianQuantiles(
            quality_threshold=calibration.quality_threshold,
            score_version=calibration.score_version,
            strata=tuple(
                StratumQuantile(
                    quality=row.quality,
                    criticality=row.criticality,
                    threshold=row.threshold,
                    fields=row.fields,
                )
                for row in calibration.strata
            ),
        ),
        conformal_alpha=calibration.alpha,
        non_critical_alpha=calibration.non_critical_alpha,
        quality_proxy_config=_proxy_config(settings, calibration),
        package_version=package_version or __version__,
        calibration_run=calibration.calibration_run,
        calibration_split=calibration.calibration_split,
    )


def read_calibration(path: Path) -> MondrianCalibration:
    """Read a calibration artifact or the ``calibration`` member of a report.

    Args:
        path: ``calibration.json`` or a ``conformal.json`` report.

    Returns:
        The validated calibration.

    Raises:
        BundleError: If the file is missing, not JSON or carries no calibration.
    """
    payload = _read_json(path)
    raw = payload.get("calibration", payload)
    try:
        return MondrianCalibration.model_validate(raw)
    except ValidationError as exc:
        raise BundleError(f"{path} carries no valid calibration: {exc}") from exc


def read_terminology_sha(path: Path) -> str:
    """Read the workbook SHA-256 from a CIE-10-ES artifact manifest.

    Args:
        path: Manifest written by ``scripts/build_coding_index.py``.

    Returns:
        The lowercase workbook digest.

    Raises:
        BundleError: If the manifest is missing or carries no valid digest.
    """
    payload = _read_json(path)
    source = payload.get("source")
    candidate = source.get("sha256") if isinstance(source, dict) else None
    if candidate is None:
        workbook = payload.get("workbook")
        candidate = workbook.get("sha256") if isinstance(workbook, dict) else None
    if not isinstance(candidate, str) or not _SHA256.fullmatch(candidate.lower()):
        raise BundleError(f"{path} carries no terminology workbook SHA-256")
    return candidate.lower()


class BundleRegistry:
    """Register, promote and load immutable pipeline bundles in MLflow."""

    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        experiment: str = DEFAULT_BUNDLE_EXPERIMENT,
    ) -> None:
        """Resolve the store and the registered-model name.

        Args:
            tracking_uri: MLflow tracking URI; defaults to
                ``$MLFLOW_TRACKING_URI``, then the local SQLite store.
            model_name: Registered-model name holding the bundle versions.
            experiment: Experiment that owns the bundle artifacts.
        """
        if not model_name:
            raise BundleError("model_name must not be empty")
        self._target: TrackingTarget = resolve_target(
            tracking_uri=tracking_uri,
            experiment=experiment,
        )
        self.model_name = model_name
        self.experiment = experiment

    def register(
        self,
        bundle: PipelineBundle,
        *,
        alias: str | None = CANDIDATE_ALIAS,
    ) -> LoadedBundle:
        """Register a new immutable version, optionally pointing an alias at it.

        Args:
            bundle: The bundle to register.
            alias: Alias to move to the new version, or ``None`` to leave every
                alias untouched.

        Returns:
            The registered bundle with its MLflow version.

        Raises:
            BundleError: If the alias is not part of the contract or MLflow
                rejects the registration.
        """
        _check_alias(alias)

        def operation(client: MlflowClient) -> LoadedBundle:
            payload = encode_bundle(bundle)
            digest = payload["bundle_sha256"]
            experiment_id = self._ensure_experiment(client)
            run = client.create_run(
                experiment_id=experiment_id,
                run_name=f"bundle-{digest[:12]}",
                tags=self._run_tags(bundle, digest),
            )
            run_id = run.info.run_id
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / BUNDLE_FILE
                path.write_text(_payload_text(payload), encoding="utf-8")
                client.log_artifact(
                    run_id,
                    str(path),
                    artifact_path=BUNDLE_ARTIFACT_PATH,
                )
            client.set_terminated(run_id, status="FINISHED")
            self._ensure_model(client)
            version = client.create_model_version(
                self.model_name,
                source=f"runs:/{run_id}/{BUNDLE_ARTIFACT_PATH}",
                run_id=run_id,
                description=f"Immutable CDI pipeline bundle {digest}",
            )
            client.set_model_version_tag(
                self.model_name,
                version.version,
                "cdi.bundle_sha256",
                digest,
            )
            if alias is not None:
                client.set_registered_model_alias(
                    self.model_name,
                    alias,
                    version.version,
                )
            return LoadedBundle(
                artifact=BundleArtifact(bundle=bundle, bundle_sha256=digest),
                version=str(version.version),
                alias=alias or "",
                source=version.source or "",
                run_id=run_id,
            )

        return self._guard(
            f"could not register bundle {bundle.model_id!r} in "
            f"{self._target.tracking_uri}",
            operation,
        )

    def promote(self, version: str, *, alias: str = PRODUCTION_ALIAS) -> str:
        """Point an alias at one registered version.

        Promotion and rollback are the same operation: the alias moves, the
        bundle bytes do not.

        Args:
            version: Registered-model version to serve.
            alias: Alias to move, normally ``production``.

        Returns:
            The moved version.

        Raises:
            BundleError: If the alias is invalid or MLflow rejects the move.
        """
        _check_alias(alias)

        def operation(client: MlflowClient) -> str:
            self._ensure_model(client)
            client.set_registered_model_alias(self.model_name, alias, version)
            return str(version)

        return self._guard(
            f"could not point @{alias} at version {version}",
            operation,
        )

    def load(self, alias: str = PRODUCTION_ALIAS) -> LoadedBundle:
        """Resolve an alias to its bundle, verifying the artifact digest.

        Args:
            alias: Alias to resolve; defaults to ``production``.

        Returns:
            The active bundle and the registry version that answered.

        Raises:
            BundleError: If the alias is invalid, missing or its artifact is
                absent or corrupted.
        """
        _check_alias(alias)

        def operation(client: MlflowClient) -> LoadedBundle:
            version = client.get_model_version_by_alias(self.model_name, alias)
            if not version.run_id:
                raise BundleError(
                    f"{self.model_name} v{version.version} has no run artifacts"
                )
            path = client.download_artifacts(
                version.run_id,
                f"{BUNDLE_ARTIFACT_PATH}/{BUNDLE_FILE}",
            )
            return LoadedBundle(
                artifact=read_bundle(Path(path)),
                version=str(version.version),
                alias=alias,
                source=version.source or "",
                run_id=version.run_id,
            )

        return self._guard(
            f"could not load @{alias} from {self._target.tracking_uri}",
            operation,
        )

    def _ensure_experiment(self, client: MlflowClient) -> str:
        """Return the bundle experiment id, creating it when missing."""
        existing = client.get_experiment_by_name(self.experiment)
        if existing is not None:
            return existing.experiment_id
        location = self._target.artifact_location
        return client.create_experiment(
            self.experiment,
            artifact_location=None if location is None else str(location),
        )

    def _ensure_model(self, client: MlflowClient) -> None:
        """Create the registered model when the store does not have it yet."""
        from mlflow.exceptions import MlflowException

        try:
            client.get_registered_model(self.model_name)
        except MlflowException:
            client.create_registered_model(
                self.model_name,
                description="Immutable CDI pipeline bundles (FO-03)",
            )

    def _run_tags(self, bundle: PipelineBundle, digest: str) -> dict[str, str]:
        """Return searchable tags that make a bundle version findable."""
        return {
            "cdi.bundle_format": BUNDLE_FORMAT,
            "cdi.bundle_sha256": digest,
            "cdi.bundle_model_id": bundle.model_id,
            "cdi.schema_version": bundle.schema_version,
            "cdi.terminology_sha": bundle.terminology_sha,
            "cdi.conformal_alpha": str(bundle.conformal_alpha),
            "cdi.quality_proxy": bundle.quality_proxy_config.version,
        }

    def _guard(self, action: str, operation: Callable[[MlflowClient], T]) -> T:
        """Run one registry operation, translating MLflow errors."""
        mlflow = _require_mlflow()
        from mlflow.exceptions import MlflowException

        client = mlflow.MlflowClient(
            tracking_uri=self._target.tracking_uri,
            registry_uri=self._target.tracking_uri,
        )
        try:
            return operation(client)
        except MlflowException as exc:
            raise BundleError(f"{action}: {exc}") from exc


def _proxy_config(
    settings: QualityProxySettings,
    calibration: MondrianCalibration,
) -> QualityProxyConfig:
    """Join the code's proxy weights with the calibration's bucket cutoff."""
    return QualityProxyConfig(
        version=settings.version,
        threshold=calibration.quality_threshold,
        ocr_weight=settings.ocr_weight,
        character_weight=settings.character_weight,
        perplexity_weight=settings.perplexity_weight,
        duplicate_section_penalty=settings.duplicate_section_penalty,
        ocr_scale=settings.ocr_scale,
        character_scale=settings.character_scale,
        perplexity_base_bits=settings.perplexity_base_bits,
        perplexity_span_bits=settings.perplexity_span_bits,
        perplexity_min_chars=settings.perplexity_min_chars,
    )


def _require_mlflow() -> Any:
    """Import MLflow lazily and silence its assistant hint."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - mlflow is a dependency
        raise BundleError(
            "MLflow is not installed; install the project dependencies"
        ) from exc
    return mlflow


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object, translating filesystem and parse errors."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BundleError(f"could not read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise BundleError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise BundleError(f"{path} does not hold a JSON object")
    return payload


def _payload_text(payload: Mapping[str, Any]) -> str:
    """Render an artifact payload deterministically."""
    return (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
    )


def _check_alias(alias: str | None) -> None:
    """Reject an alias outside the documented contract."""
    if alias is not None and alias not in ALIASES:
        raise BundleError(
            f"unknown alias {alias!r}; expected one of {', '.join(ALIASES)}"
        )


__all__ = [
    "ALIASES",
    "BUNDLE_ALIAS_ENV",
    "BUNDLE_FORMAT",
    "CANDIDATE_ALIAS",
    "DEFAULT_BUNDLE_EXPERIMENT",
    "DEFAULT_MODEL_NAME",
    "PRODUCTION_ALIAS",
    "BundleArtifact",
    "BundleError",
    "BundleRegistry",
    "LoadedBundle",
    "MondrianQuantiles",
    "PipelineBundle",
    "PromptHashes",
    "QualityProxyConfig",
    "StratumQuantile",
    "build_bundle",
    "bundle_digest",
    "encode_bundle",
    "read_bundle",
    "read_calibration",
    "read_terminology_sha",
    "schema_fingerprint",
    "write_bundle",
]
