"""Serving state: active bundle, review tickets and the online ACI budget (FO-04).

The FastAPI app is a thin transport around three pieces of state:

- a **bundle source** (FO-03) that resolves ``@production`` and refuses a
  corrupted or unknown bundle;
- a **review store** holding the escalated fields of documents waiting for a
  reviewer, plus the completed ``review.json`` artifact once they are resolved;
- an **online ACI budget** that consumes the audited labels of a completed
  review and moves ``alpha_t`` with the F3-05 rule.

The ACI update is deliberately the same rule as the offline replay: a reviewed
(escalated) field is covered by the reviewer and is not loss; only an
auto-accepted field that the reviewer explicitly audits carries a label. A
review without audits therefore records the window and holds ``alpha_t`` —
inventing a label would be worse than waiting for one. The service exposes the
audited share so a demo can show the loop moving when an audit says a field was
wrong.

``alpha_t`` is a **steering signal online, not an actuator**: the policy still
decides with the bundle's frozen Mondrian thresholds, because refitting them
needs the labelled calibration samples the bundle deliberately omits. The
effect of a lower ``alpha_t`` lands through an offline refit and a bundle
promotion, which is why readiness and every response stamp the served version
next to the budget.

State is persisted under ``data/serve`` (override with ``CDI_STATE_DIR``). A
bundle promotion changes the target budget; the old ``alpha_t`` was fitted
against another policy, so the controller restarts at the new bundle's
``conformal_alpha`` instead of inheriting a number that no longer applies.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cdi.conformal.aci import (
    DEFAULT_GAMMA,
    MAX_ALPHA,
    MIN_ALPHA,
    MIN_STRATUM_AUDITS,
    aci_update,
)
from cdi.conformal.calibration import (
    MondrianCalibration,
    StratumCalibration,
    error_budget,
)
from cdi.conformal.quality import QUALITY_PROXY_VERSION
from cdi.conformal.scores import SCORE_VERSION
from cdi.extract import CriticalityStratum, Language, ResourceType
from cdi.extract.cache import CachedClient, ReplayCache
from cdi.extract.llm import CompletionClient, LiteLlmClient
from cdi.observe.cost import CallLedger
from cdi.observe.registry import LoadedBundle, PipelineBundle
from cdi.review import (
    REVIEW_JSON,
    ReviewedDocument,
    ReviewItem,
    ReviewLabel,
    ReviewQueue,
    write_review,
)
from cdi.serve.settings import ServiceSettings

logger = logging.getLogger("cdi.serve.state")

ACI_STATE_FILE = "aci_state.json"
ACI_STATE_FORMAT = 1
# The online loop is slow and a review is a small window; keeping the recent
# trace is enough for a demo or a dashboard, and bounds the state file.
ACI_HISTORY_LIMIT = 200

TicketStatus = Literal["pending", "completed"]


class ServiceUnavailableError(RuntimeError):
    """The service cannot serve requests yet or anymore."""


class ReplayMissError(RuntimeError):
    """Replay mode was asked for a document that is not in the cache."""


class AuditError(RuntimeError):
    """An audit names a field that is not an auto-accepted claim of the queue."""


class ReviewConflictError(RuntimeError):
    """A review artifact already exists for this ticket."""


class BundleSource(Protocol):
    """The one bundle operation the service needs."""

    def load(self, *, refresh: bool = False) -> LoadedBundle:
        """Return the bundle the configured alias points at."""


@dataclass(frozen=True, slots=True)
class ReplayOnlyClient:
    """A completion client that refuses every call.

    Wrapped in :class:`~cdi.extract.cache.CachedClient`, it turns replay mode
    into a hard guarantee: a cache hit is served, a miss fails loudly, and no
    provider is ever called. That is what makes a demo quota-safe.
    """

    model: str
    # These mirror ``LiteLlmClient`` so a cache key computed in replay mode is
    # byte-identical to the key the live call recorded.
    temperature: float = 0.0
    reasoning: str | None = None
    ledger: CallLedger = field(default_factory=CallLedger, compare=False, repr=False)

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_schema: Mapping[str, object],
        schema_name: str,
    ) -> str:
        """Refuse the call; the caller should have hit the replay cache.

        Raises:
            ReplayMissError: Always. The message names the model so an operator
                knows which recording to restore.
        """
        raise ReplayMissError(
            f"replay mode has no recorded response for model {self.model!r}; "
            "record it in live mode or point CDI_CACHE_DIR at the demo cache"
        )


def _check_replay_cache(settings: ServiceSettings) -> None:
    """Refuse replay mode with no recording, before the first note fails.

    A replay cache is normally a read-only mount prepared by
    ``scripts/replay_telemetry.py`` or seeded from a recorded eval run. When the
    mount is missing or empty, Docker silently creates an empty directory, and
    every extraction would fail with a 503 ``ReplayMissError``. Readiness is a
    better place to say so: ``docker compose up --wait`` and the API probe both
    surface the actionable message.

    Args:
        settings: Runtime mode and cache location.

    Raises:
        ServiceUnavailableError: If replay mode is on and the cache has no
            recorded responses.
    """
    if not settings.replay:
        return
    directory = settings.cache_dir
    if next(directory.glob("*/*.json"), None) is None:
        raise ServiceUnavailableError(
            f"replay mode has no recorded responses under {directory}; run "
            "`uv run python scripts/replay_telemetry.py --prepare-only` or point "
            "CDI_CACHE_DIR at a recorded cache"
        )


def build_client(
    settings: ServiceSettings,
    model_id: str,
) -> CompletionClient:
    """Build the completion client for the configured demo mode.

    Live mode prices every call and writes it to the replay cache, so a repeated
    note is free. Replay mode never constructs a provider adapter, so a missing
    API key cannot break the demo.

    Args:
        settings: Runtime mode and cache location.
        model_id: The bundle's provider model id; it is part of the cache key.

    Returns:
        A client wrapped in the replay cache.

    Raises:
        ExtractionError: If live mode cannot build the provider adapter, e.g.
            because its key is missing.
    """
    cache = ReplayCache(directory=settings.cache_dir)
    if settings.replay:
        return CachedClient(inner=ReplayOnlyClient(model=model_id), cache=cache)
    inner = LiteLlmClient(model=model_id, timeout=settings.llm_timeout)
    return CachedClient(inner=inner, cache=cache)


def calibration_from_bundle(bundle: PipelineBundle) -> MondrianCalibration:
    """Reconstruct the serving calibration from a pipeline bundle.

    The bundle carries what the policy decision needs — the quality cutoff, the
    score and proxy versions, and the four thresholds — but not the calibration
    counts, because they are lineage rather than serving inputs. The count
    fields are therefore placeholders, and the docstring says so instead of
    pretending they are a refit. The thresholds themselves are exact.

    Args:
        bundle: The active pipeline bundle.

    Returns:
        A calibration whose ``threshold_for`` answers exactly as the bundle's
        quantiles do.
    """
    alpha = bundle.conformal_alpha
    rows = []
    for row in bundle.mondrian_quantiles.strata:
        alpha_for = (
            bundle.non_critical_alpha
            if row.criticality is CriticalityStratum.NON_CRITICAL
            and bundle.non_critical_alpha is not None
            else alpha
        )
        # ``StratumCalibration`` checks ``errors <= allowed_errors``. With no
        # known accepted fields the only honest counts are zero; the bound is
        # clamped so the artifact validates without claiming accepted errors.
        allowed = max(error_budget(row.fields, alpha_for), 0)
        rows.append(
            StratumCalibration(
                quality=row.quality,
                criticality=row.criticality,
                fields=row.fields,
                allowed_errors=allowed,
                accepted=0,
                errors=0,
                threshold=row.threshold,
            )
        )
    return MondrianCalibration(
        alpha=alpha,
        non_critical_alpha=bundle.non_critical_alpha,
        quality_threshold=bundle.mondrian_quantiles.quality_threshold,
        quality_proxy=bundle.quality_proxy_config.version,
        score_version=bundle.mondrian_quantiles.score_version,
        calibration_split=bundle.calibration_split,
        calibration_run=bundle.calibration_run,
        calibration_documents=0,
        calibration_fields=sum(row.fields for row in rows),
        strata=tuple(rows),
    )


def check_bundle_compatibility(bundle: PipelineBundle) -> None:
    """Refuse a bundle whose proxy or score implementation no longer matches.

    Args:
        bundle: The bundle about to serve requests.

    Raises:
        ServiceUnavailableError: If the code computes a score or quality proxy the
            bundle was not fitted with. Serving it would silently apply another
            rule than the one the thresholds were certified on.
    """
    proxy = bundle.quality_proxy_config.version
    if proxy != QUALITY_PROXY_VERSION:
        raise ServiceUnavailableError(
            f"bundle quality proxy {proxy!r} does not match {QUALITY_PROXY_VERSION!r}"
        )
    score = bundle.mondrian_quantiles.score_version
    if score != SCORE_VERSION:
        raise ServiceUnavailableError(
            f"bundle score version {score!r} does not match {SCORE_VERSION!r}"
        )


class ACIWindow(BaseModel):
    """One completed review as the online loop saw it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    fields: int = Field(ge=0)
    accepted: int = Field(ge=0)
    audited: int = Field(ge=0)
    audited_wrong: int = Field(ge=0)
    observed_loss: float | None = Field(default=None, ge=0.0, le=1.0)
    observed_stratum: str | None = None
    alpha_before: float = Field(gt=0.0, lt=1.0)
    alpha_after: float = Field(gt=0.0, lt=1.0)
    recorded_at: datetime


class ACIUpdate(BaseModel):
    """What one review did to the online budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    fields: int = Field(ge=0)
    accepted: int = Field(ge=0)
    audited: int = Field(ge=0)
    audited_wrong: int = Field(ge=0)
    observed_loss: float | None = Field(default=None, ge=0.0, le=1.0)
    observed_stratum: str | None = None
    alpha_before: float = Field(gt=0.0, lt=1.0)
    alpha_after: float = Field(gt=0.0, lt=1.0)
    updated: bool

    @property
    def delta(self) -> float:
        """Return the signed change in the accepted-error budget."""
        return self.alpha_after - self.alpha_before


def _clip_bounds(target_alpha: float) -> tuple[float, float]:
    """Return clip bounds that straddle any target inside ``(0, 1)``."""
    lower = MIN_ALPHA if target_alpha > MIN_ALPHA else target_alpha / 2.0
    upper = MAX_ALPHA if target_alpha < MAX_ALPHA else (1.0 + target_alpha) / 2.0
    return lower, upper


@dataclass(slots=True)
class OnlineACI:
    """The deployed accepted-error budget and its recent windows."""

    bundle_version: str
    target_alpha: float
    alpha: float
    gamma: float = DEFAULT_GAMMA
    state_path: Path | None = None
    windows: list[ACIWindow] = field(default_factory=list)

    @classmethod
    def open(
        cls,
        *,
        bundle_version: str,
        target_alpha: float,
        gamma: float = DEFAULT_GAMMA,
        state_dir: Path | None = None,
    ) -> OnlineACI:
        """Load the persisted budget, or start one at the bundle's alpha.

        Args:
            bundle_version: Version that owns this state.
            target_alpha: The bundle's calibrated budget.
            gamma: ACI step size.
            state_dir: Directory holding ``aci_state.json``; ``None`` keeps the
                controller in memory.

        Returns:
            A controller ready to consume review windows.
        """
        path = None if state_dir is None else state_dir / ACI_STATE_FILE
        controller = cls(
            bundle_version=bundle_version,
            target_alpha=target_alpha,
            alpha=target_alpha,
            gamma=gamma,
            state_path=path,
        )
        if path is None or not path.exists():
            return controller
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("ignoring unreadable ACI state at %s: %s", path, exc)
            return controller
        if payload.get("format") != ACI_STATE_FORMAT:
            logger.warning("ignoring ACI state at %s: unknown format", path)
            return controller
        if payload.get("bundle_version") != bundle_version:
            logger.info(
                "resetting alpha_t at %s: state belongs to bundle %r",
                path,
                payload.get("bundle_version"),
            )
            return controller
        try:
            alpha = float(payload["alpha"])
            target = float(payload["target_alpha"])
            windows = tuple(
                ACIWindow.model_validate(row) for row in payload.get("windows", ())
            )
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            logger.warning("ignoring invalid ACI state at %s: %s", path, exc)
            return controller
        if not (0.0 < alpha < 1.0) or target != controller.target_alpha:
            logger.warning("ignoring ACI state at %s: alpha or target mismatch", path)
            return controller
        controller.alpha = alpha
        controller.windows = list(windows[-ACI_HISTORY_LIMIT:])
        return controller

    def observe(
        self,
        *,
        review_id: str,
        document_id: str,
        queue: ReviewQueue,
        audits: Sequence[ReviewLabel] = (),
        now: datetime | None = None,
    ) -> ACIUpdate:
        """Feed one completed review's audited labels into the controller.

        The loss follows F3-05: a reviewed field is covered and is not loss; an
        auto-accepted field contributes only when audited, reweighted by the
        accepted share. The worst stratum with at least
        :data:`~cdi.conformal.aci.MIN_STRATUM_AUDITS` audits drives the update,
        with the pooled rate as the fallback. No audit holds ``alpha_t``.

        Args:
            review_id: Completed review identifier.
            document_id: Document the review belongs to.
            queue: The reviewed document's queue.
            audits: Reviewer labels for auto-accepted fields. Every label must
                name a distinct auto-accepted field.
            now: Timestamp for the window; defaults to the current UTC time.

        Returns:
            The before/after budget and the signal that moved it.

        Raises:
            AuditError: If an audit names a field that is not an auto-accepted
                claim of the queue, or repeats one.
        """
        record = now if now is not None else datetime.now(UTC)
        auto = {item.instance: item for item in queue.auto_accepted}
        audit_rows = list(audits)
        self.validate_audits(queue, audit_rows)

        fields = queue.fields
        accepted = len(queue.auto_accepted)
        observed_loss, observed_stratum = self._loss(queue, audit_rows, auto)
        before = self.alpha
        after = before
        if observed_loss is not None:
            lower, upper = _clip_bounds(self.target_alpha)
            after = aci_update(
                before,
                observed_loss,
                target_alpha=self.target_alpha,
                gamma=self.gamma,
                min_alpha=lower,
                max_alpha=upper,
            )

        audited_wrong = sum(1 for label in audit_rows if not label.correct)
        window = ACIWindow(
            review_id=review_id,
            document_id=document_id,
            fields=fields,
            accepted=accepted,
            audited=len(audit_rows),
            audited_wrong=audited_wrong,
            observed_loss=observed_loss,
            observed_stratum=observed_stratum,
            alpha_before=before,
            alpha_after=after,
            recorded_at=record,
        )
        self.alpha = after
        self.windows.append(window)
        del self.windows[:-ACI_HISTORY_LIMIT]
        self._persist()
        return ACIUpdate(
            review_id=review_id,
            document_id=document_id,
            fields=fields,
            accepted=accepted,
            audited=len(audit_rows),
            audited_wrong=audited_wrong,
            observed_loss=observed_loss,
            observed_stratum=observed_stratum,
            alpha_before=before,
            alpha_after=after,
            updated=after != before,
        )

    def validate_audits(
        self,
        queue: ReviewQueue,
        audits: Sequence[ReviewLabel],
    ) -> None:
        """Refuse audits that do not name distinct auto-accepted fields.

        Kept public so the HTTP layer can reject a bad submission before it
        writes the review artifact and moves the budget.

        Args:
            queue: The reviewed document's queue.
            audits: Reviewer labels for auto-accepted fields.

        Raises:
            AuditError: If an audit names an escalated or unknown field, or
                repeats one.
        """
        auto = {item.instance for item in queue.auto_accepted}
        seen: set[tuple[ResourceType, str, int]] = set()
        for label in audits:
            instance = (label.resource_type, label.field_path, label.occurrence_index)
            if instance in seen:
                raise AuditError(
                    f"duplicate audit for {label.resource_type.value} "
                    f"{label.field_path}[{label.occurrence_index}]"
                )
            if instance not in auto:
                raise AuditError(
                    f"audit for a field that was not auto-accepted: "
                    f"{label.resource_type.value} {label.field_path}"
                    f"[{label.occurrence_index}]"
                )
            seen.add(instance)

    def _loss(
        self,
        queue: ReviewQueue,
        audits: Sequence[ReviewLabel],
        auto: Mapping[tuple[ResourceType, str, int], ReviewItem],
    ) -> tuple[float | None, str | None]:
        """Return the loss that drives the update and the stratum that set it."""
        if not audits or queue.fields == 0:
            return None, None

        totals: dict[str, dict[str, int]] = {}
        for item in queue.escalated + queue.auto_accepted:
            row = totals.setdefault(
                item.label, {"fields": 0, "accepted": 0, "audited": 0, "wrong": 0}
            )
            row["fields"] += 1
            row["accepted"] += int(not item.escalated)
        for label in audits:
            instance = (label.resource_type, label.field_path, label.occurrence_index)
            row = totals[auto[instance].label]
            row["audited"] += 1
            row["wrong"] += int(not label.correct)

        eligible: list[tuple[float, str]] = []
        for label, row in totals.items():
            if row["audited"] >= MIN_STRATUM_AUDITS and row["fields"] > 0:
                loss = row["accepted"] * (row["wrong"] / row["audited"]) / row["fields"]
                eligible.append((loss, label))
        if eligible:
            loss, label = max(eligible, key=lambda pair: (pair[0], pair[1]))
            return loss, label

        accepted = sum(row["accepted"] for row in totals.values())
        audited = sum(row["audited"] for row in totals.values())
        wrong = sum(row["wrong"] for row in totals.values())
        fields = sum(row["fields"] for row in totals.values())
        if audited == 0 or fields == 0:
            return None, None
        return accepted * (wrong / audited) / fields, "pooled"

    def _persist(self) -> None:
        """Write the controller state, logging rather than failing on I/O."""
        if self.state_path is None:
            return
        payload = {
            "format": ACI_STATE_FORMAT,
            "bundle_version": self.bundle_version,
            "target_alpha": self.target_alpha,
            "gamma": self.gamma,
            "alpha": self.alpha,
            "windows": [window.model_dump(mode="json") for window in self.windows],
        }
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_path.with_name(f".{self.state_path.name}.tmp")
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(self.state_path)
        except OSError as exc:
            logger.warning(
                "could not persist ACI state to %s: %s", self.state_path, exc
            )


@dataclass(slots=True)
class ReviewTicket:
    """One document waiting for a reviewer, or one that has been reviewed."""

    review_id: str
    document_id: str
    language: Language
    text: str
    queue: ReviewQueue
    created_at: datetime
    status: TicketStatus = "pending"
    review: ReviewedDocument | None = None


class ReviewStore:
    """In-process review queue with on-disk completed artifacts.

    Pending tickets live in memory: the queue is a work list, not an audit
    trail. The artifact a reviewer produced is written to ``review.json`` and
    ``review.md`` under the configured review directory, which is the durable
    record and the one ACI reads back after a restart.
    """

    def __init__(self, review_dir: Path) -> None:
        """Create an empty store writing artifacts under ``review_dir``."""
        self.review_dir = review_dir
        self._tickets: dict[str, ReviewTicket] = {}

    def add(
        self,
        *,
        queue: ReviewQueue,
        text: str,
        now: datetime | None = None,
    ) -> ReviewTicket:
        """Register a pending ticket and return it."""
        ticket = ReviewTicket(
            review_id=_new_review_id(),
            document_id=queue.document_id,
            language=queue.language,
            text=text,
            queue=queue,
            created_at=now if now is not None else datetime.now(UTC),
        )
        self._tickets[ticket.review_id] = ticket
        return ticket

    def get(self, review_id: str) -> ReviewTicket:
        """Return one ticket.

        Raises:
            KeyError: If the id is unknown, including after a restart because
                pending tickets are not persisted.
        """
        return self._tickets[review_id]

    def pending(self) -> list[ReviewTicket]:
        """Return pending tickets, oldest first."""
        return sorted(
            (ticket for ticket in self._tickets.values() if ticket.status == "pending"),
            key=lambda ticket: ticket.created_at,
        )

    def all(self) -> list[ReviewTicket]:
        """Return every ticket of this process, oldest first."""
        return sorted(self._tickets.values(), key=lambda ticket: ticket.created_at)

    def complete(
        self,
        ticket: ReviewTicket,
        review: ReviewedDocument,
    ) -> tuple[Path, Path]:
        """Mark a ticket reviewed and write its two artifacts.

        Args:
            ticket: The ticket being resolved.
            review: The completed review artifact.

        Returns:
            ``review.json`` and ``review.md`` paths.

        Raises:
            ReviewConflictError: If the ticket's artifact already exists.
            ReviewError: If the artifact cannot be written.
        """
        out_dir = self.review_dir / ticket.review_id
        if (out_dir / REVIEW_JSON).exists():
            raise ReviewConflictError(
                f"review {ticket.review_id!r} already has a persisted artifact"
            )
        paths = write_review(review, out_dir)
        ticket.status = "completed"
        ticket.review = review
        return paths


@dataclass(frozen=True, slots=True)
class ReadyService:
    """The bundle, calibration, client and controller that can serve now."""

    bundle: LoadedBundle
    calibration: MondrianCalibration
    client: CompletionClient
    aci: OnlineACI


@dataclass(slots=True)
class ServiceState:
    """Lazily resolved, cached serving dependencies."""

    settings: ServiceSettings
    loader: BundleSource
    client: CompletionClient | None = None
    review_store: ReviewStore | None = None
    _bundle: LoadedBundle | None = None
    _calibration: MondrianCalibration | None = None
    _aci: OnlineACI | None = None

    def __post_init__(self) -> None:
        """Create the store now; the bundle needs a registry round trip."""
        if self.review_store is None:
            self.review_store = ReviewStore(self.settings.review_dir)

    @property
    def store(self) -> ReviewStore:
        """Return the review store, which is created with the state.

        Raises:
            ServiceUnavailableError: If a caller bypassed ``__post_init__`` by
                constructing a state with a missing store and no factory.
        """
        if self.review_store is None:
            raise ServiceUnavailableError("review store is not configured")
        return self.review_store

    def ready(self) -> ReadyService:
        """Resolve every dependency or explain what is missing.

        Readiness is a probe, so a failure is retried on the next call. That
        makes the service come up after a transient registry or key problem
        without a restart.

        Raises:
            ServiceUnavailableError: If the bundle, its compatibility, the client or
                the replay cache cannot be resolved.
        """
        bundle = self._load_bundle()
        calibration = self._calibration_for(bundle)
        client = self._client_for(bundle)
        aci = self._aci_for(bundle)
        return ReadyService(
            bundle=bundle,
            calibration=calibration,
            client=client,
            aci=aci,
        )

    def _load_bundle(self) -> LoadedBundle:
        """Load and cache the active bundle."""
        if self._bundle is None:
            try:
                self._bundle = self.loader.load()
            except Exception as exc:  # noqa: BLE001 - registry errors are open-ended
                raise ServiceUnavailableError(
                    f"bundle @{self.settings.bundle_alias} unavailable: {exc}"
                ) from exc
        return self._bundle

    def _calibration_for(self, bundle: LoadedBundle) -> MondrianCalibration:
        """Derive the serving calibration and refuse an incompatible bundle."""
        if self._calibration is None:
            check_bundle_compatibility(bundle.bundle)
            self._calibration = calibration_from_bundle(bundle.bundle)
        return self._calibration

    def _client_for(self, bundle: LoadedBundle) -> CompletionClient:
        """Build the completion client once, or explain why it cannot be built."""
        if self.client is None:
            _check_replay_cache(self.settings)
            try:
                self.client = build_client(self.settings, bundle.bundle.model_id)
            except Exception as exc:  # noqa: BLE001 - provider setup is open-ended
                raise ServiceUnavailableError(
                    f"extraction client unavailable in {self.settings.demo_mode} "
                    f"mode: {exc}"
                ) from exc
        return self.client

    def _aci_for(self, bundle: LoadedBundle) -> OnlineACI:
        """Load the online controller for the active bundle version."""
        if self._aci is None:
            self._aci = OnlineACI.open(
                bundle_version=bundle.version,
                target_alpha=bundle.bundle.conformal_alpha,
                state_dir=self.settings.state_dir,
            )
        return self._aci


def _new_review_id() -> str:
    """Return an opaque review id accepted by ``ReviewedDocument``."""
    return f"rev-{uuid4().hex[:12]}"


__all__ = [
    "ACI_STATE_FILE",
    "ACI_HISTORY_LIMIT",
    "ACIUpdate",
    "ACIWindow",
    "AuditError",
    "BundleSource",
    "OnlineACI",
    "ReadyService",
    "ReplayMissError",
    "ReplayOnlyClient",
    "ReviewConflictError",
    "ReviewStore",
    "ReviewTicket",
    "ServiceState",
    "ServiceUnavailableError",
    "build_client",
    "calibration_from_bundle",
    "check_bundle_compatibility",
]
