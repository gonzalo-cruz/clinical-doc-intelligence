"""Prometheus telemetry for the serving layer (FO-07).

The service is the one process that sees every signal a dashboard needs, so it
owns the exposition instead of making Prometheus reconstruct it from logs. Four
families live here, each with one question:

- **SRE** — request rate, latency (a histogram, so p50/p95/p99 are computed by
  Prometheus, not here), 5xx rate and replay-cache hit ratio.
- **LLM** — provider calls, tokens, euro spend and failures, copied from the
  per-call ledger (FE-08). A replay hit is a call with no provider usage, so it
  is counted but contributes no tokens and no cost: replay is free by design.
- **CDI contract** — rolling per-stratum coverage, escalation rate, review
  verdicts and the online ACI budget ``alpha_t``. Escalated fields are covered
  by the reviewer; an auto-accepted field is covered only when an audit labels
  it correct. Only fields with a known outcome enter the coverage ratio, so an
  unaudited accepted field cannot be counted as free coverage.
- **Drift** — KS distance and PSI between the rolling inference window and the
  calibration reference, per observable feature (FO-08). This is the signal
  that moves before human labels arrive. The statistics are computed in
  :mod:`cdi.observe.drift`; this module only owns the gauges, so a scrape sees
  a fresh window without paying for the sort on the request path.

The primitives are the two dozen lines of exposition this service needs, not a
client library. ``prometheus_client`` would be a new runtime dependency, and the
FO-06 replay lock hashes ``pyproject.toml`` and ``uv.lock``: adding it would
declare every frozen benchmark prediction stale. The text format is stable and
small, and ``histogram_quantile`` only needs cumulative ``_bucket`` samples.

The module deliberately does not import the review or conformal packages: the
service passes plain ``(stratum, escalated, covered)`` tuples, which keeps the
metrics layer a leaf of the dependency graph.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from cdi.observe.cost import CallUsage
from cdi.observe.drift import DriftMonitor, InferenceFeatures, load_drift_reference

# The content type every Prometheus scrape expects.
CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"

# HTTP latency is measured in seconds. The buckets straddle a local validation
# call (tens of milliseconds) and a provider extraction (seconds to a minute).
LATENCY_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)

# Every exposition family the dashboards and tests may query. Histograms expose
# ``_bucket``/``_count``/``_sum``; the bare name is what a panel references.
DECLARED_METRICS = (
    "cdi_http_requests_total",
    "cdi_http_request_duration_seconds",
    "cdi_documents_total",
    "cdi_schema_valid_total",
    "cdi_extraction_attempts_total",
    "cdi_extraction_retries_total",
    "cdi_llm_calls_total",
    "cdi_llm_tokens_total",
    "cdi_llm_cost_eur_total",
    "cdi_llm_failures_total",
    "cdi_review_tickets_total",
    "cdi_review_verdicts_total",
    "cdi_review_fields_total",
    "cdi_review_escalated_fields_total",
    "cdi_coverage_fields_total",
    "cdi_coverage_fields_covered_total",
    "cdi_aci_alpha_t",
    "cdi_aci_target_alpha",
    "cdi_aci_updates_total",
    "cdi_review_pending",
    "cdi_policy_info",
    "cdi_drift_ks",
    "cdi_drift_psi",
    "cdi_drift_observations",
    "cdi_drift_reference_documents",
)

LabelKey = tuple[str, ...]


def _format_value(value: float) -> str:
    """Render a sample value in a form Prometheus parses."""
    return repr(float(value))


def _escape(value: str) -> str:
    """Escape one label value for the text exposition."""
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _label_text(labels: Sequence[tuple[str, str]]) -> str:
    """Render a label set in sorted order, or nothing when it is empty."""
    if not labels:
        return ""
    body = ",".join(f'{name}="{_escape(value)}"' for name, value in sorted(labels))
    return "{" + body + "}"


@dataclass
class _Metric:
    """One exposition family and its per-label samples."""

    name: str
    help: str
    kind: str
    label_names: LabelKey = ()
    samples: dict[LabelKey, float] = field(default_factory=dict)

    def key(self, values: Mapping[str, str]) -> LabelKey:
        """Return the label tuple for one call, in declared order.

        Raises:
            ValueError: If a declared label is missing or an extra one arrives,
                which would silently create an unqueryable series.
        """
        if set(values) != set(self.label_names):
            raise ValueError(
                f"{self.name} expects labels {self.label_names}, got {tuple(values)}"
            )
        return tuple(str(values[name]) for name in self.label_names)

    def labels(self, **values: str) -> _Child:
        """Return a child bound to one label set."""
        return _Child(self, self.key(values))

    def inc(self, amount: float = 1.0) -> None:
        """Increment an unlabelled counter."""
        self.samples[()] = self.samples.get((), 0.0) + amount

    def set(self, value: float) -> None:
        """Set an unlabelled gauge."""
        self.samples[()] = float(value)

    def clear(self) -> None:
        """Drop every sample, used when an identity gauge changes."""
        self.samples.clear()

    def render(self, lines: list[str]) -> None:
        """Append this family's HELP, TYPE and samples."""
        lines.append(f"# HELP {self.name} {self.help}")
        lines.append(f"# TYPE {self.name} {self.kind}")
        for key in sorted(self.samples):
            labels = list(zip(self.label_names, key, strict=True))
            lines.append(
                f"{self.name}{_label_text(labels)} {_format_value(self.samples[key])}"
            )


@dataclass
class _HistogramState:
    """One label set's bucket counts and totals."""

    counts: list[int] = field(default_factory=list)
    count: int = 0
    total: float = 0.0


@dataclass
class _Histogram(_Metric):
    """A cumulative histogram family; the render step cumulates the buckets."""

    buckets: tuple[float, ...] = ()
    observations: dict[LabelKey, _HistogramState] = field(default_factory=dict)

    def observe(self, value: float, labels: Mapping[str, str] | None = None) -> None:
        """Record one observation in the right label set."""
        key = () if labels is None else self.key(labels)
        state = self.observations.setdefault(
            key, _HistogramState([0] * len(self.buckets))
        )
        # Store non-cumulative per-bucket counts; the render step accumulates
        # them. Adding to every bucket whose bound the value clears would make
        # the stored counts cumulative and double-count on render.
        for index, bound in enumerate(self.buckets):
            if value <= bound:
                state.counts[index] += 1
                break
        state.count += 1
        state.total += float(value)

    def render(self, lines: list[str]) -> None:
        """Append the histogram in the format ``histogram_quantile`` reads."""
        lines.append(f"# HELP {self.name} {self.help}")
        lines.append(f"# TYPE {self.name} {self.kind}")
        for key in sorted(self.observations):
            state = self.observations[key]
            base = list(zip(self.label_names, key, strict=True))
            cumulative = 0
            for boundary, count in zip(self.buckets, state.counts, strict=True):
                cumulative += count
                labels = [*base, ("le", _format_value(boundary))]
                lines.append(
                    f"{self.name}_bucket{_label_text(labels)} "
                    f"{_format_value(cumulative)}"
                )
            labels = [*base, ("le", "+Inf")]
            lines.append(
                f"{self.name}_bucket{_label_text(labels)} {_format_value(state.count)}"
            )
            lines.append(
                f"{self.name}_count{_label_text(base)} {_format_value(state.count)}"
            )
            lines.append(
                f"{self.name}_sum{_label_text(base)} {_format_value(state.total)}"
            )


@dataclass(frozen=True)
class _Child:
    """A metric bound to one label set."""

    metric: _Metric
    key: LabelKey

    def inc(self, amount: float = 1.0) -> None:
        """Increment the bound counter."""
        self.metric.samples[self.key] = self.metric.samples.get(self.key, 0.0) + amount

    def set(self, value: float) -> None:
        """Set the bound gauge."""
        self.metric.samples[self.key] = float(value)


def _counter(name: str, help_text: str, labels: LabelKey = ()) -> _Metric:
    """Build a counter family."""
    return _Metric(name=name, help=help_text, kind="counter", label_names=labels)


def _gauge(name: str, help_text: str, labels: LabelKey = ()) -> _Metric:
    """Build a gauge family."""
    return _Metric(name=name, help=help_text, kind="gauge", label_names=labels)


def _histogram(
    name: str,
    help_text: str,
    labels: LabelKey,
    buckets: tuple[float, ...],
) -> _Histogram:
    """Build a histogram family."""
    return _Histogram(
        name=name,
        help=help_text,
        kind="histogram",
        label_names=labels,
        buckets=buckets,
    )


@dataclass
class Metrics:
    """The service's collectors and the methods that update them.

    Every update is best effort under concurrency (a counter add is not atomic),
    which is the same trade-off D67 records for the shared client counters:
    metrics must never fail or block a request.
    """

    http_requests: _Metric = field(init=False, repr=False)
    http_duration: _Histogram = field(init=False, repr=False)
    documents: _Metric = field(init=False, repr=False)
    schema_valid: _Metric = field(init=False, repr=False)
    extraction_attempts: _Metric = field(init=False, repr=False)
    extraction_retries: _Metric = field(init=False, repr=False)
    llm_calls: _Metric = field(init=False, repr=False)
    llm_tokens: _Metric = field(init=False, repr=False)
    llm_cost_eur: _Metric = field(init=False, repr=False)
    llm_failures: _Metric = field(init=False, repr=False)
    review_tickets: _Metric = field(init=False, repr=False)
    review_verdicts: _Metric = field(init=False, repr=False)
    review_fields: _Metric = field(init=False, repr=False)
    review_escalated: _Metric = field(init=False, repr=False)
    coverage_fields: _Metric = field(init=False, repr=False)
    coverage_covered: _Metric = field(init=False, repr=False)
    aci_alpha: _Metric = field(init=False, repr=False)
    aci_target: _Metric = field(init=False, repr=False)
    aci_updates: _Metric = field(init=False, repr=False)
    review_pending: _Metric = field(init=False, repr=False)
    policy_info: _Metric = field(init=False, repr=False)
    drift_ks: _Metric = field(init=False, repr=False)
    drift_psi: _Metric = field(init=False, repr=False)
    drift_observations: _Metric = field(init=False, repr=False)
    drift_reference_documents: _Metric = field(init=False, repr=False)
    drift_monitor: DriftMonitor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Create every family."""
        self.http_requests = _counter(
            "cdi_http_requests_total",
            "HTTP requests by method, route and status.",
            ("method", "route", "status"),
        )
        self.http_duration = _histogram(
            "cdi_http_request_duration_seconds",
            "HTTP request duration in seconds by method and route.",
            ("method", "route"),
            LATENCY_BUCKETS,
        )
        self.documents = _counter(
            "cdi_documents_total",
            "Documents submitted for extraction, by language and outcome.",
            ("language", "outcome"),
        )
        self.schema_valid = _counter(
            "cdi_schema_valid_total",
            "Extraction attempts that produced a valid record or did not.",
            ("valid",),
        )
        self.extraction_attempts = _counter(
            "cdi_extraction_attempts_total",
            "Provider attempts spent on documents, retries included.",
        )
        self.extraction_retries = _counter(
            "cdi_extraction_retries_total",
            "Correction-loop attempts after the first call.",
        )
        self.llm_calls = _counter(
            "cdi_llm_calls_total",
            "Completion calls, split into live provider calls and replay hits.",
            ("model", "cached"),
        )
        self.llm_tokens = _counter(
            "cdi_llm_tokens_total",
            "Provider tokens by model and direction; replay hits carry none.",
            ("model", "direction"),
        )
        self.llm_cost_eur = _counter(
            "cdi_llm_cost_eur_total",
            "Provider spend in EUR by model; replay hits are free.",
            ("model",),
        )
        self.llm_failures = _counter(
            "cdi_llm_failures_total",
            "Provider calls that raised, by model.",
            ("model",),
        )
        self.review_tickets = _counter(
            "cdi_review_tickets_total",
            "Review tickets opened and completed.",
            ("status",),
        )
        self.review_verdicts = _counter(
            "cdi_review_verdicts_total",
            "Reviewer verdicts by accept, edit or reject.",
            ("action",),
        )
        self.review_fields = _counter(
            "cdi_review_fields_total",
            "Extracted fields entering the queue, by Mondrian stratum.",
            ("stratum",),
        )
        self.review_escalated = _counter(
            "cdi_review_escalated_fields_total",
            "Fields escalated to a reviewer, by Mondrian stratum.",
            ("stratum",),
        )
        self.coverage_fields = _counter(
            "cdi_coverage_fields_total",
            "Reviewed fields with a known outcome, by Mondrian stratum.",
            ("stratum",),
        )
        self.coverage_covered = _counter(
            "cdi_coverage_fields_covered_total",
            "Known-outcome fields the policy covered, by Mondrian stratum.",
            ("stratum",),
        )
        self.aci_alpha = _gauge(
            "cdi_aci_alpha_t",
            "Online accepted-error budget alpha_t.",
        )
        self.aci_target = _gauge(
            "cdi_aci_target_alpha",
            "Accepted-error budget the online controller holds.",
        )
        self.aci_updates = _counter(
            "cdi_aci_updates_total",
            "Completed reviews, split by whether they moved alpha_t.",
            ("updated",),
        )
        self.review_pending = _gauge(
            "cdi_review_pending",
            "Review tickets waiting for a reviewer.",
        )
        self.policy_info = _gauge(
            "cdi_policy_info",
            "Serving bundle identity; exactly one series is active.",
            ("bundle_version", "model"),
        )
        self.drift_ks = _gauge(
            "cdi_drift_ks",
            "Kolmogorov-Smirnov distance from the calibration reference by feature.",
            ("feature",),
        )
        self.drift_psi = _gauge(
            "cdi_drift_psi",
            "Population stability index against the calibration reference by feature.",
            ("feature",),
        )
        self.drift_observations = _gauge(
            "cdi_drift_observations",
            "Inference notes currently inside the rolling drift window.",
        )
        self.drift_reference_documents = _gauge(
            "cdi_drift_reference_documents",
            "Calibration notes behind the committed drift reference.",
        )
        self.drift_monitor = DriftMonitor(load_drift_reference())
        self.drift_reference_documents.set(self.drift_monitor.reference.documents)

    def observe_request(
        self,
        method: str,
        route: str,
        status: int,
        duration_seconds: float,
    ) -> None:
        """Record one HTTP request that reached a route.

        Args:
            method: HTTP method.
            route: Matched route template, so a path parameter does not create
                one series per document.
            status: HTTP status code.
            duration_seconds: Wall-clock time from request to response.
        """
        self.http_requests.labels(
            method=method,
            route=route,
            status=str(status),
        ).inc()
        self.http_duration.observe(
            duration_seconds,
            {"method": method, "route": route},
        )

    def observe_extraction(
        self,
        *,
        language: str,
        succeeded: bool,
        attempts: int,
        calls: Sequence[CallUsage],
        eur_per_usd: float,
    ) -> None:
        """Record one extraction and the provider calls it spent.

        Args:
            language: Document language.
            succeeded: Whether an attempt produced a valid record.
            attempts: Number of provider attempts the document spent.
            calls: The ledger rows appended by this document, replay rows
                included.
            eur_per_usd: Rate used to convert the ledger's USD cost to EUR.
        """
        self.documents.labels(
            language=language,
            outcome="extracted" if succeeded else "failed",
        ).inc()
        self.schema_valid.labels(valid="true" if succeeded else "false").inc()
        self.extraction_attempts.inc(attempts)
        if attempts > 1:
            self.extraction_retries.inc(attempts - 1)
        for call in calls:
            self.llm_calls.labels(
                model=call.model,
                cached="true" if call.cache_hit else "false",
            ).inc()
            if call.failed:
                self.llm_failures.labels(model=call.model).inc()
            if call.prompt_tokens is not None:
                self.llm_tokens.labels(
                    model=call.model,
                    direction="prompt",
                ).inc(call.prompt_tokens)
            if call.completion_tokens is not None:
                self.llm_tokens.labels(
                    model=call.model,
                    direction="completion",
                ).inc(call.completion_tokens)
            if call.cost_usd is not None:
                self.llm_cost_eur.labels(model=call.model).inc(
                    call.cost_usd * eur_per_usd
                )

    def observe_queue(self, fields: Iterable[tuple[str, bool]]) -> None:
        """Count every field a document put in or out of review.

        Args:
            fields: ``(stratum, escalated)`` for each extracted claim.
        """
        for stratum, escalated in fields:
            self.review_fields.labels(stratum=stratum).inc()
            if escalated:
                self.review_escalated.labels(stratum=stratum).inc()

    def observe_review(
        self,
        *,
        actions: Mapping[str, int],
        coverage: Iterable[tuple[str, bool]],
        updated: bool,
        alpha: float,
        target: float,
        pending: int,
    ) -> None:
        """Record one completed review and the budget it left behind.

        Args:
            actions: Verdict counts keyed by ``accept``/``edit``/``reject``.
            coverage: ``(stratum, covered)`` for each field whose outcome the
                review made known.
            updated: Whether the review moved ``alpha_t``.
            alpha: Budget after the review.
            target: Budget the controller holds.
            pending: Tickets still waiting after this review.
        """
        for action, count in actions.items():
            if count:
                self.review_verdicts.labels(action=action).inc(count)
        for stratum, covered in coverage:
            self.coverage_fields.labels(stratum=stratum).inc()
            if covered:
                self.coverage_covered.labels(stratum=stratum).inc()
        self.aci_updates.labels(updated="true" if updated else "false").inc()
        self.aci_alpha.set(alpha)
        self.aci_target.set(target)
        self.review_pending.set(pending)

    def observe_ticket(self, status: str) -> None:
        """Count a ticket transition, ``opened`` or ``completed``."""
        self.review_tickets.labels(status=status).inc()

    def observe_inference(self, features: InferenceFeatures) -> None:
        """Record one request's observable features for drift monitoring.

        The statistics are not computed here: a scrape calls
        :meth:`render`, which refreshes the gauges only when the window
        changed. A request therefore pays one deque append, not five sorts.

        Args:
            features: The feature vector the request produced.
        """
        self.drift_monitor.observe(features)

    def _refresh_drift(self) -> None:
        """Publish the drift gauges for the current window.

        A window that has not warmed up withdraws the series rather than
        publishing a zero: an absent series cannot fire an alert, while a zero
        would claim "no drift" on evidence that does not exist.
        """
        self.drift_observations.set(self.drift_monitor.observations)
        statistics = self.drift_monitor.statistics()
        if not statistics:
            self.drift_ks.clear()
            self.drift_psi.clear()
            return
        for feature, row in statistics.items():
            self.drift_ks.labels(feature=feature).set(row.ks)
            self.drift_psi.labels(feature=feature).set(row.psi)

    def set_policy(
        self,
        *,
        bundle_version: str,
        model: str,
        alpha: float,
        target: float,
    ) -> None:
        """Publish the bundle identity and the budget it currently serves."""
        self.policy_info.clear()
        self.policy_info.labels(bundle_version=bundle_version, model=model).set(1.0)
        self.aci_alpha.set(alpha)
        self.aci_target.set(target)

    def render(self) -> bytes:
        """Return the Prometheus text exposition of every family."""
        self._refresh_drift()
        lines: list[str] = []
        for metric in (
            self.http_requests,
            self.http_duration,
            self.documents,
            self.schema_valid,
            self.extraction_attempts,
            self.extraction_retries,
            self.llm_calls,
            self.llm_tokens,
            self.llm_cost_eur,
            self.llm_failures,
            self.review_tickets,
            self.review_verdicts,
            self.review_fields,
            self.review_escalated,
            self.coverage_fields,
            self.coverage_covered,
            self.aci_alpha,
            self.aci_target,
            self.aci_updates,
            self.review_pending,
            self.policy_info,
            self.drift_ks,
            self.drift_psi,
            self.drift_observations,
            self.drift_reference_documents,
        ):
            metric.render(lines)
        return ("\n".join(lines) + "\n").encode("utf-8")


__all__ = ["CONTENT_TYPE_LATEST", "DECLARED_METRICS", "LATENCY_BUCKETS", "Metrics"]
