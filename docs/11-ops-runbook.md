# Ops runbook — serving, alerts, bundles and cost (FO-12)

> The operational half of Gate O. It answers four questions for the one service
> that exists: what is broken, what to check first, how to roll back, and what a
> request costs. Everything here is run against the committed deploy fixture or
> the public origin; no provider key is needed.
>
> Last verified: **2026-12-12**. The file name is the one O.12 names;
> `docs/11-provider-noise.md` (FE-10) was added later and shares the numeric
> prefix. The live Compose Prometheus listed all four rules `inactive` with both
> scrape targets `up` on that date.

## 1. Topology and endpoints

There are two ways to run the same service. They serve the same bundle format
and the same API; only the registry and the cache location differ.

| | Local Compose | Public demo |
|---|---|---|
| API | `http://127.0.0.1:8000` | <https://cdi-demo.calmstone-15cbb8f5.spaincentral.azurecontainerapps.io> |
| MLflow | `http://127.0.0.1:5000` | container-local SQLite, not exposed |
| Prometheus | `http://127.0.0.1:9092` | not deployed |
| Grafana | `http://127.0.0.1:3002` | not deployed |
| Mode | `CDI_DEMO_MODE=replay` | `CDI_DEMO_MODE=replay` |
| State | `cdi-data` volume | ephemeral, reset on scale-to-zero |
| Cost | €0 | €0 idle, free grant while warm |

All Compose ports are bound to `127.0.0.1`; the public demo is HTTPS only.
The API endpoints that matter during an incident:

| Endpoint | What it tells you |
|---|---|
| `GET /health/live` | Process and event loop are up. No dependency check. |
| `GET /health/ready` | `status`, `demo_mode`, `bundle_version`, `alpha_t`, `pending_reviews`, and the error when not ready. |
| `POST /v1/extract` | The extraction path. `413` too long, `422` rejected document, `502` provider, `503` replay miss or unavailable dependency, `504` request budget. |
| `GET /v1/review?status=pending` | The queue the reviewer sees. `status=all` includes completed tickets. |
| `GET /v1/review/{review_id}` | One ticket with its escalated fields and, after completion, the review artifact. |
| `POST /v1/review` | Reviewer verdicts and optional audits; updates `alpha_t`. |
| `GET /metrics` | The Prometheus exposition the alerts and dashboards read. |
| `GET /docs` | The generated API contract, useful for a quick manual call. |

First five minutes of any incident:

```bash
curl -fsS http://127.0.0.1:8000/health/ready | jq .
curl -fsS http://127.0.0.1:8000/metrics | grep -E 'cdi_(documents_total|http_requests_total|llm_failures_total|review_pending)'
curl -fsS http://127.0.0.1:9092/api/v1/alerts | jq '.data.alerts[] | {name:.labels.alertname,state:.state}'
```

On the public origin, the first request after idle pays the scale-from-zero
cost. A readiness probe answers `503` with `not_ready` while the container
starts; that is not an incident until it persists past the probe budget.

## 2. The four alerts

`ops/prometheus/alerts.yml` is the only alert contract. The thresholds are
deliberate, not round numbers:

| Alert | Severity | Condition | `for` | First question |
|---|---|---|---|---|
| `CoverageBreach` | page | per-stratum rolling coverage < 0.85 | 5m | Is the guarantee being applied outside its calibration population? |
| `QualityProxyDrift` | page | KS > 0.25 on any observable feature | 5m | Did the input change before the labels arrived? |
| `ReviewVolumeSpike` | warn | escalation ratio > 0.5 or `pending > 25` | 5m | Is the queue absorbing the traffic, or is the policy over-escalating? |
| `HighErrorOrLatency` | page | 5xx ratio > 5 % or p95 > 2 s | 2m | Is the service failing, or is the provider/Azure slow? |

The 0.85 line is `1 − alpha − 0.05` at `alpha = 0.1`, which is Gate 3's failure
line. The 0.25 KS threshold sits above the two-sample 95 % critical value for a
50-note window against the 600-note reference (about 0.20) plus the measured
nominal margin. The 5 % / 2 s pair is the SRE SLO the dashboard already draws.
A single scrape is not a shift; that is what `for` buys.

### 2.1 `CoverageBreach` (page, component `contract`)

```promql
sum by (stratum) (rate(cdi_coverage_fields_covered_total[10m]))
  /
sum by (stratum) (rate(cdi_coverage_fields_total[10m]))
```

1. Read the stratum in the alert label: `high/critical`, `high/non_critical`,
   `low/critical` or `low/non_critical`. The four are quality × criticality.
2. Check which bundle is serving: `cdi_policy_info{bundle_version,model}` and
   `/health/ready`. If this started after a promotion, **roll back first**
   (§3.5) and diagnose afterwards.
3. Check `cdi_drift_ks` and the `QualityProxyDrift` section. Coverage falling
   with drift is the expected failure mode; coverage falling without drift is
   more likely a bundle or policy problem.
4. Check the denominator. The rule has no minimum-volume guard: a handful of
   fields in a thin stratum can cross 0.85 without meaning anything. Compare
   `sum by (stratum) (rate(cdi_coverage_fields_total[10m]))` with the usual
   traffic before acting.
5. Do not hand-edit thresholds or the `alpha`. A threshold change is an offline
   refit and a new bundle (D66), not a runtime patch.

### 2.2 `QualityProxyDrift` (page, component `drift`)

```promql
cdi_drift_ks{feature=~"quality_score|low_bucket|token_length|ocr_noise|character_noise|perplexity|es_share"}
```

The alert names the feature. `quality_score` is the proxy itself; `low_bucket`
is the share of low-quality notes; `token_length` tracks note length;
`ocr_noise`, `character_noise` and `perplexity` track the template-free quality
components; `es_share` is the ES/EN mix.

1. Check whether the input changed by design: a new document type, a new
   language mix, a new degradation class or a longer note template.
2. Check the provider path: `cdi_llm_calls_total{cached="true"}` versus live,
   `cdi_llm_failures_total`, and the trace ledger. A drift that coincides with a
   provider or prompt change is a deployment question, not a data question.
3. If the corpus changed for good, rebuild the reference with
   `uv run python scripts/build_drift_reference.py` (it needs the synthetic
   calibration split and corpus checksum), re-run the eval gate and cut a new
   bundle. The reference is committed on purpose; do not regenerate it on the
   serving host.
4. If the change is bad traffic, route it to review and keep the current bundle.
   Drift is an early warning, not proof that the fields are wrong.

### 2.3 `ReviewVolumeSpike` (warn, component `review`)

```promql
sum by (stratum) (rate(cdi_review_escalated_fields_total[10m]))
  /
sum by (stratum) (rate(cdi_review_fields_total[10m]))
  > 0.5
or
cdi_review_pending > 25
```

1. List the queue: `curl -s 'http://127.0.0.1:8000/v1/review?status=pending'`.
2. Check `cdi_aci_alpha_t` and the policy panel. A collapsing `alpha_t` means
   the online controller is tightening after audited auto-accepted errors; more
   fields will escalate until it recovers. That is the intended loop, but it
   needs reviewer capacity.
3. If one stratum dominates, check its quality signals. If all strata rise
   after a promotion, roll back.
4. The public demo has no reviewer and an ephemeral queue. A growing
   `pending_reviews` there is expected under load; it is not a production
   backlog. Scale-to-zero clears it.
5. Escalate to the review lead when the ratio stays above 0.5 for two windows.
   Do not silence the rule to clear the warning.

### 2.4 `HighErrorOrLatency` (page, component `sre`)

```promql
sum(rate(cdi_http_requests_total{status=~"5.."}[5m]))
  /
sum(rate(cdi_http_requests_total[5m])) > 0.05
or
histogram_quantile(
  0.95,
  sum by (le) (rate(cdi_http_request_duration_seconds_bucket[5m]))
) > 2
```

1. Split 5xx by route and status:
   `curl -s localhost:8000/metrics | grep 'cdi_http_requests_total.*status="5'`.
2. `503` on every extraction usually means the bundle alias or the replay cache
   is unavailable. Read `/health/ready`'s `error`; it names the missing piece.
   `503` on a single note in replay mode is a cache miss, not an outage.
3. `502` is the provider; `504` is the request budget (`CDI_REQUEST_TIMEOUT`,
   default 90 s). Check `cdi_llm_failures_total` and the provider status page.
4. A p95 above 2 s with no 5xx is capacity, not failure. The default deployment
   runs one worker, so concurrency queues rather than scales; raise
   `CDI_WORKERS` or replicas only against the shared transactional store.
   Compare with the baseline in §5 before changing anything.
5. On the public origin, confirm whether the revision is cold. A cold start is
   slow but bounded by the readiness probe; a warm p95 above 2 s at
   concurrency 1 is a real regression.
6. Mitigations in order: roll back the bundle, restart the API to re-resolve the
   alias and rebuild the client, reduce concurrency, or switch to replay. Add
   replicas with `CDI_DATABASE_URL` pointing at shared Postgres (V2-05).

## 3. Bundles: promotion, rollback and the restart

The registered bundle is the serving contract. `@candidate` is what is being
evaluated; `@production` is what the service answers with. Both aliases live in
MLflow Registry (`cdi-pipeline` model, `cdi-bundles` experiment). Promotion and
rollback are the same alias move; the CLI names both because an incident should
not need a mental translation.

### 3.1 Inspect before moving anything

```bash
export MLFLOW_TRACKING_URI=sqlite:///$PWD/data/mlflow/mlflow.db
uv run eval bundle show --alias candidate
uv run eval bundle show --alias production
```

`show` verifies the artifact digest and prints `bundle_version`. A digest
mismatch is a hard failure, not a warning: the bytes in the registry no longer
match the bundle's own hash.

### 3.2 Promote after the gate

```bash
uv run eval gate                       # dev replay gate; exit 0 is the pass
uv run eval bundle promote --version 2 --alias production
uv run eval bundle show --alias production
docker compose restart api             # reload the cached alias
curl -fsS http://127.0.0.1:8000/health/ready | jq .bundle_version
```

The gate is the promotion precondition. A failed gate means the candidate does
not ship; a passing gate does not prove the candidate is better, only that it
did not cross a contract line. For Compose, point the eval command at the
running server with `--tracking-uri http://127.0.0.1:5000` if the registry is
the Compose one rather than the local SQLite store.

**The service caches the bundle.** `BundleLoader` resolves the alias on the
first readiness call and keeps it. A promotion takes effect on the next process
start, so the restart is part of the procedure. `refresh()` exists for code that
wants to re-resolve in place; the HTTP app does not call it on every request.
This is also why a rollback is fast and boring: move the alias, restart, confirm
the stamped version.

### 3.3 Verify the served version

Every `/v1/extract` response, the review list and submission responses, and
`/health/ready` carry `bundle_version`. Compare the readiness probe with
`eval bundle show`; if they disagree, the process is still on the old alias or
talks to another registry.

### 3.4 Roll back

```bash
uv run eval bundle rollback --to 1
uv run eval bundle show --alias production
docker compose restart api
curl -fsS http://127.0.0.1:8000/health/ready | jq .bundle_version
```

Rollback is `bundle promote --alias production` under another name. The old
version's bytes are immutable, so this is the same artifact that served before,
not a rebuild. Use it first when a contract alert follows a promotion, then
diagnose.

### 3.5 Public demo: promotion is an image, not an alias

The Container App has no MLflow server. `scripts/start_deploy.py` seeds the
committed `evals/deploy/bundle.json` into a container-local SQLite registry on
every cold start. The alias move there lasts only as long as the replica, so the
durable operation is a new image (and therefore a new `evals/deploy/bundle.json`)
or a redeploy of the previous image. Rollback on Azure is the previous image
SHA, not `eval bundle rollback` in a container that will be recycled. Keep the
two procedures separate.

## 4. Cost caps

The demo is free by construction; a live batch is not. These are the levers, in
order of how hard they bite.

| Lever | Default | What it caps | Where |
|---|---|---|---|
| `CDI_DEMO_MODE=replay` | `replay` in Compose and Azure | Every provider call. A cache miss is `503`, never a paid call. | `CDI_DEMO_MODE` |
| Replay cache | read-only mount | One recorded answer per `(model, prompt, schema, temperature, reasoning)`; reruns are €0. | `CDI_CACHE_DIR` |
| `CDI_REQUEST_TIMEOUT` | 90 s | Wall clock of one extraction, retries included. | `CDI_REQUEST_TIMEOUT` |
| `CDI_LLM_TIMEOUT` | 45 s | One provider call. | `CDI_LLM_TIMEOUT` |
| Self-correction retries | 2 (hard ceiling 3) | Default 3 calls per document, absolute ceiling 4. | `validate.repair` |
| Document size | 200 000 chars | A pathological note is `413` before any call. | `CDI_MAX_DOCUMENT_CHARS` |
| Euro conversion | 0.92 EUR/USD | A pinned planning rate, stamped into each ledger. | `CDI_EUR_PER_USD` |
| Azure replicas | min 0, max 1 | Idle is €0; the free grant covers the warm demo. | `infra/terraform` |
| Azure CPU/memory | 0.25 CPU, 0.5 GiB | Bounds the spend rate when warm. | `container-app` module |
| Log Analytics | 0.1 GB/day, 30 days | Ingestion stays inside the Azure Monitor free grant. | `log_analytics_daily_quota_gb` |
| Provider account limit | external | The last line; the project has already seen a `402 API budget exhausted`. | provider console |

The service enforces a hard daily euro cap (`CDI_DAILY_SPEND_CAP_EUR`) from the
FE-08 live ledger and persists the day's aggregate under `CDI_STATE_DIR`; once
hit, live extraction returns `503` naming replay mode instead of calling the
provider again. The provider account cap is still the outer backstop. Before
any live batch, set `CDI_API_KEYS`, confirm the daily cap and rate limit; after
the batch, read `costs.json` beside the run and compare `cost_eur` with the
budget; the dashboard's `cdi_llm_cost_eur_total / cdi_documents_total` is the
live €/doc view.

Replay is the default for every shared endpoint and needs no API key. If a live
call is needed for a recording, run it locally, not on the demo; live mode
refuses to start ready without `CDI_API_KEYS`.

## 5. Load and latency baseline

`scripts/load_test.py` sends the committed deploy notes to `/v1/extract`,
measures p50/p95/p99 and throughput, and logs the run to the `cdi-load`
experiment. Warm-up requests are sequential and excluded; their total is logged
separately. The loop is closed: `--concurrency` limits requests in flight.

```bash
# Local API (Compose or scripts/start_deploy.py), 60 measured requests.
uv run python scripts/load_test.py --requests 60 --concurrency 4

# Public demo.
uv run python scripts/load_test.py \
  --base-url https://cdi-demo.calmstone-15cbb8f5.spaincentral.azurecontainerapps.io \
  --label live-azure --requests 30 --concurrency 1

# A quick check with no MLflow write.
uv run python scripts/load_test.py --no-track --requests 20
```

Measured on 2026-12-12. Local is this 12-thread host running one uvicorn worker
from `scripts/start_deploy.py`; Azure is the public demo at 0.25 CPU. Both serve
bundle `v1` from the deploy fixture in replay mode.

| Target | Conc. | Requests | p50 | p95 | p99 | Throughput | Errors | Bundle |
|---|---|---|---|---|---|---|---|---|
| local | 1 | 30 | 120 ms | 162 ms | 166 ms | 8.2 req/s | 0 | 1 |
| local | 4 | 60 | 816 ms | 1 256 ms | 1 276 ms | 4.9 req/s | 0 | 1 |
| local | 8 | 60 | 1 574 ms | 2 798 ms | 2 949 ms | 4.8 req/s | 0 | 1 |
| live Azure | 1 | 30 | 822 ms | 922 ms | 976 ms | 1.9 req/s | 0 | 1 |
| live Azure | 4 | 30 | 1 997 ms | 3 800 ms | 3 826 ms | 1.8 req/s | 0 | 1 |

MLflow runs (local store, experiment `cdi-load`):
`c615a943e52048a19ae753532dfc86f1`, `d5276f88ba754faabf330dce64eb5379`,
`fcd4707b936e44d196ff0a242f408b4a`, `f9490ee857e843a28c7d7ed0407f38f9`,
`4b61920373e846d4a71fcc120c72b219`.

Read the table as a capacity statement, not a score:

- **The baseline is one worker.** The review queue and online `alpha_t` now
  live in the transactional store (V2-05), so multiple workers or replicas can
  share them, but these measurements are one uvicorn worker. Local throughput
  flattens near 5 req/s; adding concurrency past 4 only grows p95 until it
  crosses the 2 s alert line at 8.
- **The free tier is one user, not a crowd.** At 0.25 CPU the public app
  sustains about 1.8 req/s; concurrency 4 queues to a 3.8 s p95. That is the
  expected trade for a €0 scale-to-zero demo, not a regression.
- **Sequential is the honest single-user number.** 120 ms locally and 822 ms on
  Azure are what one reviewer sees. A p95 of 2 s means more than one concurrent
  user on the free tier, and the SLO page is correct to fire.
- **Replay, not provider, latency.** These rows measure extraction, validation
  and review-queue construction. A live provider call adds seconds and money and
  is deliberately out of scope for the baseline.

If traffic must exceed this, the order is: raise CPU on the single replica,
share review state so replicas can be added (`FO-11` did the infrastructure, not
the state), then add a queue. Do not raise `max_replicas` while the queue is in
memory.

## 6. The 60-second cold walkthrough

This is DoD #12 in `docs/01-project-spec.md` (the task description calls it
#11; the list has the runbook at #10 and the walkthrough at #12). The definition
used here: **from a cold process and an empty registry to a validated extraction,
an accepted review and a moved `alpha_t`, in under 60 seconds.** It is the same
contract `scripts/smoke_deploy.py` proves against the public origin.

```bash
# Local, from an empty registry and state directory. This is the cold run.
rm -rf /tmp/cdi-walk && mkdir -p /tmp/cdi-walk
PORT=8013 \
MLFLOW_TRACKING_URI=sqlite:////tmp/cdi-walk/mlflow.db \
CDI_DEMO_MODE=replay \
CDI_DEPLOY_BUNDLE=$PWD/evals/deploy/bundle.json \
CDI_CACHE_DIR=$PWD/evals/deploy/cache/llm \
CDI_REVIEW_DIR=/tmp/cdi-walk/reviews \
CDI_STATE_DIR=/tmp/cdi-walk/state \
uv run python scripts/start_deploy.py &

time uv run python scripts/smoke_deploy.py --base-url http://127.0.0.1:8013 --timeout 60
```

Expected, and measured:

| Path | Measured | What it proves |
|---|---|---|
| Cold local process → smoke summary | **6.9 s** | Start, seed `@production`, extract two notes, accept reviews, move `alpha_t`. |
| Warm public origin → smoke summary | **0.8 s** | The same contract on the deployed image. |
| Cold public origin after idle | up to the readiness budget | Scale-from-zero; the first request pays the start. |

The summary must show `demo_mode: replay`, `bundle_version`, two documents,
`spans_verified` counts, `fhir_resources`, `aci_updated: true`, and a final
`alpha_t` that matches `/health/ready`. A clean run exits `0` and leaves
`pending_reviews: 0` because both tickets were accepted.

For the public origin:

```bash
export CDI_DEPLOY_URL=https://cdi-demo.calmstone-15cbb8f5.spaincentral.azurecontainerapps.io
time uv run python scripts/smoke_deploy.py --timeout 120
```

`--timeout 120` is for a scale-to-zero start. If the first run exceeds 60 s but
the second is under a second, the walkthrough passed; the platform was cold, not
the contract.

## 7. Known limits

- **Shared state needs Postgres for durability.** Pending reviews and `alpha_t`
  live in the transactional store; the default SQLite file under
  `CDI_STATE_DIR` survives a process restart on a persistent volume, but
  scale-to-zero or multi-replica deployments need `CDI_DATABASE_URL` pointing
  at a shared Postgres. The Azure blank default keeps the ephemeral SQLite
  fallback; the Helm chart runs Postgres with the HPA on by default (V2-05).
- **Replay is a demo mode.** A cache miss is a `503`; it is not a silent live
  call. Recording a new note needs a local live run.
- **No Alertmanager in Compose.** Prometheus evaluates the rules and shows them
  at `/alerts`; there is no notification receiver. The intended route tree is
  below. Wiring it is one service and one config file when a channel exists.
- **The public replay demo has no auth.** It is cache-only and cannot spend
  money; live mode requires `CDI_API_KEYS`, rate limiting and the daily spend
  breaker, but still do not put real documents or a provider key on a public
  endpoint without a DPIA.
- **The 60-second walkthrough measures a process, not a Docker build.** A cold
  `docker compose up --build` is minutes; image builds belong to CI (FO-06).

## 8. Alertmanager routing

Alertmanager is not deployed, so this is the intended tree rather than a live
config. It uses only the labels the rules already set.

| Labels | Receiver | Cadence |
|---|---|---|
| `severity=page`, `component=contract` | on-call engineer | immediate, repeat 1 h |
| `severity=page`, `component=drift` | on-call engineer | immediate, repeat 1 h |
| `severity=page`, `component=sre` | on-call engineer | immediate, repeat 1 h |
| `severity=warn`, `component=review` | review lead | next working block, repeat 4 h |

```yaml
route:
  receiver: ops-default
  group_by: [alertname, component, stratum]
  routes:
    - matchers: [severity="page"]
      receiver: on-call
      repeat_interval: 1h
    - matchers: [severity="warn"]
      receiver: review-lead
      repeat_interval: 4h
```

Two rules of thumb: a `page` is answered now; a `warn` is answered in the next
review block. Do not inhibit the contract alerts behind the SRE alert — a
coverage breach during an outage is still a coverage breach, and it is what the
next batch will inherit.
