# Clinical Document Intelligence

Unstructured ES/EN clinical discharge summaries to validated FHIR R4 resources and CIE-10-ES codes, with a **per-stratum conformal coverage guarantee** (Mondrian Conformal Risk Control + online ACI) and a **human-in-the-loop review policy**.

> **Status: Phases F1–F3 complete (`Gate 1`, `Gate 2`, and `Gate 3` passed; 857 tests green).**
> The synthetic corpus, 7-class degradation engine (extracted as standalone `clinical-degradations`), LLM extraction with mandatory evidence spans + FHIR validation + self-correction, CIE-10-ES retrieval/reranking, replay cache, MLflow tracking (`FO-01`), reconciled local trace ledger + optional Langfuse mirror (`FO-02`), Mondrian CRC over four observable strata, calibrated nonconformity score, decoupled critical/non-critical error budgets, online ACI, review queue, and the offline **Benchmark v1.0** release (`FR-10`, full 200-patient dev split, dataset card, CC-BY-4.0/MIT licences, `uv run benchmark`; the frozen v0.1 slice stays for the CI gate) are implemented and verified.
> **Next:** MLOps & evaluation hardening (`FO-07`–`FO-12`: Prometheus/Grafana and proven drift/coverage alerts, live deploy, Helm/Terraform), and real-text OOD evaluation on CodiEsp (`F4`).

Scope: **one document type** (Discharge Summary, ES/EN) and **four FHIR R4 resources** (`Patient`, `Condition`, `MedicationRequest`, `AllergyIntolerance`).

## Headline Results (`dev` split — 200 patients, 400 ES/EN docs per variant)

![Review volume against critical-field miss on dev](docs/figures/pareto.svg)

### 1. Score & Stratification Ablation (`F3-08`, `α = 0.10`, 37,724 fields, clean + degraded)

Calibrated out-of-fold on the disjoint `calibration` split (600 docs, 5 patient-grouped folds, OOF AUC **0.921**, Brier **0.044**; zero `dev` leakage, €0 via replay cache):

| Policy (`α = 0.10`) | `l/c` review | `l/n` review | Pooled review | `h/c` cov. | `h/n` cov. | `l/c` cov. | `l/n` cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `heuristic-v1` + Mondrian CRC | 63.5% | 23.4% | 11.2% | 93.2% | 93.9% | 89.7% | 88.7% |
| Calibrated score + global threshold | 0.0% | 12.0% | 2.3% | 93.2% | 94.9% | **67.8% (FAIL)** | **84.7% (FAIL)** |
| **Calibrated score + Mondrian CRC** | **21.4%** | **16.7%** | **5.2%** | **93.2%** | **93.9%** | **89.0%** | **88.7%** |

- **Closes the oracle ranking gap:** `low/critical` review drops **63.5% → 21.4%** (label-aware oracle floor: **22.2%**), cutting pooled review in half (**11.2% → 5.2%**) while keeping all four strata above the 85% **Gate 3** floor (`88.7%–93.9%`).
- **Stratification is load-bearing:** Dropping Mondrian collapses `low/critical` coverage to **67.8%** even with a 0.921-AUC calibrated score.

#### Tightening to the `≤ 2%` critical-miss target (`F3-14`, decoupled error budgets)

| Policy | Budget | Degraded review | Critical miss | Non-critical cov. |
|---|---|---:|---:|---|
| `heuristic-v1` + Mondrian CRC | uniform `α = 0.0125` | 75.9% | 0.81% *(39/4,800)* | ≥98.75% *(over-covered)* |
| Calibrated + Mondrian CRC | uniform `α = 0.0075` | 68.1% | 1.46% *(70/4,800)* | ≥99.25% *(over-covered)* |
| **Calibrated + Mondrian CRC (decoupled)** | **`α_crit = 0.0075`, `α_non = 0.10`** | **37.1%** *(26.8% combined)* | **1.46%** *(70/4,800)* | **92.4%** *(93.9% `h/n`, 88.7% `l/n`)* |

Holding `α_non_critical = 0.10` while tightening only `α_critical = 0.0075` keeps `h/c` at **99.4%** and `l/c` at **99.2%** coverage without spending **31.0 pp** of reviewer capacity over-covering non-critical fields.

### 2. Baselines B1–B3 (`F3-06`, degraded `dev`, 95% paired document bootstrap)

| Baseline | Adds | Macro F1 | Field coverage | Critical miss | Review volume | Missing docs |
|---|---|---:|---:|---:|---:|---:|
| **B1** | Zero-shot LLM (`max-retries 0`) | 46.1% `(41.0–50.9)` | 30.1% `(25.5–34.5)` | 76.6% `(72.7–80.7)` | 0.0% | 223 / 400 |
| **B2** | + FHIR validation & self-correction | 79.9% `(77.8–81.6)` | 74.7% `(71.3–77.6)` | 36.1% `(33.0–39.5)` | 0.0% | 43 / 400 |
| **B3** | + Mondrian CRC (`heuristic-v1`, `α = 0.10`) | `= B2` | 85.0% `(82.7–86.9)` | 21.4% `(18.9–24.1)` | 22.4% `(19.3–26.0)` | 43 / 400 |

On `clean` notes, B2/B3 hit **99.8%** Macro F1, **0.0%** critical miss, and **0.0%** review volume.

### 3. Gates 1–3 & Online ACI

- **Gate 1 (`B0`, deterministic regex baseline):** `clean` **90.0%** → `degraded` **72.6%** Macro F1 (**ΔF1 = 17.4 pp**, 95% CI `16.2–18.5` pp ≥ 10 pp; copy-code shortcut `0 / 7,888`; unsupported claims `0.0%` clean / `0.2%` degraded) — **PASS**.
- **Gate 2 (`deepseek/deepseek-flash`, prompt `v1`, `--reasoning off`):** **757/800 (94.6%)** schema-valid (`400/400` clean, `357/400` degraded), Macro F1 **99.8%** `(99.6–99.9)` clean / **79.9%** `(77.8–81.6)` degraded, critical miss **0.0%** / **36.1%** `(33.0–39.5)`, unsupported-claim rate **0.0%** (`0/15,762`) / **5.1%** (`636/12,561`, CI `3.6–6.6` pp), degraded negation accuracy **64.9%** `(60.8–68.7)`. Live cost **€1.24** (`1,069` calls, `0` failures); offline replay **1,069/1,069** cache hits, byte-identical, `traces.json` reconciled — **PASS**.
- **Gate 3 (Mondrian CRC per-stratum coverage ≥ 85% at `α = 0.10`):** all four strata pass (`93.2%`, `93.9%`, `89.0%`, `88.7%`); degradation-class diagnostic (`F3-02`) maps residual blind spots (`capture` 37.6%, `encoding` 50.7%, `lexical` 62.0%, `negation` 75.3%) — **PASS**.
- **Online ACI (`F3-05`, shifted degraded-only stream, 5 × 400 docs = 94,590 fields):** adapts `α_t: 0.100 → 0.030` from review + 10% audit labels alone, holding **94.9%** second-half coverage (`4/4` strata ≥ 90%, `55.3%` review under the stress shift).

### 4. Final golden read (`FR-09`, unsealed once, 240 variants)

Frozen protocol locked before the read; calibration-only score/thresholds; same decoupled `α_crit = 0.0075`, `α_non = 0.10`.

| Variant | Macro F1 | Critical miss after policy | Field review | Note-variant review |
|---|---:|---:|---:|---:|
| clean | 98.8% | 0.0% *(0/1,598)* | 17.2% | 96.7% |
| **degraded** | **77.4%** | **0.8%** *(11/1,427)* | **39.2%** | **100.0%** |
| combined | — | 0.4% *(11/3,025)* | 28.2% | 98.3% |

Raw degraded extraction: 107/120 valid, macro F1 77.4%, critical miss 42.7%, unsupported claims 5.3%; live cost **€0.9078**, replay 331/331 cache hits, 0 live calls, byte-identical. Honest caveat: degraded `high/non_critical` coverage is **80.5%** (95% CI 71.5–87.8%), below its 90% target, because the frozen threshold is 1.0; golden is never gated and nothing was tuned afterwards. Full protocol, strata and caveats: [docs/19-golden-results.md](docs/19-golden-results.md).

## Gotchas & Declared Limitations

- **Synthetic corpus, not real Spanish clinical prose:** The legacy bullet template is short and list-shaped (`125` median tokens vs `334` in CodiEsp; `70.5%` bullet lines vs `8.5%`); V2-08 adds a prose mode with Spanish AEMPS/CIMA generic drug names (`116` tokens, `0.0%` bullets, `0.0` English pharmacy terms per 1,000) but the notes are still 2.9× shorter than CodiEsp. See [docs/10-realism-gap.md](docs/10-realism-gap.md). Real-text coding is measured on CodiEsp (dev: 91.9% table coverage, 70.0% lexical evidencing, 46.3% reranked top-1 of evidenced, 29.8% end to end with an oracle mention) in [docs/13-codesp-ood.md](docs/13-codesp-ood.md); V2-01's hybrid coder improves end-to-end dev micro F1 from 20.0% to 21.9% offline (+1.85 pp, 95% paired document bootstrap CI +0.85 to +2.83) and to **38.1%** with the batched contextual LLM candidate reranker (+18.10 pp, CI +16.06 to +20.11; 1 call/document, replayable offline at EUR 0) in [docs/20-hybrid-codesp.md](docs/20-hybrid-codesp.md).
- **Simulated perfect reviewer:** F3 coverage, Pareto, and ACI assume an escalated field is resolved correctly by the reviewer; real reviewer error lowers coverage outside this model.
- **DeepSeek V4.1 Flash reasoning overhead:** `deepseek/deepseek-flash` defaults to `reasoning=high`, which bloats schema-bound JSON outputs and can hit token caps. Pass `--reasoning off` when running `eval extract`.
- **`golden` split was unsealed once (`FR-09`):** All tuning, ablations, and gates run on `dev` / `calibration`; `golden` (60 patients / 120 docs) was read once with the frozen protocol and is never gated. Result and caveats: [docs/19-golden-results.md](docs/19-golden-results.md).
- **No real patient data:** Synthetic (Synthea) only. Never commit `.env` or PHI.

## Architecture

```text
document (Discharge Summary, ES / EN)
  │
  ├─ [F1 · done]  ingest → flatten → deterministic ES/EN render → 7-class degradation (clinical-degradations)
  ├─ [F2 · done]  segmentation → LLM extraction (evidence spans) → FHIR validation + self-correction → CIE-10-ES coding
  ├─ [F3 · done]  calibrated nonconformity score → Mondrian CRC (4 observable strata) + ACI → human review queue
  ├─ [F4 · plan]  CodiEsp OOD coding · local 7–13B vs frontier · golden run · Benchmark v1.0
  │
  ├─ [measurement plane]  uv run eval (splits, score, coding, codiesp, extract, conformal, ablation, pareto, aci, review, blind-review, golden)
  └─ [observation plane]  MLflow tracking + @production bundle registry (FO-01, FO-03 done) · local trace ledger + Langfuse (FO-02 done) · FastAPI serving + review API + replay demo (FO-04 done) · Compose stack + CI eval gate + GHCR CD (FO-05, FO-06 done) · Prometheus / Grafana / deploy (FO-07–12 next)
```

## Requirements & Installation

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)

```bash
git clone <repo-url>
cd clinical-doc-intelligence
uv sync
```

The degradation engine is also packaged standalone under [`packages/clinical-degradations/`](packages/clinical-degradations/) (`pydantic`-only dependency; `cdi.degrade` is a compatibility shim):

```bash
pip install ./packages/clinical-degradations
pytest packages/clinical-degradations/tests
```

## Usage

### 1. Corpus, splits & baselines

```bash
# Generate deterministic synthetic FHIR corpus (Spain locale, tietai-synthea==1.5.0)
uv run python scripts/generate_data.py --seed 20260101 --population 620 --verify-determinism

# Partition disjoint patient splits (dev / calibration / golden / pool) and render ES/EN variants
uv run eval splits

# Run deterministic B0 baseline on dev (logs to local SQLite MLflow; pass --no-track to skip)
uv run eval --baseline b0 --split-dir data/splits/dev

# Score an existing run or recompute Gate 2 paired bootstrap CIs
uv run eval score --split-dir data/splits/dev --predictions data/runs/llm-dev-deepseek-flash-v1-replay
uv run python scripts/gate2_cis.py --split-dir data/splits/dev --run-dir data/runs/llm-dev-deepseek-flash-v1-replay

# Reproduce B1-B3 baseline table from local runs (paired document bootstrap)
uv run python scripts/baseline_table.py \
  --b1-run data/runs/b1-dev-deepseek-flash-v1 \
  --b2-run data/runs/llm-dev-deepseek-flash-v1-replay \
  --calibration-run data/runs/llm-calibration-deepseek-flash-v1

# Benchmark v1.0: verify the committed release and rebuild its table offline
uv run benchmark        # full dev release, no keys, no cache; see evals/benchmark/README.md
uv run benchmark evals/benchmark/v0.1   # frozen 20-patient CI slice

# Validate/score an external submission and rebuild the public leaderboard
uv run eval submit evals/benchmark/submissions/<slug>
uv run eval leaderboard --check
```

The benchmark leaderboard is published at
<https://gonzalo-cruz.github.io/clinical-doc-intelligence/> (rebuilt by
`.github/workflows/pages.yml` on `main`); the submission and scoring contract
is in [evals/benchmark/EVALUATOR.md](evals/benchmark/EVALUATOR.md).

### 2. LLM extraction, replay cache & tracing

```bash
# Smoke run on 1 clean + 1 degraded twin
DEEPSEEK_API_KEY=... uv run eval extract --split-dir data/splits/dev \
  --model deepseek/deepseek-flash --reasoning off --limit 1

# Full Gate 2 dev run (populates replay cache at $CDI_CACHE_DIR, default data/cache/llm)
DEEPSEEK_API_KEY=... uv run eval extract --split-dir data/splits/dev \
  --model deepseek/deepseek-flash --reasoning off \
  --workers 32 --max-tokens 8192 \
  --run-id llm-dev-deepseek-flash-v1 --out data/runs/llm-dev-deepseek-flash-v1
```

Re-running the same command serves 100% of responses from `data/cache/llm` (`live_calls: 0`, byte-identical predictions, `traces.json` reconciled against `costs.json`). Pass `--no-cache` for uncached sampling runs or `--max-retries 0` for `B1`. To mirror traces into Langfuse, run `uv sync --extra tracing` and set `LANGFUSE_HOST` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` (a local Docker Compose stack is in [ops/langfuse/README.md](ops/langfuse/README.md)).

### 3. CIE-10-ES coding & realism-gap audit

```bash
uv run python scripts/build_coding_index.py --download
uv run eval coding --split-dir data/splits/dev
uv run eval codiesp --split dev     # real-text OOD: coverage, evidencing, top-1/top-5

# V2-01: hybrid dense+BM25, contextual reranker and 2020<->2026 crosswalk
uv pip install -r requirements-dense.txt
uv run python scripts/build_coding_embeddings.py
uv run python scripts/build_crosswalk.py --download
uv run eval codiesp-hybrid --split dev --from-run \
  data/runs/codiesp-dev-deepseek-flash-v1-replay --llm-rerank

# Optional: compare synthetic surface stats against CodiEsp (gitignored)
uv run python scripts/realism_gap.py --download
```

### 4. Conformal contract, ablation, Pareto curve, ACI & review queue (all €0 offline from cache)

```bash
# Mondrian CRC coverage + degradation-class diagnostic + workload policy
uv run eval conformal \
  --split-dir data/splits/dev \
  --predictions data/runs/llm-dev-deepseek-flash-v1-replay \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1 \
  --alpha 0.10

# Three-policy score ablation (heuristic Mondrian vs calibrated global vs calibrated Mondrian)
uv run eval ablation \
  --split-dir data/splits/dev \
  --predictions data/runs/llm-dev-deepseek-flash-v1-replay \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1

# Regenerate Pareto report and docs/figures/pareto.svg (includes decoupled alpha_non_critical=0.10)
uv run eval pareto \
  --split-dir data/splits/dev \
  --predictions data/runs/llm-dev-deepseek-flash-v1-replay \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1 \
  --non-critical-alpha 0.10 \
  --figure docs/figures/pareto.svg

# Online ACI simulation on shifted degraded stream
uv run eval aci \
  --split-dir data/splits/dev \
  --predictions data/runs/llm-dev-deepseek-flash-v1-replay \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1 \
  --variant degraded --epochs 5

# Once-only golden read with calibration-frozen score and thresholds (FR-09)
uv run eval golden \
  --split-dir data/splits/golden \
  --predictions data/runs/llm-golden-deepseek-flash-v1-replay \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1

# Single-document human review queue (accept / edit / reject -> review.{json,md})
uv run eval review \
  --document tests/fixtures/discharge_summary_es.txt \
  --extraction tests/fixtures/extraction_es.json \
  --calibration data/reports/conformal-b0-dev/conformal.json \
  --reviewer alice \
  --decisions decisions.json
```

### 5. Versioned pipeline bundles (MLflow Registry)

```bash
# Package the calibration + model + prompt/schema/terminology identity into a sealed JSON
uv run eval bundle package \
  --calibration data/reports/conformal-llm-dev-deepseek-flash-v1-replay/conformal.json \
  --model deepseek/deepseek-flash \
  --out data/bundles/v1.json

# Register as @candidate, promote after the eval gate, then roll back with one command
uv run eval bundle register --bundle data/bundles/v1.json --alias candidate
uv run eval bundle promote --version 1 --alias production
uv run eval bundle rollback --to 1
uv run eval bundle show --alias production
```

The service resolves `@production` through the registry and stamps
`bundle_version` on every response, so promotion and rollback never edit code.

### 6. Serving API (FO-04)

```bash
# Live mode: extract, review, health. Reads @production from the registry.
uv run uvicorn cdi.serve.app:app --reload

# Quota-safe demo: recorded responses only; a cache miss is a 503, never a call.
CDI_DEMO_MODE=replay CDI_CACHE_DIR=data/cache/llm \
  uv run uvicorn cdi.serve.app:app --port 8000
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/extract` | Note → validated extraction + FHIR record + ranked CIE-10-ES `coding` + review ticket + `alpha_t` (traced `segment → extract → validate → retry → code`) |
| `GET /v1/review` | Pending queue (`?status=pending\|completed\|all`) |
| `GET /v1/review/{id}` | One ticket with its escalated fields and calibration |
| `POST /v1/review` | Accept/edit/reject verdicts → `review.json` + online ACI update |
| `GET /health/live` | Process liveness |
| `GET /health/ready` | Bundle, calibration, client and replay cache readiness |

The app writes its own JSON access line per request (request id, method, path,
status, duration); pass `--no-access-log` to uvicorn to avoid a second, free-text
line. The request boundary maps failures the same way every time: malformed body
or unvalidatable document → 422, oversized document → 413, unknown/duplicate
review → 404/409, missing bundle or key or a replay miss → 503, provider outage
→ 502, request timeout → 504.
`POST /v1/review` accepts optional `audits` (reviewer labels for auto-accepted
fields). Without an audit the review is persisted but `alpha_t` holds, because
only an audited accepted field carries a loss signal into ACI. Online `alpha_t`
is a steering signal, not an actuator: the served thresholds stay the bundle's
frozen quantiles until an offline refit is promoted as a new bundle version.

Live exposure is guarded: `/v1/extract` and `/v1/review` require an API key
(`X-API-Key` or `Authorization: Bearer`) when `CDI_API_KEYS` is set, returning
`401` without one and `403` for an unknown key. Requests are rate limited per
client (`429` + `Retry-After`), and a hard daily EUR cap backed by the FE-08
ledger trips live extraction to `503` with a replay-mode pointer. Live mode
without configured API keys fails closed (readiness `503`); replay mode remains
cache-only and free. The public replay demo keeps no auth because it cannot
spend money.

### 7. Local MLOps stack (Docker Compose, FO-05)

```bash
# Build once, then bring up api + mlflow + prometheus + grafana, waiting for health.
docker compose up -d --build --wait

# Run the degraded-note smoke test: extract -> review verdict -> API restart ->
# verify the review artifact and alpha_t survived on the cdi-data volume.
uv run python scripts/smoke_compose.py
```

The API image is multi-stage and runs as UID/GID `10001` with a read-only root
filesystem, `cap_drop: [ALL]` and `no-new-privileges`. It carries no corpus or
calibration: `bundle-init` seeds the sealed `evals/smoke/bundle.json` into the
MLflow registry under `@production`, and the API resolves it through the
registry exactly as it does elsewhere. The one degraded note is replayed from a
read-only cache mount, so the stack needs no provider key.

| Service | URL | Persists |
|---|---|---|
| `api` | http://127.0.0.1:8000 | Reviews and `alpha_t` in `cdi-data` |
| `mlflow` | http://127.0.0.1:5000 | Bundles, runs and artifacts in `mlflow-data` |
| `prometheus` | http://127.0.0.1:9092 | TSDB in `prometheus-data` |
| `grafana` | http://127.0.0.1:3002 | Dashboards in `grafana-data` (admin/admin by default; local only) |

Ports are overridable (`API_PORT`, `MLFLOW_PORT`, `PROMETHEUS_PORT`,
`GRAFANA_PORT`); 9092/3002 avoid the common 9090/3000 collisions. Langfuse is
opt-in and reuses the stack in `ops/langfuse/`:

```bash
docker compose --profile tracing --env-file ops/langfuse/settings.local up -d
```

The tracing profile publishes the same Langfuse ports as the standalone
`ops/langfuse` stack, so run one or the other (or override its `*_PORT`
variables). The root profile uses project `cdi` and `cdi_langfuse_*` volumes;
the standalone `-f` commands use project `langfuse`, so pick one for a given
dataset instead of expecting shared state. The API mirrors its per-request
`segment → extract → validate → retry → code` spans to Langfuse when
`LANGFUSE_*` keys are set and always merges the local reconciled ledger into
`<CDI_STATE_DIR>/traces.json`; the same profile also receives `uv run eval`
traces from `FO-02`.

`docker compose down` keeps all named volumes; `down -v` is the explicit reset.
Prometheus scrapes `api:8000/metrics` and Grafana boots both CDI dashboards from
`ops/grafana/dashboards/` with no click (FO-07). Pending review tickets and
`alpha_t` live in the persistent transactional store under the `cdi-data`
volume, so `docker compose restart api` keeps both; set `CDI_DATABASE_URL` to
Postgres for multiple API workers or replicas.

### 8. CI eval gate & GHCR publishing (FO-06)

```bash
# Replay the frozen dev benchmark offline; exits 1 when any contract check fails.
uv run eval gate

# Proving the gate red: drop nine degraded predictions from a temp copy.
uv run eval gate --regress-drop 9

# Read the baseline from a live MLflow run and log this gate run back.
uv run eval gate --mlflow-run <production-run-id> \
  --tracking-uri sqlite:///data/mlflow/mlflow.db --track
```

The gate checks schema validity ≥ 90 %, every Mondrian stratum ≥
`1 − alpha − 0.05`, and the degraded harm-weighted miss against the tighter of
a 15 % ceiling and the `@production` baseline + 0.5 pp. `evals/gate/` holds the
contract, the baseline snapshot, and a `replay.lock` fingerprint of the
prediction path: change extraction without cutting a new benchmark release and
the gate goes red with "the committed replay is stale". Exit codes are `0`
green, `1` failed check, `2` the gate could not run. On every push and pull
request `.github/workflows/ci.yml` runs the gate **and** the fault-injected red
gate; only green `main` then publishes an immutable
`ghcr.io/<repo>:<commit-sha>` image. A regression blocks the publish job.

### 9. Telemetry & provisioned dashboards (FO-07)

```bash
# Populate both dashboards from a 50-note replay with simulated verdicts.
uv run python scripts/replay_telemetry.py --up --build

# Reuse an already running stack; keep Prometheus history or start clean.
uv run python scripts/replay_telemetry.py --no-up
uv run python scripts/replay_telemetry.py --up --reset-prometheus
```

The API serves `/metrics` in Prometheus text format. The families group into
three questions: SRE (`cdi_http_requests_total`,
`cdi_http_request_duration_seconds`, 5xx and replay-cache ratios), LLM
(`cdi_llm_calls_total`, tokens, `cdi_llm_cost_eur_total`, retries and
schema validity) and the CDI contract (`cdi_review_fields_total`,
`cdi_review_escalated_fields_total`, `cdi_coverage_fields_covered_total`,
`cdi_aci_alpha_t`, `cdi_review_pending`). A replay hit is counted as a call but
carries no tokens and no cost, so a replay dashboard honestly shows €0/doc and
a 100 % cache-hit ratio.

The replay reads `evals/replay/fixture.json` (50 notes with labels and the
recorded predictions), so it works from a fresh clone with no corpus and no
provider key. If the cache mount is empty, the API reports `not_ready` with the
command that prepares it instead of failing one note at a time. Scrapes and
health probes are excluded from the SRE counters and latency histogram.

Grafana provisions `CDI · SRE & LLM` and `CDI · Contract & Review` from code in
`ops/grafana/`. The replay script asserts both dashboards exist, waits for
Prometheus to scrape the batch, and checks the panel values against the replay
it just sent (50 documents, 186 verdicts, per-stratum coverage, `alpha_t`).
`ops/compose.replay.yml` is the override that swaps the smoke bundle and cache
for the replay fixtures.

### 10. Live public demo on Azure Container Apps (FO-09)

The image published to GHCR runs on a free, scale-to-zero Azure Container Apps
environment. No MLflow server is deployed: `scripts/start_deploy.py` seeds the
committed deploy bundle into a container-local SQLite registry, then starts the
same FastAPI app Compose runs.

**Live demo:** <https://cdi-demo.calmstone-15cbb8f5.spaincentral.azurecontainerapps.io>

The deploy files and the image contents must be on `main` first: commit them,
wait for the `publish-image` job, then run this in Azure Cloud Shell.

```bash
# Deploy from Azure Cloud Shell (the university tenant blocks local az login).
git clone https://github.com/gonzalo-cruz/clinical-doc-intelligence.git
cd clinical-doc-intelligence
export IMAGE="ghcr.io/gonzalo-cruz/clinical-doc-intelligence:$(git rev-parse HEAD)"
# Private package only: a PAT with read:packages. Public package: skip these.
read -rp "GitHub user: " GHCR_USER
read -rsp "GitHub PAT with read:packages: " GHCR_TOKEN; echo
export GHCR_USER GHCR_TOKEN
bash infra/azure/deploy.sh

# Verify the public origin end to end: extract -> evidence spans -> flagged
# review -> accepted verdicts + audited fields -> ACI update.
read -rp "Public https origin: " CDI_DEPLOY_URL
export CDI_DEPLOY_URL
uv run python scripts/smoke_deploy.py
```

The app runs `CDI_DEMO_MODE=replay` with the two visibly degraded notes in
`evals/deploy/notes/` (ES `syn-es-75fd98466ed5040b`, EN
`syn-en-0bd7893c26e1ca8a`). The calibrated bundle auto-accepts most fields and
escalates the low-quality ones, so the public URL exercises both the review
queue and `alpha_t` without a provider key. Readiness (`/health/ready`) gates
traffic, liveness is `/health/live`, and `minReplicas: 0` keeps an idle demo at
EUR 0/month on the Container Apps free grant (`--logs-destination none`, no
Log Analytics workspace). Set `CDI_DATABASE_URL` to a managed Postgres to keep
reviews and `alpha_t` across scale-to-zero restarts; the blank default keeps a
container-local SQLite fallback. Full commands and the Portal fallback are in
[`infra/azure/README.md`](infra/azure/README.md).

### 11. Kubernetes Helm chart on kind (FO-10)

`infra/helm/cdi/` deploys the same image Container Apps runs, with readiness
(`/health/ready`) and liveness (`/health/live`) probes, resource requests and
limits, a ConfigMap for the `CDI_*` settings, an optional provider Secret, an
HPA, a Prometheus Operator `ServiceMonitor` and a `networking.k8s.io/v1`
Ingress. The container is non-root (uid 10001), runs with a read-only root
filesystem and writes only to two `emptyDir` mounts (`/tmp` and `/var/lib/cdi`).

```bash
# Local acceptance: build the image, create/reuse kind, install, upgrade,
# roll back, and check readiness, metrics and the Ingress.
infra/kind/verify.sh

# Or by hand, reusing a loaded image:
kind create cluster --name cdi --config infra/kind/kind-config.yaml
kind load docker-image cdi-api:kind --name cdi
helm upgrade --install cdi infra/helm/cdi -n cdi --create-namespace \
  -f infra/helm/cdi/values-kind.yaml --wait
kubectl -n cdi port-forward svc/cdi 8000:8000
curl -fsS http://127.0.0.1:8000/health/ready
```

The chart enables the HPA by default: pending review tickets and `alpha_t` live
in the shared transactional store (a chart-managed Postgres by default, or
`config.databaseUrl` for a managed one), so replicas share the queue and the
budget. `serviceMonitor.enabled` still needs the Prometheus Operator CRDs. CI
lints the chart and validates both the default and the full-feature render with
`kubeconform` against Kubernetes 1.31 schemas plus the CRDs catalog; the kind
run is local because it needs Docker. Values and upgrade/rollback details are
in [`infra/helm/cdi/README.md`](infra/helm/cdi/README.md).

### 12. Self-hosted model baseline (FR-03)

A 7B open model at 4-bit AWQ served by vLLM, measured on one document with the
same prompt and schema as the frontier run:

```bash
HOSTED_VLLM_API_BASE=http://127.0.0.1:8000/v1 HOSTED_VLLM_API_KEY=local \
uv run python scripts/local_model_setup.py \
    --model hosted_vllm/qwen2.5-7b-instruct-awq \
    --quant "awq-4bit (group 128)" --context 8192 \
    --gpu-memory-utilization 0.90
```

The Colab notebook is `notebooks/fr03_local_model_colab.ipynb`. It prints GPU,
VRAM, quantization, load time and tokens/s as JSON. `docs/14-local-model.md`
explains the model choice, the JSON Schema dialect guided decoders need, and
why peak VRAM is a pool ceiling.

The split run (FR-04) reuses the same wrapper through the normal eval CLI:
`--local-schema` sends the portable dialect, `--no-cache` keeps local calls out
of the replay store, `--workers` lets vLLM batch, and `--timeout 600` covers a
call slower than the 90 s default. The Colab path is
`notebooks/fr04_local_run_colab.ipynb`; `scripts/verify_local_run.py` proves
every dev variant is either predicted or recorded as a failure and that the
prompt contract matches the frontier run.

The local-vs-frontier comparison (FR-05) reads those two runs offline and
writes the acceptance table (hardware, VRAM, quantization, tokens/s, €/doc,
p95, plus field and degradation-class gaps):

```bash
uv run eval local-compare \
    --split-dir data/splits/dev \
    --local-run data/runs/llm-dev-qwen2.5-7b-instruct-awq \
    --frontier-run data/runs/llm-dev-deepseek-flash-v1 \
    --out data/reports/local-vs-frontier
```

See `docs/14-local-model.md` for the result and the €1.50/h GPU assumption.

## Configuration

Copy `.env.example` to `.env` (loaded automatically by `uv run eval`; exported env vars take precedence):

| Variable | Purpose | Status |
|---|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek API key (`deepseek/deepseek-flash`, Gate 2) | Active |
| `GEMINI_API_KEY` / `MISTRAL_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` | Alternative LiteLLM providers | Active / Optional |
| `OLLAMA_HOST` | Local Ollama endpoint | Optional |
| `CDI_MODEL` | Default LiteLLM model override | Active |
| `CDI_CACHE_DIR` | Replay cache directory (default `data/cache/llm`) | Active |
| `CDI_EUR_PER_USD` | Pinned USD→EUR rate in `costs.json` (default `0.92`) | Active |
| `MLFLOW_TRACKING_URI` | MLflow store (default local `data/mlflow/mlflow.db`) | Active (`FO-01`) |
| `LANGFUSE_HOST` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Optional Langfuse trace mirror (`traces.json` always writes locally) | Active (`FO-02`) |
| `CDI_BUNDLE_ALIAS` | Registry alias the service resolves (default `production`) | Active (`FO-03`) |
| `CDI_DEMO_MODE` | Serving mode: `live` calls the provider, `replay` serves the cache only | Active (`FO-04`) |
| `CDI_API_KEYS` / `CDI_API_KEY` | Comma-separated API keys (or one-key fallback) for `/v1/extract`, `/v1/extract/file` and `/v1/review`; required in live mode | Active (`V2-06`) |
| `CDI_RATE_LIMIT_REQUESTS` / `CDI_RATE_LIMIT_WINDOW_SECONDS` | Per-client protected-request limit and window (defaults `60` / `60 s`) | Active (`V2-06`) |
| `CDI_DAILY_SPEND_CAP_EUR` | Hard daily live EUR spend cap from the FE-08 ledger (default `10`; `0` refuses live calls) | Active (`V2-06`) |
| `CDI_REVIEW_DIR` / `CDI_STATE_DIR` | Completed review artifacts / default SQLite state and daily spend store (defaults `data/reviews`, `data/serve`) | Active (`FO-04`) |
| `CDI_DATABASE_URL` | Shared transactional store for pending reviews and `alpha_t` (SQLite or Postgres); blank uses SQLite under `CDI_STATE_DIR` | Active (`V2-05`) |
| `CDI_CODING_INDEX` | CIE-10-ES terminology index for `/v1/extract` coding (`CDI_TERMINOLOGY_PATH` / `CDI_CODE_INDEX` aliases); default `data/external/cie10es/cie10es-2026-index.json` | Active (`V2-07`) |
| `CDI_CODING_TOP_K` / `CDI_TRACE_FILE` | Ranked codes returned per Condition mention (default `5`) / override the local API `traces.json` path (default `<CDI_STATE_DIR>/traces.json`) | Active (`V2-07`) |
| `API_PORT` / `MLFLOW_PORT` / `PROMETHEUS_PORT` / `GRAFANA_PORT` | Host ports for the Compose stack (defaults `8000`, `5000`, `9092`, `3002`) | Active (`FO-05`) |
| `CDI_CACHE_DIR_HOST` | Host cache directory the API container mounts read-only (default `evals/smoke/cache/llm`; the replay override defaults to `data/replay/cache/llm`) | Active (`FO-07`) |
| `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` | Local Grafana login (default `admin`/`admin`; never use on a public host) | Active (`FO-05`) |

## Development

```bash
uv run pytest                  # 915 tests
uv run ruff check .            # lint
uv run ruff format --check .   # format check
```

## Project Layout

```text
src/cdi/
  ingest/      # Synthea discharge-episode filtering & reference-free flattening
  render/      # Deterministic ES/EN templates, seeded variation, Spanish diagnosis labels
  degrade/     # Compatibility shim over packages/clinical-degradations
  extract/     # Extraction schema, criticality weights, B0, LiteLLM extractor (prompt v1), replay cache
  validate/    # Canonical-value parsing, FHIR R4B assembly, bounded self-correction loop
  code/        # CIE-10-ES BM25 + dense hybrid retrieval, contextual reranker, 2020<->2026 crosswalk
  conformal/   # Quality proxy, heuristic & calibrated scores, Mondrian CRC, degradation diagnostic, Pareto, ablation, ACI
  review/      # Single-document human review queue (accept/edit/reject)
  observe/     # Cost/trace ledgers, Prometheus telemetry, optional Langfuse mirror, MLflow bundle registry
  serve/       # FastAPI service, review queue API, replay fallback, online ACI state
  eval/        # Splits, ground-truth scoring, Gate 1 checks, MLflow tracking, CLI (`uv run eval`), baseline table & release evaluator
packages/
  clinical-degradations/  # Standalone pydantic-only 7-class degradation package
evals/benchmark/         # Benchmark v1.0 (full dev) + frozen v0.1 CI slice, dataset card, evaluator (`uv run benchmark`), submissions/ and leaderboard/
evals/smoke/   # Degraded note + replay cache + demo bundle for the Compose smoke test
evals/replay/  # Benchmark-calibrated replay bundle and committed 50-note fixture (FO-07)
evals/deploy/  # Two degraded ES/EN notes, replay cache and bundle shipped in the image (FO-09)
ops/prometheus/  # Local scrape config (alerts are FO-08)
ops/grafana/     # Provisioned Prometheus data source and CDI dashboards (FO-07)
ops/compose.replay.yml  # Replay override for the FO-07 dashboard run
ops/langfuse/  # Local Langfuse 4.x Docker Compose stack (optional tracing profile)
infra/helm/cdi/  # Helm chart: Deployment, probes, limits, ConfigMap/Secret, HPA, ServiceMonitor, Ingress (FO-10)
infra/kind/      # kind cluster config and the local chart verification script (FO-10)
infra/azure/     # Azure Container Apps deploy script and manifest (FO-09)
scripts/       # generate_data.py, realism_gap.py, build_coding_index.py, gate2_cis.py, baseline_table.py, sampling_study.py, smoke_compose.py, smoke_deploy.py, start_deploy.py, prepare_deploy_fixture.py, replay_telemetry.py, local_model_setup.py
notebooks/     # Colab notebook for the self-hosted model measurement (FR-03)
tests/         # Unit & integration test suite (pytest)
docs/          # Spec, evaluation design, decision log (D01–D83), realism-gap study, figures
```

## Documentation

| Doc | Contents |
|---|---|
| [docs/01-project-spec.md](docs/01-project-spec.md) | Architecture, scope (v3), and the four pillars |
| [docs/08-evaluation-design.md](docs/08-evaluation-design.md) | Splits, statistical power, matching rules, and metrics contract |
| [docs/10-realism-gap.md](docs/10-realism-gap.md) | Pre- and post-fix synthetic vs CodiEsp surface comparison |
| [docs/13-codesp-ood.md](docs/13-codesp-ood.md) | CodiEsp out-of-distribution coding: coverage, evidencing, top-1/top-5, synthetic delta |
| [docs/14-local-model.md](docs/14-local-model.md) | Self-hosted 7B baseline: model, quantization, VRAM and tokens/s measurement |
| [docs/15-model-card.md](docs/15-model-card.md) | Model card, risk register, limitations/mitigations, EU AI Act framing |
| [docs/16-blind-review-protocol.md](docs/16-blind-review-protocol.md) | Blind expert review: recruitment, blinding, sampling and locked decision rules |
| [docs/17-harm-weight-rubric.md](docs/17-harm-weight-rubric.md) | Harm-weight rubric and response form for the blind clinical-coder review |
| [docs/18-blind-review-results.md](docs/18-blind-review-results.md) | FR-08 results: proxy ratings, agreement, disagreements and unapplied corrections |
| [docs/19-golden-results.md](docs/19-golden-results.md) | FR-09 final golden run: frozen protocol, once-only numbers, strata and caveats |
| [docs/20-hybrid-codesp.md](docs/20-hybrid-codesp.md) | V2-01 hybrid dense+BM25, ONNX contextual signal, batched LLM candidate reranker and 2020↔2026 crosswalk on CodiEsp dev (+18.10 pp F1, paired CI) |
| [docs/21-coder-scorer.md](docs/21-coder-scorer.md) | V2-03 domain-agnostic coder scorer: zero-shot OOD AUC/Brier and feature design |
| [docs/22-codesp-recalibration.md](docs/22-codesp-recalibration.md) | V2-04 CodiEsp-train recalibration, per-stratum ACI and reviewer-error bound |
| [docs/23-head-to-head.md](docs/23-head-to-head.md) | V2-10 paired CodiEsp + synthetic V2 vs V1 report (F1, AUC/Brier, Pareto, ACI, cost); figure `docs/figures/codesp-pareto.svg` |
| [docs/03-decisions.md](docs/03-decisions.md) | Architecture and methodology decision log (`D01`–`D96`) |
| [docs/00-master-plan.md](docs/00-master-plan.md) | Roadmap, phases, and milestones |
| [docs/04-progress.md](docs/04-progress.md) | Phase-by-phase checklist |
| [evals/benchmark/README.md](evals/benchmark/README.md) | Benchmark v1.0 release: what it contains and how to run the table |
| [evals/benchmark/DATASET_CARD.md](evals/benchmark/DATASET_CARD.md) | Benchmark v1.0 dataset card: composition, provenance, limits, licence, citation |
| [evals/benchmark/EVALUATOR.md](evals/benchmark/EVALUATOR.md) | Evaluator contract: submission format, metrics, frozen-policy scoring, leaderboard ranking |
| [evals/benchmark/submissions/README.md](evals/benchmark/submissions/README.md) | How to submit an external system |

## Citation and licence

If you use the benchmark, cite `CITATION.cff` (Benchmark v1.0, Gonzalo Cruz,
2026, data CC-BY-4.0). Synthetic benchmark data is CC-BY-4.0
([`evals/benchmark/LICENSE`](evals/benchmark/LICENSE)); repository code is MIT
([`LICENSE`](LICENSE)). Zenodo deposit metadata is prepared in `.zenodo.json`;
the DOI is recorded in `CITATION.cff` and `evals/benchmark/v1.0/release.json`
once the deposit mints it.
