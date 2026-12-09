# Clinical Document Intelligence

Clinical discharge summaries (ES/EN) to validated FHIR R4 resources with CIE-10-ES coding, a per-stratum conformal coverage guarantee, and a human-in-the-loop review policy.

> **Status: Phase F1 complete (`Gate 1` passed); Phase F2 complete (`Gate 2` passed 2026-12-07).**
> The deterministic synthetic corpus, 7-class degradation engine, patient-level splits, evaluation harness, `B0` baseline, and offline MLflow tracking are implemented and tested. F2 adds segmentation (`FE-01`), Extraction v0 (`FE-02`: LiteLLM + Gemini, JSON-schema output), mandatory evidence spans (`FE-03`), FHIR validation (`FE-04`), the capped self-correction loop (`FE-05`), CIE-10-ES retrieval and reranking (`FE-06`–`FE-07`), the cost/latency ledger (`FE-08`), the replay cache (`FE-09`), the N=3 sampling study (`FE-10`), the standalone `clinical-degradations` package (`FE-11`), the Gate 2 scoring fixes (`FE-12`), and the prompt-v1 full dev replay (`FE-13`). Gate 2: **757/800 variants schema-valid (94.6 %)**, macro F1 **99.8 % clean / 79.9 % degraded**, critical miss **0.0 % / 36.1 %**, with paired bootstrap CIs. The observation plane is live: MLflow tracking (`FO-01`) and the local trace ledger with an optional Langfuse mirror (`FO-02`). Next: F3's contract is in place — Mondrian CP over four strata, the degradation-class diagnostic, the review queue, the split-level review policy, the online ACI loop, baselines B1–B3, the Pareto curve and the calibrated-score ablation (`F3-08`) are done — culminating in `GT-03`. CodiEsp OOD evaluation (`F4`) and serving/ops (`FO-03`–`FO-12`) are planned.

## Architecture

```
document (Discharge Summary, ES / EN)
  │
  ├─ [F1 · done]  ingest → flatten → deterministic ES/EN render → 7-class degradation
  ├─ [F2 · done]  segmentation → LLM extraction (evidence spans) → FHIR validation + self-correction → CIE-10-ES coding
  ├─ [F3 · next]  Mondrian CP (4 observable strata) + ACI → human review queue
  │
  ├─ [measurement plane]  uv run eval (splits, field P/R/F1, critical-miss, copy-code, Gate 1)
  └─ [observation plane]  MLflow tracking (FO-01 done) · local trace ledger + Langfuse (FO-02 done) · Prometheus / Grafana / CI-CD (planned)
```

Scope (v3): **one document type** (Discharge Summary, Spanish and English) and **four FHIR R4 resources** (`Patient`, `Condition`, `MedicationRequest`, `AllergyIntolerance`).

## Current Progress & Benchmark Results

### Implemented

- **Corpus & schema (`FC-01`–`FC-06`, `FC-13`–`FC-14`):** Pinned `tietai-synthea==1.5.0` (Spain locale, plain R4), discharge-episode filtering, reference-free field flattening, criticality weights, Spanish condition display terms, and deterministic ES/EN templates with seeded variation.
- **Degradation engine (`FC-07`, `FC-08`, `FC-15`):** Seven seeded corruption classes (`capture` split into legible OCR and severe unreadable damage, `layout`, `lexical`, `negation`, `redundancy`, `structural`, `encoding`).
- **Evaluation harness & Gate 1 (`FC-09`–`FC-11`, `GT-01`):** Disjoint patient-level splits (`dev` 200 / `calibration` 300 / `golden` 60 / `pool`), field-level P/R/F1, critical-field weighted miss, grounding and copy-code checks, and deterministic `B0` regex/template baseline.
- **Extraction v0 (`FE-01`–`FE-05`, prompt `v1`):** ES/EN section segmentation, one LiteLLM structured-output call per document with a flat JSON schema, evidence spans that must contain the field's surface form, strict Pydantic validation, a validator that assembles the four-resource FHIR record and rejects invalid output with a named field and reason, and a capped self-correction loop that feeds the named issues back to the model. Prompt `v1` stops reading a product-name strength as a dose and separates negation cues from uncertainty.
- **Coding (`FE-06`–`FE-07`):** CIE-10-ES retrieval over an official checksummed table (BM25), plus a lexical reranker and a coding eval that reports recall and reranked top-1 separately.
- **Replay and cost (`FE-08`–`FE-10`):** A per-call token/euro/millisecond ledger owned by the adapter, a replay cache keyed by model, prompt hash and inputs, and an N=3 sampling study that quantifies provider noise next to the cached numbers.
- **Standalone degradation package (`FE-11`):** The engine extracted to `packages/clinical-degradations` with its own `pydantic`-only distribution, standalone test suite and `cdi.degrade` compatibility shim.
- **Gate 2 scoring and prompt v1 (`FE-12`, `FE-13`, `GT-02`):** Extraction-stage scoring aligned `Condition.code` with the printed display term and canonicalised equivalent timing units and Synthea allergy tags; prompt `v1` removed strength-as-dose extraction. The full dev replay is tracked in MLflow and reproducible offline from the replay cache.
- **Realism-gap audit (`FC-12`):** Measured surface gap against 200 unannotated CodiEsp cases ([docs/10-realism-gap.md](docs/10-realism-gap.md)).
- **Review queue and policy (`F3-01`–`F3-05`):** Mondrian conformal risk control over four observable strata, a coverage-by-degradation-class diagnostic, a single-document review queue (accept/edit/reject), the split-level review workload at the error budget, and the online ACI loop fed by review labels plus a sampled audit — with long-run per-stratum coverage tracked.
- **Baselines, the Pareto curve and the score ablation (`F3-06`–`F3-08`):** B1–B3 on the same dev documents with paired document-bootstrap intervals, the review-volume / critical-miss curve behind the README figure, and a three-policy ablation of the heuristic score against an out-of-fold calibrated score (global and Mondrian thresholds). Reproducible with `uv run eval pareto` and `uv run eval ablation`.
- **Experiment tracking and tracing (`FO-01`, `FO-02`):** Offline-by-default SQLite MLflow logging wired into `uv run eval`; a local per-document trace ledger with an optional Langfuse mirror.

### Gate 1 Baseline (`B0`, `dev` split — 200 patients, 400 ES/EN docs per variant)

| Variant | Macro F1 | Micro F1 | Presence | Critical miss | Weighted miss (clinical) | Grounded | Unsupported claims |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 90.0% | 75.0% | 100.0% | 76.0% | 35.2% | 100.0% | 0.0% |
| `degraded` | 72.6% | 61.5% | 90.9% | 82.9% | 50.1% | 99.8% | 0.2% |

- **Gate 1 (`ΔF1` clean → degraded):** **17.4 pp** (95% paired document bootstrap CI: `16.2` to `18.5` pp; threshold `≥ 10.0 pp`) — **PASS**.
- **Copy-code check (`Condition.code`):** `0` / `7888` codes printed verbatim in notes — **PASS**.

### Gate 2 Extraction (`deepseek/deepseek-flash`, prompt `v1`, `dev` split — 200 patients, 400 ES/EN docs per variant)

95% intervals are a paired document bootstrap over 400 documents (1,000 resamples, seed `20260101`); a document's clean and degraded twins enter each resample together.

| Variant | Schema-valid | Macro F1 | Micro F1 | Critical miss | Weighted miss (clinical) | Grounded | Negation acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 400/400 | 99.8% (99.6–99.9) | 99.8% (99.7–99.9) | 0.0% (0.0–0.0) | 0.2% (0.1–0.2) | 100.0% | — |
| `degraded` | 357/400 | 79.9% (77.8–81.6) | 77.5% (75.2–79.5) | 36.1% (33.0–39.5) | 28.5% (25.6–32.0) | 94.9% (93.4–96.4) | 64.9% (60.8–68.7) |

- **Schema validity:** **757/800 variants (94.6 %)**, threshold `≥ 90.0 %` — **PASS**. All 43 failures are degraded notes.
- **Replay:** 1,069/1,069 calls served from the cache, **0 live calls**, clean/degraded predictions byte-identical, `traces.json` reconciles with `costs.json`.
- **Dose fix:** `doseQuantity` F1 rose from 47.7 % → **99.7 %** clean and 22.4 % → **76.0 %** degraded; clean predictions contain no product-name strength used as a dose.
- **Grounding:** unsupported-claim rate **0.0 % (0/15,762)** clean and **5.1 % (636/12,561)** degraded (95 % paired bootstrap CI `3.6–6.6` pp), reported beside macro/micro F1, not instead of it. The 500 degraded claims at instances the variant does not state sit outside the denominator and already count as fabricated.
- **Run:** `llm-dev-deepseek-flash-v1`, 1,069 calls, 0 provider failures, **EUR 1.24**; MLflow run `87ecec20257c4bb4a4583e37e0e9db4f`.

### Declared Corpus Limitation

The synthetic corpus is a **controlled schema and degradation benchmark**, not realistic Spanish clinical prose. Even after episode filtering and Spanish condition display labels, notes remain short list-shaped summaries (`125` median tokens vs `334` in CodiEsp; `70.5%` bullet lines vs `8.5%`; `0.00` sentence-ending punctuation per 100 tokens vs `4.19`), and Synthea medication names remain US English product strings (`34.0` per 1,000 tokens). See [docs/10-realism-gap.md](docs/10-realism-gap.md) for the full pre- and post-fix comparison.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
git clone <repo-url>
cd clinical-doc-intelligence
uv sync
```

### Standalone packages

The degradation engine is also published as its own distribution,
[`clinical-degradations`](packages/clinical-degradations/): `uv sync` installs
it from the local path, and the repo's `cdi.degrade` is a compatibility shim
over it. It depends only on `pydantic` and is tested without the rest of this
project:

```bash
pip install ./packages/clinical-degradations
pytest packages/clinical-degradations/tests
```

## Usage

### 1. Generate the synthetic corpus

```bash
uv run python scripts/generate_data.py --seed 20260101 --population 620 --verify-determinism
```

Writes FHIR bundles to `data/synthetic/`, per-file hashes to `data/synthetic/manifest.json`, and the corpus digest to `data/corpus-checksum.json`.

### 2. Build splits (`dev`, `calibration`, `golden`, `pool`)

```bash
uv run eval splits
```

Partitions patients disjointly and renders clean and degraded ES/EN variants under `data/splits/`.

### 3. Run the `B0` baseline, score a run, or recompute Gate 2 CIs

```bash
# Run B0 end-to-end on dev (logs to local MLflow by default; pass --no-track to skip)
uv run eval --baseline b0 --split-dir data/splits/dev

# Score an existing prediction directory (logs to MLflow by default)
uv run eval score --split-dir data/splits/dev --predictions data/runs/b0-dev

# Recompute the Gate 2 metric table with paired document-bootstrap CIs
uv run python scripts/gate2_cis.py --split-dir data/splits/dev \
  --run-dir data/runs/llm-dev-deepseek-flash-v1-replay
```

Reports are written as `report.json` and `report.md` under `data/reports/<run-id>/`.

### 4. Measure coding retrieval vs reranking

```bash
# Build the official index once (downloads the pinned workbook), then measure
uv run python scripts/build_coding_index.py --download
uv run eval coding --split-dir data/splits/dev
```

Prints the coding-fixture coverage, BM25 recall@20 and the retrieval and reranked top-1 separately. Reranking only reorders the retrieved pool, so recall is the ceiling.

### 5. Run Extraction v0 (requires a provider key)

```bash
# Smoke run on one clean document and one degraded twin
GEMINI_API_KEY=... uv run eval extract --split-dir data/splits/dev --limit 1

# The default model is gemini/gemini-2.5-flash; override it with CDI_MODEL or --model
CDI_MODEL=gemini/gemini-2.0-flash uv run eval extract --out data/runs/llm-dev
```

Valid predictions are written as a standard run. `schema_validity.json` records
the counts, rate and per-document failures for documents that survive extraction
*and* FHIR validation; `corrections.json` records the self-correction gain and
cost — valid on the first call, recovered by each retry round, documents still
failed at the cap, provider calls and wall-clock seconds. `costs.json` is the
per-attempt ledger: one row per provider call of that run (retries and failures
included) with prompt/completion tokens, USD, EUR and milliseconds, plus the
USD→EUR rate used. A cache hit is a row too, marked `cache_hit` and carrying no
usage, so `live_calls` counts only real spend. Token and cost totals sum only
known values and carry `tokens_complete` / `cost_complete` flags; an unpriced or
unmeasured live call stays `null` and is counted, never treated as free. The
command exits non-zero when the rate is below `--min-valid-rate` (default 0.90).

`traces.json` is the per-document execution ledger: one trace per document
variant with `segment -> extract/retry -> validate` spans and one `llm_call`
span per provider call. Its token and euro totals are reconciled against
`costs.json` before the run is written, and a mismatch aborts the run. The
local ledger needs no key or network. To mirror the same traces into Langfuse,
install the optional extra and set the keys:

```bash
uv sync --extra tracing
LANGFUSE_HOST=https://cloud.langfuse.com \
LANGFUSE_PUBLIC_KEY=pk-... LANGFUSE_SECRET_KEY=sk-... uv run eval extract --limit 1
```

For a fully local server, `ops/langfuse/README.md` has a one-command Docker
Compose stack (Langfuse 4.x, Postgres, ClickHouse, Redis, MinIO) bound to
localhost.

The loop retries twice by default; `--max-retries 0` reproduces the single-call
extraction (the B1 baseline), and the cap is three:

```bash
# Two runs of the same split: score both to get ΔF1 for the loop
uv run eval extract --max-retries 0 --out data/runs/llm-dev-b1
uv run eval extract --max-retries 2 --out data/runs/llm-dev-b2
```

Mistral is a drop-in alternative:

```bash
MISTRAL_API_KEY=... CDI_MODEL=mistral/mistral-medium-latest uv run eval extract --limit 10
```

DeepSeek V4.1 Flash (`deepseek/deepseek-flash`) is the Gate 2 model. It reasons
by default, which is wasteful for schema-bound extraction; `--reasoning off`
disables thinking, and `low` / `high` / `max` set the provider's effort levels:

```bash
# Full dev run used for Gate 2
DEEPSEEK_API_KEY=... uv run eval extract --split-dir data/splits/dev \
  --model deepseek/deepseek-flash --reasoning off \
  --workers 32 --max-tokens 8192 \
  --run-id llm-dev-deepseek-flash-v1 --out data/runs/llm-dev-deepseek-flash-v1
```

Replay cache. `eval extract` caches every provider response under
`$CDI_CACHE_DIR` (default `data/cache/llm`), keyed by model, prompt, response
schema, temperature and any non-default reasoning setting. A second run with
the same split and model serves the recorded text without a provider call; its
predictions are byte-identical, its `costs.json` has `live_calls: 0`, and its
traces are tagged `cache_hit`. The cache does not expire: change the model or
prompt to miss, or delete the entry. `--no-cache` forces live calls (needed for
the uncached sampling study), and `--cache-dir` picks another store.

### 6. Reproduce the realism-gap measurement (optional)

```bash
uv run python scripts/realism_gap.py --download
```

Downloads CodiEsp to `data/external/codiesp/` (gitignored; never committed or redistributed) and compares surface statistics against 200 synthetic Spanish notes.

### 7. Review an extraction (accept, edit, reject)

F3-03 builds the review queue for one document and writes an auditable
`review.json` + `review.md`. The document does not have to belong to a split:
a note, its extraction and a fitted calibration are enough. Synthetic notes
only — never point the queue at real patient data.

```bash
uv run eval review \
  --document tests/fixtures/discharge_summary_es.txt \
  --extraction tests/fixtures/extraction_es.json \
  --calibration data/reports/conformal-b0-dev/conformal.json \
  --reviewer alice \
  --decisions decisions.json
```

Without `--decisions` the command prompts for one verdict per escalated field.
Each field is one of:

- `accept` — the extracted claim is correct;
- `edit` — the claim is wrong; supply `presence` and, unless the corrected
  field is absent, a `value` plus the printed `evidence` quote (a blank quote
  searches the document for the value);
- `reject` — the claim is wrong and no replacement is supplied.

A decisions file is a list (or `{"decisions": [...]}`) of
`resource_type`, `field_path`, `occurrence_index`, `action` and, for an edit,
`presence` / `value` / `evidence`. Every escalated field needs exactly one
verdict; a partial review is refused rather than written. The artifact also
carries the correctness labels ACI consumes (`accept` = correct, `edit` and
`reject` = wrong) and is written under `data/reviews/<review-id>/` by default.
Those labels cover reviewed fields only: auto-accepted fields are not labelled,
so the review artifact is not a coverage measurement.

### 8. Review policy at the error budget

The calibrated thresholds decide what a reviewer sees, so `uv run eval
conformal` also records the workload the policy costs on the evaluated split.
The summary is written into `conformal.json` (`policy`) and a section of
`conformal.md`, and is reproduced from the stored calibration and its `alpha` —
not typed into a document.

| Predictor | Alpha | Fields reviewed | Note variants reviewed | Pooled accepted-error loss |
|---|---:|---:|---:|---:|
| B0 | 0.10 | 8.8 % (3,298 / 37,363) | 27.6 % (221 / 800) | 6.0 % |
| LLM (`deepseek-flash`, prompt v1) | 0.10 | 11.2 % (4,239 / 37,724) | 29.0 % (232 / 800) | 7.6 % |

- **Two workloads.** Fields are the metric; note variants answer how many notes
  a reviewer opens. Clean and degraded text of one source document count as
  two variants, because each is a note a reviewer sees.
- **"Minimum" is conditional.** Per stratum the policy takes the largest
  certified threshold, so among observed-score thresholds this is the least
  review that stays within the budget on the calibration split. It is not a
  label-aware oracle minimum (F3-08) and not a held-out guarantee: the pooled
  accepted-error rate is a measured loss, while the certified bound is the
  calibration table's `(errors + 1) / (n + 1) <= alpha` per stratum.
- **Rerun it** with a tighter budget by changing `--alpha`:

  ```bash
  uv run eval conformal \
    --split-dir data/splits/dev \
    --predictions data/runs/llm-dev-deepseek-flash-v1-replay \
    --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1 \
    --alpha 0.05
  ```

### 9. Online coverage: ACI from review labels

`uv run eval aci` replays a labelled split through the adaptive conformal
inference (ACI) loop. The calibrated policy decides each field; an escalated
field is resolved by the reviewer and is covered after review; a sampled audit
(`--audit-rate`, default 10 %) labels auto-accepted fields. Per window
(`--window`, default 20 notes) the audit estimates the worst stratum's
accepted-error loss and updates

```text
alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - loss_t), 0, 1)
```

The next window refits every stratum's risk-controlled threshold at the new
budget. Loss above target tightens alpha and escalates more; loss below target
spends the budget. A window with no audited field records no loss and leaves
alpha unchanged rather than inventing a zero.

```bash
uv run eval aci \
  --split-dir data/splits/dev \
  --predictions data/runs/llm-dev-deepseek-flash-v1-replay \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1 \
  --variant degraded --epochs 5
```

`--variant degraded` replays only the damaged notes. The calibration split holds
clean and degraded notes, so this is a labelled proxy for a shift the
calibration never saw; it is not a claim that deployment traffic is only
degraded. `--variant both` plays every clean note before the degraded ones.

| Stream | Fields | Final alpha | Long-run coverage (target 90 %) | Strata at target | Review volume |
|---|---:|---:|---:|---:|---:|
| Degraded, 5 × 400 docs | 94,590 | 0.030 | 94.9 % | 4 / 4 | 55.3 % |

Per-stratum long-run coverage: high/critical 91.3 %, high/non-critical 91.3 %,
low/critical 98.3 %, low/non-critical 97.3 %. The loop starts at `alpha = 0.1`
and the first windows pay the adaptation cost: cumulative coverage over the
whole replay is 93.4 %, and the second half — the long-run window the verdict
reads — is 94.9 %.

- **One alpha, the worst stratum.** The controller carries one deployed
  `alpha_t` and reacts to the worst stratum with enough audited fields, not to
  the pooled average. A single stratum cannot drift below target while the pool
  hides it. The cost is visible above: rescuing the drifting high-quality
  strata also tightens the low ones, so 55.3 % of fields are reviewed. That is
  the stress-stream price of one global budget; a per-stratum `alpha_t` is the
  natural next step if the review volume matters.
- **Labels, not oracle leakage.** The controller sees review verdicts on
  escalated fields and audit labels on a sample of accepted fields. The
  long-run and per-stratum coverages are latent measurements on the labelled
  split — the check, not an input.
- **Not a live reviewer.** The simulation resolves every escalated field
  perfectly and draws audit labels from ground truth, the "estimate its update
  on a labelled split" branch D57 allows. A reviewer who accepts a wrong edit
  lowers coverage outside this model.
- The artifact is `data/reports/aci-<run-id>-<variant>/aci.{json,md}`
  (gitignored), with every window's audit counts, observed loss, signal
  stratum and `alpha_t`.

### 10. The Pareto curve: what catching errors costs

![Review volume against critical-field miss on dev](docs/figures/pareto.svg)

`uv run eval pareto` sweeps the review policy and records what each point
buys. The axes are the contract: `x` is fields sent to review over evaluable
fields, `y` is **stated** critical fields still wrong after review. An
escalated wrong field is resolved because review is modelled as perfect, the
same model B3 uses; an absent critical label is not a miss, and a fabricated
claim is a false positive, not a critical miss.

| Policy | Setting | Review volume | Critical miss |
|---|---|---:|---:|
| heuristic-v1 threshold | score ≤ 0.10 | 71.8 % (13,591 / 18,918) | 1.98 % (95 / 4,800) |
| Mondrian CRC | α = 0.0125 | 75.9 % (14,366 / 18,918) | 0.81 % (39 / 4,800) |
| calibrated Mondrian CRC | α = 0.0075 | 68.1 % (12,880 / 18,918) | 1.46 % (70 / 4,800) |
| **calibrated Mondrian CRC (decoupled)** | **α_crit = 0.0075, α_non = 0.10** | **37.1 % (7,028 / 18,918)** | **1.46 % (70 / 4,800)** |
| Mondrian CRC | α = 0.10 (operating point) | 22.4 % (4,239 / 18,918) | 21.40 % (1,027 / 4,800) |
| calibrated Mondrian CRC | α = 0.10 (operating point) | 10.4 % (1,966 / 18,918) | 21.73 % (1,043 / 4,800) |

The α = 0.10 row is F3-06's B3 measurement, reproduced from the sweep. The
heuristic-v1 score is the bottleneck: holding the 2 % critical-miss target costs
about three quarters of the fields, and the per-stratum guarantee does not make
that cheaper on this score. The calibrated line (F3-08) is fitted out-of-fold on
the calibration split from observable field, presence, evidence, document-quality
and cue features; it cuts the 2 %-target workload to 68.1 % and the α = 0.10
operating point to 10.4 % review at a similar miss. That is the lever F3-07
identified, and the ablation shows it closes almost all of the label-aware
ranking gap. The heuristic has no coverage claim; Mondrian is the only curve with
a finite-sample one.

The decoupled row splits the error budget by criticality. A single α spends the
same 0.0075 budget on non-critical fields, so it over-covers them: at the 2 %
critical target the uniform calibrated curve reviews 68.1 % of degraded fields,
while holding `alpha_non_critical = 0.10` and tightening only the critical strata
reviews **37.1 %** at the same 1.46 % critical miss (70 / 4,800) — 31.0 pp of
review capacity not spent on non-critical strata. Combined clean + degraded that
is 26.8 % review (10,128 / 37,724), and pooled non-critical coverage stays above
the 90 % target at 92.4 % (high/non 93.9 %, low/non 88.7 % under its own 90 %
target on this finite split, the same small shortfall D62 reports for the uniform
row). The two budgets are recorded in the calibration artifact; uniform α remains
the default when `--non-critical-alpha` is omitted.

`uv run eval ablation` prints the three-policy comparison behind that reading at
α = 0.10 on the same dev fields: low/critical review falls from 63.5 % to 21.4 %
under the calibrated Mondrian policy (low/non 23.4 % → 16.7 %), against a
label-aware oracle floor of 22.2 %. One pooled global threshold — the ablation's
control — looks cheaper at 2.3 % and reaches the 2 % target at 59.3 % review /
1.94 % miss, but only by dropping low/critical coverage to 67.8 %. The
stratification is load-bearing, and the observable score has essentially
recovered the oracle ranking.

```bash
uv run eval pareto \
  --split-dir data/splits/dev \
  --predictions data/runs/llm-dev-deepseek-flash-v1-replay \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1 \
  --non-critical-alpha 0.10 \
  --figure docs/figures/pareto.svg
```

The command writes `data/reports/pareto-<run-id>-<variant>/pareto.{json,md}`
(gitignored) and the committed SVG. The figure carries four lines: the heuristic
threshold, uniform Mondrian CRC, the uniform calibrated curve and the decoupled
calibrated curve; `--non-critical-alpha` sets the fixed budget on the last one.
The sweep is measured on the degraded variant: the clean curve sits near
(0 %, 0 %) and would flatten the axes. The at-target setting is read off this same
split, so it is an optimistic operating point, not a held-out estimate: the
Mondrian thresholds are fitted on calibration, but the choice of alpha is not.
This is a single-split measurement, not a held-out gate; it does not replace
Gate 3.

## Configuration

Copy `.env.example` to `.env` — the `eval` CLI loads it automatically, and an exported variable still wins — then fill in the provider key you use:

| Variable | Purpose | Status |
|---|---|---|
| `MLFLOW_TRACKING_URI` | MLflow tracking URI (defaults to local `data/mlflow/mlflow.db`) | Active (`FO-01`) |
| `GEMINI_API_KEY` | Primary LLM provider key | Active (`FE-02`) |
| `DEEPSEEK_API_KEY` | DeepSeek platform key (`deepseek/deepseek-flash`, Gate 2) | Active (`FE-13`) |
| `GROQ_API_KEY` | Groq provider key for the provider-neutral client | Optional |
| `MISTRAL_API_KEY` | Mistral API provider key | Active (`FE-02`) |
| `OPENROUTER_API_KEY` | OpenRouter provider key | Optional (`FE-02`) |
| `OLLAMA_HOST` | Local Ollama endpoint (no automatic fallback route yet) | Optional |
| `CDI_MODEL` | Model identifier override | Active (`FE-02`) |
| `CDI_EUR_PER_USD` | Pinned USD→EUR rate in `costs.json` (default `0.92`) | Active (`FE-08`) |
| `CDI_CACHE_DIR` | Replay cache directory (default `data/cache/llm`) | Active (`FE-09`) |
| `LANGFUSE_HOST` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | Optional Langfuse trace mirror; `traces.json` is the offline fallback | Active (`FO-02`, `uv sync --extra tracing`) |
| `CDI_BUNDLE_ALIAS` | MLflow registry alias (`production`) | Planned (`FO-03`) |
| `CDI_DEMO_MODE` | Serving mode (`live` / `replay`) | Planned (`FO-04`) |

## Development

```bash
uv run pytest                  # run test suite
uv run ruff check .            # lint
uv run ruff format --check .   # format check
```

## Project Layout

```text
src/cdi/
  ingest/     # Synthea discharge-episode filtering & reference-free flattening
  render/     # Deterministic ES/EN templates, seeded variation, Spanish diagnosis labels
  degrade/    # 7-class seeded degradation engine (text + physical/capture)
  extract/    # Extraction schema, criticality weights, B0 baseline, LiteLLM extractor (prompt v1)
  validate/   # Canonical-value parsing, FHIR R4B assembly & named validation errors
  eval/       # Splits, ground-truth scoring, copy-code & Gate 1 checks, MLflow tracking, CLI
scripts/      # generate_data.py, realism_gap.py, gate2_cis.py, build_coding_index.py
tests/        # Unit & integration tests (pytest)
docs/         # Architecture spec, decisions, evaluation contract, realism-gap study
```

## Documentation

| Doc | Contents |
|---|---|
| [docs/01-project-spec.md](docs/01-project-spec.md) | Architecture, scope (v3), and the four pillars |
| [docs/08-evaluation-design.md](docs/08-evaluation-design.md) | Splits, statistical power, matching rules, and metrics contract |
| [docs/10-realism-gap.md](docs/10-realism-gap.md) | Pre- and post-fix synthetic vs CodiEsp surface comparison |
| [docs/03-decisions.md](docs/03-decisions.md) | Architecture and methodology decision log |
| [docs/00-master-plan.md](docs/00-master-plan.md) | Roadmap, phases, and milestones |
| [docs/04-progress.md](docs/04-progress.md) | Phase-by-phase checklist |

## Ground Rules

1. **No real patient data.** Synthetic (Synthea) only; never commit `.env` or PHI.
2. **Evaluation is the product.** Gates run on `dev`; `golden` is reported once at the end and never gated.
3. **Scope discipline.** One document type, four FHIR resources, one pipeline.
4. **Ground truth comes from the source record.** Never hand-edit labels or use another LLM as ground truth.
