# Clinical Document Intelligence (v2.0)

Turn unstructured ES/EN hospital discharge summaries and real Spanish clinical
case reports (text, PDF, or scanned images) into validated **FHIR R4** resources
(`Patient`, `Condition`, `MedicationRequest`, `AllergyIntolerance`) and
official **CIE-10-ES** codes — with a **per-stratum conformal coverage
guarantee** and a human-in-the-loop review policy that meets an error budget at
minimum review volume.

- **Live demo:** <https://cdi-demo.calmstone-15cbb8f5.spaincentral.azurecontainerapps.io>
- **Benchmark leaderboard:** <https://gonzalo-cruz.github.io/clinical-doc-intelligence/>
- **Research paper (8-page PDF):** [`paper/paper.pdf`](paper/paper.pdf) (source: [`paper/paper.tex`](paper/paper.tex))

Synthetic data only. No real patient data or PHI.

---

## The problem

Clinical extraction pipelines usually report one aggregate score and leave the
hard question unanswered: *how wrong can this field be before a clinician has
to look at it?* Plain conformal prediction only guarantees marginal coverage,
which hides critical-field failures inside degraded notes — and synthetic
uncertainty scores calibrated on formatting cues collapse out of distribution
on real clinical prose.

This project treats clinical extraction and coding as a **measured, reviewable
contract**:

- **Scope:** one document type (Discharge Summary, ES/EN) and four FHIR R4
  resources, plus real-text Spanish case-report coding (**CodiEsp**);
- **Grounded extraction:** mandatory verbatim `[start:end]` evidence spans,
  mention-level partial grounding (`250/250` CodiEsp dev docs valid), and
  bounded FHIR self-correction;
- **Hybrid CIE-10-ES coding:** BM25 + multilingual dense embeddings (`RRF`),
  ONNX contextual cross-encoder, batched LLM candidate selector (constrained to
  official codes), and 2020↔2026 Ministerio de Sanidad crosswalk;
- **Conformal risk control:** domain-agnostic uncertainty (`coder-v2`) and
  template-free quality proxy (`ocr-noise-perplexity-v2`) routed through
  **Mondrian Conformal Risk Control** over four observable strata
  (`high/low quality × critical/non-critical`), decoupled error budgets,
  reviewer-error bounds, and per-stratum online **ACI**;
- **Production serving & MLOps:** PDF/OCR ingestion (`POST /v1/extract/file`),
  live coding + `SpanKind.CODE` tracing, API-key auth, per-client rate limiting,
  daily EUR spend circuit breaker, SQLite/Postgres shared state, MLflow
  `@production` bundle registry, Langfuse mirror, Prometheus/Grafana alerts,
  CI eval gate, Helm (`kind`), and Terraform (Azure Container Apps).

## Architecture

```text
Document (Text / PDF / Scanned Image, ES / EN)
  │
  ├─ ingest      PDF/OCR front-end (ocr_confidence → quality proxy) + episode flattening
  ├─ render      deterministic ES/EN templates & V2-08 prose + AEMPS/CIMA drug lexicon
  ├─ degrade     7-class degradation engine (standalone clinical-degradations)
  ├─ extract     segmentation → LLM extraction + verbatim evidence spans + partial grounding
  ├─ validate    Pydantic + fhir.resources → bounded self-correction
  ├─ code        CIE-10-ES BM25 + dense RRF + ONNX + batched LLM reranker + crosswalk
  ├─ conformal   domain-agnostic coder-v2 / calibrated-lr-v1 → Mondrian CRC + per-stratum ACI
  ├─ review      accept / edit / reject queue; audited fields steer alpha_t
  └─ serve       FastAPI API, editorial workbench at /, replay-safe mode, auth & spend guard

Measurement plane: uv run eval (splits, score, codiesp, codiesp-hybrid, codiesp-scorer,
                   codiesp-recalibrate, head-to-head, conformal, pareto, aci, golden, gate)
                   + uv run benchmark (Benchmark v1.0)
Observation & CD:  MLflow tracking & registry · reconciled traces.json + Langfuse ·
                   Prometheus / Grafana alerts · GHCR immutable SHA images ·
                   Azure Container Apps · Helm / kind · Terraform
```

---

## V2 vs V1 Head-to-Head Results (CodiEsp `dev`, 250 real case reports)

All CodiEsp comparisons use paired document bootstraps (`2,000` resamples, seed
`20260101`, 95% percentile intervals) on the 250-document `dev` split. **V1** is
the frozen `FR-14` pipeline (`223/250` schema-valid docs, `2,796` mentions,
BM25 + lexical rerank, synthetic-fitted `calibrated-lr-v1`). **V2** adds
mention-level partial grounding (`250/250` valid docs, `3,184` mentions), hybrid
BM25 + dense RRF + crosswalk + batched LLM candidate reranker, and the
domain-agnostic `coder-v2` scorer recalibrated strictly on `150` disjoint
CodiEsp `train` notes (`0` dev/test leakage). Full report:
[`docs/23-head-to-head.md`](docs/23-head-to-head.md).

![CodiEsp dev: V1 vs V2 review cost](docs/figures/codesp-pareto.svg)

### 1. CodiEsp `dev` end-to-end CIE-10-ES coding (`all` gold scope)

| Match | V1 micro F1 | V2 micro F1 | Δ micro (95% CI) | `p(Δ≤0)` | V1 macro F1 | V2 macro F1 | Δ macro (95% CI) |
|---|---:|---:|---|---:|---:|---:|---|
| Exact | 20.0% | **40.8%** | **+20.79 pp** `[+18.82, +22.72]` | 0.0000 | 17.6% | **36.6%** | **+19.03 pp** `[+16.78, +21.26]` |
| Ancestor | 20.7% | **40.8%** | **+20.11 pp** `[+18.19, +22.04]` | 0.0000 | 18.3% | **36.6%** | **+18.36 pp** `[+16.23, +20.56]` |
| 3-char block | 23.9% | **45.4%** | **+21.58 pp** `[+19.74, +23.47]` | 0.0000 | 21.3% | **41.6%** | **+20.29 pp** `[+18.29, +22.39]` |

- Mention top-1 accuracy rises **20.2% → 29.5%** across all 3,184 mentions; the
  official 2020↔2026 crosswalk resolves **217/217** retired gold instances.
- Reranking is `1` JSON-schema call/document constrained to the context-expanded
  candidate pool (`EUR 0.00026/doc` cached-plus-live, `228 ms/doc`; extraction
  replays from cache at `EUR 0.00`).

### 2. OOD uncertainty scorer & selective automation (`CodiEsp dev`)

| Scorer | Rows | AUC | Brier | Log loss |
|---|---:|---:|---:|---:|
| V1 `calibrated-lr-v1` (synthetic OOF, zero-shot) | 2,796 | 0.445 | 0.755 | 3.336 |
| V2 `coder-v2` (V2-03, synthetic OOF, zero-shot) | 3,184 | 0.693 | 0.202 | 0.708 |
| **V2 `coder-v2` (V2-04, 150 CodiEsp `train` refit)** | 3,184 | **0.895** | **0.119** | **0.346** |
| V2 `coder-v2` (V2-03, **coded mentions only**) | 1,813 | 0.648 | 0.288 | 1.006 |
| **V2 `coder-v2` (V2-04, coded mentions only)** | 1,813 | **0.730** | **0.209** | **0.607** |

Because the V2-01 LLM reranker abstains (`selected_code=None`) on `1,371/3,184`
(`43.1%`) mentions, we report both all-mention and coded-only (`1,813` emitted
codes) rows so discrimination is verified without relying on the abstention flag:

| Policy (`CodiEsp dev`) | Fields | Review volume | Critical miss | Coverage |
|---|---:|---:|---:|---:|
| V1 fail-safe (no CodiEsp threshold) | 2,796 | 100.0% | 0.00% | 100.00% |
| V1 static `calibrated-lr-v1` (`α = 0.10`) | 2,796 | 0.1% | **79.76%** | **20.24% (FAIL)** |
| **V2 recalibrated + Mondrian CRC (`α = 0.10`)** | 3,184 | **71.6%** | **8.57%** | **91.43%** |
| V2 least-review at `≤ 2%` miss (`α = 0.025`) | 3,184 | 89.0% | **1.92%** | **98.08%** |
| V2 deployed policy on **coded mentions only** | 1,813 | **50.1%** *(49.9% auto)* | 15.06% | 84.94% *(69.8% prec.)* |
| V2 coded-only Mondrian CRC (`α = 0.10`, abstentions routed separately) | 1,813 | **63.3%** | **8.71%** | **91.29%** |

- Under reviewer-error sensitivity (`e_r = 0.02 / 0.05`), V2 holds coverage at
  **90.99% / 90.82%** by raising review to **73.6% / 78.6%**.
- Per-stratum online **ACI** reaches **90.4%** exact long-run coverage at
  **70.8%** review in 1 epoch (1-epoch `high/critical` is `89.9%`, a `0.1 pp`
  finite-sample near-miss; 5 epochs pass at `90.4%` / `70.3%` review), whereas
  V1's single budget fails 1-epoch coverage (`89.8%`).

---

## Synthetic Benchmark v1.0 & V2-08 Prose (`dev` & `golden`)

All synthetic primary results use the 200-patient `dev` split (`400` ES/EN docs
per clean/degraded variant).

![Review volume against critical-field miss on synthetic dev](docs/figures/pareto.svg)

### Score, stratification & decoupled budget ablation (`α = 0.10`, 37,724 fields)

Calibrated out-of-fold on the disjoint 600-doc `calibration` split (`5`
patient-grouped folds, OOF AUC **0.921**, Brier **0.044**):

| Policy | `l/c` review | `l/n` review | Pooled review | `h/c` cov. | `h/n` cov. | `l/c` cov. | `l/n` cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `heuristic-v1` + Mondrian CRC | 63.5% | 23.4% | 11.2% | 93.2% | 93.9% | 89.7% | 88.7% |
| Calibrated + global threshold | 0.0% | 12.0% | 2.3% | 93.2% | 94.9% | **67.8% (FAIL)** | **84.7% (FAIL)** |
| **Calibrated + Mondrian CRC** | **21.4%** | **16.7%** | **5.2%** | **93.2%** | **93.9%** | **89.0%** | **88.7%** |

- **Decoupled critical budget (`α_crit = 0.0075`, `α_non = 0.10`):** holds
  degraded critical miss at **1.46%** (`70/4,800`, vs `36.1%` raw B2) at
  **37.1%** degraded review (`26.8%` combined) and **92.4%** non-critical
  coverage — saving `31.0 pp` review over a uniform `0.0075` budget.
- **Baselines B1–B3 (degraded `dev`):** Macro F1 rises **46.1%** (B1 zero-shot,
  `223/400` missing docs) → **79.9%** (B2 + FHIR validation/repair, `43/400`
  missing), while Mondrian CRC (B3) cuts critical miss **36.1% → 21.4%** at
  `22.4%` review. Clean notes hit **99.8%** Macro F1 (`0.0%` critical miss).
- **V2-08 Spanish prose & AEMPS/CIMA lexicon:** eliminates bullet formatting
  (`70.5% → 0.0%`) and English drug-name leakage (`34.0 → 0.0` per 1,000 tokens),
  achieving **99.9%** clean Macro F1 / **0.0%** critical miss at **3.0%** review
  (notes remain `2.9×` shorter than CodiEsp: `116` vs `334` median tokens; see
  [`docs/10-realism-gap.md`](docs/10-realism-gap.md)).
- **Final held-out `golden` read (240 variants, unsealed once):** degraded Macro
  F1 **77.4%**, critical miss after policy **0.8%** (`11/1,427`), field review
  **39.2%**; combined critical miss **0.4%** (`11/3,025`). Degraded
  `high/non_critical` coverage is **80.5%** (95% CI `71.5–87.8%`), reported
  without post-hoc tuning ([`docs/19-golden-results.md`](docs/19-golden-results.md)).
- **Self-hosted 7B baseline (`Qwen2.5-7B-Instruct-AWQ`):** `54.0%` schema-valid,
  `59.6%` clean / `23.5%` degraded Macro F1, `61.7%` clean critical miss —
  reported as a measured capability gap ([`docs/14-local-model.md`](docs/14-local-model.md)).

---

## Research Paper

- **Manuscript PDF:** [`paper/paper.pdf`](paper/paper.pdf) — 8-page ACL-style paper covering controlled ES/EN clinical extraction, decoupled observable Mondrian Conformal Risk Control, hybrid CIE-10-ES 2026 coding transfer on CodiEsp, domain-agnostic `coder-v2` OOD recalibration, per-stratum ACI, and negative controls.
- **LaTeX & drafts:** [`paper/paper.tex`](paper/paper.tex), [`paper/references.bib`](paper/references.bib), [`paper/methods.md`](paper/methods.md), and [`paper/results.md`](paper/results.md).
- **Deterministic figures:** [`paper/figures/`](paper/figures/) (`architecture.svg`, `pareto-synthetic.svg`, `class-diagnostic.svg`, `pareto-codiesp.svg`, `figure_data.json`).

Rebuild figures and PDF locally without provider calls:

```bash
uv run python scripts/paper_figures.py
cd paper && tectonic paper.tex
```

---

## Live Demo & Editorial Workbench

**Live demo:** <https://cdi-demo.calmstone-15cbb8f5.spaincentral.azurecontainerapps.io>

The public Azure Container App runs the FastAPI image in quota-safe replay mode
(`CDI_DEMO_MODE=replay`, no provider key, scales to zero). The workbench at `/`:

- displays the **V2 vs V1 head-to-head ledger** and preloaded ES/EN notes
  (plus a V2-08 Spanish prose / AEMPS-CIMA fixture when exported to
  `evals/deploy/prose_fixture.json`);
- wires **PDF / scanned-image / text upload** to `POST /v1/extract/file`,
  surfacing `ExtractResponse.ingestion` (`source_format`, `engine`, `scanned`,
  `ocr_confidence -> quality_score`) with verbatim evidence highlighting (and
  offline `B0 Regex` fallback for unrecorded custom uploads in replay mode);
- renders `ExtractResponse.coding` ranked **CIE-10-ES** candidates (code,
  official Spanish description, score) beside extracted `Condition` mentions
  along with `trace_id`;
- supports inline **accept / edit / reject** review verdicts and auto-accepted
  spot-audits that update online `alpha_t`.

State on the scale-to-zero demo is ephemeral by default; set `CDI_DATABASE_URL`
to Postgres for durable multi-worker state.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/gonzalo-cruz/clinical-doc-intelligence.git
cd clinical-doc-intelligence
uv sync

# Rebuild and verify the published Benchmark v1.0 table offline
uv run benchmark

# Full test suite, lint, format check, and offline CI eval gate
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run eval gate
```

Run the interactive demo locally from the committed deploy fixture:

```bash
CDI_DEMO_MODE=replay \
CDI_CACHE_DIR=evals/deploy/cache/llm \
uv run python scripts/start_deploy.py
# open http://127.0.0.1:8000
```

### Reproducing V2 CodiEsp & Synthetic Pipelines

```bash
# 1. Synthetic corpus & splits (deterministic, seed 20260101)
uv run python scripts/generate_data.py --seed 20260101 --population 620 --verify-determinism
uv run eval splits

# 2. CIE-10-ES terminology & V2-01 hybrid stack (downloaded locally, never redistributed)
uv run python scripts/build_coding_index.py --download
uv pip install -r requirements-dense.txt
uv run python scripts/build_coding_embeddings.py
uv run python scripts/build_crosswalk.py --download

# 3. V2 CodiEsp evaluation, coder scorer, recalibration & V2 vs V1 head-to-head
uv run eval codiesp-hybrid --split dev --from-run data/runs/codiesp-dev-deepseek-flash-v2 --llm-rerank
uv run eval codiesp-scorer --split dev --from-run data/runs/codiesp-dev-deepseek-flash-v2
uv run eval codiesp-recalibrate
uv run eval head-to-head --resamples 2000 --replay-only

# 4. Benchmark leaderboard verification
uv run eval leaderboard --check
```

The standalone degradation engine lives under
[`packages/clinical-degradations/`](packages/clinical-degradations/) with a
`pydantic`-only dependency surface.

## Serving API & Security

| Endpoint | Purpose |
|---|---|
| `POST /v1/extract` | Note → validated FHIR R4 + `coding` (CIE-10-ES) + review queue + `alpha_t` + `trace_id` |
| `POST /v1/extract/file` | Uploaded `.txt`/`.pdf`/image → OCR ingestion + full pipeline (`ingestion`, `source_text`) |
| `GET /v1/demo-notes` | Preloaded synthetic (degraded/clean/prose) and 5 attributed CodiEsp CC-BY-4.0 cases |
| `GET /v1/variants` | Selectable pipeline variants (`calibrated-mondrian-decoupled` default) |
| `GET /v1/review` / `GET /v1/review/{id}` | Pending or completed review tickets |
| `POST /v1/review` | Accept/edit/reject verdicts + auto-accepted audits → online `alpha_t` update |
| `GET /health/live` / `GET /health/ready` | Liveness and bundle/cache/auth readiness probes |
| `GET /metrics` | Prometheus SRE, LLM cost/tokens, and conformal contract metrics |

Live mode (`CDI_DEMO_MODE=live`) fails closed without `CDI_API_KEYS` (constant-time
`X-API-Key` / `Authorization: Bearer` check), enforces per-client rate limits
(`429` + `Retry-After`), and trips a hard daily EUR spend circuit breaker
(`CDI_DAILY_SPEND_CAP_EUR`, returning `503` with a `replay` pointer). See
[`.env.example`](.env.example) for all configuration variables.

## Limitations and safety

- **Synthetic corpus, not real Spanish clinical prose.** Even with V2-08 prose
  and AEMPS/CIMA generic drug names, synthetic notes are `2.9×` shorter than
  CodiEsp (`116` vs `334` median tokens). See
  [`docs/10-realism-gap.md`](docs/10-realism-gap.md).
- **Simulated reviewer & unvalidated harm weights.** Conformal coverage and
  Pareto curves model a perfect reviewer by default (supplemented in V2-04 by
  empirical `reviewer_error_rate` sensitivity at `e_r = 0.02 / 0.05`). Clinical
  validation of the harm-weight rubric remains pending
  ([`docs/16-blind-review-protocol.md`](docs/16-blind-review-protocol.md)).
- **Residual OOD review cost.** On all CodiEsp dev mentions (`43.1%` reranker
  abstentions), certifying `91.4%` coverage costs `71.6%` review (`89.0%` for
  `≤ 2%` miss); on coded mentions alone, `49.9%` auto-accept at `69.8%` exact
  precision.
- **Held-out golden split was unsealed once.** All tuning uses `dev` /
  `calibration`; `golden` is never gated.
- **No real patient data.** Synthetic (Synthea) + 5 attributed CodiEsp
  (CC-BY-4.0) published case reports for the live demo; full CodiEsp and
  CIE-10-ES archives are downloaded locally.
- **Research prototype.** Not medical guidance, diagnosis, triage, or autonomous
  clinical coding; not an EU AI Act conformity claim
  ([`docs/15-model-card.md`](docs/15-model-card.md)).

## Documentation

| Doc | Contents |
|---|---|
| [paper/paper.pdf](paper/paper.pdf) | Camera-ready 8-page ACL-style paper PDF ([LaTeX source](paper/paper.tex), [BibTeX](paper/references.bib)) |
| [paper/methods.md](paper/methods.md) | Method formulation & contract traceability (`08-evaluation-design.md`) |
| [paper/results.md](paper/results.md) | Results draft, negative controls & full number traceability matrix |
| [docs/01-project-spec.md](docs/01-project-spec.md) | Architecture, scope, and design pillars |
| [docs/08-evaluation-design.md](docs/08-evaluation-design.md) | Splits, statistical power, metrics contract |
| [docs/10-realism-gap.md](docs/10-realism-gap.md) | Synthetic (template & V2-08 prose) vs CodiEsp surface comparison |
| [docs/11-ops-runbook.md](docs/11-ops-runbook.md) | Serving, alerts, bundles, and cost runbook |
| [docs/11-provider-noise.md](docs/11-provider-noise.md) | Temperature-0 provider sampling variance study |
| [docs/13-codesp-ood.md](docs/13-codesp-ood.md) | CodiEsp out-of-distribution coding & ACI results |
| [docs/14-local-model.md](docs/14-local-model.md) | Self-hosted 7B baseline: quantization, VRAM, tokens/s |
| [docs/15-model-card.md](docs/15-model-card.md) | Model card, risk register, limitations, and EU AI Act framing |
| [docs/16-blind-review-protocol.md](docs/16-blind-review-protocol.md) | Blind expert review protocol |
| [docs/17-harm-weight-rubric.md](docs/17-harm-weight-rubric.md) | Harm-weight rubric for clinical review |
| [docs/18-blind-review-results.md](docs/18-blind-review-results.md) | Harm-weight proxy review results and deviations |
| [docs/19-golden-results.md](docs/19-golden-results.md) | Final golden run: frozen protocol, numbers, caveats |
| [docs/20-hybrid-codesp.md](docs/20-hybrid-codesp.md) | V2-01 hybrid BM25+dense, ONNX, LLM reranker & crosswalk |
| [docs/21-coder-scorer.md](docs/21-coder-scorer.md) | V2-03 domain-agnostic OOD coder uncertainty scorer |
| [docs/22-codesp-recalibration.md](docs/22-codesp-recalibration.md) | V2-04 CodiEsp-train recalibration, per-stratum ACI & `e_r` bound |
| [docs/23-head-to-head.md](docs/23-head-to-head.md) | V2-10 V2 vs V1 paired benchmark report |
| [docs/03-decisions.md](docs/03-decisions.md) | Architecture and methodology decision log |
| [evals/benchmark/README.md](evals/benchmark/README.md) | Benchmark v1.0 release contents and offline reproduction |
| [evals/benchmark/DATASET_CARD.md](evals/benchmark/DATASET_CARD.md) | Dataset card: composition, provenance, limits, licence |
| [evals/benchmark/EVALUATOR.md](evals/benchmark/EVALUATOR.md) | Evaluator contract, submission format, and leaderboard ranking |

Operations guides: [Azure Container Apps deploy](infra/azure/README.md),
[Helm chart](infra/helm/cdi/README.md),
[Terraform](infra/terraform/README.md), [Langfuse tracing](ops/langfuse/README.md).

## Citation and licence

If you use the benchmark, cite `CITATION.cff`:

```bibtex
@dataset{cruz2026cdi,
  author    = {Gonzalo Cruz},
  title     = {Clinical Document Intelligence Benchmark v1.0},
  year      = {2026},
  version   = {1.0},
  publisher = {Zenodo},
  url       = {https://github.com/gonzalo-cruz/clinical-doc-intelligence}
}
```

- Repository code: **MIT** — see [`LICENSE`](LICENSE).
- Benchmark data: **CC-BY-4.0** — see
  [`evals/benchmark/LICENSE`](evals/benchmark/LICENSE).
- Zenodo deposit metadata: [`.zenodo.json`](.zenodo.json); the DOI is recorded
  in `CITATION.cff` and `evals/benchmark/v1.0/release.json` once minted.
