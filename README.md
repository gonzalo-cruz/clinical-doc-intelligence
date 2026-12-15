# Clinical Document Intelligence

Turn unstructured ES/EN hospital discharge summaries into validated **FHIR R4**
resources (`Patient`, `Condition`, `MedicationRequest`, `AllergyIntolerance`)
and **CIE-10-ES** codes — with a **per-stratum conformal coverage guarantee**
and a human-in-the-loop review policy that meets an error budget at minimum
review volume.

**Live demo:** <https://cdi-demo.calmstone-15cbb8f5.spaincentral.azurecontainerapps.io>

Synthetic data only. No real patient data or PHI.

---

## The problem

Clinical extraction pipelines usually report one aggregate score and leave the
hard question unanswered: *how wrong can this field be before a clinician has
to look at it?* Plain conformal prediction only guarantees marginal coverage,
which hides exactly the failure that matters — critical fields (allergies,
doses, condition codes) inside degraded notes.

This project treats extraction as a **measured, reviewable contract**:

- one document type (Discharge Summary, ES/EN) and four FHIR R4 resources;
- mandatory verbatim evidence spans on every extracted field;
- strict schema + FHIR validation with a bounded self-correction loop;
- a calibrated nonconformity score routed through **Mondrian Conformal Risk
  Control** over four observable strata (`high/low quality ×
  critical/non-critical`) with **decoupled error budgets** and online **ACI**
  from review-queue labels;
- a reproducible synthetic benchmark (**Benchmark v1.0**), real-text CodiEsp
  coding evaluation, a self-hostable 7B baseline, and an offline evaluation
  harness (`uv run eval`, `uv run benchmark`).

## Architecture

```text
Discharge Summary (ES / EN)
  │
  ├─ ingest      generated FHIR corpus → discharge-episode filter → flatten
  ├─ render      deterministic ES/EN templates + seeded variation
  ├─ degrade     7-class degradation engine (clinical-degradations)
  ├─ extract     segmentation → LLM extraction + mandatory evidence spans
  ├─ validate    Pydantic + fhir.resources → bounded self-correction
  ├─ code        CIE-10-ES BM25 retrieval + lexical reranking
  ├─ conformal   calibrated score → Mondrian CRC (4 strata) + online ACI
  ├─ review      accept / edit / reject queue; audited fields feed ACI
  └─ serve       FastAPI API, review workbench UI at /, replay-safe demo mode

Observation & delivery: MLflow tracking + @production bundle registry ·
Langfuse trace mirror · Prometheus / Grafana dashboards and alerts ·
Docker Compose · GitHub Actions CI eval gate + GHCR publishing ·
Azure Container Apps (live demo) · Helm / kind · Terraform
```

The measurement plane (`uv run eval`, `uv run benchmark`) runs deterministically
offline from committed predictions and caches; it sits outside the inference
loop.

## Headline results

All primary results are on the 200-patient `dev` split (400 ES/EN documents per
variant: clean and degraded). Intervals are 95% paired document bootstrap
unless noted.

![Review volume against critical-field miss on dev](docs/figures/pareto.svg)

### Score, stratification and work-policy ablation (`α = 0.10`)

Calibrated out-of-fold on the disjoint 600-document `calibration` split
(5 patient-grouped folds; OOF AUC **0.921**, Brier **0.044**; no `dev`
leakage):

| Policy | `low/critical` review | `low/non-critical` review | Pooled review | `high/critical` cov. | `high/non` cov. | `low/critical` cov. | `low/non` cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Heuristic score + Mondrian CRC | 63.5% | 23.4% | 11.2% | 93.2% | 93.9% | 89.7% | 88.7% |
| Calibrated score + global threshold | 0.0% | 12.0% | 2.3% | 93.2% | 94.9% | **67.8%** | **84.7%** |
| **Calibrated score + Mondrian CRC** | **21.4%** | **16.7%** | **5.2%** | **93.2%** | **93.9%** | **89.0%** | **88.7%** |

- Calibration cuts `low/critical` review from **63.5% → 21.4%** (label-aware
  oracle floor: **22.2%**) and pooled review from **11.2% → 5.2%**.
- Mondrian stratification is load-bearing: dropping it collapses
  `low/critical` coverage to **67.8%** despite the 0.921-AUC score.

Tightening the critical-miss target to `≤ 2%` with decoupled budgets
(`α_crit = 0.0075`, `α_non-critical = 0.10`) keeps critical coverage at
**99.4% (high/crit)** and **99.2% (low/crit)** while holding degraded review at
**37.1%** and non-critical coverage at **92.4%** — compared with 68–76% review
under a uniform budget.

### Baselines B1–B3 (degraded `dev`)

| Baseline | Adds | Macro F1 | Field coverage | Critical miss | Review volume | Missing docs |
|---|---|---:|---:|---:|---:|---:|
| **B1** | Zero-shot LLM (`max-retries 0`) | 46.1% `(41.0–50.9)` | 30.1% `(25.5–34.5)` | 76.6% `(72.7–80.7)` | 0.0% | 223 / 400 |
| **B2** | + FHIR validation & self-correction | 79.9% `(77.8–81.6)` | 74.7% `(71.3–77.6)` | 36.1% `(33.0–39.5)` | 0.0% | 43 / 400 |
| **B3** | + Mondrian CRC (`α = 0.10`) | `= B2` | 85.0% `(82.7–86.9)` | 21.4% `(18.9–24.1)` | 22.4% `(19.3–26.0)` | 43 / 400 |

On clean notes, B2/B3 reach **99.8%** Macro F1, **0.0%** critical miss and
**0.0%** review volume.

### Other headline measurements

- **Extraction vs degradation:** deterministic regex baseline (B0) drops from
  **90.0%** clean to **72.6%** degraded Macro F1 (ΔF1 **17.4 pp**, 95% CI
  16.2–18.5 pp); zero copy-code shortcuts (`0 / 7,888`).
- **Frontier model (`deepseek/deepseek-flash`, prompt v1, reasoning off):**
  **757/800 (94.6%)** schema-valid, Macro F1 **99.8%** clean / **79.9%**
  degraded, unsupported-claim rate **0.0%** / **5.1%** (`636/12,561`), live
  cost **€1.24** for the dev run; offline replay **1,069/1,069** cache hits,
  byte-identical.
- **Online ACI** on a shifted degraded-only stream holds **94.9%** second-half
  coverage (`4/4` strata ≥ 90%) while adapting `α_t: 0.100 → 0.030` from
  review plus 10% audit labels alone.
- **Final held-out golden read** (240 variants, protocol locked before
  unsealing): degraded Macro F1 **77.4%**, critical miss after policy **0.8%**
  (`11/1,427`), field review **39.2%**; combined critical miss **0.4%**. The
  golden degraded `high/non-critical` coverage is **80.5%** (95% CI 71.5–87.8%)
  — an honest below-target caveat, reported and not tuned afterwards.
- **Real-text CodiEsp OOD coding:** dev table coverage **91.9%**, lexical
  evidencing **70.0%**, reranked top-1 of evidenced **46.3%**, end-to-end
  **29.8%** with an oracle mention. The frozen synthetic thresholds do not
  automatically transfer to real Spanish case reports.

Full protocols and caveats: [evaluation design](docs/08-evaluation-design.md),
[golden results](docs/19-golden-results.md), [CodiEsp OOD](docs/13-codesp-ood.md),
[realism gap](docs/10-realism-gap.md).

## Live demo

**Live demo:** <https://cdi-demo.calmstone-15cbb8f5.spaincentral.azurecontainerapps.io>

The public Container App runs the same FastAPI image in quota-safe replay mode
(`CDI_DEMO_MODE=replay`, no provider key, scales to zero). The front page is the
interactive editorial workbench:

- load the preloaded degraded ES or EN discharge summary, or edit a synthetic
  note;
- run extraction and see verbatim evidence-span highlighting alongside FHIR
  fields grouped by resource, with stratum, calibrated score, threshold and
  `AUTO-ACCEPTED` / `REVIEW` badges;
- accept, edit or reject escalated fields inline; audited auto-accepted fields
  update live `alpha_t` and the review status.

State is ephemeral across scale-to-zero; this is a demo, not a durable review
store.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/gonzalo-cruz/clinical-doc-intelligence.git
cd clinical-doc-intelligence
uv sync

# Rebuild and verify the published Benchmark v1.0 table offline
uv run benchmark

# Full test suite, lint and offline evaluation gate
uv run pytest
uv run ruff check .
uv run eval gate

# Validate/score an external submission and rebuild the public leaderboard
uv run eval submit evals/benchmark/submissions/<slug>
uv run eval leaderboard --check
```

The benchmark leaderboard is published at
<https://gonzalo-cruz.github.io/clinical-doc-intelligence/> (rebuilt by
`.github/workflows/pages.yml` on `main`); the submission and scoring contract
is in [evals/benchmark/EVALUATOR.md](evals/benchmark/EVALUATOR.md).

Run the interactive demo locally from the committed deploy fixture:

```bash
CDI_DEMO_MODE=replay \
CDI_CACHE_DIR=evals/deploy/cache/llm \
uv run python scripts/start_deploy.py
# open http://127.0.0.1:8000
```

Regenerate the synthetic corpus and splits (optional, deterministic):

```bash
uv run python scripts/generate_data.py --seed 20260101 --population 620 --verify-determinism
uv run eval splits
```

The standalone degradation engine lives under
[`packages/clinical-degradations/`](packages/clinical-degradations/) and has a
pydantic-only dependency surface.

## Limitations and safety

- **Synthetic corpus, not real Spanish clinical prose.** Notes are short,
  list-shaped Synthea discharge summaries (`125` median tokens vs `334` in
  CodiEsp; `70.5%` bullet lines vs `8.5%`). See
  [docs/10-realism-gap.md](docs/10-realism-gap.md).
- **Simulated perfect reviewer.** Coverage, Pareto and ACI results assume an
  escalated field is resolved correctly; real reviewer error lowers coverage
  outside this model.
- **Held-out golden split is read once.** All tuning uses `dev` /
  `calibration`; the frozen golden read is never gated.
- **No real patient data.** Synthetic (Synthea) only. Never commit `.env`,
  PHI or a real clinical document.
- **Research prototype.** Not medical guidance, diagnosis, triage or
  autonomous clinical coding; not a compliance claim.

## Documentation

| Doc | Contents |
|---|---|
| [docs/01-project-spec.md](docs/01-project-spec.md) | Architecture, scope and design pillars |
| [docs/08-evaluation-design.md](docs/08-evaluation-design.md) | Splits, statistical power, metrics contract |
| [docs/10-realism-gap.md](docs/10-realism-gap.md) | Synthetic vs CodiEsp surface comparison |
| [docs/11-ops-runbook.md](docs/11-ops-runbook.md) | Serving, alerts, bundles and cost runbook |
| [docs/13-codesp-ood.md](docs/13-codesp-ood.md) | CodiEsp out-of-distribution coding results |
| [docs/14-local-model.md](docs/14-local-model.md) | Self-hosted 7B baseline: quantization, VRAM, tokens/s |
| [docs/15-model-card.md](docs/15-model-card.md) | Model card, risk register, limitations and EU AI Act framing |
| [docs/16-blind-review-protocol.md](docs/16-blind-review-protocol.md) | Blind expert review protocol |
| [docs/17-harm-weight-rubric.md](docs/17-harm-weight-rubric.md) | Harm-weight rubric for clinical review |
| [docs/18-blind-review-results.md](docs/18-blind-review-results.md) | Harm-weight review results and deviations |
| [docs/19-golden-results.md](docs/19-golden-results.md) | Final golden run: frozen protocol, numbers, caveats |
| [docs/03-decisions.md](docs/03-decisions.md) | Architecture and methodology decision log |
| [evals/benchmark/README.md](evals/benchmark/README.md) | Benchmark v1.0 release contents and offline reproduction |
| [evals/benchmark/DATASET_CARD.md](evals/benchmark/DATASET_CARD.md) | Dataset card: composition, provenance, limits, licence |
| [evals/benchmark/EVALUATOR.md](evals/benchmark/EVALUATOR.md) | Evaluator contract: submission format, metrics, scoring, leaderboard ranking |
| [evals/benchmark/submissions/README.md](evals/benchmark/submissions/README.md) | How to submit an external system |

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
