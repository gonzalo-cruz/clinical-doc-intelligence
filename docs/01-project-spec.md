# Project spec — Clinical Document Intelligence v3

An agentic pipeline that turns clinical documents into **validated FHIR resources with CIE-10-ES coding**, and that
**knows when it isn't reliable**: a per-stratum coverage guarantee and a review policy that hits a stated error budget at
minimum human review.

The patterns are the point: **unstructured → validated structured data, measured and reviewed.** That is the universal
enterprise document-AI job (banking, insurance, energy, healthcare).

> **v3 (2026-11-25).** Narrower and more sellable. One document type, four FHIR resources, deterministic templates,
> Mondrian + ACI instead of plain conformal, CodiEsp as real OOD, local-vs-frontier on the same Pareto curve, and a
> published benchmark. The multi-agent v2, the injection/PHI evals and the second document type are **cut** — see D18.

## Positioning

> "I don't sell extraction, I sell the guarantee: how much human review you need to trust the output, and how much it
> costs per document."

## Scope

**In**

- **One document type:** Discharge Summary, in **Spanish and English**.
- **Four FHIR resources:** `Patient`, `Condition`, `MedicationRequest`, `AllergyIntolerance` — which between them carry
  the four things degradation attacks: codes, doses, dates, negations.
- Synthetic data only, labels from the generator's source record — framed honestly as a **controlled schema and degradation benchmark** with a measured realism gap (`10-realism-gap.md`, D27), not realistic Spanish clinical prose.
- A **deterministic** corpus pipeline: pinned `tietai-synthea` → discharge-episode filtering → reference-free flattening → deterministic templates with Spanish condition display terms + **seeded variation** → clinical noise (Spanish abbreviations, broken tables, OCR).
- Per-stratum conformal (Mondrian) + ACI + a diagnostic by degradation class.
- Evidence spans on every field; strict schema validation; lightweight model card.
- CIE-10-ES via retrieval + reranking, hierarchy-aware metrics.
- CodiEsp as **out-of-distribution** coding validation.
- Local open model vs frontier API on the **same** review-volume/error curve.
- One FastAPI service, one CLI entry point (`uv run eval`), and an **end-to-end MLOps plane (`FO`)**: MLflow experiment tracking + versioned bundle registry, Langfuse LLM tracing, Prometheus/Grafana monitoring (SRE + rolling per-stratum coverage + ACI `α_t` + quality-proxy KS/PSI drift with proven-red alerts), CI eval gate + GHCR CD, live public cloud deploy, and Helm (`kind`) + Terraform (Azure Container Apps) IaC.

**Out**

- Real patient data, EHR integration, a full FHIR server.
- A second document type; more than four resources.
- Fine-tuning; a UI beyond the review queue.
- Multi-agent orchestration (cut in v3).
- Document-borne injection and PHI re-identification evals (cut in v3 — they need separate security work).
- Redistributing any public clinical corpus.

## Architecture

```
document (ES / EN)
  │
  ├─ segmentation              sections
  ├─ extraction                LLM + JSON-schema → FHIR draft
  │     └─ evidence span per field (mandatory)
  ├─ validation                Pydantic + fhir.resources
  │     └─ errors → self-correction (capped)
  ├─ coding                    CIE-10-ES retrieval + reranking
  ├─ conformal                 Mondrian over 4 observable strata (+ ACI)
  │     └─ review policy: error budget at minimum review volume
  ├─ review queue              accept / edit / reject (feeds online ACI α_t)
  │
  ├─ [observation & ops plane] MLflow (experiments + @production bundle registry) ·
  │                            Langfuse (per-doc spans/cost) · Prometheus + Grafana
  │                            (SRE + rolling coverage + quality-proxy drift alerts) ·
  │                            Docker/Compose · GHCR CD · Render/Fly · Helm + Terraform
  └─ [measurement plane]       field F1 · critical miss · coverage · Pareto ·
                               grounding · €/doc · OOD · local vs frontier
```

**Neither the measurement plane nor the observation plane sits inside the inference loop.** Whatever path the pipeline takes, evaluation sees `(document, artifacts, cost, latency)` deterministically, and telemetry/tracing degrade gracefully when offline.

## The four pillars

### Pillar 1 — A corpus that bites, without circularity

The corpus is **rendered deterministically** from the structured record: labels come from the source, never from another
LLM. Templates carry **seeded variation** (template families, section order, abbreviation choices) so the task can't be
memorised.

Seven degradation classes, each seeded and manifested:

| Class | Corruptions | Victims |
|---|---|---|
| Capture | render→OCR round-trip, skew, contrast | codes, doses, dates |
| Layout | table flattening, column bleed | medication tables |
| Lexical | Spanish abbreviations (HTA, DM2, c/8h), ES/EN switching | conditions, allergies |
| Negation / uncertainty | "niega", "posible", "descartar" | conditions |
| Redundancy / conflict | duplicated sections, contradictions | current meds |
| Structural loss | section drop, truncation | whole-resource recall |
| Encoding | mojibake, non-ASCII damage | names, units |

### Pillar 2 — Abstention as a statistical contract

Plain conformal gives **marginal** coverage, which hides the failure the project is about. So:

- **Mondrian CP over 4 observable strata** — `quality bucket (2) × criticality (2)`, fields pooled. The quality bucket
  comes from a **cheap observable proxy**, never from the degradation class (unobservable in production).
- **Diagnostic by degradation class** — a table showing *where* marginal coverage would break. Not a guarantee; a result.
- **ACI** fed by review-queue labels — the only mechanism that handles unobserved shift.

See `08-evaluation-design.md` for the protocol, the power calculation and the traps.

### Pillar 3 — Grounding, validation, documentation

- **Evidence spans mandatory** → groundedness and unsupported-claim rate.
- **Strict schema validation** — Pydantic + `fhir.resources`, errors fed back to the model.
- **Model card + light risk register** (EU AI Act framing). Clinical coding support is high-risk; document intended use,
  limits and mitigations. **Do not claim compliance** — claim that it is designed to be defensible.

### Pillar 4 — Spanish, OOD, and sovereignty

- **CIE-10-ES by retrieval + reranking**, hierarchy-aware metrics (exact / parent / sibling, top-k).
- **CodiEsp as real OOD** — clinical case reports in Spanish, real codes. It measures the **coding step** on real text,
  not the full pipeline; say so.
- **Local vs frontier on the same curve** — a 7–13B quantized open model (self-hostable on commodity hardware) against
  an API model, at equal error budget: review volume, €/doc, p95, tokens/s. Report the gap; don't claim parity.
- **Do not claim "first"** — CodiEsp (CLEF eHealth 2020) already covers Spanish clinical coding. The claim is *LLM-era,
  degradation-conditioned, with a coverage guarantee*.

## Data strategy

1. Generate with **`tietai-synthea`**, pinned and seeded.
2. Filter each bundle to the **discharge episode** (active problem list + encounter-scoped meds/allergies) at record construction, *before* flattening (D28).
3. Flatten FHIR → one row per field (ground truth). Keep it independent of the resource graph so the evaluation doesn't inherit the generator's modelling choices (D24).
4. Render templates (ES/EN) using **condition display terms** (top 30–50 Spanish table, English display fallback — never bare codes) with **seeded variation**; assert that every critical field appears in its expected form.
5. Degrade with the seven classes, seeded, with a manifest.
6. Split: **dev 200** (gates) · **calibration 300** (quantiles) · **golden 60** (reported once) · pool.
7. **Realism-gap study** against public non-PHI text (`10-realism-gap.md`, CodiEsp background cases) — comparison only, never redistributed, rerun after episode/display fixes.

## Metrics (the deliverable)

| Metric | Detail |
|---|---|
| Field-level P/R/F1 | per resource per field; per-field table, never only micro |
| **Critical-field weighted miss** | harm weights: critical 5 (allergy, dose/frequency, condition code) · important 3 (drug name, onset, DOB) · contextual 1 (sex, name); two alternative weightings tested |
| **Coverage per stratum** | Mondrian, pooled within stratum, cluster bootstrap CI; a per-stratum CI wider than ±10 pp is descriptive |
| Coverage by degradation class | diagnostic table |
| **Review volume @ error budget** | % fields **and** % documents to hold ≤2% critical miss |
| **Pareto curve** | heuristic vs calibrated vs Mondrian — the README figure |
| Groundedness / unsupported-claim rate | span contains the expected surface form (display term for conditions)? |
| Coding accuracy | exact / parent / sibling, top-1 and top-5 |
| **OOD coding (CodiEsp)** | diagnosis-only, hierarchy-aware, real Spanish text |
| **Local vs frontier** | same curve; €/doc, p95, tokens/s |
| Cost + latency | per document, per model |
| ES vs EN delta | the bilingual comparison |
| Failure taxonomy | ΔF1 per degradation class |

**Baselines:** B0 deterministic regex · B1 zero-shot LLM · B2 + validation/self-correction · B3 + Mondrian review policy.
`B1 → B3` is the claimed contribution, stated as a delta.

## Stack

Python 3.11 · uv · FastAPI · Pydantic + `fhir.resources` · HAPI validator · LiteLLM · MAPIE (conformal) · MLflow (tracking + registry) · Langfuse (LLM tracing) · Prometheus + Grafana (monitoring & alerting) · Tesseract (degradation) · Docker + Compose + GitHub Actions (CI/CD + GHCR) · Render/Fly (live demo) · Helm/Kubernetes (`kind`) + Terraform (Azure Container Apps) · **`uv run eval` as the only entry point**
(no notebooks in the core).

## Repo layout

```
clinical-doc-intelligence/
├── src/cdi/
│   ├── ingest/         # PDF/text → sections + episode filter + flatten
│   ├── render/         # deterministic ES/EN templates + display terms
│   ├── degrade/        # degradation engine (published as clinical-degradations)
│   ├── extract/        # extraction + schemas + evidence spans
│   ├── validate/       # Pydantic + FHIR + self-correction
│   ├── conformal/      # Mondrian strata, quantiles, ACI, review policy
│   ├── code/           # CIE-10-ES retrieval + reranking
│   ├── review/         # human-in-the-loop queue
│   ├── observe/        # MLflow tracking/registry, Langfuse tracing, Prometheus metrics, drift
│   ├── serve/          # FastAPI + review queue endpoints + demo fallback
│   └── eval/           # metrics, harness, report
├── ops/                    # Prometheus, Alertmanager, and provisioned Grafana dashboards
├── infra/                  # Helm chart (helm/cdi/) and Terraform IaC (terraform/)
├── evals/golden/           # 60 docs, committed, sealed
├── evals/benchmark/        # public release: dataset card, splits, submissions
├── data/synthetic/         # generated (gitignored)
├── docs/                   # this spec, decisions, build plan, model card, ops runbook
├── scripts/
├── tests/
└── pyproject.toml
```

## Milestones

| Phase | Window | Hours | Ships | Gate |
|---|---|---|---|---|
| **F1 · Corpus y benchmark** | Nov 2026 | 49 | Schema · generator · episode filter · display-term templates · degradation engine · splits · harness · **B0 + copy-code check** · realism-gap study | **The benchmark bites** |
| **F2 · Extracción y validación** | Dec 2026 + Feb–Mar 2027 | 45 | Segmentation · extraction · spans · validation · self-correction · coding + reranker · replay cache · sampling study · `clinical-degradations` | First numbers on dev (+ tracking live) |
| **F3 · El contrato** | Apr–May 2027 | 44 | Mondrian · diagnostic · review queue · ACI · baselines B1–B3 · Pareto · ablation · grounding · **benchmark v0.1** | Coverage holds per stratum |
| **FO · Producción y MLOps** | Hooks Dec/Mar · core May–Jun 2027 | 55 | MLflow tracking + bundle registry · Langfuse tracing · FastAPI + demo fallback · Compose MLOps stack · CI eval gate + GHCR CD · Prometheus/Grafana + proven drift/coverage alerts · live cloud deploy · Helm (`kind`) + Terraform (Azure ACA) · ops runbook | **Deployed, tracked, and alerts proven red** |
| **F4 · Realidad y soberanía** | Jul–Aug 2027 (Phase 2) | 58 | CodiEsp OOD · local vs frontier · model card · expert review · **final golden run** · **benchmark v1.0 package** · leaderboard · PyPI package | Comparison holds; a stranger can run it |
| **F5 · Paper** | Sep 2027 (Phase 2) | 35 | Draft · figures · submission · revisions · artifact appendix — **flagship, separate from the TFG** | Submitted |
| | **Total** | **286** | | |

v1 deploys live at the end of **FO (June 2027)** with Benchmark v0.1 already shipped at the end of F3, so both the benchmark and the live monitored deployment exist during the job hunt. **Phase 1 carries F1–F3 + FO (193 h; 49 h F1 finished Nov 2026 + 144 h remaining, absorbing the 25 h K8s/Terraform module); F4–F5 (93 h) are Phase 2.**

## Definition of done

1. **Benchmark v1.0 public** — full corpus, DOI, dataset card, licence, leaderboard, `submissions/`, runnable evaluator.
2. A **headline number**: X% of critical-field errors caught at Y% review volume, coverage per stratum validated.
3. **Coverage diagnostic by degradation class** — the table showing where marginal coverage breaks.
4. **CodiEsp OOD** results with hierarchy-aware metrics.
5. **Local vs frontier** on the same curve, with hardware and cost stated honestly.
6. **End-to-end MLOps & observability** — F2–F4 runs tracked in MLflow, traces in Langfuse, versioned bundle promotion/rollback in MLflow Registry, live public deploy with demo fallback, and validated Helm (`kind`) + Terraform (Azure) configs.
7. **Eval gate in CI + production alerts — both proven red** on a deliberate regression and an injected degradation/coverage shift.
8. `clinical-degradations` on PyPI.
9. **Blind expert review** with a clinical coder validating the harm weights.
10. Model card + risk register + ops runbook.
11. Paper submitted (flagship, not TFG).
12. The 60-second cold walkthrough.

## Risks

| Risk | Guard |
|---|---|
| Templates too uniform | seeded variation, families, abbreviation sampling |
| Mondrian strata too thin | 4 strata, fields pooled; 300 calibration docs |
| Quality proxy unreliable | fall back to marginal + diagnostic, and say so |
| Local model too weak to be interesting | that *is* the result — report the gap, with GPU/quant/tokens-s |
| False OOD claim | CodiEsp measures coding only; state it |
| Free-tier rate limits | cache responses; version the cache; check the daily cap before designing the sweep |
| Scope creep | one document type, four resources, no new pillar mid-phase |

## Cut from earlier versions (deliberately)

Multi-agent orchestration · document-borne injection · PHI re-identification · second document type · three FHIR
resources (Encounter, Observation, DocumentReference) · the two-release v1/v2 structure.

## Stretch (only after v1 ships)

Second document type · Observation (labs) for a richer numeric degradation case · a Spanish hospital pilot under a data
agreement · an MCP server exposing terminology + FHIR validation.

## Related

- `03-decisions.md` — D18–D21 are the v3 decisions
- `08-evaluation-design.md` — splits, metrics, Mondrian protocol
- `10-realism-gap.md` — synthetic vs CodiEsp surface gap
- `15-model-card.md` — model card and risk register
- `11-ops-runbook.md` — serving, alerts, bundles and cost
