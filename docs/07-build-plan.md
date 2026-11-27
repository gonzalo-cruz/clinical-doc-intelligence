# Build plan — Clinical Document Intelligence v3

> The **execution order**. `01-project-spec.md` says *what and why*; `03-decisions.md` says *why this way*; this file says **what I do next, in what order, and how I know it's done**.
>
> **Revised 2026-11-25.** v3 is narrower and more sellable: one document type, four FHIR resources, deterministic templates, Mondrian + ACI, CodiEsp as real OOD, local vs frontier on the same Pareto curve, and a published benchmark. The multi-agent v2 is gone.

## How to read this

- **Tasks are ordered by dependency.** The order is the risk control.
- Every task has an **acceptance criterion**. If you can't check it, it isn't done.
- **One task = one or two sessions (3–6 h).** Split anything bigger; a task that never reaches review is not a task.
- **`uv run eval` is the only entry point.** No notebooks in the core.

## The scope, fixed

| | |
|---|---|
| Document types | **1** — Discharge Summary (ES + EN) |
| FHIR resources | **4** — Patient · Condition · MedicationRequest · AllergyIntolerance |
| Corpus | `tietai-synthea` (pinned, seeded) → deterministic templates + seeded variation → clinical noise |
| Guarantee | Mondrian CP over **4 observable strata** + ACI, with the 7 degradation classes as a diagnostic |
| Externals | CodiEsp (OOD coding) · local open model vs frontier on the same Pareto curve |
| Deliverables | Benchmark público (DOI + leaderboard) · `clinical-degradations` (PyPI) · paper (separate from the TFG) |

## The four splits

| Split | Size | Purpose | Committed? | Gated? |
|---|---|---|---|---|
| **dev** | 200 | iteration, error analysis, **every gate** | no | **yes** |
| **calibration** | 300 | conformal quantiles per stratum | no | no |
| **golden** | 60 | reported **once**, at the end | yes | **never** |
| **pool** | rest | regeneration source | no | no |

Non-negotiables: calibration ≠ dev · no patient in two splits · degradation seeded and identical across splits · gates on dev, golden never gated.

## Critical traps

- **Split leakage** — tuning on calibration, then claiming coverage.
- **Templates that are too uniform** — one fixed template turns the task into memorisation. Variation must be *seeded*, not absent.
- **Mondrian without an observable stratum** — degradation class is unknown at inference; stratifying by it guarantees nothing in production.
- **Too many strata** — 4 resources × 7 classes = 28 groups makes quantiles unstable and sets vacuous.
- **Micro-F1 only** — hides 0.4 on allergies behind 0.94 overall.
- **A gate that can never fail.** A gate that has never gone red is theatre.
- **Printing bare codes or lifetime histories** — rendering bare SNOMED codes measures copying instead of coding, and dumping 100+ lifetime conditions inflates recall (FC-12 / D27). Filter to the discharge episode and render display terms before degradation.
- **Claiming "on-premise" from a Colab run.** Say "self-hostable open model on commodity hardware".
- **Retroactive tracking or silent alerts.** Wiring MLflow/Langfuse after experiments already ran, or defining alert rules never proven to fire under injected shift, is MLOps theatre (D31).

## Calendar

| Window | Hours | Work |
|---|---|---|
| **Nov 2026** | 49 | F1 complete (scaffold, schema, generator, FC-12/13/14 fixes, degradation, splits, harness, B0); Gate 1 |
| **Dec 2026** | 15 | `FO-01` (MLflow in eval) + F2 start |
| **Jan 2027 (exams)** | **0** | Nothing external |
| **Feb 2027** | 20 | F2 core (extraction, spans, validation, self-correction, coding) |
| **Mar 2027** | 18 | F2 finish + `FO-02` (Langfuse tracing); Gate 2 |
| **Apr 2027** | 24 | F3 start (Mondrian, diagnostic, review queue, policy, ACI) |
| **May 2027** | 34 | F3 finish + Gate 3 + Benchmark v0.1 (20 h) · `FO-03`–`FO-05` start (14 h) |
| **Jun 2027** | 33 | `FO-06`–`FO-12` (CI/CD gate, Prometheus/Grafana, drift alerts, live deploy, Helm/K8s, Terraform, runbook); Gate O |
| **Jul 2027** | 28 | F4 start (Phase 2) |
| **Aug 2027** | 30 | F4 finish; Gate 4 |
| **Sep 2027** | 35 | F5 paper |

**Phase 1 (Nov 2026–Jun 2027) carries F1–F3 + FO: 193 h** (49 h F1 finished in Nov 2026 + **144 h** remaining across Dec 2026 and Feb–Jun 2027, absorbing the 25 h K8s/Terraform module — see D31). Phase 2 (Jul–Sep 2027) carries F4 and F5: 93 h. Total **286 h** — see §Budget. **Safety valve:** if June thesis defense squeezes bandwidth, slide `FO-10` (Helm/K8s, 6 h) and `FO-11` (Terraform, 6 h) into early July without blocking the live PaaS demo (`FO-09`), CI eval gate (`FO-06`), drift/coverage alerts (`FO-08`), or Benchmark v0.1 (`3.13`).

---

## F1 · Corpus y benchmark — Nov 2026 (49 h)

| # | Task | h | Acceptance criterion |
|---|---|---|---|
| 1.1 | Repo scaffold: uv, ruff, pytest, pre-commit, CI, **`uv run eval` entry point** | 3 | `uv run pytest` and `ruff check .` pass; `uv run eval --help` works |
| 1.2 | Schema: 4 FHIR resources + field-level extraction schema + **criticality weights** | 3 | a hand-written example validates; required vs optional covered by tests |
| 1.3 | `generate_data.py` — pinned PySynthea, seeded → FHIR | 3 | **same seed → byte-identical output**; checksum recorded |
| 1.4 | Flattening: FHIR → one row per field | 3 | round-trip fixture asserts known values; no cross-resource references |
| 1.5 | Renderer: deterministic templates, ES + EN | 3 | for every note, an assert proves each critical field appears in the expected form |
| 1.6 | Renderer: **seeded variation** + abbreviation sampling | 4 | two seeds produce different notes with identical ground truth |
| 1.12 | **Realism-gap study**: synthetic sample vs CodiEsp text, documented | 3 | a table of the gap and a written decision on what it means (D27) |
| 1.13 | **Episode filtering** at record construction (before flattening) | 4 | median conditions/note drops from 101 to episode scope; D24 reference-free flattening preserved |
| 1.14 | **Condition display terms** (top 30–50 Spanish table, English display fallback) + post-fix realism-gap rerun | 4 | 6+ digit code density drops near zero; critical-field span checks pass; `10-realism-gap.md` updated |
| 1.7 | Degradation engine: text classes (lexical, negation, redundancy/conflict) | 4 | one unit test per class; manifest records every transform |
| 1.8 | Degradation engine: layout, capture, encoding, **structural loss** | 4 | OCR, table and section-drop tests run offline; manifest records the render parameters |
| 1.9 | Splits + manifests | 3 | no patient in two splits; identical degradation across splits |
| 1.10 | Eval harness: predictions + ground truth → markdown + JSON | 4 | runs offline from cache; fails loudly on malformed input |
| 1.11 | **Baseline B0**: deterministic regex/template extractor + **copy-code check** | 4 | `uv run eval --baseline b0` produces the full metric table and reports the copy-code shortcut check |

**Gate 1 — the benchmark bites.** B0 must show a **ΔF1 ≥ 10 pp** clean → degraded, paired bootstrap 95% CI lower bound > 0, and the post-fix realism-gap table (1.14) + copy-code check (1.11) must be recorded. If not, fix the renderer or degradation engine. **Do not build extraction on a benchmark that doesn't hurt.**

---

## F2 · Extracción y validación — Dec 2026 + Feb–Mar 2027 (45 h)

| # | Task | h | Acceptance criterion |
|---|---|---|---|
| 2.1 | **Document segmentation** (sections, ES/EN) | 4 | section spans round-trip on a fixture; malformed input fails loudly |
| 2.2 | Extraction v0: LiteLLM + Gemini, JSON-schema output | 5 | ≥90% of dev docs schema-valid |
| 2.3 | **Evidence spans** mandatory on every field | 4 | a test asserts the cited span contains the expected surface form after normalisation — a condition's display term, not its code |
| 2.4 | Validation: Pydantic + `fhir.resources` | 3 | invalid output rejected with a named field and reason |
| 2.5 | Self-correction loop (capped) | 4 | **measured**: gain and cost reported; a doc failing after N retries is marked failed, not dropped |
| 2.6 | Coding v0: CIE-10-ES **retrieval** | 4 | top-k returns codes that exist in the official table |
| 2.7 | Coding **reranker** + retrieval-vs-rerank eval | 5 | the reranker improves top-1 on the coding fixture, measured separately |
| 2.8 | **Cost + latency logging** | 4 | every call records tokens, €, ms |
| 2.9 | **Replay cache** keyed by (model, prompt hash, inputs) | 4 | a second run reads the cache and is bit-for-bit identical |
| 2.10 | **Sampling study N=3** (uncached, one-off) | 4 | provider-noise estimate reported next to the replayed numbers |
| 2.11 | `clinical-degradations` extracted as a package | 4 | importable from outside the repo; tests pass standalone |

**Gate 2 — first real numbers.** Full run on dev from replay; metric table populated with CIs; schema-valid ≥90%; MLflow (`FO-01`) and Langfuse (`FO-02`) tracking verified. Golden stays sealed.

---

## F3 · El contrato — Apr–May 2027 (44 h)

| # | Task | h | Acceptance criterion |
|---|---|---|---|
| 3.1 | **Mondrian CP** over 4 observable strata (2 quality buckets × critical/non-critical), fields pooled | 5 | coverage per stratum within the bootstrap CI on dev |
| 3.2 | **Diagnostic**: coverage by degradation class | 4 | a table showing *where* marginal coverage breaks |
| 3.3 | **Review queue** (accept/edit/reject) | 5 | a stranger's document goes through the queue end to end |
| 3.4 | Review policy: minimum review volume at the error budget | 4 | reproduced from config, not memory |
| 3.5 | **ACI** fed by review-queue labels | 4 | long-run coverage tracked; no drift below target |
| 3.6 | **Baselines B1–B3** on dev | 5 | three rows, same documents, paired bootstrap |
| 3.7 | **Pareto curve**: review volume vs critical-field miss | 5 | the README figure, reproducible from the harness |
| 3.8 | Ablation: heuristic vs calibrated vs Mondrian | 4 | three-row table with coverage checks |
| 3.9 | Grounding: span contains expected surface form (display term for conditions) + unsupported-claim rate | 4 | reported beside accuracy, not instead of it |
| 3.13 | **Benchmark v0.1** package + evaluator | 4 | someone else can run the baseline table (after Gate 3) |

**Gate 3 — coverage holds per stratum.** Pass iff, on dev, per-stratum coverage is **≥ 1−α − 0.05 in all four strata**. If any stratum is below, the gate fails; report the negative result. Unlocks Benchmark v0.1 (`3.13`) and the `FO` serving/registry/monitoring build (`3.10`–`3.12` moved and upgraded into `FO` — see D31).

---

## FO · Producción, despliegue y observabilidad — hooks at F1/F2, core May–Jun 2027 (55 h)

> Kanvas group `FO · Production & MLOps`. `O.1` (`FO-01`) hooks immediately after `1.10` (blocking `2.2`) and `O.2` (`FO-02`) hooks after `2.8` (blocking Gate 2) so F2–F4 runs are genuinely tracked as they happen. `O.3`–`O.12` run after Gate 3 and absorb the withdrawn `3.10`–`3.12` stubs plus the 25 h Kubernetes + Terraform module (D31).

| # | Kanvas | Task | h | Acceptance criterion |
|---|---|---|---|---|
| O.1 | `FO-01` | **MLflow experiment tracking** wired into `uv run eval` *(after 1.10, before 2.2)* | 4 | every eval run logs git SHA, corpus SHA-256, `regime` (`replay`/`sampling`), model/prompt params, all harness metrics, and report artifacts; `--no-track` and offline unit test pass without a running server |
| O.2 | `FO-02` | **Langfuse LLM tracing** & per-document execution ledger *(after 2.8, before Gate 2)* | 4 | one document emits hierarchical spans (`segment → extract → validate → retry → code`) reconciled to `FE-08` tokens/€; local JSON ledger always works offline; cached replays tagged `cache_hit=true` |
| O.3 | `FO-03` | **Versioned pipeline bundle & MLflow Registry** (prompts, schema, terminology SHA, Mondrian quantiles) | 4 | bundles registered under `@candidate` / `@production` aliases; service loads by alias, stamps `bundle_version` on responses, and rolls back `v2 → v1` with zero code edits |
| O.4 | `FO-04` | **Production FastAPI service** + review queue API + `CDI_DEMO_MODE=replay` fallback *(replaces 3.10)* | 5 | `POST /v1/extract`, review accept/edit/reject persisting and updating ACI `α_t`, `/health/live`, `/health/ready`, timeouts/lifespan, and offline demo fallback covered by `httpx` tests |
| O.5 | `FO-05` | **Hardened Docker image & full local Compose MLOps stack** *(replaces 3.11)* | 5 | multi-stage non-root image + `docker compose up -d` starts `api`, `mlflow`, `prometheus`, `grafana` (+ optional `--profile tracing` Langfuse) healthy in <60 s; named volumes survive restart |
| O.6 | `FO-06` | **CI eval gate (proven red)** + MLflow baseline diff + GHCR container publish (CD) *(replaces 3.12)* | 5 | PR/main workflow runs dev replay gate against `@production` thresholds, **proven red** on a deliberate regression, and on green publishes an immutable SHA-tagged image to GHCR |
| O.7 | `FO-07` | **Prometheus telemetry & Grafana dashboards as code** (SRE + LLM cost + Conformal/ACI) | 5 | `/metrics` exposes latency/errors/retries/€/doc plus rolling per-stratum coverage, ACI `α_t`, and review volume; Grafana boots pre-provisioned with both dashboards populated by a 50-doc replay |
| O.8 | `FO-08` | **Quality-proxy drift monitor & proven Prometheus alerts** | 4 | KS/PSI gauges on observable quality proxy, doc length, section-drop, and ES/EN ratio; automated shift-injection test proves `QualityProxyDrift` and `CoverageBreach` stay silent nominally and reach `FIRING` under injected shift |
| O.9 | `FO-09` | **Live public cloud deploy** (Render/Fly) + smoke test + demo fallback | 4 | public HTTPS URL passes `scripts/smoke_deploy.py` on a visibly degraded Spanish discharge summary (FHIR + evidence spans + review queue → ACI update), supports `CDI_DEMO_MODE=replay`, and is linked in `README.md` |
| O.10 | `FO-10` | **Kubernetes + Helm chart** + local cluster verification (`kind`) | 6 | `infra/helm/cdi/` passes `helm lint` + `kubeconform` in CI; deploys on local `kind` with probes, limits, HPA, `ServiceMonitor`, and verified `helm upgrade` + `helm rollback` |
| O.11 | `FO-11` | **Terraform IaC (Azure Container Apps)** + CI `validate`/`plan` | 6 | `infra/terraform/` provisions Azure Container Apps + secrets + Log Analytics (scale-to-zero, <€5/mo idle); `terraform fmt -check` and `validate` pass in CI; clean plan (plus one apply→smoke→destroy if Azure Student credit active) recorded |
| O.12 | `FO-12` | **Ops runbook, load/latency baseline & 60-second cold walkthrough** | 3 | `docs/11-ops-runbook.md` covers all 4 alerts and rollback; load script logs p50/p95/throughput to MLflow; 60-second cold walkthrough verified end to end |

**Gate O (`GT-05`) — deployed, tracked, monitored, and alerts proven red.** Pass iff: (1) F2/F3 runs are logged in MLflow and live traces in Langfuse; (2) CI eval gate is proven red on regression and green publishes GHCR; (3) public live URL passes smoke + demo fallback; (4) `QualityProxyDrift` and `CoverageBreach` alerts are proven `FIRING` under injected shift; (5) Helm (`kind`), Terraform `validate`/`plan`, and bundle rollback all pass. Unlocks `F4 · Realidad y soberanía`.

---

## F4 · Realidad y soberanía — Jul–Aug 2027, Phase 2 (58 h)

| # | Task | h | Acceptance criterion |
|---|---|---|---|
| 4.1 | **CodiEsp**: annotated diagnosis split loader (archive/checksum landed in 1.12) | 2 | reproducible load of annotated diagnosis cases; nothing redistributed |
| 4.2 | **CodiEsp OOD**: diagnosis-only coding, hierarchy-aware metrics | 6 | top-1/top-5 reported; synthetic→real delta stated |
| 4.3 | **Local model setup**: 7–13B quantized on Colab Pro | 6 | model loads and runs one document; VRAM/quant/tokens-s recorded |
| 4.4a | **Local run**: same documents and prompts as the frontier run | 4 | every document produced; failures recorded, not dropped |
| 4.4b | **Local vs frontier**: comparison and report | 4 | same docs and prompts; GPU, VRAM, quant, tokens/s, €/doc, p95 |
| 4.5 | Model card + light risk register (EU AI Act framing) | 4 | intended use, limits, mitigations |
| 4.6 | **Blind expert review**: recruit coder + protocol | 4 | protocol and rubric written before any field is shown |
| 4.7 | **Blind expert review**: 30–50 fields, validate harm weights | 6 | harm weights validated or corrected; disagreements recorded |
| 4.8 | **Final golden run** (unsealed, once) | 5 | the one reported number; no tuning afterwards |
| 4.9 | **Benchmark v1.0 package**: dataset card, DOI, licence | 6 | versioned, citable; the package builds from the repo |
| **Gate 4** | **Clean-room check** | — | fresh container, documented command, baseline table reproduced; local-vs-frontier gap reported |
| 4.10 | **Public release**: leaderboard + `submissions/` + evaluator docs | 6 | leaderboard live, `submissions/` workflow verified, evaluator docs published (after Gate 4) |
| 4.11 | `clinical-degradations` on PyPI + docs | 5 | installable, documented; publish **after** Gate 4 |

**Gate 4 — the comparison holds and a stranger can run it.** Clean-room check: fresh container, documented command, baseline table reproduced. If the local model loses catastrophically, that *is* the result: report the gap. **Public release happens after this gate, not before.**

---

## F5 · Paper — Sep 2027, Phase 2 (35 h)

Two publishable findings, pick one as the spine:

1. **Coverage breaks under degradation, and how to fix it** — Mondrian over observable strata + the diagnostic by class. Workshop: BioNLP, ClinicalNLP, ML4H.
2. **The cost of trust** — local open model vs frontier on the same error-budget/review-volume frontier. Procurement-relevant, less crowded.

| # | Task | h | Acceptance criterion |
|---|---|---|---|
| 5.1 | Choose the spine and outline | 4 | decision recorded in `09-narrative.md` |
| 5.2a | Draft methods | 4 | every method statement traceable to `08-evaluation-design.md` |
| 5.2b | Draft results | 6 | every number traceable to the harness and the dataset card |
| 5.3 | Internal review + figures | 6 | a second reader reviews; figures regenerated from the harness |
| 5.4 | Workshop submission | 5 | submitted before the deadline |
| 5.5 | Revisions / camera-ready | 6 | reviewer points answered |
| 5.6 | Artifact appendix + reproducibility check | 4 | a stranger reproduces one table from the appendix |

**This paper is on the flagship, not the TFG.** The TFG is PDASC (ANN); its paper, if it happens, is a separate decision with its own tutor and venue.

---

## Budget

| Phase | Hours | Window |
|---|---|---|
| F1 | 49 | Nov 2026 |
| F2 | 45 | Dec 2026 + Feb–Mar 2027 |
| F3 | 44 | Apr–May 2027 |
| FO | 55 | Hooks Dec/Mar · core May–Jun 2027 |
| F4 | 58 | Jul–Aug 2027 (Phase 2) |
| F5 (paper) | 35 | Sep 2027 (Phase 2) |
| **Total** | **286** | |

**Why 286 and not 242.** D28 set v3 at 242 h. D31 added the dedicated production, deployment, monitoring, and experiment tracking phase `FO` (+55 h) while moving `3.10`–`3.12` (−11 h) out of F3, for +44 h inside the flagship (**286 h**). Because `FO-10` and `FO-11` absorb the standalone 25 h Kubernetes + Terraform module from `00-master-plan.md`, the net career-plan addition is **+19 h**.

**Phase split.** Phase 1 (Nov 2026–Jun 2027) carries `F1–F3 + FO` (**193 h** total, of which 49 h F1 finishes in Nov 2026, leaving **144 h** across Dec 2026 and Feb–Jun 2027 inside the original 150–180 h Phase-1 cap). `F4–F5` (**93 h**) land in Phase 2, where capacity rises to 8–10 h/week.

**If 286 h does not fit:** first slide `FO-10`/`FO-11` (Helm/Terraform, 12 h) into early July; if Phase 2 still overflows, cut **benchmark publication** (−12) or **CodiEsp** (−15) before the pillars. Do not cut the corpus, the conformal contract, the live monitored deploy + proven alerts, or the local-vs-frontier comparison.

## Gates summary

| Gate | When | Pass condition | If it fails |
|---|---|---|---|
| 1 · Benchmark bites | end F1 | B0 ΔF1 ≥ 10 pp, paired bootstrap CI > 0; post-fix realism-gap table (1.14) and copy-code check (1.11) recorded | fix the renderer or degradation engine; do not build extraction |
| 2 · Numbers on dev | end F2 | full dev table with CIs; schema-valid ≥90%; MLflow (`FO-01`) + Langfuse (`FO-02`) lineage verified | fix extraction, schema, or tracing — not the metric |
| 3 · Coverage holds | end F3 | per-stratum coverage ≥ 1−α − 0.05 in all four strata on dev | report the negative result; calibrate or narrow the claim |
| O · Production & alerts | end FO | MLflow + Langfuse lineage; CI eval gate proven red; live URL passes smoke + demo fallback; `QualityProxyDrift` & `CoverageBreach` alerts proven `FIRING`; Helm (`kind`), Terraform `validate`/`plan`, and bundle rollback pass | fix the serving, tracking, or alerting gap before starting F4 |
| 4 · Comparison + stranger | end F4 | clean-room Docker reproduces the baseline table | report the gap; it is the finding |

## Weekly shape

One 3–6 h block = one task. One 30 min block = one paper or vault note. Friday: update `04-progress.md`. Zero during exam weeks.

## Related

- `01-project-spec.md` · `03-decisions.md` · `08-evaluation-design.md` · `09-narrative.md`
- `04-progress.md` — the tickable checklist
