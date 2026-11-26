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

## Calendar

| Window | Hours | Work |
|---|---|---|
| **Dec 2026** | 15 | F1 start: scaffold, schema, generator |
| **Jan 2027 (exams)** | **0** | Nothing external |
| **Feb 2027** | 34 | F1 finish (incl. FC-13/FC-14 fixes); Gate 1 |
| **Mar 2027** | 20 | F2 start |
| **Apr 2027** | 25 | F2 finish; Gate 2 |
| **May 2027** | 25 | F3 start |
| **Jun 2027** | 30 | F3 finish; Gate 3 |
| **Jul 2027** | 28 | F4 start (Phase 2) |
| **Aug 2027** | 30 | F4 finish; Gate 4 |
| **Sep 2027** | 35 | F5 paper |

**Phase 1 (Sep 2026–Jun 2027) carries F1–F3: 149 h.** Phase 2 (Jul–Sep 2027) carries F4 and F5: 93 h. Total **242 h** — see §Budget (revised in D28 after FC-12). Monthly loads: 3–4 h/week in Dec, **5–7 h/week Feb–Jun**, 8–10 h/week Jul–Sep. If that is not realistic, move **3.12 and 3.13 into July**: Gate 3 slips one month and nothing else moves.

---

## F1 · Corpus y benchmark — Dec 2026 + Feb 2027 (49 h)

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

## F2 · Extracción y validación — Mar–Apr 2027 (45 h)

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

**Gate 2 — first real numbers.** Full run on dev from replay; metric table populated with CIs; schema-valid ≥90%. Golden stays sealed.

---

## F3 · El contrato — May–Jun 2027 (55 h)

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
| 3.10 | **FastAPI service** | 3 | one endpoint, validated request/response, tested |
| 3.11 | **Docker deploy** | 4 | `docker compose up` serves the review queue |
| 3.12 | **Eval gate in CI** | 4 | **prove it fails**: a deliberately regressed model turns it red |
| 3.13 | **Benchmark v0.1** package + evaluator | 4 | someone else can run the baseline table |

**Gate 3 — coverage holds per stratum, and the gate goes red.** Pass iff, on dev, per-stratum coverage is **≥ 1−α − 0.05 in all four strata** and the CI gate is red on a deliberate regression. If any stratum is below, the gate fails; report the negative result. Benchmark v0.1 ships **after** this gate.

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
| F1 | 49 | Dec 2026 + Feb 2027 |
| F2 | 45 | Mar–Apr 2027 |
| F3 | 55 | May–Jun 2027 |
| F4 | 58 | Jul–Aug 2027 (Phase 2) |
| F5 (paper) | 35 | Sep 2027 (Phase 2) |
| **Total** | **242** | |

**Why 242 and not 235.** D22 set v3 at 235 h. After FC-12 exposed lifetime-condition dumps and bare SNOMED codes (D27), D28 added episode filtering (+4), Spanish display terms + gap rerun (+4) and the B0 copy-code check (+1) to F1, while crediting the already-completed CodiEsp download/checksum in F4 (−2), for +7 h net (**242 h**).

**Phase split.** Phase 1 (Sep 2026–Jun 2027) has a 150–180 h budget; F1–F3 take **149 h**, leaving room for interview prep and the deploy-depth Kubernetes block. F4–F5 (93 h) land in Phase 2, where capacity rises to 8–10 h/week.

**If 242 h does not fit:** cut **benchmark publication** (−12) or **CodiEsp** (−15) before the pillars. Do not cut the corpus, the conformal contract, or the local-vs-frontier comparison.

## Gates summary

| Gate | When | Pass condition | If it fails |
|---|---|---|---|
| 1 · Benchmark bites | end F1 | B0 ΔF1 ≥ 10 pp, paired bootstrap CI > 0; post-fix realism-gap table (1.14) and copy-code check (1.11) recorded | fix the renderer or degradation engine; do not build extraction |
| 2 · Numbers on dev | end F2 | full dev table with CIs; schema-valid ≥90% | fix extraction or schema, not the metric |
| 3 · Coverage + red gate | end F3 | per-stratum coverage ≥ 1−α − 0.05 in all four strata; CI gate proven red | report the negative result; a gate that never fails is theatre |
| 4 · Comparison + stranger | end F4 | clean-room Docker reproduces the baseline table | report the gap; it is the finding |

## Weekly shape

One 3–6 h block = one task. One 30 min block = one paper or vault note. Friday: update `04-progress.md`. Zero during exam weeks.

## Related

- `01-project-spec.md` · `03-decisions.md` · `08-evaluation-design.md` · `09-narrative.md`
- `04-progress.md` — the tickable checklist
