# Build plan — Clinical Document Intelligence v2

> The **execution order** for the spec. `01-project-spec.md` says *what and why*; `03-decisions.md` says *why this way*; this file says **what I do next, in what order, and how I know it's done**.
>
> Supersedes `00-master-plan.md`, which still describes the old (pre-v2) flagship and a stale thesis. Track progress in `04-progress.md`.

## How to read this

- **Tasks are ordered by dependency, not importance.** The order *is* the risk control.
- Every task has an **acceptance criterion**. If you can't check it, it isn't done.
- **One working session = one task.** If it doesn't fit 3 hours, split it.
- Commit at the end of every session, even if the task is only partly done — with the acceptance criterion still unticked.

## Why this order

The benchmark and the eval harness come **first**, for three reasons:

1. They are **LLM-independent**, so they fit the December slack window.
2. Everything else is *measured by them* — build extraction first and you can't tell whether a change helped.
3. The benchmark is the moat. If it's thin, no amount of extraction polish earns the grade.

Extraction is second, the statistical layer third, and the Spanish axis last — because it is the most likely thing to be cut, and it must not block the deploy.

## The dependency chain

```
schema ──► generator ──► flattening ──► renderer ──► degradation ──► splits ──► eval harness
                                                                                  │
                                                          extraction ──► validation ──► self-correction
                                                                                  │
                                                    conformal ──► review policy ──► queue ──► serve ──► CI gate
                                                                                  │
                                                       safety evals · coding retrieval · Spanish · docs
```

## The four data splits — decide now or you will leak

| Split | Size | Purpose | Committed? | Gated? |
|---|---|---|---|---|
| **dev** | 200 docs | prompt iteration, error analysis, **and every gate** | no | **yes** |
| **calibration** | 250 docs | **conformal quantiles only** | no | no |
| **golden (test)** | 60 docs | **reported exactly once, at the end** | yes | **never** |
| **pool** | remainder | regeneration source | no | no |

Non-negotiables:

- **The calibration split is not the dev split.** Reusing dev for both invalidates the coverage guarantee — the single easiest way to destroy Pillar 2.
- **No patient appears in two splits** (assert by patient ID in a test).
- **Degradation is deterministic and identical across all splits**, or the numbers aren't comparable.
- **Gates run on dev; golden is never gated.** A gate that runs on golden every commit turns golden into a dev set. Report golden once, at the end, and lock it.

## Critical traps (each of these silently ruins the project)

- **Split leakage** — tuning prompts on calibration, then claiming coverage.
- **Non-deterministic degradation** — the eval stops being reproducible after the first `pip upgrade`.
- **Circular ground truth** — deriving labels from the model's own output format instead of the generator's source.
- **Micro-F1 only** — hides 0.4 on allergies behind 0.94 overall.
- **A threshold picked by eye** with no empirical coverage check.
- **An eval gate that can never fail.** A gate that has never gone red is theatre, not a gate.
- **Presenting synthetic-perfect labels as a result.**

## Phase 0 — lock these before writing code (this week, ~2 h)

- [ ] Lock the two document types and their section lists (discharge summary, referral note; **ES + EN**).
- [ ] Lock the FHIR subset: 7 resources for discharge, 3–4 for referral.
- [ ] Define the **field-level extraction schema** per resource, and mark which fields are **critical** (harm-weighted: meds, allergies, doses first).
- [ ] Write the **metric definitions down** (field P/R/F1, critical-field miss, coverage, review volume, groundedness, coding accuracy) — before any implementation, so the numbers survive a rewrite.
- [ ] Pin `tietai-synthea` to an exact version; read `CHANGELOG.md`'s limitations; confirm the licence.
- [ ] Define the four splits, their sizes, and the degradation config.

**Acceptance:** `docs/08-evaluation-design.md` that a stranger could implement from without asking a question.

## Phase 1 — Dec 2026 (~25 h): the benchmark (LLM-independent)

| # | Task | Acceptance criterion |
|---|---|---|
| 1.1 | Repo scaffold: uv, ruff, pytest, pre-commit, CI skeleton | `uv run pytest` and `ruff check .` pass on the empty repo |
| 1.2 | FHIR-subset Pydantic schema + field-level extraction schema | a hand-written example validates; unit tests cover required vs optional |
| 1.3 | `scripts/generate_data.py` — pinned PySynthea, seeded, N patients → FHIR | **same seed → byte-identical output**; checksum recorded |
| 1.4 | Flattening: FHIR → one row per field (ground truth) | round-trip fixture asserts known values; output has no cross-resource references |
| 1.5 | Renderer: templates → discharge + referral notes (ES + EN) | for every note, an assert proves each critical field appears verbatim in the text |
| 1.6 | **Degradation engine**: 7 classes, config-driven, deterministic | one unit test per class; a manifest records which transforms ran on which doc |
| 1.7 | Splits built, each with degraded variants + manifest | no patient in two splits; identical degradation across splits |
| 1.8 | **Realism-gap study** vs a public non-PHI corpus | a comparison table + a written conclusion |
| 1.9 | Eval harness skeleton: (predictions, ground truth) → markdown report | runs against a stub predictor; fails loudly on malformed input |

**Gate 1 — the benchmark works.** The harness must show a **measurable F1 drop** between clean and degraded docs. If it doesn't, the degradations are too weak: fix the engine before building anything else. Do not proceed on a benchmark that doesn't bite.

## Phase 2 — Feb 2027 (~35 h): extraction and the statistical layer

| # | Task | Acceptance criterion |
|---|---|---|
| 2.1 | Extraction v0: LiteLLM + Gemini, JSON-schema output | ≥90% of dev docs produce schema-valid JSON |
| 2.2 | **Evidence spans** required on every field | a test asserts the cited span contains the value |
| 2.3 | Validation: Pydantic + `fhir.resources` + HAPI validator (CI) | invalid output rejected with actionable errors |
| 2.4 | Self-correction loop (errors → retry, capped N) | **measured**: gain and cost reported; a doc failing after N retries is *marked failed*, not dropped |
| 2.5 | Coding v0: ICD-10 / CIE-10-ES via terminology lookup + LLM candidates | top-k returns codes that exist in the official table |
| 2.6 | **Conformal v1**: per-field nonconformity + quantile on the calibration split | **pooled** coverage on **dev** within ±5 pp of target, with a bootstrap CI |
| 2.7 | Cost + latency logging on every call | each run records tokens, €, latency |

**Gate 2 — first real numbers.** A full run on **dev** with the metric table populated. **Golden stays sealed.**

## Phase 3 — Mar 2027 (~35 h): the contract (this is the differentiator)

| # | Task | Acceptance criterion |
|---|---|---|
| 3.1 | **Review policy**: the threshold meeting the error budget at minimum review volume | policy reproduced from a config, not from memory |
| 3.2 | **Pareto curve**: review volume vs critical-field miss | the figure for the README |
| 3.3 | Ablation: heuristic threshold vs calibrated probability vs conformal | a three-row table with the coverage check for each |
| 3.4 | Grounding metric: span-contains-value + unsupported-claim rate | reported alongside accuracy, not instead of it |
| 3.5 | Review queue: accept / edit / reject, wired to the policy | a flagged doc can be resolved end-to-end |
| 3.6 | Field-level F1 + **critical-field-weighted miss** harness | per-field table, never only micro-averaged |
| 3.7 | **Failure taxonomy**: per-degradation-class delta table | every cell explained in one sentence — no unexplained numbers |

## Phase 4 — Apr 2027 (~30 h): ship and gate

| # | Task | Acceptance criterion |
|---|---|---|
| 4.1 | FastAPI: upload → FHIR + coding + evidence spans | documented example request/response |
| 4.2 | Docker image + deploy (HF Space or Render/Fly) | a stranger's document goes through it |
| 4.3 | **Eval gate in CI**: fail the build on regression | **prove it fails**: a deliberately degraded model turns it red |
| 4.4 | Injection eval on the document path | attack success rate before/after the defence |
| 4.5 | PHI re-identification red-team + defence | before/after leak rate, test in CI |
| 4.6 | Golden set locked at 60 docs, **still unread** | frozen; never opened before the final report |

**Gate 3 — the gate works.** If the eval gate has never gone red on a deliberate regression, it isn't a gate.

## Phase 5 — May 2027 (~25 h): coding and the Spanish axis

| # | Task | Acceptance criterion |
|---|---|---|
| 5.1 | CIE-10-ES retrieval + reranking over the terminology | beats "ask the LLM for a code" on exact match |
| 5.2 | Hierarchy-aware metrics (exact / parent / sibling, top-k) | retrieval and ranking judged separately |
| 5.3 | Spanish-native document type | rendered, extracted, evaluated end-to-end |
| 5.4 | ES vs EN comparison table | a result nobody else has |
| 5.5 | Model card + risk register (EU AI Act framing) | intended use, limitations, mitigations written |
| 5.6 | Cost + p95 latency table | € and ms per document |

## The cost of "everything"

v1 + orchestration is **~220 h**, not 165. It does not fit Feb–Jun 2027, so the plan is
explicit about the shape:

- **v1 ships April 2027** — single agent, eval gate green, deployed.
- **v2 (orchestration) ships Jun–Jul 2027** — after the thesis defense, ~15–20 h/wk, measured
  against v1 on the same benchmark.
- **The trade:** the summer was the fallback slot for the optional tier-1 interview-prep block
  (see `07-Interviews/Interview Prep Plan`). Building v2 spends it. "Flagship as good as it can
  be" and "tier-1 block" are alternatives, not both.

The v1 → v2 delta is the story, not a compromise: *"I shipped it, then re-architected it as a
supervised multi-agent system, and measured whether the architecture actually paid for itself."*
A negative delta is still a deliverable.

## Phase 6 — Jun–Jul 2027 (~45 h): orchestration v2, measured

This is a re-architecture with a before/after, not a bigger v1.

| # | Task | Acceptance criterion |
|---|---|---|
| 6.1 | Typed document state + ledger schema | every step of v1 is representable |
| 6.2 | v1 pipeline re-expressed as a supervised graph | **parity** with v1 on the benchmark (within CI) |
| 6.3 | Verifier agent (bounded repair) | unsupported-claim rate compared to v1 |
| 6.4 | Reconciler agent | conflict detection rate on the *seeded* contradictions |
| 6.5 | Coder as an MCP tool | accuracy + cost vs v1's retrieval-in-prompt |
| 6.6 | MCP tool server | the same tools callable from Cursor/Claude |
| 6.7 | Orchestration metrics table | routing accuracy, hand-offs, €/run, attribution, retries |
| 6.8 | **Delta report vs v1** | the table that justifies (or refutes) the architecture |

**Gate 6 — the delta justifies itself.** If orchestration loses on accuracy-at-cost, report it.
The negative result is a legitimate deliverable and makes the better interview story.

## Phase 7 — Jul–Aug 2027 (~25 h): the story

| # | Task | Acceptance criterion |
|---|---|---|
| 7.1 | README v2: v1 → v2 delta front and centre | a non-specialist gets it in 60 s |
| 7.2 | Public benchmark + leaderboard + dataset card + Zenodo DOI | someone else can run it |
| 7.3 | Demo (video or hosted) | recorded, not promised |
| 7.4 | Write-up (vault + Medium) | published |
| 7.5 | 60-second walkthrough | given cold, out loud, without notes |

## Gates summary

| Gate | When | If it fails |
|---|---|---|
| 1 · Benchmark bites | end of Phase 1 | fix the degradation engine; do not build extraction yet |
| 2 · Coverage holds (pooled, on **dev**) | end of Phase 2 | fall back to a calibrated threshold and **report the negative result** — it is still a finding |
| 3 · Gate goes red | end of Phase 4 | don't ship the deploy; the gate is the product |
| 6 · Delta justifies itself | end of Phase 6 | report the negative result; **do not keep an architecture that didn't pay** |

## The weekly shape

- **One 3 h block:** one task, acceptance criterion checked, commit.
- **One 30 min block:** one paper or vault note, logged in `02-Techniques/`.
- **Friday:** update `04-progress.md` — tick what's public and documented, not what merely runs.

Zero during exam weeks (late Oct–Nov, January). Don't catch up; resume.

## What I am NOT doing (phase guards)

- No real patient data, ever. Synthetic only.
- No third document type. No fine-tuning. No UI beyond the review queue.
- No push to a real FHIR server. No "improve segmentation" as its own module — it lives in Phase 1.
- No new pillar mid-phase. New ideas go to `docs/03-decisions.md` and get decided, not built.

## Related

- `01-project-spec.md` — what and why
- `03-decisions.md` — D10–D15 (v2, conformal, Spanish axis, scheduling, A2 absorption, PySynthea)
- `04-progress.md` — the tickable checklist
- `08-evaluation-design.md` — Phase 0's deliverable
