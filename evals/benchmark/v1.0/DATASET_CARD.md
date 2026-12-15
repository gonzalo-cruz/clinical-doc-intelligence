# Dataset card — Clinical Document Intelligence Benchmark v1.0

> **Version:** 1.0 (released 2026-12-15)
> **Data licence:** CC-BY-4.0 (`LICENSE` in this folder; full legal text)
> **Code licence:** MIT (repository root `LICENSE`)
> **DOI:** pending Zenodo deposit from `.zenodo.json`; this card and
> `release.json` record the DOI once minted. Do not cite a DOI that is not
> present in those files.
> **Citation:** see [Citation and DOI](#citation-and-doi) and `CITATION.cff`.

## Summary

The Clinical Document Intelligence Benchmark is a controlled synthetic corpus
of Spanish and English hospital discharge summaries paired with exact
source-record labels, deterministic clean/degraded twins, frozen model
predictions and a reproducible evaluation contract for extraction, conformal
review coverage and review workload.

It is designed to measure **where LLM clinical extraction breaks under text
degradation** and whether a **Mondrian conformal review policy** keeps its
per-stratum error budget at a stated review volume. It is a schema and
degradation benchmark, not realistic Spanish clinical prose (see
[Out-of-distribution and realism limits](#out-of-distribution-and-realism-limits)).

- **Data:** synthetic only, generated with `tietai-synthea==1.5.0` (Spain
  locale), corpus seed `20260101`, 620-patient source pool.
- **Document type:** Discharge Summary, ES and EN (one note per language per
  patient), clean and degraded variants.
- **Target schema:** four FHIR R4-shaped resources — `Patient`, `Condition`,
  `MedicationRequest`, `AllergyIntolerance` — flattened into a closed field
  catalogue with criticality weights.
- **Labels:** derived from the synthetic generator record, never hand-edited.
  Every clean note carries verbatim evidence spans for its stated fields.
- **Release:** `evals/benchmark/v1.0/` — full `dev` split (200 patients / 400
  documents / 800 note variants), frozen B1/B2 predictions for exactly those
  documents, the full-calibration Mondrian threshold artifact and the
  published B1–B3 table.

## Composition

### Splits

| Split | Patients | Documents | Note variants | Purpose | In v1.0 package |
|---|---:|---:|---:|---|---|
| `dev` | 200 | 400 | 800 | iteration, error analysis, all gates, B1–B3 benchmark table | **yes, full split + frozen predictions** |
| `calibration` | 300 | 600 | 1,200 | conformal threshold fitting only | fitted `calibration.json` artifact only |
| `golden` | 60 | 120 | 240 | once-only final read (`docs/19-golden-results.md`); never gated | no (results documented separately) |
| `pool` | 60 | 120 | 240 | regeneration source | no |

The full source pool is 620 patients; splits are patient-disjoint, and the same
degradation seed and configuration apply across splits. Each release document
holds both its clean and degraded text; the frozen prediction runs hold
`clean/` and `degraded/` predictions for the 400 dev documents.

### Fields and labels

The closed catalogue covers 4 FHIR resources and 37,724 dev+calibration fields
in the reported ablation population. Field identity is
`(resource_type, field_path, occurrence_index)`. Presence is separate from
correctness: `present`, `absent` and `negated` are modelled, with mandatory
verbatim evidence spans on stated fields, and `conflict_present` / `unreadable`
flags come from the degradation log. Criticality weights are clinical 5 /
important 3 / contextual 1, collapsing to critical vs non-critical for the
Mondrian strata.

### Degradation

Seven seeded degradation classes are applied to the clean render:
capture (OCR-like character confusion), layout (table flow, column bleed,
footnote order), lexical (abbreviations and code-switching), negation /
uncertainty insertion, redundancy / value conflict, structural loss (section
drop, truncation, reordering) and encoding (mojibake, accent loss). The engine
is the standalone `clinical-degradations` package (see its repository README);
the exact frozen configuration and seed are recorded in the split manifest.

### Release files

| Path | Contents |
|---|---|
| `release.json` | Version, licence, metric configuration, provenance and SHA-256 of every file in the release |
| `split/dev/` | 200-patient / 400-document full dev split with labels, clean and degraded texts |
| `runs/b1/`, `runs/b2/` | Frozen `deepseek/deepseek-flash` prompt `v1` predictions for exactly those documents |
| `calibration.json` | Mondrian thresholds fitted on the full 600-document calibration split |
| `table.json`, `table.md` | Published B1–B3 baseline table and paired document-bootstrap intervals |
| `DATASET_CARD.md`, `LICENSE`, `CITATION.cff` | This card, the CC-BY-4.0 data licence and the dataset citation metadata |

`evals/benchmark/v0.1/` remains committed as the frozen 20-patient packaging
slice replayed by the CI eval gate; v1.0 is the full dev benchmark release.
`release.json` binds every byte with SHA-256 and strict stray-file checks.

## Provenance and intentional design

- **Generator:** `tietai-synthea==1.5.0`, Spain locale pack, `--profile none`,
  one R4 bundle per patient, reference date `20260101`, seed `20260101`.
  Corpus SHA-256:
  `1504838176180356ea1f3443a80a31bea37bd392637ebbb08c02e3f3adea0521`.
- **Why Synthea:** it is Apache-2.0, open and reproducible; the version is
  pinned because 1.4.1 cannot reproduce the 1.5.0 cohort. The patient cohort
  and episode filtering are documented in `docs/03-decisions.md` (D15, D28,
  D29) and `docs/10-realism-gap.md`.
- **Rendering:** deterministic ES/EN templates with seeded variation and a
  curated Spanish diagnosis display-term table with English fallback. Labels
  come from the structured record before rendering, so ES and EN renders share
  identical labels.
- **Selection:** the v1.0 release takes all 200 dev patients; no metric, model
  output or quality score influences split membership. The v0.1 slice is the
  first 20 patient ids in sorted order for gate-speed offline CI.
- **Predictions:** B1 is one zero-shot extraction call (`max_retries=0`); B2
  adds FHIR validation and the capped self-correction loop. Both use
  `deepseek/deepseek-flash`, prompt `v1`, `reasoning=off`, recorded from the
  replay cache. B3 is B2 behind the fitted Mondrian policy (perfect simulated
  reviewer). The table is rebuilt from the committed bytes by
  `uv run benchmark`.

## Intended uses

- Research and benchmark evaluation of clinical extraction from degraded ES/EN
  discharge summaries: field-level accuracy, harm-weighted critical miss,
  unsupported claims, evidence-span grounding, per-stratum conformal coverage
  and review workload.
- Comparing a frontier API model with a self-hosted open model on the same
  documents, prompt and schema (see `docs/14-local-model.md`).
- Reproducing the B1–B3 baseline table and the gate/ablation contracts offline
  with no keys, no provider cache and no hidden data.

## Out-of-scope and prohibited uses

- **Not medical guidance, diagnosis, triage, treatment or autonomous clinical
  coding/billing.** This is a research benchmark; any clinical use needs human
  review, governance and separate validation.
- **Not real patient data.** Do not inject real PHI into the benchmark or use
  it to claim real-document performance. No real discharge-summary corpus is
  redistributed.
- **Not a realistic Spanish prose benchmark.** Synthetic notes are short and
  list-shaped; the measured realism gap is in `docs/10-realism-gap.md`.
- **Not a guarantee for unseen sites/languages/document types.** Coverage
  assumes exchangeability with the calibration distribution; CodiEsp OOD
  results show the frozen synthetic thresholds do not transfer to real
  Spanish case reports (`docs/13-codesp-ood.md`).

## Out-of-distribution and realism limits

- Synthetic notes have median 125 tokens vs 334 in CodiEsp, 70.5% bullet lines
  vs 8.5%, and US English medication names. It is a **controlled schema and
  degradation benchmark**, not a substitute for real-text validation.
- CodiEsp (CLEF eHealth 2020, CC-BY-4.0, DOI `10.5281/zenodo.3837305`) is used
  for coding-only OOD measurement, downloaded separately and checksummed; it is
  **never redistributed** in this package. It measures the coding step only and
  uses the 2020 code vintage against the CIE-10-ES 2026 table.
- Conformal coverage, Pareto and ACI metrics model a **perfect reviewer** who
  resolves every escalated field correctly; real reviewer error lowers
  post-review coverage. The harm weights are a documented judgment; a clinical
  coder has not validated them (an LLM proxy review is in
  `docs/18-blind-review-results.md`).
- The once-only golden read (`60` patients / `240` variants) reported degraded
  critical-field miss `0.8% (11/1,427)` at `39.2%` field review, but degraded
  `high/non_critical` coverage was `80.5% (95% CI 71.5–87.8%)`, below its 90%
  target and the 85% Gate 3 floor because the frozen threshold is `1.0`.
  Golden is never gated and was not tuned afterwards (`docs/19-golden-results.md`).
- Local-vs-frontier, provider-noise and degradation-class blind spots are
  documented in `docs/14-local-model.md`, `docs/11-provider-noise.md` and the
  evaluation reports; they are declared limits, not hidden caveats.

## Ethics, privacy and licensing

- **No real patient data and no PHI.** Names, identifiers, addresses and
  clinical values are synthetic from the pinned generator; the Spain locale
  emits deliberately invalid identifiers. Do not add real documents to this
  repository.
- **Data licence:** CC-BY-4.0 for the synthetic corpus, predictions, labels,
  table and documentation in `evals/benchmark/` (full text in
  `evals/benchmark/LICENSE`). Attribute: "Clinical Document Intelligence
  Benchmark v1.0, Gonzalo Cruz (2026), CC-BY-4.0".
- **Code licence:** MIT for the repository source code (`LICENSE` at the
  repository root). Third-party dependencies keep their own licences
  (`tietai-synthea` Apache-2.0; CodiEsp CC-BY-4.0 and not redistributed).
- **No warranty / not legal advice.** The dataset is provided for research;
  clinical, regulatory (EU AI Act / MDR) and data-protection obligations remain
  with any deployer or downstream user.

## Maintenance, versioning and change control

- v1.0 is immutable: any change to split membership, degradation config,
  renderer, labels, scorer, calibration or table changes the bytes and must
  publish a new version directory (`v1.1`, `v2.0`), never edit `table.json`,
  `release.json` data entries or hand-edit labels.
- The builder needs the gitignored `data/splits/` tree and recorded prediction
  runs (see `evals/benchmark/README.md`); the evaluator needs only the
  committed release. Run `uv run benchmark` to verify every digest and rebuild
  the published table offline.
- Contact/issues: repository issue tracker at
  <https://github.com/gonzalo-cruz/clinical-doc-intelligence>.

## Citation and DOI

Version 1.0 is citable with the repository artefact URL and `CITATION.cff`:
`Gonzalo Cruz (2026). Clinical Document Intelligence Benchmark v1.0 (Version
1.0) [Data set]. https://github.com/gonzalo-cruz/clinical-doc-intelligence`.
The Zenodo deposit metadata is prepared in `.zenodo.json`; when the deposit
mints the DOI, record it in `CITATION.cff`, `release.json` (`doi` field,
written by `uv run python evals/benchmark/build.py --doi ...` / release
maintenance) and here, and cite that DOI with this exact version.
