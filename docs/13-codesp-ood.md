# CodiEsp OOD coding — diagnosis-only, hierarchy-aware

**Task:** FR-02. **Measured:** 2026-12-13. **Sample:** CodiEsp dev (250 case
reports, 2,677 annotated diagnosis instances) and test (250 case reports,
2,842 instances). The synthetic control is the dev split's 200 clean Spanish
notes (1,262 mapped condition instances).

This is the project's only real-text coding measurement. CodiEsp annotates a
whole case report with CIE-10 (2020) diagnosis codes and ships **no mention
spans**, so the coding step needs a localiser that does not invent gold. The
protocol reads the note, reports how often a diagnosis is lexically evidenced
at all, and then codes the note's own words. Every number is
**oracle-mention and evidence-conditional**: the gold code picks which span to
query, never the answer. It bounds the coding step; it is not an end-to-end
coding score.

## Provenance

| Field | Value |
|---|---|
| Corpus | CodiEsp — CLEF eHealth 2020 |
| DOI | [10.5281/zenodo.3837305](https://doi.org/10.5281/zenodo.3837305) |
| Licence | CC-BY-4.0 |
| Archive | `codiesp.zip`, 11.2 MB, SHA-256 `52b29023…16688`, MD5 `0642277a…5e28c` |
| Annotation used | `final_dataset_v4_to_publish/{train,dev,test}/*D.tsv` only (diagnosis; the procedure and X tracks are ignored) |
| Splits | 500 / 250 / 250 cases; 5,639 / 2,677 / 2,842 diagnosis instances |
| Corpus digest (all splits) | `100c9f16dfcd9bd4a549bf9bc369f5232acea6d736ea8ce9f6421c1e4d3693ba` |
| Table | CIE-10-ES diagnostics, 6.ª edición, enero 2026 (Ministerio de Sanidad) |
| Table SHA-256 | `3695159d8f9a5a77e7ecdcee29657debbee4ed74b470a6d6143e99c80a5782fc` |

The archive is downloaded to `data/external/codiesp/` (gitignored) and is
**never committed or redistributed**; `data/codiesp-checksum.json` records the
digests and `cdi.eval.codiesp` re-verifies them on every load (D27, FR-01).

## Protocol

1. **Coverage.** An annotated code is *covered* when it exists in the ES2026
   table. CodiEsp carries the 2020 vintage, so renamed or retired codes are
   unreachable no matter how good the coder is; they stay in the denominator.
2. **Evidencing.** For a covered code, the official description (minus the
   negated tail after `sin`) and the note are folded to lowercase ASCII,
   stopwords are dropped and abbreviations expand exactly as they do on the
   retrieval side. The longest contiguous run of shared tokens becomes the
   mention, and the run must contain a token with BM25 IDF ≥ **3.0**. That is
   a token present in no more than ~5 % of the table's 74,260 descriptions.
   The floor is deliberately permissive: it filters function words, not weak
   medical ones — `no` (IDF 2.65) fails, `enfermedad` (4.60) passes. It was
   frozen on **train**, not tuned on the reported splits (sweep below).
3. **Mention.** The mention is the note text, never the description: e.g.
   `duodenal` for K26.9, `estreñimiento` for K59.00, `hemangioma` for D18.09.
   A one-token mention is a real measurement of what the note said, not a
   truncation artefact.
4. **Coding.** The existing BM25 retriever (pool 20) and lexical reranker code
   the mention. Top-1 is exact top-1; top-5 is the gold code anywhere in the
   first five retrieval or reranked answers; hierarchy-aware credit is the
   project's metric (1.0 exact, 0.5 ancestor, 0 otherwise, D47 §4).
5. **Synthetic control.** The identical localiser, table and coder run on the
   dev split's clean **Spanish** notes, whose gold is the CIE-10-ES target of
   each mapped SNOMED concept (D46). English notes are excluded because they
   print the English fallback, outside the Spanish vocabulary by design (D30).
   Unmapped care-management concepts and the type-1-diabetes caveat row stay
   out, as in the synthetic fixture.

`uv run eval codiesp --split dev` prints the report; `--json PATH` writes it.

## The result

| Split | Instances | Covered | Evidenced | 2+ token run | Retrieval top-1 | Retrieval top-5 | Credit | Rerank top-1 | Rerank top-5 | Credit | End to end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 2,677 | 91.9 % | 70.0 % | 348 (20.2 %) | 43.6 % | 60.4 % | 0.436 | 46.3 % | 60.9 % | 0.463 | 29.8 % |
| test | 2,842 | 90.8 % | 71.0 % | 390 (21.3 %) | 44.7 % | 61.1 % | 0.447 | 46.6 % | 62.1 % | 0.466 | 30.0 % |

Coverage, evidencing and end to end are shares of annotated instances;
top-1/top-5/credit are shares of **evidenced** instances (dev n=1,723, test
n=1,833). The 2+ token column is the share of evidenced mentions whose run is
a multiword phrase. Dev and test agree within 1.2 points on every column, so
the split was not tuned through.

**Reading the waterfall.** Of 100 annotated diagnoses, ~91 exist in the 2026
table, ~64 are lexically evidenced, and ~30 are placed top-1 end to end by an
oracle localiser plus this coder. The ranking step is *not* the bottleneck:
when the note's words are localised, reranked top-1 is 46 % and top-5 is 61 %.
Coverage and evidencing are.

**Hierarchy credit ≈ top-1.** 0.463 against 46.3 % and 0.466 against 46.6 %:
on these spans the coder answers either exactly or not at all, and parent
answers that earn 0.5 are rare. The metric is reported because it is the
project's coding contract, not because it flatters the result.

## Synthetic → real delta

The control runs the same procedure, so the delta isolates the corpus.

| Quantity | Synthetic dev ES | CodiEsp dev | Delta |
|---|---:|---:|---:|
| Table coverage (of annotated) | 100.0 % | 91.9 % | −8.1 pts |
| Lexical evidencing (of covered) | 76.7 % | 70.0 % | −6.7 pts |
| Rerank top-1 (of evidenced) | 46.7 % | 46.3 % | −0.4 pts |
| Rerank top-5 (of evidenced) | 47.6 % | 60.9 % | +13.3 pts |
| Hierarchy credit | 0.467 | 0.463 | −0.004 |
| End to end (of annotated) | 35.8 % | 29.8 % | −6.0 pts |

On test the same table reads 90.8 % / 71.0 % / 46.6 % / 62.1 % / 0.466 /
30.0 %: −9.2, −5.7, −0.1, +14.5, −0.001, −5.8.

**What it says.** The lexer transfers: a Spanish clinical mention is codes
almost as well on real case reports as on rendered notes (46.3 % vs 46.7 %
top-1). What does not transfer is the vocabulary: roughly one in twelve real
diagnoses is outside the 2026 table (8.1 % on dev, 9.2 % on test), and three
in ten covered diagnoses are not named in the note's words closely enough for
a lexical localiser. That is where the
6-point end-to-end gap lives. The higher real top-5 is the useful surprise:
real mentions are broader, so the right code sits in the candidate list more
often even when the reranker does not promote it.

**Not comparable to D47.** D47's synthetic fixture is keyed by 45 distinct
curated mentions; here the synthetic control is instance-weighted over 1,262
rows and queries the note span, not the curated label, so retrieval top-1 is
35.4 % here against D47's 37.8 % for the distinct-label fixture. The two
rerank top-1 numbers coincide at 46.7 % (452/968 here, 21/45 in D47), which is
a coincidence of the ratio, not a replication.

## IDF floor sweep (train)

The floor is the only free constant, so it was fixed on train and reported
without reselection. Evidencing and coding on train:

| Floor | Evidenced | Rerank top-1 | Rerank top-5 | End to end |
|---:|---:|---:|---:|---:|
| 2.5 | 72.1 % | 46.4 % | 61.3 % | 30.8 % |
| **3.0** | **69.1 %** | **48.4 %** | **63.9 %** | **30.8 %** |
| 3.5 | 68.3 % | 48.8 % | 64.5 % | 30.7 % |

The composite varies by 0.1 point across the sweep: stricter evidence trades
denominator for precision almost exactly. The floor is not a knob that buys a
result.

## Limitations

- **Oracle mention.** The gold code chooses the span. The ranking numbers
  bound the coding step; the end-to-end number is an upper bound that assumes
  a localiser as good as the label. No end-to-end text→code claim is made.
- **Case reports, not discharge summaries.** CodiEsp is the CPF Spanish case
  report corpus; the synthetic side is a discharge summary. The document-type
  difference is unquantified here (D27).
- **Lexical evidence only.** Paraphrases, synonyms and abbreviations outside
  the declared table are invisible to the localiser. Evidencing is a lower
  bound on what a semantic localiser could find and an upper bound on what a
  lexical coder can use. The floor is also permissive: **197 of 1,723
  dev-evidenced rows (11.4 %)** rest on a strongest token no better than
  `enfermedad`, and those rows supply just 2 top-1 and 8 top-5 answers. A weak
  mention therefore counts as evidence but rarely scores, which makes the
  coding number pessimistic rather than inflated.
- **2020 vs 2026 vintage.** Codes absent from ES2026 stay unmeasured. Hierarchy
  credit cannot rescue a code that is not in the table.
- **No negation or family-history handling.** A negated mention inside a
  diagnosis code's lexical run still counts; CodiEsp has no negation gold, so
  this is declared, not fixed.

## Reproduce

```bash
uv run python scripts/build_coding_index.py --download   # CIE-10-ES table
uv run python scripts/realism_gap.py --download          # codiesp.zip, once
uv run eval codiesp --split dev --json /tmp/codesp-dev.json
uv run eval codiesp --split test --json /tmp/codesp-test.json
uv run eval codiesp --split train --min-idf 2.5          # sweep
```

The command reads local files only, calls no model, and writes nothing except
the optional JSON. The decision behind the protocol is D76.

---

# End-to-end LLM + Mondrian CRC + ACI on CodiEsp dev (FR-14)

**Task:** FR-14. **Measured:** 2026-12-13. **Sample:** CodiEsp dev (250 real
Spanish case reports, 2,677 annotated diagnosis instances). **Model:**
`deepseek/deepseek-flash` (`--reasoning off --workers 24 --max-tokens 8192`,
cached in `data/cache/llm`).

FR-02 above bounded the coding step with an oracle localiser. FR-14 runs the
full LLM-powered pipeline end to end on real Spanish clinical prose —
diagnosis-only extraction with mandatory verbatim evidence spans → BM25 +
reranker CIE-10-ES coding → frozen synthetic `structure-damage-v1` + `F3-08`
logistic scorer + Mondrian CRC (`alpha = 0.10` and decoupled `alpha_crit =
0.0075`) → online `F3-05` ACI (10 % audit rate) — with **zero refitting on
CodiEsp**.

## Structure & scope caveats

- **No 4-resource Patient FHIR assembly.** CodiEsp notes are journal case
  reports with document-level CIE-10 diagnosis codes only (no Synthea section
  headers, no `Patient`/`MedicationRequest`/`AllergyIntolerance` gold). Diagnosis
  extraction uses a dedicated `Condition.code`-only JSON schema and prompt
  (`cdi.eval.codiesp_extract`) over the same `LiteLlmClient`, `ReplayCache`,
  `CallLedger`, `TraceRecorder`, and verbatim `resolve_evidence` grounding,
  skipping the 4-resource Patient validator.
- **Spanish prose negation cues.** Synthea's synthetic negation table (`cues.py`)
  only includes four Spanish cues (`niega`, `sin`, `no presenta`, `no constatar`).
  Real prose uses `No antecedentes de...`, `negativo/a`, `ausencia de`, `se
  descarta`, `no refiere`, etc.; `resolve_diagnosis_evidence` extends clause-level
  negation verification to real Spanish negation cues while still failing any
  negated claim lacking a cue.
- **Document-level gold only.** Coding and OOD conformal correctness are
  measured on extracted `present` diagnosis mentions (`2,796`) against each
  case report's gold code set (`negated` mentions are reported in extraction and
  excluded from diagnosis coding, because CodiEsp carries no negation gold).

## 1. LLM extraction & verbatim grounding

| Metric | Value |
|---|---:|
| Schema-valid documents (final / attempt 0) | 223/250 (89.2 %) / 205/250 (82.0 %) |
| Bounded retry (`max_retries=2`) | 18 recovered / 27 failed |
| Total LLM calls (live / cache hits) | 326 (308 live / 18 cache hits) |
| Tokens (prompt + completion) | 438,208 + 241,210 = 679,418 |
| Live extraction cost | **EUR 0.1645** |
| Provider call latency (mean / p50 / p95) | 2,576 ms / 2,394 ms / 4,528 ms |
| Offline `--replay-only` verification | **326 hits, 0 live calls, EUR 0.0000, byte-identical** |
| Extracted mentions (total / present / negated) | 3,378 (13.51/doc: 2,796 present, 582 negated) |
| Attempt-0 raw groundedness / unsupported-claim rate | 98.7 % / 1.3 % (52/3,896) |
| Final enforced verbatim groundedness | **100.0 %** (3,378/3,378) |

All 27 failed documents (10.8 %) were rejected by mandatory verbatim
evidence-span grounding (`no verbatim supporting evidence`), where the model
normalised or paraphrased a finding instead of copying a contiguous span and
did not fix it within two retries.

## 2. End-to-end CIE-10-ES coding (no oracle localiser)

All `2,796` extracted `present` mentions were piped through `CodeIndex`
(BM25, pool 20) and `CodeReranker`, deduplicated to `2,298` document-level
predicted codes (`9.19/doc` vs `10.71` gold/doc and `9.84` ES2026-covered/doc).
At mention level against document gold: retrieval top-1 `18.9 %`, rerank top-1
`20.2 %` (top-5 `28.9 %`), ancestor `21.5 %`, 3-char block `28.9 %`.

Document-level precision, recall, and F1 (using 1-to-1 maximum-weight bipartite
matching for hierarchy credit: `1.0` exact, `0.5` ancestor / 3-char block):

| Gold scope | Match mode | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| All gold (2,677) | Exact | 21.7 % | 18.6 % | **20.0 %** | 18.6 % | 17.9 % | 17.6 % |
| All gold (2,677) | Hierarchy (ancestor) | 22.4 % | 19.2 % | 20.7 % | 19.4 % | 18.6 % | 18.3 % |
| All gold (2,677) | Hierarchy (3-char block) | 25.8 % | 22.2 % | 23.9 % | 22.3 % | 22.1 % | 21.3 % |
| ES2026-covered (2,460) | Exact | 21.7 % | 20.2 % | **20.9 %** | 18.6 % | 19.2 % | 18.2 % |
| ES2026-covered (2,460) | Hierarchy (ancestor) | 21.7 % | 20.2 % | 20.9 % | 18.6 % | 19.2 % | 18.2 % |
| ES2026-covered (2,460) | Hierarchy (3-char block) | 24.9 % | 23.3 % | 24.0 % | 21.4 % | 22.6 % | 21.1 % |
| *FR-02 oracle-mention bound* | *Exact (annotated / covered)* | *—* | *29.8 % / 32.4 %* | *—* | *—* | *—* | *—* |

Without an oracle localiser, end-to-end recall reaches `18.6 %` on all gold
codes (`20.2 %` on ES2026-covered gold) against FR-02's `29.8 %` oracle-mention
upper bound — a `11.2 pp` gap explained by (a) 27 ungrounded/failed documents
contributing zero predictions, (b) broad LLM prose spans vs concise index
descriptions, and (c) lexical BM25 inability to bridge clinical paraphrases
outside the abbreviation table.

## 3. Zero-shot OOD Mondrian CRC & decoupled alpha transfer

All scorers and thresholds were frozen on synthetic `calibration` (`llm-calibration-deepseek-flash-v1`,
600 documents / 60,478 fields, `structure-damage-v1` cutoff `0.840`).

### Covariate drift & quality-proxy collapse

- `structure-damage-v1`: **250/250 (100.0 %)** CodiEsp notes fall into the
  `low` quality bucket (`0/250` segmented, mean `section_drop = 5.00/5`, median
  quality score `0.200` `[0.196, 0.200]`) vs `57.2 %` `low` bucket in the
  synthetic degraded reference (`drift_reference.json`). Because every CodiEsp
  mention is `Condition.code`, 100 % of extracted mentions land in `low/critical`.
- `FO-08` covariate drift gauges (`KS > 0.25` alert threshold) fire `FIRING` on
  all five monitored features:

| Feature | Synthetic ref mean | CodiEsp OOD mean | KS | PSI | `QualityProxyDrift` |
|---|---:|---:|---:|---:|---|
| `quality_score` | 0.633 | 0.200 | **0.652** | 8.554 | FIRING |
| `low_bucket` | 0.572 | 1.000 | **0.428** | 5.794 | FIRING |
| `token_length` | 148.780 | 352.296 | **0.596** | 4.002 | FIRING |
| `section_drop` | 2.150 | 5.000 | **0.652** | 8.752 | FIRING |
| `es_share` | 0.500 | 1.000 | **0.500** | 6.908 | FIRING |

- `F3-08` `calibrated-lr-v1` collapse: on synthetic calibration, 5-fold OOF AUC
  is `0.921` (Brier `0.044`). Zero-shot on CodiEsp (`2,796` mentions), OOD AUC
  drops to **`0.458`** exact / **`0.463`** ancestor (Brier `0.639`; median
  score `0.0821`, mean `0.1154`, range `[0.0223, 0.9516]`). Because CodiEsp text
  is clean UTF-8 prose with verbatim spans (`mojibake=false`, `edit=exact`,
  `digit_words=none`), the synthetic logistic scorer mistakes clean formatting for
  low error probability even though downstream lexical coding fails 79.8 % of
  the time.

### Zero-shot frozen thresholds (2,796 coded `Condition.code` mentions)

Frozen `low/critical` thresholds: `calibrated-lr-v1 @ alpha=0.10` = `0.7359`;
decoupled `calibrated-lr-v1 @ alpha_crit=0.0075` = `0.0294`; `heuristic-v1 @
alpha=0.10` = `0.3024`.

| Policy | Correctness | Raw acc. | Review vol. | Coverage | Accepted-error risk | Accepted loss |
|---|---|---:|---:|---:|---:|---:|
| `calibrated-lr-v1` (`alpha=0.10`) | Exact | 20.2 % | 1.4 % | **21.4 %** | 79.8 % | 78.6 % |
| Decoupled `calibrated-lr-v1` (`alpha_crit=0.0075`) | Exact | 20.2 % | **99.9 %** | **99.9 %** | 66.7 % | 0.1 % |
| `heuristic-v1` (`alpha=0.10`) | Exact | 20.2 % | 0.0 % | 20.2 % | 79.8 % | 79.8 % |
| `calibrated-lr-v1` (`alpha=0.10`) | Hierarchy (ancestor) | 21.5 % | 1.4 % | **22.7 %** | 78.4 % | 77.3 % |
| Decoupled `calibrated-lr-v1` (`alpha_crit=0.0075`) | Hierarchy (ancestor) | 21.5 % | **99.9 %** | **99.9 %** | 66.7 % | 0.1 % |
| `heuristic-v1` (`alpha=0.10`) | Hierarchy (ancestor) | 21.5 % | 0.0 % | 21.5 % | 78.5 % | 78.5 % |
| `calibrated-lr-v1` (`alpha=0.10`) | Hierarchy (3-char) | 28.9 % | 1.4 % | **29.9 %** | 71.1 % | 70.1 % |
| Decoupled `calibrated-lr-v1` (`alpha_crit=0.0075`) | Hierarchy (3-char) | 28.9 % | **99.9 %** | **100.0 %** | 33.3 % | 0.0 % |
| `heuristic-v1` (`alpha=0.10`) | Hierarchy (3-char) | 28.9 % | 0.0 % | 28.9 % | 71.1 % | 71.1 % |

**Honest finding:** Static synthetic CRC at `alpha = 0.10` fails completely
under this OOD shift (`21.4 %` coverage, `79.8 %` accepted-error risk) because
the frozen `low/critical` threshold (`0.736`) was calibrated on ~32 % error rate
and trusts clean-looking spans. Tightening to `F3-14`'s `alpha_crit = 0.0075`
(`0.0294`) sits below almost every CodiEsp score, escalating `99.9 %` of
mentions (`2,793/2,796`) and recovering `99.9 %` coverage at near-full human
review.

## 4. Online ACI under real OOD shift (`alpha = 0.10`, 10 % audit rate)

Running `F3-05` online ACI (`gamma = 0.02`, `audit_rate = 0.10`,
`window_documents = 20`, `seed = 20260101`) with thresholds refitted exclusively
from synthetic `calibrated_samples` across the 250-case stream (13 windows):

| Correctness | Epochs | Init `alpha` | Final `alpha` | Cumulative cov. | Long-run cov. (2nd half) | Min window | Review vol. | Target (90 %) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Exact | 1 | 0.100 | **0.0125** | 59.0 % | **92.2 %** | 44.8 % | 49.0 % | **pass** |
| Hierarchy (ancestor) | 1 | 0.100 | 0.0171 | 57.8 % | 88.7 % | 45.8 % | 46.9 % | FAIL |
| Hierarchy (3-char) | 1 | 0.100 | 0.0110 | 56.0 % | 78.2 % | 46.4 % | 39.0 % | FAIL |
| Exact *(convergence diag.)* | 5 | 0.100 | 0.0097 | 90.5 % | **99.9 %** | 99.5 % | 88.3 % | **pass** |
| Hierarchy (ancestor) *(diag.)* | 5 | 0.100 | 0.0136 | 90.7 % | **99.9 %** | 99.5 % | 88.4 % | **pass** |

**What ACI actually does on real shift:** Within the first 7 windows (140 cases),
the 10 % spot audit sees `61–90 %` accepted-error loss and drives `alpha_t` down
from `0.1000` to `0.0125` (exact). At step 8, the refitted synthetic
`low/critical` threshold crosses below the bulk of CodiEsp scores, jumping
window coverage from `16.2–44.8 %` to `99.5–100.0 %` for steps 8–13 and
recovering second-half long-run coverage to **92.2 %** (`pass`). Under hierarchy
credit (where slightly higher raw accuracy slows `alpha_t` decay by 1–2
windows), the 1-epoch second-half average still includes the pre-cliff windows
(`88.7 %` ancestor, `78.2 %` 3-char), and converges to **99.9 %** (`pass`) over
the `F3-05` 5-epoch stream at `88 %` review volume.

## Reproduce FR-14

```bash
# Live run (cached in data/cache/llm; ~EUR 0.16)
uv run eval codiesp-llm --split dev --model deepseek/deepseek-flash \
  --reasoning off --workers 24 --max-tokens 8192

# Offline zero-cost replay verification (0 live calls, byte-identical extractions)
uv run eval codiesp-llm --split dev --model deepseek/deepseek-flash \
  --reasoning off --workers 24 --max-tokens 8192 --replay-only \
  --run-dir data/runs/codiesp-dev-deepseek-flash-v1-replay \
  --out data/reports/codiesp-llm-dev-replay --force
```

The decision behind the FR-14 OOD protocol is D77.
