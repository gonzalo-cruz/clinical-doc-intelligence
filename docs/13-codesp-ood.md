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

# End-to-end LLM + Mondrian CRC + ACI on CodiEsp dev (FR-14 + V2-02 re-measurement)

**Task:** FR-14, re-measured by V2-02. **Measured:** 2026-12-13; re-measured
2026-12-15 after mention-level partial grounding and the template-free quality
proxy. **Sample:** CodiEsp dev (250 real Spanish case reports, 2,677 annotated
diagnosis instances). **Model:** `deepseek/deepseek-flash` (`--reasoning off`,
cached in `data/cache/llm`; the V2-02 replay used 250 cached attempts with
`0` live calls).

FR-02 above bounded the coding step with an oracle localiser. FR-14 runs the
full LLM-powered pipeline end to end on real Spanish clinical prose —
diagnosis-only extraction with mandatory verbatim evidence spans → BM25 +
reranker CIE-10-ES coding → frozen synthetic `ocr-noise-perplexity-v2` + `F3-08`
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
- **Partial mention-level grounding (V2-02).** An ungrounded model mention is
  dropped individually and counted; the remaining grounded mentions keep the
  document valid. A document whose payload has no grounded mention left is
  still rejected at the retry cap, and every accepted mention remains
  **100.0 % verbatim grounded**. This recovers all 27 previously failed
  documents (and 18 more documents that dropped a bad mention before retry)
  without accepting a single paraphrase.
- **Spanish prose negation cues.** Synthea's synthetic negation table (`cues.py`)
  only includes four Spanish cues (`niega`, `sin`, `no presenta`, `no constatar`).
  Real prose uses `No antecedentes de...`, `negativo/a`, `ausencia de`, `se
  descarta`, `no refiere`, etc.; `resolve_diagnosis_evidence` extends clause-level
  negation verification to real Spanish negation cues while still failing any
  negated claim lacking a cue.
- **Document-level gold only.** Coding and OOD conformal correctness are
  measured on extracted `present` diagnosis mentions (`3,184`) against each
  case report's gold code set (`negated` mentions are reported in extraction and
  excluded from diagnosis coding, because CodiEsp carries no negation gold).

## 1. LLM extraction & verbatim grounding

| Metric | Value |
|---|---:|
| Schema-valid documents (final / attempt 0) | **250/250 (100.0 %)** / 250/250 (100.0 %) |
| Bounded retry (`max_retries=2`) | 0 recovered / **0 failed** |
| Total LLM calls (live / cache hits) | 250 (0 live / 250 cache hits) |
| Tokens (prompt + completion) | replay; live V1 totals 438,208 + 241,210 = 679,418 |
| Live extraction cost | **EUR 0.0000** replay (V1 live run was EUR 0.1645) |
| Offline `--replay-only` verification | **250 hits, 0 live calls, byte-identical** |
| Accepted mentions (present / negated) | 3,844 (15.38/doc: 3,184 present, 660 negated) |
| Dropped ungrounded mentions (documents) | 52 (45 docs) |
| Attempt-0 raw groundedness / unsupported-claim rate | 98.7 % / 1.3 % (52/3,896) |
| Final enforced verbatim groundedness | **100.0 %** (3,844/3,844) |

Before V2-02, 27 documents were rejected because one ungrounded mention failed
the whole document. Dropping that mention individually recovers every grounded
claim in those notes: 3,844 accepted mentions remain 100 % verbatim grounded,
and only the 52 unsupported mentions are discarded.

## 2. End-to-end CIE-10-ES coding (no oracle localiser)

All `3,184` extracted `present` mentions were piped through `CodeIndex`
(BM25, pool 20) and `CodeReranker`, deduplicated to `2,625` document-level
predicted codes (`10.50/doc` vs `10.71` gold/doc and `9.84` ES2026-covered/doc).
At mention level against document gold: retrieval top-1 `19.1 %`, rerank top-1
`20.4 %` (top-5 `28.7 %`), ancestor `21.8 %`, 3-char block `29.4 %`.

Document-level precision, recall, and F1 (using 1-to-1 maximum-weight bipartite
matching for hierarchy credit: `1.0` exact, `0.5` ancestor / 3-char block):

| Gold scope | Match mode | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| All gold (2,677) | Exact | 22.0 % | 21.6 % | **21.8 %** | 21.0 % | 20.2 % | 19.8 % |
| All gold (2,677) | Hierarchy (ancestor) | 22.8 % | 22.3 % | 22.5 % | 21.8 % | 20.9 % | 20.6 % |
| All gold (2,677) | Hierarchy (3-char block) | 26.3 % | 25.8 % | 26.0 % | 25.2 % | 25.0 % | 24.1 % |
| ES2026-covered (2,460) | Exact | 22.0 % | 23.5 % | **22.7 %** | 21.0 % | 21.7 % | 20.5 % |
| ES2026-covered (2,460) | Hierarchy (ancestor) | 22.0 % | 23.5 % | 22.7 % | 21.0 % | 21.7 % | 20.5 % |
| ES2026-covered (2,460) | Hierarchy (3-char block) | 25.3 % | 27.0 % | 26.1 % | 24.1 % | 25.7 % | 23.8 % |
| *FR-02 oracle-mention bound* | *Exact (annotated / covered)* | *—* | *29.8 % / 32.4 %* | *—* | *—* | *—* | *—* |

Without an oracle localiser, end-to-end recall reaches `21.6 %` on all gold
codes (`23.5 %` on ES2026-covered gold) against FR-02's `29.8 %` oracle-mention
upper bound — an `8.2 pp` gap explained by broad LLM prose spans vs concise
index descriptions and lexical BM25 inability to bridge clinical paraphrases
outside the abbreviation table.

## 3. Zero-shot OOD Mondrian CRC & decoupled alpha transfer

All scorers and thresholds were frozen on synthetic `calibration`
(`llm-calibration-deepseek-flash-v1`, 600 documents / 60,478 fields,
`ocr-noise-perplexity-v2` cutoff `0.8881`).

### Covariate drift & quality-bucket spread

- `ocr-noise-perplexity-v2` replaces the Synthea-header proxy with three
  template-free signals: OCR mixed-token noise, encoding/control character
  noise and a compression-perplexity penalty. CodiEsp notes now split
  **35/250 (14.0 %) `low` / 215/250 (86.0 %) `high`** (score median `0.934`
  `[0.676, 1.000]`; mean OCR noise `0.053`, character noise `0.000`,
  perplexity `0.178`) instead of falling 100 % into `low` at a constant `0.200`.
  The synthetic degraded reference has `90.0 %` `low` at the same cutoff.
- `FO-08` covariate drift gauges (`KS > 0.25` alert threshold) still fire on
  all seven monitored features under the domain shift, as expected for real
  prose vs synthetic notes:

| Feature | Synthetic ref mean | CodiEsp OOD mean | KS | PSI | `QualityProxyDrift` |
|---|---:|---:|---:|---:|---|
| `quality_score` | 0.759 | 0.928 | **0.799** | 5.152 | FIRING |
| `low_bucket` | 0.900 | 0.140 | **0.760** | 0.000 | FIRING |
| `token_length` | 148.780 | 352.296 | **0.596** | 4.002 | FIRING |
| `ocr_noise` | 0.464 | 0.053 | **0.791** | 5.351 | FIRING |
| `character_noise` | 0.047 | 0.000 | **0.403** | 5.072 | FIRING |
| `perplexity` | 0.122 | 0.178 | **0.389** | 1.268 | FIRING |
| `es_share` | 0.500 | 1.000 | **0.500** | 6.908 | FIRING |

- `F3-08` `calibrated-lr-v1` still collapses OOD: synthetic 5-fold OOF AUC
  `0.938` (Brier `0.042`) → CodiEsp (`3,184` mentions) OOD AUC **`0.447`**
  exact / **`0.454`** ancestor (Brier `0.750`; median score `0.010`, mean
  `0.033`, range `[0.003, 0.892]`). Clean prose still looks confident to the
  synthetic logistic model although downstream lexical coding fails `79.5 %` of
  the time.

### Zero-shot frozen thresholds (3,184 coded `Condition.code` mentions)

Frozen `low/critical` thresholds: `calibrated-lr-v1 @ alpha=0.10` = `0.8265`;
decoupled `calibrated-lr-v1 @ alpha_crit=0.0075` = `0.0320`; `heuristic-v1 @
alpha=0.10` = `0.1919`.

| Policy | Correctness | Raw acc. | Review vol. | Coverage | Accepted-error risk | Accepted loss |
|---|---|---:|---:|---:|---:|---:|
| `calibrated-lr-v1` (`alpha=0.10`) | Exact | 20.4 % | 0.1 % | **20.5 %** | 79.5 % | 79.5 % |
| Decoupled `calibrated-lr-v1` (`alpha_crit=0.0075`) | Exact | 20.4 % | 11.0 % | **28.6 %** | 80.2 % | 71.4 % |
| `heuristic-v1` (`alpha=0.10`) | Exact | 20.4 % | 0.0 % | 20.4 % | 79.5 % | 79.5 % |
| `calibrated-lr-v1` (`alpha=0.10`) | Hierarchy (ancestor) | 21.8 % | 0.1 % | **21.9 %** | 78.2 % | 78.1 % |
| Decoupled `calibrated-lr-v1` (`alpha_crit=0.0075`) | Hierarchy (ancestor) | 21.8 % | 11.0 % | **29.9 %** | 78.7 % | 70.1 % |
| `heuristic-v1` (`alpha=0.10`) | Hierarchy (ancestor) | 21.8 % | 0.0 % | 21.8 % | 78.2 % | 78.2 % |
| `calibrated-lr-v1` (`alpha=0.10`) | Hierarchy (3-char) | 29.4 % | 0.1 % | **29.5 %** | 70.5 % | 70.5 % |
| Decoupled `calibrated-lr-v1` (`alpha_crit=0.0075`) | Hierarchy (3-char) | 29.4 % | 11.0 % | **36.7 %** | 71.1 % | 63.3 % |
| `heuristic-v1` (`alpha=0.10`) | Hierarchy (3-char) | 29.4 % | 0.0 % | 29.4 % | 70.6 % | 70.6 % |

**Honest finding:** Static synthetic CRC at `alpha = 0.10` still fails under
this OOD shift (`20.5 %` coverage, `79.5 %` accepted-error risk) because the
frozen threshold trusts clean-looking Spanish prose while downstream lexical
coding fails most mentions. Tightening to `F3-14`'s `alpha_crit = 0.0075`
(`0.0320`) escalates `11.0 %` of mentions and lifts exact coverage to `28.6 %`,
still far below the 90 % target: the bottleneck is now the OOD scorer/coder,
not grounding or the quality bucket.

## 4. Online ACI under real OOD shift (`alpha = 0.10`, 10 % audit rate)

Running `F3-05` online ACI (`gamma = 0.02`, `audit_rate = 0.10`,
`window_documents = 20`, `seed = 20260101`) with thresholds refitted exclusively
from synthetic `calibrated_samples` across the 250-case stream (13 windows):

| Correctness | Epochs | Init `alpha` | Final `alpha` | Cumulative cov. | Long-run cov. (2nd half) | Min window | Review vol. | Target (90 %) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Exact | 1 | 0.100 | 0.0016 | 55.2 % | 90.3 % | 36.7 % | 44.0 % | FAIL |
| Hierarchy (ancestor) | 1 | 0.100 | 0.0010 | 52.5 % | 83.4 % | 37.6 % | 39.8 % | FAIL |
| Hierarchy (3-char) | 1 | 0.100 | 0.0010 | 49.4 % | 68.8 % | 22.0 % | 29.7 % | FAIL |
| Exact *(convergence diag.)* | 5 | 0.100 | 0.0010 | 88.6 % | **97.5 %** | 32.1 % | 85.7 % | **pass** |
| Hierarchy (ancestor) *(diag.)* | 5 | 0.100 | 0.0010 | 87.5 % | **96.2 %** | 32.8 % | 84.1 % | **pass** |

**What ACI actually does on real shift:** the 10 % spot audit sees high
accepted-error loss and pushes `alpha_t` to the `0.001` floor; over five epochs
the loop adapts and holds second-half long-run coverage at `97.5 %` exact
(`pass`) and `96.2 %` ancestor (`pass`) at `~85 %` review volume. One epoch of
250 cases is too short to reach the target under this shift.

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

The decision behind the FR-14 OOD protocol is D77; the V2-02 partial-grounding
and quality-proxy decision is D87.

---

# V2 vs V1 head-to-head on CodiEsp dev (V2-10)

**Task:** V2-10. **Measured:** 2026-12-15. **Sample:** the same 250 CodiEsp dev
case reports and 2,677 annotated diagnosis codes; paired document bootstrap,
2,000 resamples, seed `20260101`, 95 % percentile interval. **Fit:** the V2-04
coder scorer and Mondrian thresholds use only the 150 sampled CodiEsp `train`
notes (article-id disjoint from dev/test); dev/test labels never enter the fit.
**Reproduce:** `uv run eval head-to-head --resamples 2000 --replay-only`.
Full report: `docs/23-head-to-head.md`; figure:
`docs/figures/codesp-pareto.svg`.

## 1. End-to-end CIE-10-ES coding

V1 is the frozen FR-14 run (`codiesp-dev-deepseek-flash-v1-replay`: 223/250
valid documents, 2,796 present mentions, BM25 + lexical reranker). V2 is the
V2-02 partial-grounding run (`codiesp-dev-deepseek-flash-v2`: **250/250**
valid documents, 3,184 present mentions) coded by V2-01 hybrid BM25+dense +
crosswalk + batched LLM candidate reranker.

| Gold scope | Match | V1 micro F1 | V2 micro F1 | Δ micro (95 % CI) | p(Δ≤0) | V1 macro F1 | V2 macro F1 | Δ macro (95 % CI) |
|---|---|---:|---:|---|---:|---:|---:|---|
| All gold | Exact | 20.0 % | **40.8 %** | **+20.79 pp** [+18.82, +22.72] | 0.0000 | 17.6 % | **36.6 %** | **+19.03 pp** [+16.78, +21.26] |
| All gold | Ancestor | 20.7 % | **40.8 %** | **+20.11 pp** [+18.19, +22.04] | 0.0000 | 18.3 % | **36.6 %** | **+18.36 pp** [+16.23, +20.56] |
| All gold | 3-char block | 23.9 % | **45.4 %** | **+21.58 pp** [+19.74, +23.47] | 0.0000 | 21.3 % | **41.6 %** | **+20.29 pp** [+18.29, +22.39] |

Mention top-1 rises from 20.2 % to 29.5 %. The paired interval excludes zero on
every coding row.

## 2. OOD scorer AUC / Brier

The V1 collapse is reproduced on its own 2,796 mentions (AUC `0.445`, Brier
`0.755`; the task brief quoted `0.458 / 0.639` from an earlier read). V2-03's
domain-agnostic scorer, still fitted only on the synthetic calibration split,
reaches AUC **0.693** / Brier **0.202** zero-shot on the V2 population. The
V2-04 refit on real LLM-extracted CodiEsp-train mentions reaches AUC **0.895** /
Brier **0.119**, with train OOF AUC `0.884` / Brier `0.125`.

| Population | Rows | Wrong | AUC | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| V1 `calibrated-lr-v1` (FR-14, zero-shot) | 2,796 | 79.8 % | 0.445 | 0.755 | 3.336 |
| V2-03 coder scorer (synthetic OOF, zero-shot) | 3,184 | 70.5 % | 0.693 | 0.202 | 0.708 |
| V2-04 coder scorer (CodiEsp-train OOF) | 3,184 | 70.5 % | **0.895** | **0.119** | 0.346 |
| V2-04 CodiEsp-train OOF | 2,200 | 70.5 % | 0.884 | 0.125 | 0.359 |
| V2-03 coder scorer (coded mentions only — non-abstained) | 1,813 | 48.2 % | 0.648 | 0.288 | 1.006 |
| V2-04 coder scorer (coded mentions only — non-abstained) | 1,813 | 48.2 % | **0.730** | **0.209** | 0.607 |

Abstention split on V2 dev mentions: **1,813 coded (56.9 %)** vs **1,371
abstained (43.1 %)**. Excluding reranker abstentions (`selected_code=None`)
removes the deterministic abstention signal; V2-04 still reaches AUC **0.730** /
Brier **0.209** on emitted codes alone.

Paired document-bootstrap deltas (exact correctness): V2-03 vs V1 AUC
**+0.248** [+0.213, +0.282], Brier **−0.553** [−0.578, −0.526]; V2-04 vs V1
AUC **+0.450** [+0.422, +0.480], Brier **−0.636** [−0.659, −0.611]. Every
interval excludes zero; the full ancestor/block3 rows are in the report.

## 3. Review policy and Pareto curve

| Policy | Fields | Review volume | Accepted errors | Critical miss | Coverage |
|---|---:|---:|---:|---:|---:|
| V1 fail-safe (no CodiEsp threshold; review every mention) | 2,796 | 100.0 % | 0 | 0.00 % | 100.00 % |
| V1 static `calibrated-lr-v1` (alpha 0.10, synthetic thresholds) | 2,796 | 0.1 % | 2,230 | 79.76 % | 20.24 % |
| V2 recalibrated coder + Mondrian CRC (alpha 0.10) | 3,184 | 71.6 % | 273 | 8.57 % | **91.43 %** |
| V2 least-review point at ≤2 % miss (alpha 0.025) | 3,184 | **89.0 %** | 61 | **1.92 %** | 98.08 % |
| V2 alpha 0.10, `e_r = 0.02` | 3,184 | 73.6 % | 240 | 9.01 % | 90.99 % |
| V2 alpha 0.10, `e_r = 0.05` | 3,184 | 78.6 % | 167 | 9.18 % | 90.82 % |
| V2 deployed policy on coded mentions only (`alpha=0.10`) | 1,813 | 50.1 % | 273 | 15.06 % | 84.94 % |
| V2 coded-only Mondrian CRC (`alpha=0.10`, abstentions routed separately) | 1,813 | **63.3 %** | 158 | 8.71 % | **91.29 %** |
| V2 coded-only least-review at ≤2 % miss (`alpha=0.025`) | 1,813 | 89.6 % | 25 | **1.38 %** | 98.62 % |

The V1 static policy reproduces the collapse: it reviews 0.1 % of mentions and
accepts 79.76 % of them wrong (coverage 20.24 %). The fail-safe reference is
100.0 % review, not 99.9 %. V2 at alpha 0.10 reviews 71.6 % at 8.57 % miss and
91.43 % coverage. Reaching the ≤2 % critical-miss target still costs 89.0 %
review, so selective automation is real but expensive on this OOD population.
At `e_r = 0.02`/`0.05` the reviewer's own error consumes part of the budget;
coverage stays just above 90 % only because review volume also rises.

Per-stratum V2 coverage at alpha 0.10: high/critical 91.3 % at 72.4 % review
and low/critical 92.6 % at 64.9 % review. CodiEsp carries no non-critical gold,
so the two non-critical strata are uncalibrated and every field escalates.

## 4. Online ACI

V1's historical single-budget ACI needs five epochs to reach 98.4 % long-run
exact coverage at 87.0 % review; one epoch reaches 89.8 % and misses the 90 %
target. V2's per-stratum ACI reaches 90.4 % long-run exact coverage at 70.8 %
review in one epoch and 90.4 % at 70.3 % in five; ancestor and 3-char rows pass
in both. At one epoch the high/critical stratum lands at 89.9 %, a 0.1-point
miss; the low/critical stratum is 93.3 %. This is a finite-sample near-miss, not
a different policy.

## 5. Synthetic dev: template and V2-08 prose

| Version | Variant | Documents | Macro F1 | Critical miss | Review volume | Coverage |
|---|---|---:|---:|---:|---:|---:|
| V1 Benchmark 1.0 B3 (Mondrian) | clean | 400 | 99.8 % | 0.0 % | 1.6 % | 99.8 % |
| V1 Benchmark 1.0 B3 (Mondrian) | degraded | 357 | 79.9 % | 16.0 % | 33.6 % | 88.1 % |
| V2 current policy (template replay) | clean | 400 | 99.8 % | 0.0 % | 3.1 % | 99.8 % |
| V2 current policy (template replay) | degraded | 357 | 79.9 % | **1.7 %** | 40.8 % | 85.6 % |
| V2-08 prose renderer (V2 policy) | clean | 400 | 99.9 % | 0.0 % | 3.0 % | 99.9 % |

The extraction prompt/model did not change, so the clean/degraded predictions
are the frozen V1 run replayed byte-for-byte; the V2 row differs in the scoring
and conformal policy. The prose row is a declared V2-08 variant, never pooled
with the template surface. V2's degraded policy trades 7.2 pp more review for a
14.3-point lower critical miss; its overall coverage is 2.5 pp lower than the
V1 B3 row, which is reported rather than hidden. The per-stratum rows in
`docs/23-head-to-head.md` are harsher than the pooled number: degraded
high/critical is 69.4 %, high/non-critical 70.3 % and low/non-critical 76.6 %,
while low/critical is 100.0 %. The pooled 85.6 % is not a per-stratum pass.

Cost/latency per document: V1 CodiEsp extraction EUR 0.00066/doc (3,174 ms/doc),
V1 rerank EUR 0.00149/doc (1,068 ms/doc); V2 extraction was a 250/250 cache
replay (EUR 0.0000), V2 rerank EUR 0.00026/doc with 38 live calls and 212 cache
hits (228 ms/doc). Synthetic dev V1 live extraction was EUR 0.00310/doc
(16,855 ms/doc); V2 prose extraction was EUR 0.00122/doc (4,658 ms/doc).

## Honest limits

- **No oracle mentions.** Both sides are extraction → coding end to end; V1's
  27 failed documents stay empty, V2's 250/250 enter the comparison.
- **V2 review volume is high.** 71.6 % at alpha 0.10 and 89.0 % at the 2 %
  target. The scorer is better ordered, but the acceptable-error budget cannot
  certify more automation on this shift.
- **Finite-sample ACI near-miss.** V2 exact one-epoch long-run coverage is
  90.4 % pooled but high/critical is 89.9 %, so the stratum verdict fails by
  0.1 pp; five epochs pass.
- **Prose is clean-only.** V2-08 prose mode is measured on the clean variant as
  its own row; no degraded-prose or real-prose claim is made.
- **V1 reference numbers drift slightly by re-measurement.** The task brief's
  `0.458 / 0.639` and `99.9 % / 21.4 %` are not reproduced on this checkout;
  the measured values (0.445 / 0.755 and 100.0 % / 20.24 %) are reported.
