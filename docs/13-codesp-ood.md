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
