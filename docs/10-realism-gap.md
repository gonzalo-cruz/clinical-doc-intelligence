# Realism gap — synthetic notes vs CodiEsp

**Task:** FC-12. **Measured:** 2026-11-26. **Sample:** 200 unannotated CodiEsp
clinical cases and 200 rendered synthetic Spanish discharge summaries.

The synthetic side is the current renderer (FC-05/FC-06) over 200 bundles from
the seeded corpus, with seed `20260101`. The real side is CodiEsp's
**background** split, which ships without annotations. No labels are used on
either side.

## Provenance

| Field | Value |
|---|---|
| Corpus | CodiEsp — CLEF eHealth 2020 |
| DOI | [10.5281/zenodo.3837305](https://doi.org/10.5281/zenodo.3837305) |
| Citation | Miranda-Escalada A, Gonzalez-Agirre A, Armengol-Estapé J, Krallinger M. *Overview of automatic clinical coding at CodiEsp, CLEF eHealth 2020.* |
| Licence | CC-BY-4.0 |
| Archive | `codiesp.zip`, 11.2 MB |
| SHA-256 | `52b290233906a2eb589ac7b1d9429adeac88f6a9cae8b0d3c180504afbe61688` |
| MD5 | `0642277ab2e7234f7053316b57c5e28c` (matches Zenodo) |
| Text used | `final_dataset_v4_to_publish/background/text_files/` (2,751 unannotated cases) |
| Sample | 200 cases, first 200 by SHA-256 of file name |
| Sample SHA-256 | `c0d96092b2e0e1fce074a31d1da0d4b0779edccb53a564b9811b836476c6c819` |
| Synthetic corpus SHA-256 | `1504838176180356ea1f3443a80a31bea37bd392637ebbb08c02e3f3adea0521` |

The archive is downloaded to `data/external/codiesp/` (gitignored) and is
**never committed or redistributed**. `data/codiesp-checksum.json` records the
hashes; `data/realism-gap-metrics.json` records every number in the table, the
structural counts below, and the synthetic sample digest. Reproduce with:

```bash
uv run python scripts/generate_data.py --seed 20260101 --population 620  # clean checkout
uv run python scripts/realism_gap.py --download
```

Add `--force` to `generate_data.py` when regenerating an existing corpus. The
synthetic side also depends on the committed renderer: changing its templates
changes the synthetic sample SHA-256 even when the FHIR corpus and the CodiEsp
sample are identical.

## What is measured

Surface statistics only: how the text is written, not what can be extracted
from it. Rates are pooled over tokens; length and lexical diversity are
medians per document. Diversity uses a fixed 100-word window and only notes
with at least 100 alphabetic tokens, so the cell reports its own `n`.
Sentence-ending punctuation is counted only when a mark is followed by
whitespace and a capital letter or by the end of the text, which excludes
abbreviation dots such as `Tto.` and `F.`. The metric definitions live in
`scripts/realism_gap.py`.

## The gap

| Metric | CodiEsp (n=200) | Synthetic ES (n=200) | Gap |
|---|---:|---:|---|
| Tokens per note, median [IQR] | 334 [224–497] | 796 [460–1241] | synthetic 2.4× longer |
| Tokens per non-empty line, median | 89 | 6 | synthetic 15× shorter lines |
| Notes with a ≥40-token line | 98% | 0% | 98% → 0% |
| Sentence-ending punctuation per 100 tokens | 4.19 | 0.00 | absent in synthetic |
| Bullet-list lines | 8.5% | 95.5% | synthetic 11.3× more |
| Type–token ratio, first 100 words, median | 0.73 (n=185) | 0.17 (n=178) | synthetic 4.3× less diverse |
| 6+ digit code tokens per 1,000 | 0.20 | 124.6 | synthetic 621.3× more |
| Negation / uncertainty cues per 1,000 | 12.9 | 0.0 | absent in synthetic |
| Notes with ≥1 negation cue | 92% | 0% | absent in synthetic |
| Measurement tokens per 1,000 | 12.2 | 34.9 | synthetic 2.9× more |
| English pharmacy terms per 1,000 | 0.0 | 40.2 | absent in CodiEsp |
| Clinical abbreviations per 1,000 | 1.9 | 0.5 | CodiEsp 4.1× more |

### What drives the table

The synthetic side is not a discharge summary of an episode. In the same
sample, the median note carries **101 `Condition` resources** (27 distinct
SNOMED codes) spanning **40 years**, plus 19 medication requests. The renderer
writes every one of them as a bullet line, and writes `Condition.code` as the
bare SNOMED code rather than a diagnosis in Spanish.

Those two choices explain most rows:

- **Length and structure.** 101 lines of codes plus medication names produce a
  796-token list; a real case report is 334 tokens of prose.
- **Code density.** 124.6 long codes per 1,000 tokens is 12.5% of the text. A
  reader sees a code list, not a clinical narrative.
- **Repetition.** 101 condition events over 27 codes leaves the type–token
  ratio at 0.17; real clinical prose is 0.73 on the same 100-word window.
- **Negation.** The clean renderer has no negation by design (FC-07 owns it),
  so 0 cues against 92% of real notes is expected — and it is exactly why a
  clean-synthetic negation score would be meaningless.
- **Language mixing.** Synthea's medication names are US product names
  (`Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet`), so 40.2 English
  pharmacy terms per 1,000 leak into a Spanish note.

## Decision

**Keep the synthetic corpus for v1, but label it correctly: it is a schema and
degradation benchmark, not a clinical-language benchmark.**

1. **Do not claim real-text validity from synthetic numbers.** The synthetic
   corpus tests schema enforcement, matching, scoring, validation loops and the
   degradation mechanics. It does not test Spanish clinical prose. CodiEsp
   remains the only real-text measurement, and it covers the coding step only
   (`08-evaluation-design.md` §8).
2. **Report this table as a declared limitation** in the dataset card, README
   and paper. The gap is a result; hiding it would make every downstream claim
   weaker.
3. **Fix the two label-visible artefacts before v1.** They are evaluation bugs,
   not realism polish:
   - **Episode, not lifetime history.** Render only the conditions in the
     discharge encounter or the active problem list. A summary that lists 101
     historical events makes recall look better than it is and misstates the
     document type.
   - **Diagnosis text, not bare codes.** Render a Spanish display term for each
     condition, with the code as metadata. Extracting a code that the text
     already prints verbatim measures copying, not coding.
   These are follow-up tasks (fold into the renderer/degradation work or
   propose separately); FC-12 measures the gap, it does not close it.
4. **Do not chase narrative realism in Phase 1.** Abbreviations, negations and
   connective prose belong to the seeded degradation engine, where each change
   is a recorded transform and can be attributed. Making synthetic notes read
   like case reports would spend hours without creating real-text validity.
5. **Keep the paired comparison.** Clean vs degraded is compared within the
   synthetic corpus on the same records, which controls for record identity
   and makes degradation effects attributable. It does not make those effects
   representative of real clinical text. Do not pool synthetic and CodiEsp
   numbers.

### Revisit

- If the episode filter and Spanish display text still leave code density above
  50 per 1,000 and clean-text negation at zero, drop "realistic Spanish
  discharge summaries" from the README and call them "synthetic structured
  notes".
- If a licensed real discharge-summary corpus becomes available, rerun
  `scripts/realism_gap.py` against it. CodiEsp is case reports, not discharge
  summaries; a real discharge note would probably sit between the two columns
  on line length and abbreviation density.
- If these surface metrics shrink but the synthetic→CodiEsp coding delta does
  not, surface realism is not the mechanism. Stop tuning it and report the
  negative result.

## Limits of this study

- **Document type.** CodiEsp is a corpus of published Spanish clinical case
  reports, not discharge summaries. That mismatch is separate from the
  synthetic gap and is not bounded by this table: it is an additional,
  unquantified difference between the comparison text and the target document.
- **Surface only.** The metrics say nothing about clinical correctness,
  coding accuracy or patient-mix prevalence.
- **Cohort skew.** D15 records that heart failure is ~0.3%, stroke is below
  survey prevalence and obesity is about half the US rate. Even the clinical
  content is not representative.
- **One deterministic sample.** 200 documents are enough to see the direction
  and the size of the gap; the table is descriptive, not a confidence
  interval.
