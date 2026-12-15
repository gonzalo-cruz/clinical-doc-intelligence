# Realism gap — synthetic notes vs CodiEsp

**Task:** FC-12. **Measured:** 2026-11-26. **Sample:** 200 unannotated CodiEsp
clinical cases and 200 rendered synthetic Spanish discharge summaries.

The synthetic side is the current renderer (FC-05/FC-06) over 200 bundles from
the seeded corpus, with seed `20260101`. The real side is CodiEsp's
**background** split, which ships without annotations. No labels are used on
either side.

This section is the **pre-fix** measurement. The post-fix rerun after episode
filtering (FC-13) and Spanish display terms (FC-14) is appended at the end.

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
hashes; at the time of this run `data/realism-gap-metrics.json` recorded every
number in the table, the structural counts below and the synthetic sample
digest. The file now carries the post-fix rerun appended at the end of this
document. Reproduce the current run with:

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

## Post-fix rerun (FC-13 + FC-14)

**Measured:** 2026-11-26, after the two label-visible fixes D27 required: one
discharge episode per note (FC-13, D29) and a Spanish display term per
diagnosis instead of its SNOMED code (FC-14, D30). The CodiEsp sample is
unchanged (`c0d96092…c6c819`), the FHIR corpus is unchanged (`1504838176…0521`),
and the seed is still `20260101`. Only the rendered text changed; its sample
SHA-256 is now `39e12aeab338df597d9f7c932eaf546c67545b835473bf636c2034fc1d55c614`.
`data/realism-gap-metrics.json` carries the table metrics, the structure counts
and both cue summaries; the cue-word breakdown is reported below.

| Metric | CodiEsp (n=200) | Synthetic ES (n=200) | Gap |
|---|---:|---:|---|
| Tokens per note, median [IQR] | 334 [224–497] | 125 [86–172] | CodiEsp 2.7× longer |
| Tokens per non-empty line, median | 88.7 | 5.8 | CodiEsp 15.3× longer lines |
| Notes with a ≥40-token line | 98% | 0% | 98% → 0% |
| Sentence-ending punctuation per 100 tokens | 4.19 | 0.00 | absent in synthetic |
| Bullet-list lines | 8.5% | 70.5% | synthetic 8.3× more |
| Type–token ratio, first 100 words, median | 0.73 (n=185) | 0.62 (n=79) | synthetic 1.2× less diverse |
| 6+ digit code tokens per 1,000 | 0.20 | 0.0 | absent in synthetic |
| Negation / uncertainty cues per 1,000 | 12.9 | 8.8 | CodiEsp 1.5× more |
| Notes with ≥1 negation cue | 92% | 100% | synthetic 1.1× more |
| Measurement tokens per 1,000 | 12.2 | 31.1 | synthetic 2.6× more |
| English pharmacy terms per 1,000 | 0.0 | 34.0 | absent in CodiEsp |
| Clinical abbreviations per 1,000 | 1.9 | 2.9 | synthetic 1.6× more |

Both columns count the text as written; the synthetic side is not masked here.
The label-masked diagnostic is reported separately below and stored as
`summary_excluding_labels`.

### What moved

| Structure (median per note) | Pre-fix | Post-fix |
|---|---:|---:|
| `Condition` rows | 101 | 10 |
| Distinct condition codes | 27 | 10 |
| Medication requests | 19 | 3 |
| Onset span, years | 40 | 39 |

- **Code density is gone.** 6+ digit code tokens fall from 124.6 to **0.0** per
  1,000: every condition now prints a label, and no label contains a code. The
  rendered note carries no diagnosis code at all, so FC-11's copy-code check
  now measures something real.
- **Length overcorrected.** The median note is 125 tokens against CodiEsp's
  334. Episode filtering removed the lifetime dump, and ten diagnoses plus
  three medicines are shorter than a real case report. The document-type
  mismatch from the original study still applies; this direction is new.
- **Repetition is less extreme.** Type–token ratio on the first 100 words rises
  from 0.17 to 0.62 against 0.73. Only 79 of 200 notes reach the 100-word
  window, because the notes are short; the cell reports its own `n`.
- **The list shape survives.** 70.5% of lines are bullets (CodiEsp 8.5%), the
  median non-empty line is 5.8 tokens, and there is still no sentence-ending
  punctuation. This is by design until FC-07 adds prose-shaped degradation.
- **English pharmacy names linger.** 34.0 terms per 1,000, down from 40.2: the
  episode filter cut medication requests from 19 to 3, but Synthea still prints
  US product names. Translating drug names was not part of FC-14.
- **Abbreviations went up, not down.** 0.5 → 2.9 per 1,000 against 1.9 in
  CodiEsp. Sampled headings (`Dx`, `Tto.`, `F.`) are a larger share of a
  125-token note. The FC-06 variation is unchanged; the denominator shrank.

### Cue counting and diagnosis labels

The clean renderer still adds no negation; FC-07 owns that. Condition labels are
a fixed vocabulary, not narrative, and two clinically faithful terms contain
cue words: `revisión de medicación pendiente` (every note) and `migraña crónica
intratable sin aura`, plus one English fallback label, `Concussion with no loss
of consciousness (disorder)`. The symmetric table counts raw text on both
sides, so those labels produce **8.8 cues per 1,000 and at least one in all 200
notes** (200 `pendiente`, 29 `sin`, 1 `no`). That is the honest surface number,
and it is a property of the table, not of the note.

A separate diagnostic masks rendered `Condition.code` spans before matching:
**0.0 cues per 1,000 and 0% of notes**. It is stored as
`summary_excluding_labels` and is the clean baseline FC-07 should compare
against. It is deliberately **not** the headline table: masking only the
synthetic side would compare two different text treatments and flatter the
synthetic column. The labels were not reworded to fit the metric; clinical
fidelity wins, and both numbers are reported.

Consequence for FC-07: compare degraded notes against the masked baseline, and
keep the detector's limits in mind — it is a string proxy, not a language-aware
parser.

### D27 revisit threshold

D27 said to drop "realistic Spanish discharge summaries" from the README if the
two fixes **still** left code density above 50 per 1,000 **and** clean-text
negation at zero. Code density is 0.0, so the conjunction is false and the
trigger does not fire. The README already calls the corpus a controlled schema
and degradation benchmark rather than realistic prose; that wording stands.
Raw negation is 8.8 per 1,000 from label vocabulary; the masked narrative count
is 0.0. Either way, the code-density half decides the threshold, and both
numbers are reported rather than tuned away.

The threshold does not certify realism, only that the two label-visible
artefacts are fixed. What remains is structural: short list-shaped notes with
no prose, no sentence boundaries and English drug names. Those are FC-07 and
later work, not evidence that the corpus now resembles CodiEsp.

## Post-V2-08 rerun (prose renderer + AEMPS/CIMA medication lexicon)

**Measured:** 2026-12-15, after V2-08 added a seeded free-prose paragraph
renderer (`RenderStyle.PROSE`, now `scripts/realism_gap.py`'s default) and a
Spanish AEMPS/CIMA generic-name lexicon for Synthea's US medication strings.
The CodiEsp sample is unchanged (`c0d96092…c6c819`), the FHIR corpus is
unchanged (`1504838176…0521`), and the seed is still `20260101`. The default
script now renders the prose style; the legacy bullet layout remains available
with `--style template`. The post-fix prose sample SHA-256 is
`f96c9628f7bae8a6bc8a7dac15279e7793b988af983c78272f4bde4f34c9b388`;
`data/realism-gap-metrics.json` records `synthetic_style: prose` and every
number below.

| Metric | CodiEsp (n=200) | Synthetic ES prose (n=200) | Gap |
|---|---:|---:|---|
| Tokens per note, median [IQR] | 334 [224–497] | 116 [86–157] | CodiEsp 2.9× longer |
| Tokens per non-empty line, median | 88.7 | 25.8 | CodiEsp 3.4× longer lines |
| Notes with a ≥40-token line | 98% | 80% | 98% → 80% |
| Sentence-ending punctuation per 100 tokens | 4.19 | 3.74 | CodiEsp 1.1× more |
| Bullet-list lines | 8.5% | 0.0% | absent in synthetic |
| Type–token ratio, first 100 words, median | 0.73 (n=185) | 0.63 (n=66) | synthetic 1.2× less diverse |
| 6+ digit code tokens per 1,000 | 0.20 | 0.0 | absent in synthetic |
| Negation / uncertainty cues per 1,000 | 12.9 | 9.5 | CodiEsp 1.4× more |
| Notes with ≥1 negation cue | 92% | 100% | synthetic 1.1× more |
| Measurement tokens per 1,000 | 12.2 | 0.0 | absent in synthetic |
| English pharmacy terms per 1,000 | 0.0 | 0.0 | absent in both |
| Clinical abbreviations per 1,000 | 1.9 | 3.2 | synthetic 1.7× more |

### What moved

- **Bullets are gone in prose mode.** Bullet-list lines fall from **70.5% to
  0.0%** (CodiEsp 8.5%). The median non-empty line grows from 5.8 to 25.8
  tokens, 80% of notes now have a ≥40-token line (was 0%), and sentence-ending
  punctuation rises from 0.00 to **3.74 per 100 tokens** against CodiEsp's
  4.19.
- **US drug names are gone from Spanish notes.** English pharmacy terms fall
  from **34.0 to 0.0 per 1,000** (CodiEsp 0.0). The lexicon maps all 153 unique
  medication strings in the 620-patient corpus to Spanish generic names; no
  corpus medication falls through with a US dosage form. The legacy template
  uses the same lexicon, so the remaining English terms in Spanish notes are
  long-tail condition labels, not drugs.
- **Length is still the main gap.** The prose paragraph is 116 median tokens
  against CodiEsp's 334 (2.9× shorter), down slightly from the 125-token
  bullet note because the bold headings and bullet markers are gone. Diversity
  is 0.63 against 0.73; only 66 of 200 notes reach the 100-word window.
- **Measurement density is honestly zero, not improved.** The old 31.1 per
  1,000 count came from strength text inside the US product names (`25 MG Oral
  Tablet`); the translated generic name drops that product-strength suffix,
  and the corpus's separate dose fields mostly state a bare value without a
  unit. Spanish generic labels should not be credited with measuring clinical
  values; the CodiEsp gap (12.2 per 1,000) remains real.
- **Label-induced negation remains.** Raw text still counts 9.5 cues per 1,000
  from the fixed diagnosis vocabulary (`pendiente`, `sin aura`); the
  label-masked diagnostic is **0.0 per 1,000 and 0% of notes**, as in the
  previous rerun. The prose phrases themselves add no negation cues.
- **No new ablation-free realism claim.** The render mode adds skeleton prose
  and punctuation, not narrative content, negation, or abbreviations; the
  2.9× length gap and the document-type mismatch (CodiEsp case reports vs
  synthetic discharge summaries) still bound what this table can mean.

**Gate 1 after the change.** B0 on the rebuilt dev split (400 documents, seed
`20260101`) scores clean macro F1 **100.0%**, degraded **80.1%**, a drop of
**19.9 pp** (paired bootstrap 95% CI **18.6–21.1 pp**), above the 10 pp gate.
The default renderer for the splits and benchmark stays the bullet template;
the prose mode is opt-in and the gap study is its measured evaluation. Files:
`src/cdi/render/medications.py`, `src/cdi/render/templates.py`,
`src/cdi/eval/harness.py`, `scripts/realism_gap.py`, `tests/test_medications.py`.
