# Evaluator and submission guide

This document is the contract for scoring external systems on **Benchmark
v1.0** and for the public leaderboard. It complements the dataset card
([`DATASET_CARD.md`](DATASET_CARD.md)) and the evaluation design
([`docs/08-evaluation-design.md`](../../docs/08-evaluation-design.md)).

Everything runs offline from the committed release: no API keys, no provider
cache, no calibration split and no network access.

## 1. Verify the published release

```bash
uv sync --locked
uv run benchmark
```

`uv run benchmark` verifies every file against `evals/benchmark/v1.0/release.json`
(SHA-256 and size, including stray-file rejection), rebuilds the B1–B3 table
from the committed predictions and calibration, and refuses to print if the
rebuilt table or Markdown differs from the published `table.json` / `table.md`.
Use `uv run benchmark evals/benchmark/v0.1` for the frozen 20-patient CI slice.

The evaluator rejects:

- a changed, missing or unlisted file inside the release;
- a split manifest whose split name or document count disagrees with
  `release.json`;
- a release confidence different from the scorer's 95 % bootstrap;
- a B1/B2 run that targets another split or lacks a variant;
- a stale `table.json` / `table.md`.

## 2. Submission format

A submission is a **prediction run** plus one metadata file. Directory names are
lowercase slugs (`^[a-z0-9][a-z0-9-]{0,63}$`):

```text
evals/benchmark/submissions/<slug>/
  submission.json
  manifest.json
  clean/
    <document-id>.json
  degraded/
    <document-id>.json
```

`submission.json` is strict (`extra="forbid"`):

```json
{
  "name": "My extraction system",
  "authors": ["Ada Example"],
  "description": "One sentence about the system and what it adds.",
  "contact": "ada@example.org",
  "code_url": "https://github.com/example/system",
  "paper_url": null,
  "license": "MIT"
}
```

Only `name`, `authors` and `description` are required; `contact`, `code_url`,
`paper_url` and `license` are optional. `code_url` / `paper_url` are rendered as
links only when they start with `http://` or `https://`. A template is in
[`submissions/TEMPLATE.json`](submissions/TEMPLATE.json).

`manifest.json` is the existing prediction-run contract from
`src/cdi/eval/predictions.py`:

```json
{
  "run_id": "my-system-dev",
  "split": "dev",
  "regime": "sampling",
  "predictor": "my-org/my-system",
  "variants": ["clean", "degraded"],
  "metadata": {"model": "my-model", "prompt_version": "v1"}
}
```

Each `<document-id>.json` is a `DocumentExtraction` (the same schema the
harness writes: `document_id`, `language`, `fields` with presence, value,
evidence span and occurrence index). Requirements:

- `split` must equal the release split (`dev`).
- Both `clean` and `degraded` variants must be declared and non-empty.
- Every prediction must name an existing document id and match its language.
- Unknown document ids, malformed JSON, schema violations and stray entries in
  a variant directory fail loudly; a submission is never silently scored on a
  subset.
- A document the system failed to extract may be omitted; it is reported in the
  `missing` column and scored as a failure (the same contract as B1/B2). Files
  must still be valid JSON if present.

## 3. Score a submission

```bash
# Validate and score one submission against Benchmark v1.0
uv run eval submit evals/benchmark/submissions/<slug>

# Optionally save the scored JSON entry
uv run eval submit evals/benchmark/submissions/<slug> --out /tmp/score.json
```

`eval submit` verifies the release, validates `submission.json` and the
prediction run, applies the release's **frozen** Mondrian CRC calibration, and
prints JSON with the release configuration plus the scored entry. A failure
returns exit code `1` and names the offending file; no partial score is emitted.

## 4. What the numbers mean

For each variant (`clean` and `degraded`) a scored entry reports:

| Metric | Definition |
|---|---|
| `macro_f1` | Macro average of per-field-path F1 on the **raw extraction**. A published code is correct only when the canonical code matches; fabricated instances count as false positives. The review policy never changes extraction, so this column is the system's extraction quality. |
| `coverage` | Share of evaluable fields correct **after** the frozen review policy: accepted-and-correct plus every escalated field (review is modelled as a perfect reviewer). |
| `critical_miss` | Share of stated critical fields that remain wrong after the policy (an escalated wrong critical field is resolved by review; an absent critical field is not a miss). |
| `review_volume` | Escalated fields over evaluable fields. |
| `missing` | Documents with no prediction file for that variant, counted as failures. |

The population is the conformal one: every evaluable label (including absent
labels) plus any fabricated claim as a wrong field. This matches the baseline
table contract in `src/cdi/eval/baseline_table.py`.

Submissions are scored like **B3**: the release's `calibration.json` (fitted on
the disjoint 600-document calibration split) supplies the fixed per-stratum
thresholds. The macro F1 column is carried from the submitted raw predictions.
No threshold, weight or calibration is refit on dev for a submission.

Intervals are 95 % percentile bootstrap over **documents** (not fields), using
`resamples = 1000`, `seed = 20260101` from the release manifest. Clean and
degraded twins stay paired.

## 5. Leaderboard

```bash
# Rebuild and verify the committed leaderboard
uv run eval leaderboard
uv run eval leaderboard --check
```

`eval leaderboard` scores every submission directory (skipping `README.md` and
other files at the submissions root), combines them with the published B1–B3
baseline rows, and deterministically writes:

| File | Contents |
|---|---|
| `evals/benchmark/leaderboard/leaderboard.json` | Machine-readable entries, ranks, estimates, intervals, missing counts and submission metadata |
| `evals/benchmark/leaderboard/leaderboard.md` | Same ranking as Markdown |
| `evals/benchmark/leaderboard/index.html` | Self-contained static page for GitHub Pages |

**Ranking.** Entries are ordered by degraded critical miss (lower is better),
then degraded field coverage (higher), then degraded review volume (lower),
then `id` for a deterministic tie-break. Baselines B1, B2 and B3 are included
as reference entries; B3's macro F1 is displayed as `= B2` because the policy
does not change extraction (the submission rows carry the equivalent raw
macro F1 value). Missing documents lower the measured numbers instead of
dropping a row.

**Publishing.** `.github/workflows/pages.yml` runs on pushes to `main` that
touch the benchmark, verifies `uv run eval leaderboard --check`, builds the site
to `_site` and deploys it with GitHub Pages. The committed `leaderboard/` files
are what `--check` compares against, so a submission PR that forgets to
regenerate them fails the workflow instead of publishing stale numbers.

## 6. How to submit (pull request)

1. Add `evals/benchmark/submissions/<slug>/` with `submission.json` and the
   prediction run (synthetic benchmark docs only; never include real PHI).
2. Run `uv run eval submit evals/benchmark/submissions/<slug>` locally and
   confirm it exits 0.
3. Run `uv run eval leaderboard` and commit the regenerated
   `evals/benchmark/leaderboard/` files.
4. Open a pull request with the score summary. The release and leaderboard tests
   run in CI; maintainers review the metadata and prediction provenance.
5. Do not hand-edit `leaderboard.json`, `leaderboard.md`, `index.html`,
   `table.json` or `release.json`. A changed scorer, split or calibration is a
   new benchmark version directory, not an edit to v1.0.

## 7. Limits to keep in mind

- Synthetic ES/EN discharge summaries only; see the realism-gap study
  (`docs/10-realism-gap.md`) before claiming real-text generalization.
- Review is modelled as a perfect reviewer; real reviewer error lowers
  post-review coverage.
- The corpus is short and list-shaped; CodiEsp OOD results
  (`docs/13-codesp-ood.md`) show the frozen synthetic thresholds do not transfer
  to real Spanish case reports.
- The benchmark measures extraction, conformal coverage and review workload, not
  clinical safety, regulatory compliance or billing accuracy.

## 8. Licence and provenance

Benchmark data, predictions, table and documentation under `evals/benchmark/`
are CC-BY-4.0 ([`LICENSE`](LICENSE)); repository code is MIT (root `LICENSE`).
Cite v1.0 with [`CITATION.cff`](../../CITATION.cff) and the dataset card; the
Zenodo DOI slot in `release.json` is filled only after a real deposit mints it.
