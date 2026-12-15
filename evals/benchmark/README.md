# Benchmark v1.0 — baseline table

A frozen, self-contained release of the clinical document benchmark. One
command reproduces the B1–B3 baseline table with **no API keys, no provider
cache and no calibration split**. The evaluator checks every committed file
against `release.json`, rebuilds the table and refuses to print a number if the
rebuild differs from the published one.

```bash
uv sync
uv run benchmark
```

Equivalent if the console script is not installed: `uv run python
evals/benchmark/evaluate.py`. Runtime is about thirteen seconds for the full
dev split. It prints a verification line on stderr (`verified benchmark 1.0:
1742 files, 200 patients, 400 documents; rebuilt table and Markdown match the
published artifacts`) and the Markdown table on stdout; the committed copy is
[`v1.0/table.md`](v1.0/table.md). The rebuilt table and Markdown are compared
value-for-value with `v1.0/table.json` and `v1.0/table.md`, so formatting is not
the contract; the numbers are. That comparison assumes the pinned Python 3.11
from `.python-version`.

The earlier 20-patient packaging slice remains committed for the fast CI eval
gate: `uv run benchmark evals/benchmark/v0.1` (about two seconds). It is frozen
and is not edited when v1.0 ships.

## What the table measures

Four rows from [`docs/08-evaluation-design.md`](../../docs/08-evaluation-design.md)
§5, scored on the same documents with one paired document bootstrap draw:

| Row | What it is |
|---|---|
| **B1** | One zero-shot extraction call, no validation or self-correction. |
| **B2** | The same call plus FHIR validation and the capped self-correction loop. |
| **B3** | B2's extraction behind the fitted Mondrian review policy (perfect simulated reviewer). |

Metrics: macro F1, field coverage after the row's policy, **critical**-field miss
that survives the policy, and review volume. Intervals are 95 % percentile
bootstrap over **documents**, not fields, so fields inside one note stay
correlated.

## What is in `v1.0/`

| Path | Contents |
|---|---|
| `release.json` | Version, licence, DOI slot, metric configuration, provenance, and the SHA-256 of every file below |
| `split/dev/` | **Full** dev split: 200 patients / 400 documents (ES + EN, clean and degraded), full labels and texts |
| `runs/b1/`, `runs/b2/` | Frozen deepseek predictions for exactly those documents |
| `calibration.json` | Mondrian thresholds fitted on the **full** 600-document calibration split |
| `table.json`, `table.md` | The published table for this release |
| `DATASET_CARD.md`, `LICENSE`, `CITATION.cff` | Dataset card, CC-BY-4.0 data licence and citation metadata |

The v1.0 table is the full 200-patient dev table quoted in the root `README.md`:
degraded macro F1 46.1 % (B1) / 79.9 % (B2), B3 coverage 85.0 %, critical miss
21.4 %, review volume 22.4 %. The v0.1 slice is the first 20 patient ids in the
dev manifest's sorted order: with 40 documents its intervals are wide (±10 pp
and more), and its headline (degraded macro F1 44.1 % / 83.3 %, B3 coverage
88.8 %, critical miss 16.8 %, review volume 22.8 %) is reported as measured.

## Dataset card, licence and citation

- **[`DATASET_CARD.md`](DATASET_CARD.md)** — composition, provenance, intended
  use, limits, ethics, versioning and maintenance.
- **Data licence:** CC-BY-4.0, full text in [`LICENSE`](LICENSE). Repository
  **code licence:** MIT, root [`LICENSE`](../../LICENSE).
- **Citation:** [`CITATION.cff`](../../CITATION.cff), version `1.0`. Zenodo
  metadata is prepared in [`.zenodo.json`](../../.zenodo.json); the DOI is
  recorded in `release.json` once the deposit mints it.

## Reproducing or changing the release

The builder needs the gitignored `data/splits/` tree and the prediction runs the
release was cut from (see the root README for how to regenerate them):

```bash
uv run python evals/benchmark/build.py
```

Defaults for v1.0 are the recorded artifacts: `data/splits/dev`,
`data/splits/calibration`, `data/runs/b1-dev-deepseek-flash-v1`,
`data/runs/llm-dev-deepseek-flash-v1-replay` and
`data/runs/llm-calibration-deepseek-flash-v1`, with 200 patients, seed
`20260101`, 1,000 resamples, `alpha = 0.10`, the dataset card, `LICENSE` and
`CITATION.cff`. Use `--dest` to build elsewhere, `--benchmark 0.1 --patients 20`
for a slice, and `--doi` when a deposited DOI is available. The builder refuses
to overwrite an existing release without `--force`.

Do not edit `table.json` by hand. A changed scorer, input or threshold means a
new release directory (v1.1 / v2.0), so an old number always names the bytes
that produced it.

## Scoring an external system and leaderboard

A submission is a prediction run (`manifest.json` plus one `DocumentExtraction`
JSON per document under `clean/` and `degraded/`) with a strict
`submission.json` metadata file, placed under
[`submissions/<slug>/`](submissions/). The workflow is verified end to end:

```bash
# Validate and score one submission against v1.0
uv run eval submit evals/benchmark/submissions/<slug>

# Rebuild the public leaderboard (v1.0 baselines + submissions)
uv run eval leaderboard
uv run eval leaderboard --check
```

The scored leaderboard is committed under
[`leaderboard/`](leaderboard/) (`leaderboard.json`, `leaderboard.md`,
`index.html`) and published by `.github/workflows/pages.yml` on `main`:
<https://gonzalo-cruz.github.io/clinical-doc-intelligence/>.
The full contract — submission schema, metric definitions, frozen-policy
scoring, ranking and failure modes — is in
[`EVALUATOR.md`](EVALUATOR.md); submission instructions are in
[`submissions/README.md`](submissions/README.md).

## Data and provenance

Synthetic discharge summaries only, generated by `tietai-synthea==1.5.0` (Spain
locale) with corpus seed `20260101`; no real patient data and no PHI. The
degradation engine is the published `clinical-degradations` package. CodiEsp is
downloaded and checksummed separately under CC-BY-4.0 and is **never**
redistributed here.

The corpus is a **controlled schema and degradation benchmark**, not realistic
Spanish clinical prose: the measured gap against CodiEsp is in
[`docs/10-realism-gap.md`](../../docs/10-realism-gap.md).
