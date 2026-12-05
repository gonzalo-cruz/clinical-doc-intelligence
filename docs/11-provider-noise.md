# Provider noise — the sampling study (FE-10)

> One-off measurement, 2026-12-02. It exists to put a number on what the replay
> cache hides: at temperature 0 the provider still returns different answers, so
> a single run is one draw, not the truth. Read this before comparing two
> single-run results. Design contract: `docs/08-evaluation-design.md` §6.
>
> **Status: measurement complete, reference incomplete.** The noise estimate is
> below, next to the recorded live `b2-dev50` run. No replay numbers are quoted
> because no cache entry exists yet, and a fresh run could not populate the cache
> — the provider returned `402 API budget exhausted` near the end of run 3. See
> *What is missing*.

## Why this study exists

The design puts every reported number in the replay regime: responses are
cached, so a reviewer reruns the eval and gets the same predictions bit for bit.
That reproducibility is real, but it is reproducibility of **one sample**. The
provider distribution around that sample was unknown. FE-09 documented the cache
and left one question open — how much does an identical request move? — because
a sampling study over a warm cache would report noise of zero.

So: three uncached runs over the same documents, same model, same prompt, same
temperature, and a spread of the metrics plus a document- and field-level
agreement count.

## What was run

| | |
|---|---|
| Model | `mistral/mistral-medium-latest` |
| Temperature | 0 (no seed parameter; the provider is not deterministic) |
| Pipeline | extraction v0 + validation + self-correction, cap 2 retries |
| Population | first **50 documents per variant** of the dev split (100 variants) |
| Runs | **N = 3**, uncached (`--no-cache`), sequential |
| Date | 2026-12-02 |
| Wall time | 2235 s / 2211 s / 2036 s (≈ 37 min per run) |
| Calls | 131 / 135 / 130; 1 / 2 / 6 failed |
| Failures | 5 read timeouts (90 s) + 4 `402 API budget exhausted` in run 3 |
| Cost | EUR 2.92 / 2.91 / 2.69 known-only; 9 calls unpriced |

```bash
for i in 1 2 3; do
  uv run eval --no-track extract --limit 50 --no-cache --max-retries 2 \
    --out "data/runs/fe10-r$i" --run-id "fe10-r$i"
done
uv run python scripts/sampling_study.py --split-dir data/splits/dev --limit 50 \
  --run data/runs/fe10-r1 --run data/runs/fe10-r2 --run data/runs/fe10-r3 \
  --json-out data/reports/fe10-sampling/noise.json
```

Each run scored on the 50-document prefix it attempted, using the same
per-document scoring as `scripts/score_subset.py` — not the stored whole-split
report, where the 350 unattempted variants count as missing.

## The numbers, next to the reference

The reference is the recorded `b2-dev50` run (D43/D44), scored on the same
50-document prefix. It is a live run, not a replay — see *What is missing*.

| Variant | Reference run | Sampling mean | SD (N=3) | min–max | spread |
|---|---|---|---|---|---|
| clean | **78.9 %** | 78.0 % | **2.7 pp** | 74.9–79.9 % | 5.0 pp |
| degraded | **53.8 %** | 53.6 % | **3.4 pp** | 50.0–56.5 % | 6.6 pp |

Macro F1. The mean landing on the reference is the useful sanity check: the
reference is an ordinary draw, not an outlier. Full per-run metrics:

| Run | Valid (all) | clean macro F1 | degraded macro F1 | clean micro F1 | degraded micro F1 |
|---|---|---|---|---|---|
| r1 | 89/100 | 79.9 % | 56.5 % | 71.9 % | 48.3 % |
| r2 | 86/100 | 74.9 % | 54.5 % | 68.8 % | 45.0 % |
| r3 | 85/100 | 79.1 % | 50.0 % | 71.5 % | 40.6 % |

Precision is the stable part (SD 0.5–0.8 pp); recall carries the noise (SD
2.9–4.9 pp). That is what a stochastic extractor looks like: it claims the same
kind of fields and varies in how much it finds.

The degraded estimate is an **upper bound on response noise**. Four of run 3's
failed calls were a quota event, not a different answer: those four documents
produced no extraction, which depresses run 3's degraded F1. Re-scoring the 46
documents that no run lost to the quota error gives 59.6 / 57.4 / 53.4 % (the
level shifts with the population; the spread narrows from 6.6 to 6.2 pp, SD 3.1
pp). The clean arm has no quota failures and its 2.7 pp SD is the cleaner read.
A quota event is still part of what a real run experiences, which is why the
headline table keeps every document.

## Document and field agreement

Over documents every run extracted. "Stable" means the same presence and value
in all three runs; a moved evidence span is counted separately, because the
extraction can agree while its justification drifts.

| Variant | Docs | Byte-identical | Validity flips | Invalid in all | Instances | Stable | Claim-only | Different value | Presence flip | Span moved (of stable) |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 48 | 9 / 48 | 2 | 0 | 2329 | 2051 (88.1 %) | 199 (8.5 %) | 79 (3.4 %) | 3 | 402 (19.6 %) |
| degraded | 34 | 3 / 34 | 6 | 10 | 1303 | 1107 (85.0 %) | 61 (4.7 %) | 135 (10.4 %) | 52 | 209 (18.9 %) |

Three readings matter:

1. **Byte-identical output is the exception, not the rule** (9 of 48 clean
   documents, 3 of 34 degraded). Similar F1 does not mean the same extraction:
   the model reaches comparable totals through different per-document choices.
2. **Grounding is less stable than content.** About one stable value in five
   cites a different span in another run (402 of 2051 clean, 209 of 1107
   degraded). The span-containment metric is therefore noisier than field F1,
   and a single run's grounding rate should not be read as precise.
3. **The degraded variant is not uniformly less stable.** It has more validity
   flips (6 vs 2), more value disagreements (10.4 % vs 3.4 %) and far more
   presence flips (52 vs 3), and ten of its documents failed in every run. The
   clean variant has more claim-only disagreements (8.5 % vs 4.7 %): it omits a
   field one run claimed more often than the degraded one does. Damage and noise
   compound in some counters, not all.

## What this does to the claims

- **The observed spread of one arm is 5.0 pp (clean) and 6.6 pp (degraded)
  macro F1 across three draws; the SD is 2.7 and 3.4 pp.** These are descriptive
  statistics over three same-arm draws, not a calibrated threshold. They say how
  much a single run of this arm moved; they do **not** estimate the variance of a
  paired B1–B2 difference, because only the B2 arm was resampled.
- **D43's self-correction delta (+6.3 pp clean, +7.4 pp degraded) is inside that
  observed spread.** Both of its numbers are single draws of their arm, so the
  comparison cannot separate the loop's effect from provider noise. That is not
  a refutation — the loop may well help — but the delta is unestablished until
  each arm is replicated and compared on matched documents. Repeating the B1 run
  once and the B2 run once is not enough; that produces two more draws.
- **The replay cache fixes the sample, not the distribution.** A replayed number
  is one frozen draw; a redraw of the same arm could move by roughly the spread
  above. Replay makes comparisons *reproducible*, and paired bootstrap on the
  same documents remains the right test — but its CI is conditional on the draws
  that were cached. This is the honest reading of "reproducible".
- **N = 3 is enough to size the noise, not to estimate it precisely.** Two
  degrees of freedom; do not turn this SD into a confidence or prediction
  interval. The defensible sentence is "run-to-run spread of this order".

## What is missing

- **No replay reference.** The acceptance asks for the estimate next to the
  replayed numbers; the cache is empty, so the reference here is the recorded
  live `b2-dev50` run. Populating the cache needs one live run at the study
  settings, and that is blocked: run 3 hit the provider's spending cap
  (`402 API budget exhausted`, code 2303) after about EUR 8.5 of study spend. A
  top-up or another key is a human decision. Until then, no replay number exists
  to quote, and this task's acceptance is partially met.
- **One model config** (`mistral/mistral-medium-latest`, temp 0), one day, one
  50-document prefix per variant. Provider load varies by time of day.
- **The prefix is the first 50 of 400 per variant**, not a random sample; it is
  the same prefix D43 used, which is what makes the comparison possible.
- **Costs are known-only, not proven free.** Nine calls have no recorded price;
  an unpriced call may still have been billed server-side.
- **Per-degradation-class noise is unmeasured**; FE-11 owns the degradation
  classes.

## Reproduce

`scripts/sampling_study.py` is the estimator (tested in
`tests/test_sampling_study.py`). The JSON artifact is gitignored under
`data/reports/`; the table above is the record of this one-off run.
