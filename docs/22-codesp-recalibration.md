# CodiEsp-train OOD recalibration, per-stratum ACI and reviewer-error bound (V2-04)

**Task:** V2-04. **Measured:** 2026-12-15. **Split:** CodiEsp dev (250 cases,
2,677 annotated diagnosis codes; 1,723 lexically evidenced offline mentions).
**Train fit:** 150 CodiEsp `train` notes (seed `20260101`), verified disjoint
from `dev` and `test` (500/250/250 cases in the archive). **Offline:** no
network, no provider call, no dense encoder (`--no-dense`); the FR-02 lexical
mention localiser supplies real-prose spans and the coder scorer refits on
those spans.

## What changed

1. **Trigger-driven refit on CodiEsp train.** `cdi.eval.codiesp_recalibration`
   checks contract readings (OOD AUC, review volume, drift alerts) before
   fitting. The fail-safe default has `review_volume = 1.0` when no
   CodiEsp-calibrated threshold exists, so the trigger fires and reviews every
   mention become selective automation. The 100–200 train note bound is
   enforced; ids are sampled deterministically and rejected if they overlap
   dev/test.
2. **Refit scorer + Mondrian CRC promoted via MLflow Registry.** The
   domain-agnostic coder scorer is fitted with 5 patient-grouped folds on the
   sampled train rows and exported as pure-JSON fold weights
   (`CoderScoreWeights`). The out-of-fold probabilities calibrate the four
   Mondrian thresholds. The package (weights + calibration + train provenance +
   trigger) is SHA-256 sealed, registered as an immutable version of
   `cdi-coder-scorer`, and promoted to `@production` in the local MLflow store.
3. **Independent per-stratum ACI (`alpha_{t,g}`).** `run_aci` now keeps a
   budget per Mondrian stratum. Each stratum with at least `MIN_STRATUM_AUDITS`
   audited accepted fields updates its own `alpha_{t,g}` and refits only its
   threshold; healthy strata are not over-reviewed when one stratum drifts.
4. **Reviewer-error bound (`e_r`).** `risk_controlled_threshold`/`calibrate`
   accept an empirical reviewer error rate in `[0, 1)`. Escalated fields carry
   expected reviewer loss `e_r * escalated`, giving the finite-sample bound
   `(wrong_accepted + e_r * escalated + 1) / (n + 1) <= alpha`, which preserves
   historical artifacts byte-for-byte at the default `e_r = 0`. ACI charges the
   same expected loss on escalated fields and reports
   `reviewer_errors` and post-review coverage including `e_r`.

## Result (offline CodiEsp dev)

- Trigger: **FIRED** (`review_volume 1.000 > 0.500`, fail-safe baseline).
- Train selection: 150 notes, 1,113 lexical-mention rows; OOF scorer wrong
  45.7 %, **AUC 0.864**, Brier 0.142, log loss 0.450.
- Dev: 1,723 mentions; wrong 48.6 %, **AUC 0.889**, Brier 0.131, log loss 0.417.
- Registry: `cdi-coder-scorer` v1 promoted to `@production`
  (package sha256 `f1beb4c3…`).

### Per-stratum coverage at alpha = 0.10 (reviewer perfect, e_r = 0)

| Stratum | Fields | Review vol. | Threshold | Coverage | Target |
|---|---:|---:|---:|---:|---|
| high/critical | 1,518 | 48.8 % | 0.3945 | **90.6 %** | pass |
| low/critical | 205 | 50.7 % | 0.5386 | **93.2 %** | pass |
| high/non-critical | 0 | — | uncalibrated | — | — |
| low/non-critical | 0 | — | uncalibrated | — | — |

Pooled: 1,723 fields, **49.0 %** review, **90.9 %** coverage at the 90 % target.
That replaces the 100 % fail-safe review of an uncalibrated OOD stratum with
selective automation on real prose.

### CodiEsp dev Pareto curve (recalibrated scorer + Mondrian CRC)

| Alpha | Review volume | Accepted errors | Post-review miss | Frontier |
|---:|---:|---:|---:|:---:|
| 0.0001 | 100.0 % | 0 | 0.00 % | no |
| 0.005 | 92.6 % | 0 | 0.00 % | yes |
| 0.0075 | 87.3 % | 7 | 0.41 % | yes |
| 0.025 | 75.9 % | 23 | 1.33 % | yes |
| 0.03 | 74.3 % | 25 | 1.45 % | yes |
| 0.05 | 58.0 % | 78 | 4.53 % | yes |
| 0.10 | 49.0 % | 157 | 9.11 % | yes |
| 0.20 | 35.6 % | 304 | 17.64 % | yes |
| 0.50 | 0.0 % | 838 | 48.64 % | yes |

At the ≤2 % miss target the least-review point is alpha 0.03: **74.3 %** review
at **1.45 %** miss. The full per-alpha rows and thresholds are in the JSON
report.

## Honest limits

- This is the **offline lexical oracle-mention bound** (FR-02 localiser), not
  an LLM-extracted end-to-end claim. It is why the dev AUC here (0.889) is
  higher than V2-03's FR-14 extracted-mention AUC (0.707): the populations are
  different by construction; the refit itself never reads dev or test labels.
- CodiEsp has only `Condition.code` (critical) gold, so the two non-critical
  strata are **uncalibrated** (zero fields); only the two critical strata have
  coverage rows. That is honest fail-safe behaviour, not a missing print.
- The reviewer-error bound is implemented and unit-tested, but the offline
  replay above uses the default `e_r = 0` because no clinical reviewer error
  rate has been measured yet. A production deployment should supply an
  empirically audited `e_r` (calibration tightens or refuses to certify when
  `e_r + 1/(n+1) > alpha`).
- With `e_r > 0`, review volume itself adds reviewer-error exposure; the
  coverage target can become unreachable at a fixed error budget. The report
  exposes `coverage_perfect_reviewer` beside the bounded coverage so that trade
  is visible.

## Reproduce

```bash
uv run eval codiesp-recalibrate --no-dense \
  --tracking-uri sqlite:////tmp/cdi-coder-mlflow.db
```

With `uv pip install -r requirements-dense.txt`, omit `--no-dense` to include
the hybrid dense retrieval features. The command writes
`data/reports/codiesp-recalibrate-dev/codiesp-recalibrate.{json,md}` and
promotes the sealed package in the MLflow Registry.

Tests: `tests/test_codiesp_recalibration.py` covers the reviewer-error bound,
per-stratum ACI independence, trigger decisions, train disjointness, package
round-trip/tamper detection and the end-to-end offline loop.
