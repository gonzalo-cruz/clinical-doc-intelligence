# Production eval gate (FO-06)

`uv run eval gate` replays the frozen `evals/benchmark/v0.1` release offline and
enforces the serving contract. It is the CI merge gate, not a training metric:
no provider key, no network, and the same bytes on every run. A model or
prompt change ships a new release, and the gate holds that release to the
thresholds; the frozen replay deliberately does not invent live outputs. If
the prediction path changed but no release did, `replay.lock` turns the gate
red with a "cut a new release" message.

| Check | Budget | Source |
|---|---|---|
| Schema validity | ≥ 90 % of expected document variants | Gate 2 |
| Per-stratum coverage | ≥ `1 − alpha − 0.05` in all four Mondrian strata | Gate 3 |
| Harm-weighted miss (degraded) | tighter of 15 % absolute and baseline + 0.5 pp | this gate |

The weighted-miss budget has two parts on purpose. The absolute 15 % ceiling
is the regression envelope for the packaging slice; the baseline + 0.5 pp
allowance is what keeps a half-point drift from passing just because the slice
still clears the ceiling. The tighter value wins.

## Files

- `thresholds.json` — the contract. `coverage_slack` must equal the conformal
  evaluation's `GATE_TOLERANCE`; the loader refuses a second, different value.
- `replay.lock` — SHA-256 of the prediction path (extraction, validation,
  rendering, ingestion, degradation, `pyproject.toml`, `uv.lock`). The gate
  computes it and goes red when it differs: the frozen predictions no longer
  describe the code. After cutting a new benchmark release, refresh it once:

  ```bash
  uv run eval gate --write-replay-lock evals/gate/replay.lock
  ```

  The flag is deliberately separate from `--write-baseline`: updating the lock
  is the "this release measured this code" assertion. A new module on the
  prediction path must be added to `REPLAY_INPUTS` in the same change. The
  fingerprint is taken over the checkout the package is installed from, not
  the caller's working directory, so the gate behaves the same from the
  repository root and from `src/`.
- `baseline.json` — the metric snapshot the gate diffs against. It snapshots
  the `@production` benchmark replay; `source` names the provenance and
  `mlflow_run_id` is set when it was exported from a live MLflow run.
  Regenerate it only after an accepted eval change:

  ```bash
  uv run eval gate --write-baseline evals/gate/baseline.json \
    --baseline-source "benchmark 0.1 dev replay, @production"
  ```

## Proving the gate red

`--regress-drop N` deletes N degraded predictions from a temporary copy of the
replay before scoring. It is fault injection for CI, not a scoring mode:

```bash
uv run eval gate                      # PASS
uv run eval gate --regress-drop 9     # FAIL, exit 1
```

With nine removed, schema validity falls to 82.5 %, the low/non-critical
stratum to 72.5 %, and the weighted miss rises to 26.4 %: all three checks go
red. The workflow runs both paths on every push and pull request, and
`publish-image` depends on the green gate plus the proven-red job, so a
regression can never reach GHCR.

Exit codes are part of the contract: `0` green, `1` a check failed, `2` the
gate could not run (missing config, stale replay). The proven-red step asserts
exactly `1`, so a broken gate cannot masquerade as a proven red one.

The workflow only blocks the publish job, not the merge button: mark both
`eval-gate` and `eval-gate-proven-red` as required status checks in branch
protection, once, from a machine with admin on the repository:

```bash
gh api -X PUT "repos/{owner}/{repo}/branches/main/protection" --input - <<'JSON'
{
  "required_status_checks": {
    "strict": true,
    "contexts": ["eval-gate", "eval-gate-proven-red"]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": null,
  "restrictions": null
}
JSON
```

`tests/test_ci_workflow.py` parses the workflow and fails if `publish-image`
stops depending on both gates, loses its main-only condition, or gains a
mutable tag, so the wiring above cannot be weakened without a red build.

## MLflow baseline

The committed snapshot keeps CI server-free. When a tracking URI is available,
read the baseline straight from the registered run and log the result back:

```bash
uv run eval gate \
  --mlflow-run <production-run-id> \
  --tracking-uri sqlite:///data/mlflow/mlflow.db \
  --track
```

`log_gate_to_mlflow` writes the same `gate/*` keys the reader consumes, so a
green run can become the next baseline without another export format.
