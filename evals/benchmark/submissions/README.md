# Submissions

External systems are scored on **Benchmark v1.0** by opening a pull request that
adds one directory per submission:

```text
evals/benchmark/submissions/<slug>/
  submission.json
  manifest.json
  clean/<document-id>.json
  degraded/<document-id>.json
```

- Copy [`TEMPLATE.json`](TEMPLATE.json) to `submission.json` and fill it in.
- `manifest.json` and `clean/` + `degraded/` are the prediction-run contract
  (`src/cdi/eval/predictions.py`); use the v1.0 `dev` document ids and
  `DocumentExtraction` schema. A failed extraction may be omitted and is counted
  as missing; malformed files are rejected.
- Validate and score locally:

```bash
uv run eval submit evals/benchmark/submissions/<slug>
uv run eval leaderboard
```

- Commit the regenerated `evals/benchmark/leaderboard/` files and open the pull
  request.

The full metric definitions, ranking rules and failure modes are in
[`../EVALUATOR.md`](../EVALUATOR.md). Never include real patient data or PHI;
this benchmark is synthetic only.
