# Drift monitoring artifacts (FO-08)

Two committed artifacts make the drift monitor reproducible offline:

| File | What it is |
|---|---|
| `evals/monitoring/traffic.json` | 20 ES + 20 EN **dev** notes (degraded variant), the nominal sample the alert acceptance test replays. |
| `src/cdi/observe/drift_reference.json` | The per-feature samples of the 600 **calibration** notes (degraded variant), packaged with the API so monitoring starts without the corpus. |

Neither is hand-edited. Both come from `scripts/build_drift_reference.py`:

```bash
uv run python scripts/build_drift_reference.py \
  --traffic-out evals/monitoring/traffic.json
```

The reference records the corpus digest, the quality-proxy version and the
bucket cutoff (`0.84`, the deployed bundle's), so a corpus or calibration change
that is not accompanied by a rebuild is visible in the file. Rebuild it when
the seed, the split assignment, the proxy or the threshold changes.

The reference is the **degraded** variant on purpose: it is the serving regime
the corpus models and the one the 50-note replay serves. The traffic sample is
drawn from a different split, so the acceptance test's "nominal" traffic is a
held-out sample rather than the reference resampled.

The test injects the shift at the text level: it drops short section headings,
introduces mojibake, truncates each note, and drives the review/HTTP signals
into failure. See `tests/test_prometheus_alerts.py` for the exact scenario and
`ops/prometheus/alerts.yml` for the rules it evaluates.
