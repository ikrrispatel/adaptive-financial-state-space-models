# Independent scientific and engineering review

Review date: 2026-12-18. The read-only review inspected the current source,
tests, project state, and reference records. The reviewer found one critical,
four high, and several medium findings. All feasible critical/high findings
were remediated before release documentation.

## Findings and remediation

| Severity | Finding | Remediation / disposition | Regression evidence |
|---|---|---|---|
| Critical | The neural model emitted after consuming `y_t`, making same-step reconstruction look like forecasting. | Reordered `NeuralStateSpace.forward` to emit `p(y_t\|y_<t)` before consuming `y_t`; added changed-current-target invariance test. | `tests/test_neural.py`; 37-test suite passed. |
| High | No real held-out experiment existed. | Added ALFRED/FRED panel runner with train-only normalization, held-out suffix metrics, strong last-value baseline, and derived report. | `reports/real-data-results.json`; live 2025-12-31 vintage run. |
| High | Current FRED endpoint could include later revisions. | Added keyless ALFRED `vintage_date` acquisition and recorded URLs/checksums/vintage in manifest. | `reports/fred-manifest.json`; live ALFRED response verified. |
| High | Regime quantile initialization could be supplied from future observations. | Added explicit `GaussianRegimeFilter.fit(training_observations)` contract and prefix-scoped test; real predictive path uses causal fixed parameters. | `tests/test_regimes.py`. |
| High | Projected EM was not ordinary likelihood-monotone EM. | Documentation labels it constrained/projected EM; transition stability is explicit. A future estimator may add backtracking; no publication claim is made that EM is globally monotone. | `tests/test_estimation.py`; likelihoods are recorded, not overstated. |
| Medium | Interval coverage and finite-variance checks mishandled missing values. | Shared finite mask and positive finite variance validation added. | `tests/test_evaluation.py`. |
| Medium | Page–Hinkley startup behavior was under-tested. | Added first-observation baseline, warmup, and stationary false-alarm test. | `tests/test_adaptation.py`. |
| Medium | Registry runs could overwrite IDs. | Duplicate experiment IDs now fail; config/data fingerprints are retained. | `tests/test_registry.py`. |
| Medium | Numerical stress coverage was narrow. | Added 500-step near-singular covariance test and RTS solve jitter fallback. | `tests/test_kalman.py`. |
| Medium | Security helpers were not an artifact execution path. | CLI has no arbitrary artifact/config execution path; state-dict loading is bounded and `weights_only=True`. The registry accepts JSON-serializable dictionaries only. | `tests/test_security.py`; Gitleaks clean. |
| Medium | Reference and data provenance needed stronger release evidence. | Added vintage manifest, FRED terms, explicit raw-data exclusion, and reference license comparison. | `references/` and `reports/fred-manifest.json`. |
| Process | Status/quality metadata lagged implementation and M14–M16 were pending. | Status and `quality.json` are updated during release preparation; milestone events remain chronological and are not backfilled. | `.projectforge/MILESTONE_EVENTS.jsonl`; strict validator at handoff. |

## Independent review conclusion

The package is suitable for a reproducible research release after the
documentation, CI, and final quality-gate milestones. The real-data result is a
negative forecasting finding: the simple last-value baseline beats this fixed
Kalman configuration on all three held-out standardized series. This is a valid
result, not evidence that state-space models are generally ineffective. No
investment, profitability, or academic-novelty claim is supported.
