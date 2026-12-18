# Adaptive Financial State-Space Models

An independently engineered research package for causal latent-state estimation,
uncertainty, regime monitoring, and online adaptation in financial/macro time
series. The project’s strongest result is negative and reproducible: on a
2025-12-31 ALFRED vintage, a simple last-value baseline beat this fixed Kalman
configuration on all three held-out FRED series.

This is a research framework, not a trading system or investment advice.

## Measured held-out result

The experiment downloads DGS10, VIXCLS, and DTB3 from the Federal Reserve Bank
of St. Louis ALFRED graph CSV endpoint, aligns complete rows, fits normalization
only on the first 60% of the chronology, and evaluates one-step forecasts on the
remaining 3,596 observations. No raw data is committed.

| Series | Kalman MAE | Last-value MAE | Baseline − Kalman MAE | 95% block-bootstrap CI |
|---|---:|---:|---:|---:|
| DGS10 | 0.0880 | 0.0262 | -0.0619 | [-0.0669, -0.0571] |
| DTB3 | 0.0556 | 0.0068 | -0.0487 | [-0.0522, -0.0450] |
| VIXCLS | 0.1553 | 0.1348 | -0.0205 | [-0.0240, -0.0171] |

Metrics are on per-series training-standardized levels, not returns or economic
utility. The result does not establish that state-space models are broadly
inferior: it evaluates one fixed specification and motivates further model
selection, target, and vintage sensitivity work.

## What is implemented

- A formal dense linear-Gaussian SSM with causal prediction, partial-missing
  observation handling, log likelihood, Joseph-form covariance updates, and
  retrospective RTS smoothing that is never used as a predictive feature.
- Constrained/projected EM parameter estimation with PSD covariance projection
  and transition spectral-radius stabilization.
- Last-value, historical mean, moving average, exponential smoothing, and AR(1)
  baselines plus a forward-only Gaussian regime filter.
- A compact PyTorch gated latent transition with a Gaussian output head. It is
  explicitly not Mamba or S4, has a CPU path, and can use MPS when available.
- Innovation-driven Q/R adaptation and a warm-started Page–Hinkley monitor.
- Chronological/embargoed splits, walk-forward windows, NLL, CRPS, pinball loss,
  coverage, interval width, and block-bootstrap confidence intervals.
- FRED/ALFRED acquisition with schema validation, checksums, manifests, and raw
  data exclusion; SQLite experiment registry and deterministic CLI artifacts.

## Quick start

```bash
uv sync --extra dev
uv run python -m pytest -q
uv run python -m asm.cli experiment --synthetic --output /tmp/asm-synthetic.json
uv run python -m asm.cli benchmark --rows 1000 --state-dim 4 --output /tmp/asm-benchmark.json
```

The real-data run requires authorized network access and writes ignored raw files:

```bash
uv sync --extra dev --extra research
uv run python -m asm.cli experiment --real \
  --vintage-date 2025-12-31 \
  --raw-dir data/raw \
  --manifest reports/fred-manifest.json \
  --output reports/real-data-results.json
```

The default real-data path uses ALFRED’s vintage endpoint to make the historical
revision boundary explicit. Review current FRED terms before redistribution or
commercial use; this project publishes derived evidence and provenance, not the
raw series.

## Mathematical contract

The model is

```text
x_t = A x_{t-1} + w_t,  w_t ~ N(0, Q)
y_t = C x_t       + v_t,  v_t ~ N(0, R)
```

Given `p(x_t | y_0:t)`, the next-observation forecast is
`p(y_{t+1} | y_0:t)`. The neural model follows the same causal ordering: it emits
`p(y_t | y_<t)` before consuming `y_t`. Covariance updates use stable solves and
the Joseph form. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/WORKING_PAPER.md](docs/WORKING_PAPER.md).

## Reproducibility and evidence

- Source analysis and differentiation: [references/REFERENCE_ANALYSIS.md](references/REFERENCE_ANALYSIS.md)
- License/data review: [references/LICENSE_REVIEW.md](references/LICENSE_REVIEW.md)
- Held-out manifest and results: [reports/fred-manifest.json](reports/fred-manifest.json), [reports/real-data-results.json](reports/real-data-results.json)
- Independent review: [reports/independent-review.md](reports/independent-review.md)
- Interview preparation: [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md)
- Resume evidence: [reports/resume-evidence.md](reports/resume-evidence.md)

## Limitations

The panel is macro/market data, not a survivorship-free equity universe. FRED
series can have third-party ownership and revision constraints. The real run
uses one vintage, one fixed model, one-step standardized levels, and no trading
simulation. Classical baselines winning is expected to be reported, not hidden.
The package does not claim academic novelty, peer review, profitability, or
production/HFT performance.

## License and attribution

Original code is MIT licensed. Reference repositories and data terms are
recorded in [references/LICENSE_REVIEW.md](references/LICENSE_REVIEW.md). FRED
and ALFRED are services of the Federal Reserve Bank of St. Louis; their terms
and series-specific notices govern use of retrieved data.
