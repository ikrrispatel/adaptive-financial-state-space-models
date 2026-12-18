# Resume evidence — Adaptive Financial State-Space Models

## Verified stack

Python 3.13, NumPy 2.5.5, SciPy 1.18.1, optional PyTorch 2.16.0, SQLite,
uv, pytest, Ruff, Gitleaks, FRED/ALFRED CSV acquisition, ARM64 Apple Silicon
CPU/MPS.

## Evidence-backed XYZ bullets

- Engineered a causal linear-Gaussian state-space framework with Joseph-form
  covariance updates, partial-missing observation handling, projected EM, and
  RTS smoothing; validated it with 37 automated tests including a 500-step
  near-singular covariance sequence.
- Built a vintage-aware FRED/ALFRED evaluation pipeline over 8,989 complete
  aligned rows and 3,596 held-out observations; measured a negative result where
  a last-value baseline beat the fixed Kalman configuration on DGS10, DTB3, and
  VIXCLS.
- Implemented a compact probabilistic neural latent transition with causal
  one-step ordering, deterministic CPU training, and MPS inference; benchmarked
  258 parameters at 84.42 ms on the recorded local workload.
- Added online innovation adaptation, warm-started Page–Hinkley monitoring,
  proper Gaussian NLL/CRPS/pinball metrics, block-bootstrap intervals, and a
  SQLite experiment registry with reproducible fingerprints.

## Measured performance evidence

For 120 rows, state dimension 3, three repeats on macOS 27.0.1 ARM64: dense
Kalman filtering p50/p95/p99 was 6.77/7.08/7.11 ms; adaptive online filtering
p50 was 11.81 ms; throughput was 17,730 and 10,159 rows/s respectively. These
are local research benchmarks, not production or HFT claims.

## ATS keywords

State-space models; Kalman filtering; Bayesian inference; latent-variable
models; time-series forecasting; probabilistic forecasting; uncertainty
calibration; regime detection; online learning; concept drift; numerical linear
algebra; EM algorithm; PyTorch; NumPy; SciPy; walk-forward evaluation; leakage
prevention; block bootstrap; reproducible research; scientific computing;
financial engineering; machine learning engineering.

## Limitations on interpretation

Metrics are standardized level forecasts from one vintage and one fixed model;
they are not returns, Sharpe ratios, profits, or investment recommendations.
The code claims no peer-reviewed publication, institutional affiliation, or
scientific novelty. All numerical claims above are backed by committed reports
and commands in the repository.
