# Adaptive Financial State-Space Models: working paper

## Abstract

This paper describes an independently implemented research framework for causal
state estimation, probabilistic forecasting, regime monitoring, and online
adaptation. The framework combines a dense linear-Gaussian Kalman filter, a
compact neural latent transition, and controlled synthetic validation with a
vintage-aware FRED/ALFRED panel experiment. On the reported 2025-12-31 vintage,
the fixed Kalman configuration did not beat a last-value baseline on DGS10,
DTB3, or VIXCLS. The result is a negative finding about this specification, not
a claim about all state-space methods.

## Introduction

Financial observations are noisy projections of changing latent conditions.
State-space models offer an explicit separation between latent dynamics and
measurement noise, but their gains must be established against strong simple
baselines under chronological evaluation. This project asks whether causal state
estimation, learned dynamics, and online noise adaptation improve forecasts while
keeping uncertainty and leakage visible.

## Related work

Classical filtering follows Kalman (1960) and Rauch, Tung & Striebel (1965); EM
parameter estimation follows Shumway & Stoffer (1982); regime filtering is
related to Hamilton (1989). Structured and selective SSMs are represented by
Gu, Goel & Ré (2022) and Gu & Dao (2023). Public software comparisons and
licenses are in `references/REFERENCE_ANALYSIS.md`; no reference code or model
weights were copied.

## Mathematical background

The linear-Gaussian model is `x_t = A x_{t-1} + w_t` and `y_t = C x_t + v_t`,
with Gaussian `w_t ~ N(0,Q)` and `v_t ~ N(0,R)`. The filter predicts
`m^-_t = A m_{t-1}` and `P^-_t = A P_{t-1} Aᵀ + Q`, then computes innovation
`e_t = y_t - C m^-_t`, innovation covariance `S_t = C P^-_t Cᵀ + R`, and gain
`K_t` by a linear solve. The posterior is `m_t = m^-_t + K_t e_t` and uses the
Joseph covariance form `(I-KC)P^-(I-KC)ᵀ + KRKᵀ`.

## Methodology

The package validates dimensions, retains missing observations as NaN, and
selects observed rows for partial updates. The real-data path uses an ALFRED
vintage, complete-row alignment, train-only per-series normalization, and a
held-out suffix. The neural transition is a gated nonlinear recurrence that
emits before consuming the current value, so its same-shaped training target is
one-step-ahead. Page–Hinkley and innovation statistics are updated only after
the observation being scored arrives.

## Experimental design

Synthetic tests use known latent trajectories, missing values, abrupt regime
changes, and near-singular covariances. The real panel includes DGS10, VIXCLS,
and DTB3 from 1990-01-02 through 2025-12-30 in the selected vintage, with 8,989
complete aligned rows and 3,596 held-out rows. A last-value baseline is scored
on the same standardized target and horizon. Block bootstrap uses length-20
contiguous blocks and 500 resamples for the reported error difference.

## Results

The fixed Kalman model has held-out MAE 0.0880/0.0556/0.1553 for DGS10/DTB3/VIXCLS,
while last-value has 0.0262/0.0068/0.1348. Baseline-minus-Kalman MAE is negative
for every series, with 95% block-bootstrap intervals excluding zero in the
negative direction. Full manifests and values are in `reports/`.

The synthetic run is not substituted for financial evidence: with seed 5 and
300 observations it reports Kalman MAE 0.4170 versus last-value 0.4753, but this
only validates the controlled generator/filter path.

## Robustness analysis

Automated tests cover partial missing observations, covariance PSD, long
near-singular sequences, deterministic training, regime timing, missing metric
masking, registry fingerprinting, and stationary shift-monitor startup. Broader
asset-universe and horizon sensitivity remains future research because this
release intentionally avoids an unlicensed bulk equity dataset.

## Discussion and limitations

The negative result is consistent with persistent, highly autocorrelated levels
where a naive baseline is difficult to beat. The fixed model does not claim
optimal parameter learning, target selection, or economic utility. FRED/ALFRED
terms and third-party series ownership constrain redistribution. Smoothed states
are retrospective and excluded from forecasting features.

## Conclusion

The contribution is a transparent, tested state-estimation research framework
and an honest comparison protocol. The current evidence does not support a claim
that the selected adaptive/neural approach improves the chosen held-out FRED
targets.

## References

See `references/REFERENCE_ANALYSIS.md` for live repository links, licenses, and
the complete differentiation matrix. The primary data terms are at
<https://fred.stlouisfed.org/legal/terms/>.
