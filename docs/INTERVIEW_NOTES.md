# Interview preparation notes

## Linear algebra and probability

- A covariance matrix is symmetric positive semidefinite; numerical code should
  preserve symmetry and solve linear systems rather than form inverses.
- The Gaussian conditioning equations produce the Kalman gain and innovation
  covariance. Process noise models latent uncertainty; observation noise models
  measurement uncertainty.
- A posterior covariance can shrink after an informative observation, while a
  prediction covariance grows through process noise.

## Kalman filtering

- Filtering is causal: `p(x_t | y_0:t)`. Smoothing is retrospective:
  `p(x_t | y_0:T)` and must not be used as a real-time feature.
- Missing observations require a prediction-only step; partial observations use
  the observed rows of the measurement matrix and covariance.
- Joseph form is more stable under finite precision than `(I-KC)P` alone.
- Dense filtering is approximately `O(T(n^3+m^3))` and `O(n^2)` streaming memory.

## Parameter learning and regimes

- EM alternates a smoothed latent-state expectation with parameter updates. The
  implementation constrains transition radius and covariance PSD, so it is
  projected/generalized EM rather than an unconditional monotone guarantee.
- An HMM regime label is an unsupervised statistical state, not an objective
  economic truth. Causal filtering and offline segmentation answer different
  questions.

## Neural training

- The neural model emits a forecast before consuming the current observation;
  altering `y_t` cannot alter the forecast at `t`, but can alter later states.
- Gaussian NLL trains both location and variance; an output variance is not
  automatically calibrated. Coverage and proper scores must be evaluated.
- MPS/CPU compatibility matters more here than CUDA-only kernels. The project
  intentionally does not call the model Mamba or S4.

## Online learning and shifts

- Adaptation is applied after the observation used for scoring arrives. A
  forgetting factor trades responsiveness against variance and false alarms.
- Page–Hinkley is causal and needs a warm-up baseline. A detected shift is a
  monitoring signal, not proof of a market regime.

## Evaluation and trade-offs

- Chronological splits prevent future information from entering preprocessing or
  selection. Strong last-value/AR baselines can beat complex models on persistent
  levels; that negative result is informative.
- Block bootstrap preserves local dependence better than iid resampling, but its
  validity depends on block length and stationarity assumptions.
- Forecast accuracy does not imply profitability; transaction costs, execution,
  risk, and target choice would be separate evidence.
