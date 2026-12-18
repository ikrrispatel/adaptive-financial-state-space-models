# Reference-to-project improvement matrix

| Observed gap | Evidence | Project response | Acceptance evidence |
|---|---|---|---|
| Proprietary reference cannot be reproduced | HyperMamba public page | No code/weights reuse; transparent equations | License review and tests |
| Filter/smoother APIs blur causal boundaries | pykalman/FilterPy APIs | Separate filter from retrospective smoother; forbid smoothed features in evaluation | Leakage tests/docs |
| Pedagogical filters trade performance for clarity | FilterPy docs | Stable solves, Joseph covariance update, benchmarked path | PSD tests/benchmark |
| Forecast suites lack latent-state ground truth | GluonTS/NeuralForecast | First-class synthetic LDS/regime validation | Synthetic report |
| Offline change-point tools can leak future data | ruptures docs | Causal Page-Hinkley and innovation monitoring | Timing tests |
| Broad quant platforms obscure mechanism | Qlib/QuantScientist overlap | Narrow state-estimation CLI and registry | Reproducible fingerprint |
| Neural names can overclaim | Mamba/S4 requirements | Compact gated latent transition explicitly not Mamba/S4 | Model docs/tests |
| FRED has attribution/use limits | FRED legal terms | Fetch on demand, ignore raw, record provenance/disclaimer | Manifest/license review |
