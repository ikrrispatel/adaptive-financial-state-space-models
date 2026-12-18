# Reference analysis

Research date: 2026-12-18. The references were inspected through public GitHub
pages and documentation. No source was copied. The implementation is an
independent design, with citations retained for concepts and comparison.

| Reference | Availability / license | Strength | Boundary for this project | Decision |
|---|---|---|---|---|
| [HyperMamba](https://github.com/affaan-m/HyperMamba) | Public; describes itself as proprietary research; no permissive license visible. | Quantitative-finance/meta-learning motivation. | No reproducible public API or permission for source/weight reuse. | Study public topic signal only; no code or weights. |
| [Mamba](https://github.com/state-spaces/mamba) | Public, Apache-2.0; selective SSM and hardware-aware PyTorch/CUDA path. | Input-dependent selective dynamics. | CUDA/kernel build is not justified for this small Apple Silicon package. | No runtime dependency; do not label our model Mamba. |
| [S4](https://github.com/state-spaces/s4) | Public, Apache-2.0; structured SSM with optional kernels. | Long-context structured dynamics. | Kernel/build complexity and language-model focus exceed scope. | Mathematical inspiration only. |
| [pykalman](https://github.com/pykalman/pykalman) | Public, New BSD; filtering, smoothing, EM, UKF, missing data. | Practical reference API and cross-check target. | General API hides numerical choices. | Optional audit comparison only. |
| [FilterPy](https://github.com/rlabbe/filterpy) | Public, MIT; broad Bayesian filters, pedagogical style. | Equation-oriented explanations and variants. | Explicitly favors clarity over speed; no research registry. | Documentation/reference cases only. |
| [statsmodels](https://github.com/statsmodels/statsmodels) | Public, modified BSD; mature statistics and state space. | Strong baselines and inference conventions. | Large dependency surface. | Optional baseline dependency. |
| [GluonTS](https://github.com/awslabs/gluonts) | Public, Apache-2.0; probabilistic PyTorch forecasting. | Distributional forecasts and proper metrics. | Broad framework is heavier than a focused algorithm package. | Adopt evaluation principles, not framework. |
| [StatsForecast](https://github.com/Nixtla/statsforecast) | Public, Apache-2.0; fast ARIMA/ETS/Theta baselines. | Strong statistical comparison set. | Primarily univariate collection forecasting. | Reproduce small baselines locally. |
| [NeuralForecast](https://github.com/Nixtla/neuralforecast) | Public, Apache-2.0; PyTorch neural model suite. | Broad neural baselines and probabilistic losses. | Heavy model zoo would obscure state-space contribution. | Compact GRU/MLP comparison only. |
| [River](https://github.com/online-ml/river) | Public, BSD-3-Clause; streaming and concept drift. | Causal online APIs and drift vocabulary. | Does not expose Bayesian state covariance. | Implement a small causal monitor directly. |
| [Qlib](https://github.com/microsoft/qlib) | Public, MIT; quantitative research platform. | Data/feature/model workflow and organization. | Platform scope overlaps QuantScientist. | Narrow SQLite registry and CLI. |
| [ruptures](https://github.com/deepcharles/ruptures) | Public, BSD-2-Clause; offline change-point detection. | Clear segmentation algorithms. | Offline methods can leak future information. | Causal Page-Hinkley in predictive path. |
| [PyTorch](https://github.com/pytorch/pytorch) | Public, BSD-3-Clause; tensor/autograd and CPU/MPS backends. | Portable training primitives. | Optional installation varies by Python/wheel. | Optional research extra; CPU required. |

## Literature anchors

The design follows classical linear-Gaussian state-space and Kalman filtering
literature (Kalman 1960; Rauch, Tung & Striebel 1965), EM parameter estimation
for LDSs (Shumway & Stoffer 1982), switching/regime models (Hamilton 1989),
structured SSMs (Gu, Goel & Ré 2022), selective SSMs (Gu & Dao 2023), and
probabilistic forecasting evaluation. The code claims no new scientific result.
