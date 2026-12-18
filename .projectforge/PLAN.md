# Adaptive Financial State-Space Models — project plan

## Scope

Build an independently authored Python research package for causal latent-state
estimation and probabilistic forecasting. The primary target is next-observation
change in a small macro/market panel acquired from FRED: DGS10 (10-year Treasury
yield), VIXCLS (CBOE volatility index), and DTB3 (3-month Treasury bill). The
real-data experiment is deliberately a forecasting study, not a trading system.

The package will provide validated, checksummed FRED acquisition without
committing raw data; a numerically stable linear Gaussian state-space abstraction
and Kalman filter; constrained parameter estimation and causal regime filtering;
statistical baselines; leakage-resistant walk-forward evaluation; proper
probabilistic metrics; an optional compact PyTorch neural state-space model;
online innovation adaptation; a SQLite experiment registry; and a research CLI.

Non-goals: live trading, investment advice, a generic dashboard, copied Mamba or
S4 kernels, proprietary data, or claims beyond measured held-out experiments.

## Portfolio differentiation

Closest existing projects are QuantScientist (research orchestration and factor
experiments), Prediction Market Research Terminal (calibration/execution
simulation), Predictive Kubernetes Autoscaler (forecasting/control), and the
matching engine (deterministic systems performance). This project adds the
missing mathematical state-estimation competency: Bayesian filtering, covariance
propagation, parameter learning, causal regime inference, and uncertainty
calibration. The overlap risk is “another forecasting package”; the guardrail is
that the core contribution must be independently testable matrix/probability
algorithms with synthetic ground truth and explicit negative results.

Target roles: quantitative research/development, ML/research engineering,
applied mathematics, scientific computing, and backend/software engineering.

## Integration order

M01 → M02 → M03 → M04 → M05 → M06 → M07 → M08 → M09 → M10 → M11 → M12 →
M13 → M14 → M15 → M16. Each milestone gets a focused implementation/evidence
commit. ProjectForge checkpoint events are recorded with
`../../scripts/milestone_checkpoint.py`.

## Quality commands

```text
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
../../scripts/validate_milestones.py . --stage publication
../../scripts/project_quality_gate.sh . --stage publication
```

The optional neural extra is installed for the research run when a compatible
PyTorch wheel exists. Core algorithms and CI remain NumPy/SciPy/CPU runnable.
