# Architecture

```text
FRED CSV / local fixture
        │
        ▼
  validated panel + manifest ──────┐
        │                          │
        ▼                          ▼
  chronological splits       synthetic generator
        │                          │
        ├── baselines              ├── known latent truth
        ├── Kalman filter          └── regime/shift scenarios
        ├── regime filter
        └── neural SSM (optional)
                 │
                 ▼
 causal forecasts + intervals + shift events
                 │
                 ▼
 metrics / bootstrap / registry / JSON reports / CLI
```

Dependency direction is one-way: validation does not import models; models do
not import the registry; evaluation consumes model outputs and split metadata.
The only mutable online state is filter state, adaptation statistics, and a
registry transaction. Checkpoints use `torch.load(..., weights_only=True)` when
PyTorch is present.

## Causal contract

For observation `y_t`, a forecast for `y_{t+1}` may use the filtered posterior
`p(x_t | y_0:t)` and features timestamped at or before `t`. A smoothed state
`p(x_t | y_0:T)` is retrospective analysis only. The online adapter updates after
scoring a forecast against the now-observed `y_{t+1}`.

## Complexity

For state dimension `n`, observation dimension `m`, and sequence length `T`, a
dense Kalman filter is approximately `O(T(n^3 + m^3))` time and `O(n^2)` memory
for streaming filtering; storing all filtered states is `O(Tn^2)`. The neural
path is `O(T d h)` for latent width `d` and hidden width `h` per batch under the
implemented gated transition. Exact benchmark claims are recorded only from a
local benchmark command.
