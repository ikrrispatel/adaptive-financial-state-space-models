"""Optional compact neural state-space model.

This is a project-specific gated latent transition, not Mamba, S4, or a claim
of reproducing either architecture. Importing this module is safe without
PyTorch; construction then raises an actionable dependency error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:  # Optional dependency: core filtering remains NumPy/SciPy-only.
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised in minimal environments
    torch = None  # type: ignore[assignment]
    nn = Any  # type: ignore[assignment,misc]


def require_torch() -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required; install `adaptive-state-space[research]`")
    return torch


def select_device(prefer_mps: bool = True) -> Any:
    backend = require_torch()
    if prefer_mps and backend.backends.mps.is_available():
        return backend.device("mps")
    return backend.device("cpu")


def set_seed(seed: int) -> None:
    backend = require_torch()
    if seed < 0:
        raise ValueError("seed must be non-negative")
    backend.manual_seed(seed)
    if backend.cuda.is_available():
        backend.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class NeuralForecast:
    means: Any
    variances: Any
    final_state: Any


class NeuralStateSpace(nn.Module):
    """A compact input-dependent latent transition with Gaussian observations."""

    def __init__(self, input_dim: int, state_dim: int = 8, hidden_dim: int = 32) -> None:
        require_torch()
        if input_dim <= 0 or state_dim <= 0 or hidden_dim <= 0:
            raise ValueError("model dimensions must be positive")
        super().__init__()
        self.input_dim = input_dim
        self.state_dim = state_dim
        self.transition = nn.Sequential(
            nn.Linear(input_dim + state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),
        )
        self.gate = nn.Sequential(nn.Linear(input_dim + state_dim, state_dim), nn.Sigmoid())
        self.observation_head = nn.Linear(state_dim, 2 * input_dim)

    def forward(self, observations: Any, initial_state: Any | None = None) -> NeuralForecast:
        backend = require_torch()
        values = observations
        if values.ndim != 3 or values.shape[-1] != self.input_dim:
            raise ValueError("observations must have shape (batch, time, input_dim)")
        state = (
            backend.zeros(values.shape[0], self.state_dim, device=values.device, dtype=values.dtype)
            if initial_state is None
            else initial_state
        )
        means = []
        variances = []
        for time in range(values.shape[1]):
            # Emit p(y_t | y_0:t-1) before consuming y_t. This makes the
            # same-shaped target tensor a one-step-ahead forecasting target.
            output = self.observation_head(state)
            means.append(output[..., : self.input_dim])
            variances.append(backend.nn.functional.softplus(output[..., self.input_dim :]) + 1e-5)
            combined = backend.cat([state, values[:, time]], dim=-1)
            candidate = backend.tanh(self.transition(combined))
            gate = self.gate(combined)
            state = gate * candidate + (1.0 - gate) * state
        return NeuralForecast(backend.stack(means, dim=1), backend.stack(variances, dim=1), state)


def gaussian_nll(forecast: NeuralForecast, targets: Any) -> Any:
    backend = require_torch()
    return 0.5 * backend.mean(
        backend.log(forecast.variances)
        + (targets - forecast.means) ** 2 / forecast.variances
        + backend.log(backend.tensor(2.0 * np.pi, device=targets.device, dtype=targets.dtype))
    )


def count_parameters(model: NeuralStateSpace) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def train_model(
    model: NeuralStateSpace,
    inputs: Any,
    targets: Any,
    epochs: int = 50,
    learning_rate: float = 1e-3,
    gradient_clip: float = 1.0,
    device: Any | None = None,
) -> tuple[NeuralStateSpace, tuple[float, ...]]:
    backend = require_torch()
    if epochs <= 0 or learning_rate <= 0 or gradient_clip <= 0:
        raise ValueError("epochs, learning_rate, and gradient_clip must be positive")
    if inputs.shape != targets.shape:
        raise ValueError("inputs and targets must have equal shapes")
    target_device = select_device() if device is None else device
    model = model.to(target_device)
    inputs = inputs.to(target_device)
    targets = targets.to(target_device)
    optimizer = backend.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[float] = []
    model.train()
    for _epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = gaussian_nll(model(inputs), targets)
        loss.backward()
        backend.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    return model, tuple(history)
