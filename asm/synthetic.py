"""Controlled data generators for numerical and adaptation validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kalman import LinearGaussianSSM


@dataclass(frozen=True)
class SyntheticData:
    observations: np.ndarray
    latent_states: np.ndarray
    regimes: np.ndarray
    seed: int
    description: str


def generate_linear_gaussian(
    model: LinearGaussianSSM, n_observations: int, seed: int = 0, missing_rate: float = 0.0
) -> SyntheticData:
    if n_observations <= 0 or not 0 <= missing_rate < 1:
        raise ValueError("n_observations must be positive and missing_rate in [0, 1)")
    rng = np.random.default_rng(seed)
    state = model.initial_mean.copy()
    states = np.empty((n_observations, model.state_dim))
    observations = np.empty((n_observations, model.observation_dim))
    for time in range(n_observations):
        state = model.transition @ state + rng.multivariate_normal(
            np.zeros(model.state_dim), model.process_covariance
        )
        states[time] = state
        observations[time] = model.observation @ state + rng.multivariate_normal(
            np.zeros(model.observation_dim), model.observation_covariance
        )
    if missing_rate:
        missing = rng.random(observations.shape) < missing_rate
        observations[missing] = np.nan
    return SyntheticData(
        observations, states, np.zeros(n_observations, dtype=int), seed, "linear_gaussian"
    )


def generate_regime_shift(
    n_observations: int = 400, shift_at: int = 200, seed: int = 0
) -> SyntheticData:
    if n_observations <= 2 or not 1 <= shift_at < n_observations:
        raise ValueError("shift_at must split a sequence with at least two observations")
    rng = np.random.default_rng(seed)
    regimes = np.zeros(n_observations, dtype=int)
    regimes[shift_at:] = 1
    means = np.array([-1.0, 1.0])
    scales = np.array([0.2, 0.5])
    observations = rng.normal(means[regimes], scales[regimes])[:, None]
    latent = observations.copy()
    return SyntheticData(
        observations, latent, regimes, seed, f"abrupt_mean_variance_shift_at_{shift_at}"
    )
