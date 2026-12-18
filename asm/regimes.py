"""Causal Gaussian regime filtering for a one-dimensional signal."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np


def _logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    return maximum + float(np.log(np.sum(np.exp(values - maximum))))


@dataclass(frozen=True)
class RegimeState:
    probabilities: np.ndarray
    most_likely: int
    log_likelihood: float


class GaussianRegimeFilter:
    """Forward-only Gaussian HMM filter; no future observations are consulted."""

    def __init__(
        self,
        means: np.ndarray,
        variances: np.ndarray,
        transition: np.ndarray,
        initial_probabilities: np.ndarray | None = None,
    ) -> None:
        self.means = np.asarray(means, dtype=float).reshape(-1)
        self.variances = np.asarray(variances, dtype=float).reshape(-1)
        self.transition = np.asarray(transition, dtype=float)
        count = self.means.size
        if self.variances.shape != (count,) or self.transition.shape != (count, count):
            raise ValueError("regime parameters have inconsistent dimensions")
        if np.any(self.variances <= 0) or np.any(self.transition < 0):
            raise ValueError("variances must be positive and transitions non-negative")
        row_sums = self.transition.sum(axis=1)
        if not np.allclose(row_sums, 1.0):
            raise ValueError("transition rows must sum to one")
        initial = (
            np.full(count, 1.0 / count)
            if initial_probabilities is None
            else np.asarray(initial_probabilities, dtype=float)
        )
        if initial.shape != (count,) or np.any(initial < 0) or not np.isclose(initial.sum(), 1.0):
            raise ValueError("initial probabilities must be a simplex")
        self.initial_probabilities = initial
        self.probabilities = initial.copy()

    @classmethod
    def fit(
        cls, training_observations: np.ndarray, persistence: float = 0.97
    ) -> GaussianRegimeFilter:
        """Estimate emission parameters from a training prefix only."""

        values = np.asarray(training_observations, dtype=float).reshape(-1)
        values = values[np.isfinite(values)]
        if values.size < 10 or not 0.5 < persistence < 1:
            raise ValueError("at least ten observations and persistence in (0.5, 1) are required")
        means = np.quantile(values, [0.25, 0.75])
        spread = max(float(np.var(values)), 1e-8)
        variances = np.array([spread, spread])
        transition = np.array([[persistence, 1 - persistence], [1 - persistence, persistence]])
        return cls(means, variances, transition)

    @classmethod
    def from_quantiles(
        cls, training_observations: np.ndarray, persistence: float = 0.97
    ) -> GaussianRegimeFilter:
        """Backward-compatible alias whose input must be a training prefix."""

        return cls.fit(training_observations, persistence)

    def reset(self) -> None:
        self.probabilities = self.initial_probabilities.copy()

    def update(self, value: float) -> RegimeState:
        if not np.isfinite(value):
            return RegimeState(self.probabilities.copy(), int(np.argmax(self.probabilities)), 0.0)
        prior = self.probabilities @ self.transition
        log_emission = -0.5 * (
            np.log(2 * pi * self.variances) + (value - self.means) ** 2 / self.variances
        )
        log_prior = np.log(np.maximum(prior, np.finfo(float).tiny))
        normalizer = _logsumexp(log_prior + log_emission)
        self.probabilities = np.exp(log_prior + log_emission - normalizer)
        return RegimeState(
            self.probabilities.copy(), int(np.argmax(self.probabilities)), float(normalizer)
        )

    def filter(self, observations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(observations, dtype=float).reshape(-1)
        self.reset()
        probabilities = np.empty((values.size, self.means.size))
        log_likelihoods = np.empty(values.size)
        for time, value in enumerate(values):
            state = self.update(float(value))
            probabilities[time] = state.probabilities
            log_likelihoods[time] = state.log_likelihood
        return probabilities, log_likelihoods
