"""Independent dense linear-Gaussian state-space filtering.

The implementation follows the model

    x_t = A x_{t-1} + w_t,  w_t ~ N(0, Q)
    y_t = C x_t       + v_t,  v_t ~ N(0, R)

and uses stable linear solves plus the Joseph covariance update. Missing or
partially missing observations are handled by selecting observed rows of C/R.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log, pi

import numpy as np
from scipy.linalg import solve


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) / 2.0


def _psd(matrix: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    matrix = _symmetrize(np.asarray(matrix, dtype=float))
    if not np.all(np.isfinite(matrix)):
        raise ValueError("covariance contains non-finite values")
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T


def _as_square(value: np.ndarray, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (size, size):
        raise ValueError(f"{name} must have shape {(size, size)}, got {array.shape}")
    return _psd(array)


@dataclass(frozen=True)
class LinearGaussianSSM:
    transition: np.ndarray
    observation: np.ndarray
    process_covariance: np.ndarray
    observation_covariance: np.ndarray
    initial_mean: np.ndarray
    initial_covariance: np.ndarray

    def __post_init__(self) -> None:
        transition = np.asarray(self.transition, dtype=float)
        observation = np.asarray(self.observation, dtype=float)
        if transition.ndim != 2 or transition.shape[0] != transition.shape[1]:
            raise ValueError("transition must be square")
        state_dim = transition.shape[0]
        if observation.ndim != 2 or observation.shape[1] != state_dim:
            raise ValueError("observation has incompatible state dimension")
        obs_dim = observation.shape[0]
        process_covariance = _as_square(self.process_covariance, state_dim, "process_covariance")
        observation_covariance = _as_square(
            self.observation_covariance, obs_dim, "observation_covariance"
        )
        initial_mean = np.asarray(self.initial_mean, dtype=float).reshape(-1)
        if initial_mean.shape != (state_dim,):
            raise ValueError("initial_mean has the wrong shape")
        initial_covariance = _as_square(self.initial_covariance, state_dim, "initial_covariance")
        for name, value in {
            "transition": transition,
            "observation": observation,
            "initial_mean": initial_mean,
        }.items():
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite")
        object.__setattr__(self, "transition", transition)
        object.__setattr__(self, "observation", observation)
        object.__setattr__(self, "process_covariance", process_covariance)
        object.__setattr__(self, "observation_covariance", observation_covariance)
        object.__setattr__(self, "initial_mean", initial_mean)
        object.__setattr__(self, "initial_covariance", initial_covariance)

    @property
    def state_dim(self) -> int:
        return self.transition.shape[0]

    @property
    def observation_dim(self) -> int:
        return self.observation.shape[0]


@dataclass(frozen=True)
class FilterResult:
    filtered_means: np.ndarray
    filtered_covariances: np.ndarray
    predicted_means: np.ndarray
    predicted_covariances: np.ndarray
    innovations: np.ndarray
    innovation_covariances: np.ndarray
    log_likelihood: float
    observed_mask: np.ndarray


@dataclass(frozen=True)
class SmoothResult:
    smoothed_means: np.ndarray
    smoothed_covariances: np.ndarray
    cross_covariances: np.ndarray


class KalmanFilter:
    """Causal filter with optional retrospective RTS smoothing."""

    def __init__(self, model: LinearGaussianSSM) -> None:
        self.model = model
        self.mean = model.initial_mean.copy()
        self.covariance = model.initial_covariance.copy()

    def reset(self) -> None:
        self.mean = self.model.initial_mean.copy()
        self.covariance = self.model.initial_covariance.copy()

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.model.transition @ self.mean
        covariance = _psd(
            self.model.transition @ self.covariance @ self.model.transition.T
            + self.model.process_covariance
        )
        self.mean, self.covariance = mean, covariance
        return mean.copy(), covariance.copy()

    def update(
        self, observation: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        value = np.asarray(observation, dtype=float).reshape(-1)
        if value.shape != (self.model.observation_dim,):
            raise ValueError("observation has the wrong shape")
        observed = np.isfinite(value)
        innovation = np.full(value.shape, np.nan, dtype=float)
        innovation_covariance = np.full((value.size, value.size), np.nan, dtype=float)
        if not observed.any():
            return self.mean.copy(), self.covariance.copy(), 0.0, innovation, innovation_covariance
        matrix = self.model.observation[observed]
        noise = self.model.observation_covariance[np.ix_(observed, observed)]
        residual = value[observed] - matrix @ self.mean
        covariance = _psd(matrix @ self.covariance @ matrix.T + noise)
        innovation[observed] = residual
        innovation_covariance[np.ix_(observed, observed)] = covariance
        try:
            gain = solve(covariance, matrix @ self.covariance, assume_a="pos", check_finite=False).T
            whitened = solve(covariance, residual, assume_a="pos", check_finite=False)
            logdet = np.linalg.slogdet(covariance)[1]
        except np.linalg.LinAlgError:
            jittered = covariance + np.eye(covariance.shape[0]) * 1e-8
            gain = solve(jittered, matrix @ self.covariance, check_finite=False).T
            whitened = solve(jittered, residual, check_finite=False)
            logdet = np.linalg.slogdet(jittered)[1]
        self.mean = self.mean + gain @ residual
        identity = np.eye(self.model.state_dim)
        residual_operator = identity - gain @ matrix
        self.covariance = _psd(
            residual_operator @ self.covariance @ residual_operator.T + gain @ noise @ gain.T
        )
        log_likelihood = float(
            -0.5 * (residual.size * log(2.0 * pi) + logdet + residual @ whitened)
        )
        return (
            self.mean.copy(),
            self.covariance.copy(),
            log_likelihood,
            innovation,
            innovation_covariance,
        )

    def step(
        self, observation: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        self.predict()
        return self.update(observation)

    def forecast(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.model.observation @ self.mean
        covariance = _psd(
            self.model.observation @ self.covariance @ self.model.observation.T
            + self.model.observation_covariance
        )
        return mean, covariance

    def filter(self, observations: np.ndarray) -> FilterResult:
        values = np.asarray(observations, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.model.observation_dim:
            raise ValueError("observations must have shape (time, observation_dim)")
        self.reset()
        time_steps = values.shape[0]
        filtered_means = np.empty((time_steps, self.model.state_dim))
        filtered_covariances = np.empty((time_steps, self.model.state_dim, self.model.state_dim))
        predicted_means = np.empty_like(filtered_means)
        predicted_covariances = np.empty_like(filtered_covariances)
        innovations = np.full_like(values, np.nan)
        innovation_covariances = np.full(
            (time_steps, self.model.observation_dim, self.model.observation_dim), np.nan
        )
        masks = np.isfinite(values)
        total_log_likelihood = 0.0
        for time, value in enumerate(values):
            predicted_means[time], predicted_covariances[time] = self.predict()
            mean, covariance, log_likelihood, innovation, innovation_covariance = self.update(value)
            filtered_means[time] = mean
            filtered_covariances[time] = covariance
            innovations[time] = innovation
            innovation_covariances[time] = innovation_covariance
            total_log_likelihood += log_likelihood
        return FilterResult(
            filtered_means,
            filtered_covariances,
            predicted_means,
            predicted_covariances,
            innovations,
            innovation_covariances,
            float(total_log_likelihood),
            masks,
        )

    def smooth(self, result: FilterResult) -> SmoothResult:
        """Run retrospective Rauch-Tung-Striebel smoothing; never use causally."""

        means = result.filtered_means.copy()
        covariances = result.filtered_covariances.copy()
        cross = np.zeros((max(0, means.shape[0] - 1), self.model.state_dim, self.model.state_dim))
        for time in range(means.shape[0] - 2, -1, -1):
            predicted = result.predicted_covariances[time + 1]
            try:
                smoother_gain = solve(
                    predicted,
                    self.model.transition @ covariances[time],
                    assume_a="pos",
                    check_finite=False,
                ).T
            except np.linalg.LinAlgError:
                smoother_gain = solve(
                    predicted + np.eye(predicted.shape[0]) * 1e-8,
                    self.model.transition @ covariances[time],
                    check_finite=False,
                ).T
            means[time] += smoother_gain @ (means[time + 1] - result.predicted_means[time + 1])
            covariances[time] = _psd(
                covariances[time]
                + smoother_gain @ (covariances[time + 1] - predicted) @ smoother_gain.T
            )
            cross[time] = smoother_gain @ covariances[time + 1]
        return SmoothResult(means, covariances, cross)
