"""Parameter estimation for linear Gaussian state-space models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kalman import KalmanFilter, LinearGaussianSSM, _psd


def stabilize_transition(transition: np.ndarray, max_radius: float = 0.995) -> np.ndarray:
    """Scale an unstable transition matrix without changing its eigenvectors."""

    matrix = np.asarray(transition, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("transition must be square")
    if not 0.0 < max_radius < 1.0:
        raise ValueError("max_radius must be in (0, 1)")
    radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    return matrix if radius <= max_radius else matrix * (max_radius / radius)


@dataclass(frozen=True)
class EMResult:
    model: LinearGaussianSSM
    log_likelihoods: tuple[float, ...]
    converged: bool
    iterations: int


def _second_moment(mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    return covariance + np.outer(mean, mean)


def fit_em(
    observations: np.ndarray,
    initial_model: LinearGaussianSSM,
    max_iter: int = 50,
    tolerance: float = 1e-5,
    max_transition_radius: float = 0.995,
) -> EMResult:
    """Estimate a dense LDS by EM for complete observations.

    Missing observations are rejected because silently treating them as zero
    would bias the M-step. A caller can either use the filter with masks or
    impute under a documented model before invoking EM.
    """

    values = np.asarray(observations, dtype=float)
    if values.ndim != 2 or values.shape[1] != initial_model.observation_dim:
        raise ValueError("observations have the wrong shape")
    if values.shape[0] < 3 or not np.all(np.isfinite(values)):
        raise ValueError("EM requires at least three complete finite observations")
    if max_iter <= 0 or tolerance <= 0:
        raise ValueError("max_iter and tolerance must be positive")
    model = initial_model
    likelihoods: list[float] = []
    converged = False
    for _iteration in range(1, max_iter + 1):
        filter_ = KalmanFilter(model)
        filtered = filter_.filter(values)
        smooth = filter_.smooth(filtered)
        likelihoods.append(filtered.log_likelihood)
        state_dim = model.state_dim
        n = values.shape[0]
        xx = np.sum(
            [
                _second_moment(mean, covariance)
                for mean, covariance in zip(
                    smooth.smoothed_means[:-1], smooth.smoothed_covariances[:-1], strict=True
                )
            ],
            axis=0,
        )
        cross = np.sum(
            [
                smooth.cross_covariances[t].T
                + np.outer(smooth.smoothed_means[t + 1], smooth.smoothed_means[t])
                for t in range(n - 1)
            ],
            axis=0,
        )
        transition = stabilize_transition(cross @ np.linalg.pinv(xx), max_transition_radius)
        process = np.zeros((state_dim, state_dim))
        for t in range(n - 1):
            previous_second = _second_moment(
                smooth.smoothed_means[t], smooth.smoothed_covariances[t]
            )
            current_second = _second_moment(
                smooth.smoothed_means[t + 1], smooth.smoothed_covariances[t + 1]
            )
            cross_second = smooth.cross_covariances[t].T + np.outer(
                smooth.smoothed_means[t + 1], smooth.smoothed_means[t]
            )
            process += (
                current_second
                - transition @ cross_second.T
                - cross_second @ transition.T
                + transition @ previous_second @ transition.T
            )
        process = _psd(process / (n - 1))
        state_second = np.sum(
            [
                _second_moment(mean, covariance)
                for mean, covariance in zip(
                    smooth.smoothed_means, smooth.smoothed_covariances, strict=True
                )
            ],
            axis=0,
        )
        observation = values.T @ smooth.smoothed_means @ np.linalg.pinv(state_second)
        observation_residual = np.zeros((model.observation_dim, model.observation_dim))
        for t in range(n):
            state_second_t = _second_moment(
                smooth.smoothed_means[t], smooth.smoothed_covariances[t]
            )
            observation_residual += (
                np.outer(values[t], values[t])
                - np.outer(observation @ smooth.smoothed_means[t], values[t])
                - np.outer(values[t], observation @ smooth.smoothed_means[t])
                + observation @ state_second_t @ observation.T
            )
        obs_noise = _psd(observation_residual / n)
        model = LinearGaussianSSM(
            transition=transition,
            observation=observation,
            process_covariance=process,
            observation_covariance=obs_noise,
            initial_mean=smooth.smoothed_means[0],
            initial_covariance=_psd(smooth.smoothed_covariances[0]),
        )
        if len(likelihoods) > 1 and abs(likelihoods[-1] - likelihoods[-2]) < tolerance:
            converged = True
            break
    return EMResult(model, tuple(likelihoods), converged, len(likelihoods))
