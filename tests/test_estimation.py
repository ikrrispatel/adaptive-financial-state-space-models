import numpy as np
import pytest

from asm.estimation import fit_em, stabilize_transition
from asm.kalman import LinearGaussianSSM


def test_stabilize_transition_bounds_spectral_radius() -> None:
    stable = stabilize_transition(np.array([[1.4, 0.0], [0.0, -1.2]]), max_radius=0.9)
    assert np.max(np.abs(np.linalg.eigvals(stable))) <= 0.9000001


def test_em_returns_valid_covariances_and_finite_likelihoods() -> None:
    rng = np.random.default_rng(7)
    observation = np.array([[1.0]])
    state = 0.0
    values = []
    for _ in range(240):
        state = 0.82 * state + rng.normal(scale=np.sqrt(0.08))
        values.append([state + rng.normal(scale=np.sqrt(0.15))])
    initial = LinearGaussianSSM(
        transition=np.array([[0.5]]),
        observation=observation,
        process_covariance=np.array([[0.3]]),
        observation_covariance=np.array([[0.5]]),
        initial_mean=np.zeros(1),
        initial_covariance=np.eye(1),
    )
    result = fit_em(np.asarray(values), initial, max_iter=15)
    assert result.iterations >= 2
    assert np.all(np.isfinite(result.log_likelihoods))
    assert np.max(np.abs(np.linalg.eigvals(result.model.transition))) < 1.0
    assert np.min(np.linalg.eigvalsh(result.model.process_covariance)) >= 0.0
    assert np.min(np.linalg.eigvalsh(result.model.observation_covariance)) >= 0.0


def test_em_rejects_missing_values() -> None:
    model = LinearGaussianSSM(
        transition=np.eye(1),
        observation=np.eye(1),
        process_covariance=np.eye(1),
        observation_covariance=np.eye(1),
        initial_mean=np.zeros(1),
        initial_covariance=np.eye(1),
    )
    with pytest.raises(ValueError, match="complete"):
        fit_em(np.array([[1.0], [np.nan], [2.0]]), model)
