import numpy as np

from asm.kalman import LinearGaussianSSM
from asm.synthetic import generate_linear_gaussian, generate_regime_shift


def test_linear_generator_has_known_shape_and_reproducible_seed() -> None:
    model = LinearGaussianSSM(
        transition=np.eye(1),
        observation=np.eye(1),
        process_covariance=np.eye(1),
        observation_covariance=np.eye(1),
        initial_mean=np.zeros(1),
        initial_covariance=np.eye(1),
    )
    first = generate_linear_gaussian(model, 200, seed=3, missing_rate=0.1)
    second = generate_linear_gaussian(model, 200, seed=3, missing_rate=0.1)
    assert np.array_equal(first.observations, second.observations, equal_nan=True)
    assert first.latent_states.shape == (200, 1)
    assert np.isnan(first.observations).any()


def test_regime_generator_exposes_ground_truth_only_for_synthetic_data() -> None:
    data = generate_regime_shift(100, 40, seed=2)
    assert data.description.endswith("40")
    assert np.array_equal(np.flatnonzero(data.regimes == 1), np.arange(40, 100))
