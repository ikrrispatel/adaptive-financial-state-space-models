import numpy as np

from asm.kalman import KalmanFilter, LinearGaussianSSM


def scalar_model() -> LinearGaussianSSM:
    return LinearGaussianSSM(
        transition=np.array([[1.0]]),
        observation=np.array([[1.0]]),
        process_covariance=np.array([[0.1]]),
        observation_covariance=np.array([[0.2]]),
        initial_mean=np.array([0.0]),
        initial_covariance=np.array([[1.0]]),
    )


def test_scalar_update_matches_closed_form_posterior() -> None:
    result = KalmanFilter(scalar_model()).filter(np.array([[1.0]]))
    assert np.allclose(result.filtered_means[0], [1.1 / 1.3])
    assert np.allclose(result.filtered_covariances[0], [[0.22 / 1.3]])
    assert np.isfinite(result.log_likelihood)


def test_missing_observation_performs_prediction_only() -> None:
    result = KalmanFilter(scalar_model()).filter(np.array([[1.0], [np.nan]]))
    assert np.allclose(result.filtered_means[1], result.predicted_means[1])
    assert np.allclose(result.filtered_covariances[1], result.predicted_covariances[1])
    assert np.isnan(result.innovations[1, 0])


def test_multivariate_partial_missing_and_psd_covariances() -> None:
    model = LinearGaussianSSM(
        transition=np.array([[0.95, 0.1], [0.0, 0.9]]),
        observation=np.eye(2),
        process_covariance=np.diag([1e-5, 2e-5]),
        observation_covariance=np.diag([0.05, 0.2]),
        initial_mean=np.zeros(2),
        initial_covariance=np.eye(2),
    )
    observations = np.array([[0.2, -0.1], [np.nan, 0.0]] * 100)
    result = KalmanFilter(model).filter(observations)
    assert np.all(np.isfinite(result.filtered_means))
    eigenvalues = np.linalg.eigvalsh(result.filtered_covariances)
    assert np.min(eigenvalues) >= -1e-9
    assert np.allclose(result.filtered_covariances, np.swapaxes(result.filtered_covariances, 1, 2))


def test_smoothing_is_retroactive_and_does_not_change_filter_result() -> None:
    filter_ = KalmanFilter(scalar_model())
    result = filter_.filter(np.array([[0.0], [2.0], [0.0]]))
    smooth = filter_.smooth(result)
    assert smooth.smoothed_means.shape == result.filtered_means.shape
    assert smooth.cross_covariances.shape[0] == 2
    assert np.allclose(result.filtered_means[2], filter_.mean)


def test_near_singular_covariance_remains_finite_over_long_sequence() -> None:
    model = LinearGaussianSSM(
        transition=np.array([[0.999999, 0.0], [0.0, 0.999998]]),
        observation=np.eye(2),
        process_covariance=np.eye(2) * 1e-14,
        observation_covariance=np.eye(2) * 1e-14,
        initial_mean=np.zeros(2),
        initial_covariance=np.eye(2) * 1e-14,
    )
    result = KalmanFilter(model).filter(np.zeros((500, 2)))
    assert np.all(np.isfinite(result.filtered_covariances))
    assert np.min(np.linalg.eigvalsh(result.filtered_covariances)) >= 0
