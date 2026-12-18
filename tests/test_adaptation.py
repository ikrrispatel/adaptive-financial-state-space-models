import numpy as np

from asm.adaptation import AdaptiveKalmanFilter, PageHinkley
from asm.kalman import LinearGaussianSSM


def test_page_hinkley_detects_shift_after_it_occurs() -> None:
    monitor = PageHinkley(delta=0.0, threshold=3.0, forgetting=1.0)
    events = [monitor.update(value) for value in np.concatenate([np.zeros(30), np.ones(30) * 2])]
    detections = [event.index for event in events if event.detected]
    assert detections
    assert detections[0] >= 30


def test_page_hinkley_has_no_stationary_startup_alarm() -> None:
    monitor = PageHinkley(delta=0.0, threshold=3.0, forgetting=0.99)
    events = [monitor.update(value) for value in np.zeros(100)]
    assert not any(event.detected for event in events)


def test_adaptive_filter_changes_noise_scale_only_after_observations() -> None:
    model = LinearGaussianSSM(
        transition=np.array([[1.0]]),
        observation=np.array([[1.0]]),
        process_covariance=np.array([[0.01]]),
        observation_covariance=np.array([[0.05]]),
        initial_mean=np.zeros(1),
        initial_covariance=np.eye(1),
    )
    estimator = AdaptiveKalmanFilter(model, forgetting=0.9, adaptation_rate=0.5)
    initial_scale = estimator.observation_scale
    forecast = estimator.filter.forecast()[0]
    assert np.allclose(forecast, [0.0])
    result = estimator.observe(np.array([5.0]))
    assert result.observation_scale != initial_scale
    assert np.all(np.isfinite(result.mean))


def test_adaptive_filter_handles_missing_observation() -> None:
    model = LinearGaussianSSM(
        transition=np.eye(1),
        observation=np.eye(1),
        process_covariance=np.eye(1),
        observation_covariance=np.eye(1),
        initial_mean=np.zeros(1),
        initial_covariance=np.eye(1),
    )
    result = AdaptiveKalmanFilter(model).observe(np.array([np.nan]))
    assert not result.shift_events
    assert np.isnan(result.innovation[0])
