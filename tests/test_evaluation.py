import numpy as np
import pytest

from asm.evaluation import (
    assert_no_leakage,
    block_bootstrap_ci,
    chronological_split,
    crps_gaussian,
    gaussian_nll,
    interval_coverage,
    interval_width,
    mae,
    pinball_loss,
    walk_forward_windows,
)


def test_chronological_split_and_embargo_are_ordered() -> None:
    split = chronological_split(100, 0.6, 0.2, embargo=2)
    assert split.train[-1] < split.validation[0] < split.test[0]
    windows = walk_forward_windows(40, train_window=10, horizon=3, step=2, embargo=1)
    assert all(window.train_end <= window.forecast_start for window in windows)
    for window in windows:
        assert_no_leakage(window, label_horizon=3)


def test_probabilistic_metrics_are_finite_and_calibration_is_measurable() -> None:
    actual = np.array([-1.0, 0.0, 1.0])
    mean = np.zeros(3)
    variance = np.ones(3)
    assert mae(actual, mean) == pytest.approx(2 / 3)
    assert gaussian_nll(actual, mean, variance) > 0
    assert crps_gaussian(actual, mean, variance) > 0
    assert pinball_loss(actual, mean, 0.5) == pytest.approx(1 / 3)
    assert interval_coverage(actual, np.full(3, -1.96), np.full(3, 1.96)) == 1.0
    assert interval_width(np.full(3, -1.96), np.full(3, 1.96)) == pytest.approx(3.92)


def test_block_bootstrap_is_reproducible() -> None:
    values = np.arange(100, dtype=float)
    first = block_bootstrap_ci(values, block_length=5, samples=200, seed=4)
    second = block_bootstrap_ci(values, block_length=5, samples=200, seed=4)
    assert first == second


def test_interval_coverage_masks_missing_values_consistently() -> None:
    actual = np.array([0.0, np.nan, 2.0])
    lower = np.array([-1.0, -1.0, np.nan])
    upper = np.array([1.0, 1.0, 3.0])
    assert interval_coverage(actual, lower, upper) == 1.0
