"""Leakage-resistant time-series splits and probabilistic scoring."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class ChronologicalSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    embargo: int


@dataclass(frozen=True)
class WalkForwardWindow:
    train_start: int
    train_end: int
    forecast_start: int
    forecast_end: int


def chronological_split(
    n_observations: int,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    embargo: int = 0,
) -> ChronologicalSplit:
    if n_observations < 3 or not 0 < train_fraction < 1 or not 0 <= validation_fraction < 1:
        raise ValueError("invalid chronological split configuration")
    if train_fraction + validation_fraction >= 1 or embargo < 0:
        raise ValueError("fractions must leave a test set and embargo must be non-negative")
    train_end = int(n_observations * train_fraction)
    validation_end = int(n_observations * (train_fraction + validation_fraction))
    train = np.arange(0, train_end)
    validation = np.arange(train_end + embargo, validation_end)
    test = np.arange(validation_end + embargo, n_observations)
    if min(train.size, validation.size, test.size) == 0:
        raise ValueError("split configuration leaves an empty partition")
    return ChronologicalSplit(train, validation, test, embargo)


def walk_forward_windows(
    n_observations: int, train_window: int, horizon: int = 1, step: int = 1, embargo: int = 0
) -> tuple[WalkForwardWindow, ...]:
    if min(n_observations, train_window, horizon, step) <= 0 or embargo < 0:
        raise ValueError("window, horizon, step, and embargo must be valid")
    windows = []
    forecast_start = train_window + embargo
    while forecast_start + horizon <= n_observations:
        windows.append(
            WalkForwardWindow(
                forecast_start - embargo - train_window,
                forecast_start - embargo,
                forecast_start,
                forecast_start + horizon,
            )
        )
        forecast_start += step
    if not windows:
        raise ValueError("no walk-forward windows fit the data")
    return tuple(windows)


def assert_no_leakage(window: WalkForwardWindow, label_horizon: int = 1) -> None:
    if label_horizon <= 0 or window.train_end > window.forecast_start:
        raise AssertionError("training data overlaps forecast labels")
    if window.forecast_end - window.forecast_start < label_horizon:
        raise AssertionError("forecast window is shorter than the label horizon")


def _pair(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(actual, dtype=float).reshape(-1)
    forecast = np.asarray(predicted, dtype=float).reshape(-1)
    if y.shape != forecast.shape:
        raise ValueError("actual and predicted arrays must have equal shapes")
    keep = np.isfinite(y) & np.isfinite(forecast)
    if not keep.any():
        raise ValueError("no finite paired observations")
    return y[keep], forecast[keep]


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    y, forecast = _pair(actual, predicted)
    return float(np.mean(np.abs(y - forecast)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    y, forecast = _pair(actual, predicted)
    return float(np.sqrt(np.mean((y - forecast) ** 2)))


def mase(
    actual: np.ndarray, predicted: np.ndarray, training: np.ndarray, seasonality: int = 1
) -> float:
    y, forecast = _pair(actual, predicted)
    history = np.asarray(training, dtype=float).reshape(-1)
    if seasonality <= 0 or history.size <= seasonality:
        raise ValueError("training history is too short for seasonality")
    scale = float(np.mean(np.abs(history[seasonality:] - history[:-seasonality])))
    if scale <= 0:
        raise ValueError("MASE scale is zero")
    return float(np.mean(np.abs(y - forecast)) / scale)


def gaussian_nll(actual: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> float:
    y, forecast = _pair(actual, mean)
    variance = np.asarray(variance, dtype=float).reshape(-1)
    if (
        variance.shape != np.asarray(mean).reshape(-1).shape
        or np.any(~np.isfinite(variance))
        or np.any(variance <= 0)
    ):
        raise ValueError("variance must be positive and match the forecast shape")
    keep = (
        np.isfinite(np.asarray(actual).reshape(-1))
        & np.isfinite(np.asarray(mean).reshape(-1))
        & np.isfinite(variance)
    )
    y, forecast, variance = (
        np.asarray(actual).reshape(-1)[keep],
        np.asarray(mean).reshape(-1)[keep],
        variance[keep],
    )
    return float(0.5 * np.mean(np.log(2 * np.pi * variance) + (y - forecast) ** 2 / variance))


def pinball_loss(actual: np.ndarray, predicted_quantile: np.ndarray, quantile: float) -> float:
    if not 0 < quantile < 1:
        raise ValueError("quantile must be in (0, 1)")
    y, forecast = _pair(actual, predicted_quantile)
    error = y - forecast
    return float(np.mean(np.maximum(quantile * error, (quantile - 1) * error)))


def crps_gaussian(actual: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> float:
    y, forecast = _pair(actual, mean)
    variance = np.asarray(variance, dtype=float).reshape(-1)
    if (
        variance.shape != np.asarray(mean).reshape(-1).shape
        or np.any(~np.isfinite(variance))
        or np.any(variance <= 0)
    ):
        raise ValueError("variance must be positive and match the forecast shape")
    keep = (
        np.isfinite(np.asarray(actual).reshape(-1))
        & np.isfinite(np.asarray(mean).reshape(-1))
        & np.isfinite(variance)
    )
    y, forecast, variance = (
        np.asarray(actual).reshape(-1)[keep],
        np.asarray(mean).reshape(-1)[keep],
        variance[keep],
    )
    sigma = np.sqrt(variance)
    z = (y - forecast) / sigma
    phi = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return float(np.mean(sigma * (z * (2 * ndtr(z) - 1) + 2 * phi - 1 / np.sqrt(np.pi))))


def interval_coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y = np.asarray(actual, dtype=float).reshape(-1)
    low = np.asarray(lower, dtype=float).reshape(-1)
    upper = np.asarray(upper, dtype=float).reshape(-1)
    if y.shape != low.shape or upper.shape != low.shape:
        raise ValueError("interval bounds must match")
    keep = np.isfinite(y) & np.isfinite(low) & np.isfinite(upper)
    if not keep.any():
        raise ValueError("no finite interval observations")
    return float(np.mean((y[keep] >= low[keep]) & (y[keep] <= upper[keep])))


def interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    low = np.asarray(lower, dtype=float).reshape(-1)
    high = np.asarray(upper, dtype=float).reshape(-1)
    if low.shape != high.shape or np.any(high < low):
        raise ValueError("invalid interval bounds")
    return float(np.mean(high - low))


def block_bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    block_length: int = 10,
    samples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    data = np.asarray(values, dtype=float).reshape(-1)
    if data.size == 0 or block_length <= 0 or samples <= 0:
        raise ValueError("values, block_length, and samples must be positive")
    rng = np.random.default_rng(seed)
    blocks = [data[start : start + block_length] for start in range(0, data.size, block_length)]
    statistics = []
    for _ in range(samples):
        chosen = rng.integers(0, len(blocks), size=len(blocks))
        sample = np.concatenate([blocks[index] for index in chosen])[: data.size]
        statistics.append(statistic(sample))
    return tuple(float(value) for value in np.quantile(statistics, [0.025, 0.975]))
