"""Small, transparent forecasting baselines used for every comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Forecast:
    mean: np.ndarray
    variance: np.ndarray
    model_name: str


def _finite_history(history: np.ndarray) -> np.ndarray:
    values = np.asarray(history, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("history must contain at least one finite observation")
    return values


def last_value(history: np.ndarray, horizon: int = 1) -> Forecast:
    values = _finite_history(history)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    variance = float(np.var(np.diff(values))) if values.size > 1 else 1.0
    return Forecast(
        np.repeat(values[-1], horizon), np.repeat(max(variance, 1e-12), horizon), "last_value"
    )


def historical_mean(history: np.ndarray, horizon: int = 1) -> Forecast:
    values = _finite_history(history)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    return Forecast(
        np.repeat(np.mean(values), horizon),
        np.repeat(max(float(np.var(values)), 1e-12), horizon),
        "historical_mean",
    )


def moving_average(history: np.ndarray, window: int = 20, horizon: int = 1) -> Forecast:
    values = _finite_history(history)
    if window <= 0 or horizon <= 0:
        raise ValueError("window and horizon must be positive")
    value = float(np.mean(values[-window:]))
    variance = max(float(np.var(np.diff(values[-min(window, values.size) :]))), 1e-12)
    return Forecast(np.repeat(value, horizon), np.repeat(variance, horizon), "moving_average")


def exponential_smoothing(history: np.ndarray, alpha: float = 0.2, horizon: int = 1) -> Forecast:
    values = _finite_history(history)
    if not 0 < alpha <= 1 or horizon <= 0:
        raise ValueError("alpha must be in (0, 1] and horizon must be positive")
    level = values[0]
    errors: list[float] = []
    for value in values[1:]:
        errors.append(float(value - level))
        level = alpha * value + (1 - alpha) * level
    variance = max(float(np.var(errors)) if errors else 1.0, 1e-12)
    return Forecast(
        np.repeat(level, horizon), np.repeat(variance, horizon), "exponential_smoothing"
    )


def ar1(history: np.ndarray, horizon: int = 1, ridge: float = 1e-8) -> Forecast:
    values = _finite_history(history)
    if values.size < 3 or horizon <= 0 or ridge < 0:
        raise ValueError("AR(1) requires at least three observations and positive horizon")
    x = values[:-1]
    y = values[1:]
    design = np.column_stack([np.ones_like(x), x])
    coefficients = np.linalg.solve(design.T @ design + ridge * np.eye(2), design.T @ y)
    predictions = []
    current = float(values[-1])
    for _ in range(horizon):
        current = float(coefficients[0] + coefficients[1] * current)
        predictions.append(current)
    residuals = y - design @ coefficients
    variance = max(float(np.var(residuals, ddof=1)), 1e-12)
    return Forecast(np.asarray(predictions), np.repeat(variance, horizon), "ar1")
