"""Causal online adaptation and distribution-shift monitors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kalman import KalmanFilter, LinearGaussianSSM


@dataclass(frozen=True)
class ShiftEvent:
    index: int
    statistic: float
    detected: bool


class PageHinkley:
    """One-sided Page-Hinkley monitor for a scalar causal stream."""

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 5.0,
        forgetting: float = 0.99,
        warmup: int = 5,
    ) -> None:
        if delta < 0 or threshold <= 0 or not 0 < forgetting <= 1 or warmup < 0:
            raise ValueError("invalid Page-Hinkley parameters")
        self.delta = delta
        self.threshold = threshold
        self.forgetting = forgetting
        self.warmup = warmup
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.cumulative = 0.0
        self.minimum = 0.0

    def update(self, value: float) -> ShiftEvent:
        if not np.isfinite(value):
            return ShiftEvent(self.count, self.cumulative - self.minimum, False)
        self.count += 1
        if self.count == 1:
            self.mean = value
            return ShiftEvent(0, 0.0, False)
        self.mean = self.forgetting * self.mean + (1 - self.forgetting) * value
        if self.count <= self.warmup:
            return ShiftEvent(self.count - 1, 0.0, False)
        self.cumulative += value - self.mean - self.delta
        self.minimum = min(self.minimum, self.cumulative)
        statistic = self.cumulative - self.minimum
        detected = statistic > self.threshold
        if detected:
            self.cumulative = 0.0
            self.minimum = 0.0
        return ShiftEvent(self.count - 1, float(statistic), detected)


@dataclass(frozen=True)
class AdaptiveObservation:
    mean: np.ndarray
    covariance: np.ndarray
    innovation: np.ndarray
    shift_events: tuple[ShiftEvent, ...]
    process_scale: float
    observation_scale: float


class AdaptiveKalmanFilter:
    """Kalman filter whose Q/R scales adapt after each observable observation."""

    def __init__(
        self,
        model: LinearGaussianSSM,
        forgetting: float = 0.98,
        adaptation_rate: float = 0.05,
        min_scale: float = 0.25,
        max_scale: float = 20.0,
    ) -> None:
        if not 0 < forgetting <= 1 or not 0 < adaptation_rate <= 1:
            raise ValueError("forgetting and adaptation_rate must be in (0, 1]")
        if not 0 < min_scale <= 1 or max_scale < 1 or min_scale > max_scale:
            raise ValueError("invalid scale bounds")
        self.base_model = model
        self.filter = KalmanFilter(model)
        self.forgetting = forgetting
        self.adaptation_rate = adaptation_rate
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.process_scale = 1.0
        self.observation_scale = 1.0
        self.step_index = 0
        self.shift_monitors = [
            PageHinkley(delta=0.01, threshold=8.0) for _ in range(model.observation_dim)
        ]

    def _scaled_model(self) -> LinearGaussianSSM:
        return LinearGaussianSSM(
            transition=self.base_model.transition,
            observation=self.base_model.observation,
            process_covariance=self.base_model.process_covariance * self.process_scale,
            observation_covariance=self.base_model.observation_covariance * self.observation_scale,
            initial_mean=self.base_model.initial_mean,
            initial_covariance=self.base_model.initial_covariance,
        )

    def reset(self) -> None:
        self.filter = KalmanFilter(self.base_model)
        self.process_scale = 1.0
        self.observation_scale = 1.0
        self.step_index = 0
        for monitor in self.shift_monitors:
            monitor.reset()

    def observe(self, observation: np.ndarray) -> AdaptiveObservation:
        """Consume y_t, then adapt Q/R for the next call only."""

        self.filter.model = self._scaled_model()
        mean, covariance, _log_likelihood, innovation, innovation_covariance = self.filter.step(
            observation
        )
        events: list[ShiftEvent] = []
        normalized_errors: list[float] = []
        for column, value in enumerate(innovation):
            if not np.isfinite(value):
                continue
            variance = innovation_covariance[column, column]
            normalized = float(value * value / max(variance, 1e-12))
            normalized_errors.append(normalized)
            event = self.shift_monitors[column].update(normalized)
            if event.detected:
                events.append(event)
        if normalized_errors:
            surprise = float(np.mean(normalized_errors))
            target = np.clip(surprise, self.min_scale, self.max_scale)
            self.observation_scale = self.forgetting * self.observation_scale + (
                1 - self.forgetting
            ) * (self.observation_scale + self.adaptation_rate * (target - self.observation_scale))
            self.process_scale = np.clip(
                self.forgetting * self.process_scale
                + (1 - self.forgetting) * (1 + 0.25 * (target - 1)),
                self.min_scale,
                self.max_scale,
            )
        self.step_index += 1
        return AdaptiveObservation(
            mean,
            covariance,
            innovation,
            tuple(events),
            float(self.process_scale),
            float(self.observation_scale),
        )
