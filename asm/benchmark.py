"""Reproducible local latency and throughput measurements."""

from __future__ import annotations

import platform
import sys
import time
from typing import Any

import numpy as np

from .adaptation import AdaptiveKalmanFilter
from .kalman import KalmanFilter, LinearGaussianSSM


def _percentiles(seconds: list[float]) -> dict[str, float]:
    values = np.asarray(seconds, dtype=float) * 1000.0
    return {
        name: float(np.percentile(values, percentile))
        for name, percentile in [("p50_ms", 50), ("p95_ms", 95), ("p99_ms", 99)]
    }


def benchmark(
    n_observations: int = 1000, state_dim: int = 4, repeats: int = 15, seed: int = 0
) -> dict[str, Any]:
    if min(n_observations, state_dim, repeats) <= 0:
        raise ValueError("benchmark dimensions must be positive")
    rng = np.random.default_rng(seed)
    transition = np.eye(state_dim) * 0.95
    observation = np.eye(state_dim)
    model = LinearGaussianSSM(
        transition=transition,
        observation=observation,
        process_covariance=np.eye(state_dim) * 0.01,
        observation_covariance=np.eye(state_dim) * 0.1,
        initial_mean=np.zeros(state_dim),
        initial_covariance=np.eye(state_dim),
    )
    observations = rng.normal(size=(n_observations, state_dim))
    filter_times = []
    online_times = []
    for _ in range(repeats):
        filter_ = KalmanFilter(model)
        start = time.perf_counter()
        filter_.filter(observations)
        filter_times.append(time.perf_counter() - start)
        adaptive = AdaptiveKalmanFilter(model)
        start = time.perf_counter()
        for observation_row in observations:
            adaptive.observe(observation_row)
        online_times.append(time.perf_counter() - start)
    result: dict[str, Any] = {
        "workload": {
            "n_observations": n_observations,
            "state_dim": state_dim,
            "repeats": repeats,
            "seed": seed,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "kalman_filter": {
            **_percentiles(filter_times),
            "throughput_rows_per_second": float(n_observations / np.median(filter_times)),
        },
        "adaptive_online": {
            **_percentiles(online_times),
            "throughput_rows_per_second": float(n_observations / np.median(online_times)),
        },
    }
    try:
        from .neural import NeuralStateSpace, count_parameters, require_torch, select_device

        backend = require_torch()
        neural = NeuralStateSpace(
            input_dim=state_dim, state_dim=max(4, state_dim), hidden_dim=16
        ).to(select_device())
        tensor = backend.as_tensor(
            observations[None], dtype=backend.float32, device=next(neural.parameters()).device
        )
        with backend.no_grad():
            start = time.perf_counter()
            neural(tensor)
            if tensor.device.type == "mps":
                backend.mps.synchronize()
            elapsed = time.perf_counter() - start
        result["neural"] = {
            "parameters": count_parameters(neural),
            "device": str(tensor.device),
            "inference_ms": elapsed * 1000,
        }
    except (RuntimeError, ImportError):
        result["neural"] = {"available": False, "reason": "optional PyTorch path unavailable"}
    return result
