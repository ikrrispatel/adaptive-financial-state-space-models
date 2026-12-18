"""Small reproducible experiment entry points used by the CLI and CI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .evaluation import gaussian_nll, mae, rmse
from .kalman import KalmanFilter, LinearGaussianSSM
from .synthetic import generate_linear_gaussian, generate_regime_shift


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    return value


def run_synthetic_experiment(seed: int = 7, n_observations: int = 300) -> dict[str, Any]:
    model = LinearGaussianSSM(
        transition=np.array([[0.92]]), observation=np.array([[1.0]]),
        process_covariance=np.array([[0.08]]), observation_covariance=np.array([[0.15]]),
        initial_mean=np.zeros(1), initial_covariance=np.eye(1),
    )
    data = generate_linear_gaussian(model, n_observations, seed=seed)
    result = KalmanFilter(model).filter(data.observations)
    predicted_mean = result.predicted_means[:, 0]
    predicted_variance = result.predicted_covariances[:, 0, 0] + model.observation_covariance[0, 0]
    actual = data.observations[:, 0]
    baseline = np.concatenate([[actual[0]], actual[:-1]])
    report = {
        "experiment_id": f"synthetic-kalman-{seed}-{n_observations}",
        "dataset_type": "synthetic",
        "seed": seed,
        "n_observations": n_observations,
        "model": "linear_gaussian_kalman",
        "state_rmse": rmse(data.latent_states[:, 0], result.filtered_means[:, 0]),
        "kalman_mae": mae(actual, predicted_mean),
        "kalman_nll": gaussian_nll(actual, predicted_mean, predicted_variance),
        "last_value_mae": mae(actual[1:], baseline[1:]),
        "filtered_log_likelihood": result.log_likelihood,
        "missing_observations": int(np.isnan(actual).sum()),
        "honesty_note": "Synthetic ground truth validates algorithms; it is not financial evidence.",
    }
    return _json_ready(report)


def run_regime_experiment(seed: int = 7, n_observations: int = 400, shift_at: int = 200) -> dict[str, Any]:
    data = generate_regime_shift(n_observations, shift_at, seed)
    from .regimes import GaussianRegimeFilter

    filter_ = GaussianRegimeFilter(
        means=np.array([-1.0, 1.0]), variances=np.array([0.04, 0.25]),
        transition=np.array([[0.98, 0.02], [0.02, 0.98]]),
    )
    probabilities, _ = filter_.filter(data.observations[:, 0])
    detections = np.flatnonzero(probabilities[shift_at:, 1] > 0.8)
    detection_delay = int(detections[0]) if detections.size else None
    return _json_ready({
        "experiment_id": f"synthetic-regime-{seed}-{n_observations}",
        "dataset_type": "synthetic",
        "seed": seed,
        "n_observations": n_observations,
        "shift_at": shift_at,
        "detection_delay": detection_delay,
        "false_alarm_count": int(np.sum(probabilities[:shift_at, 1] > 0.8)),
        "honesty_note": "Regime labels are known only because this is a controlled synthetic scenario.",
    })


def write_json(report: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
