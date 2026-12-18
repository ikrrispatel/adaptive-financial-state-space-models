"""Small reproducible experiment entry points used by the CLI and CI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .data import FinancialPanel, SeriesManifest, download_fred_panel
from .evaluation import block_bootstrap_ci, gaussian_nll, mae, rmse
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
        transition=np.array([[0.92]]),
        observation=np.array([[1.0]]),
        process_covariance=np.array([[0.08]]),
        observation_covariance=np.array([[0.15]]),
        initial_mean=np.zeros(1),
        initial_covariance=np.eye(1),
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


def run_regime_experiment(
    seed: int = 7, n_observations: int = 400, shift_at: int = 200
) -> dict[str, Any]:
    data = generate_regime_shift(n_observations, shift_at, seed)
    from .regimes import GaussianRegimeFilter

    filter_ = GaussianRegimeFilter(
        means=np.array([-1.0, 1.0]),
        variances=np.array([0.04, 0.25]),
        transition=np.array([[0.98, 0.02], [0.02, 0.98]]),
    )
    probabilities, _ = filter_.filter(data.observations[:, 0])
    detections = np.flatnonzero(probabilities[shift_at:, 1] > 0.8)
    detection_delay = int(detections[0]) if detections.size else None
    return _json_ready(
        {
            "experiment_id": f"synthetic-regime-{seed}-{n_observations}",
            "dataset_type": "synthetic",
            "seed": seed,
            "n_observations": n_observations,
            "shift_at": shift_at,
            "detection_delay": detection_delay,
            "false_alarm_count": int(np.sum(probabilities[:shift_at, 1] > 0.8)),
            "honesty_note": "Regime labels are known only because this is a controlled synthetic scenario.",
        }
    )


def run_panel_experiment(
    panel: FinancialPanel, manifests: tuple[SeriesManifest, ...]
) -> dict[str, Any]:
    """Run a leakage-safe one-step forecast on a validated complete panel."""

    complete = panel.complete_rows()
    if complete.n_observations < 60:
        raise ValueError("real-data panel needs at least 60 complete observations")
    train_end = int(complete.n_observations * 0.6)
    train_values = complete.values[:train_end]
    center = train_values.mean(axis=0)
    scale = np.maximum(train_values.std(axis=0), 1e-8)
    scaled = (complete.values - center) / scale
    dimension = complete.n_series
    model = LinearGaussianSSM(
        transition=np.eye(dimension) * 0.98,
        observation=np.eye(dimension),
        process_covariance=np.eye(dimension) * 0.05,
        observation_covariance=np.eye(dimension) * 0.15,
        initial_mean=np.zeros(dimension),
        initial_covariance=np.eye(dimension),
    )
    result = KalmanFilter(model).filter(scaled)
    forecasts = result.predicted_means
    baseline = np.vstack([scaled[0], scaled[:-1]])
    metrics = {}
    heldout = slice(train_end, None)
    for column, series_id in enumerate(complete.series_ids):
        actual = scaled[heldout, column]
        kalman_forecast = forecasts[heldout, column]
        baseline_forecast = baseline[train_end:, column]
        error_difference = np.abs(actual - baseline_forecast) - np.abs(actual - kalman_forecast)
        metrics[series_id] = {
            "kalman_mae": mae(actual, kalman_forecast),
            "last_value_mae": mae(actual, baseline_forecast),
            "baseline_minus_kalman_mae": float(np.mean(error_difference)),
            "baseline_minus_kalman_block_bootstrap_95_ci": block_bootstrap_ci(
                error_difference, block_length=20, samples=500, seed=column
            ),
            "kalman_nll": gaussian_nll(
                actual,
                kalman_forecast,
                result.predicted_covariances[heldout, column, column]
                + model.observation_covariance[column, column],
            ),
        }
    return _json_ready(
        {
            "experiment_id": "fred-panel-kalman",
            "dataset_type": "real_fred",
            "data_source": "Federal Reserve Bank of St. Louis FRED",
            "series_ids": list(complete.series_ids),
            "n_observations": complete.n_observations,
            "heldout_n_observations": complete.n_observations - train_end,
            "raw_panel_rows_before_complete_filter": panel.n_observations,
            "missing_values_before_complete_filter": int(panel.missing.sum()),
            "date_start": str(complete.dates[0]),
            "date_end": str(complete.dates[-1]),
            "train_end_index": train_end,
            "normalization": "per-series mean/std fitted only on first 60% chronological rows",
            "metrics": metrics,
            "manifest": [manifest.__dict__ for manifest in manifests],
            "honesty_note": "FRED is a macro/market panel, not a survivorship-free equity universe; no economic utility or investment claim is made.",
        }
    )


def run_fred_experiment(
    raw_dir: Path, manifest_path: Path, vintage_date: str = "2025-12-31"
) -> dict[str, Any]:
    panel, manifests = download_fred_panel(
        ("DGS10", "VIXCLS", "DTB3"), raw_dir, manifest_path, vintage_date=vintage_date
    )
    return run_panel_experiment(panel, manifests)


def write_json(report: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
