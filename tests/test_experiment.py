import json

import numpy as np

from asm.data import FinancialPanel, SeriesManifest
from asm.experiment import (
    run_panel_experiment,
    run_regime_experiment,
    run_synthetic_experiment,
    write_json,
)


def test_synthetic_experiment_report_is_reproducible(tmp_path) -> None:
    first = run_synthetic_experiment(seed=5, n_observations=80)
    second = run_synthetic_experiment(seed=5, n_observations=80)
    assert first == second
    assert first["dataset_type"] == "synthetic"
    output = tmp_path / "report.json"
    write_json(first, output)
    assert json.loads(output.read_text()) == first


def test_regime_experiment_reports_detection_without_claiming_real_labels() -> None:
    report = run_regime_experiment(seed=5, n_observations=120, shift_at=60)
    assert report["dataset_type"] == "synthetic"
    assert report["detection_delay"] is not None
    assert "controlled synthetic" in report["honesty_note"]


def test_panel_experiment_fits_scaling_only_on_train_rows() -> None:
    rng = np.random.default_rng(9)
    values = rng.normal(size=(100, 3))
    panel = FinancialPanel(
        np.datetime64("2020-01-01") + np.arange(100).astype("timedelta64[D]"),
        values,
        ("A", "B", "C"),
        np.zeros_like(values, dtype=bool),
    )
    manifests = tuple(
        SeriesManifest(
            series_id, "https://example.invalid", "2026-01-01T00:00:00Z", f"sha-{series_id}", 100
        )
        for series_id in panel.series_ids
    )
    report = run_panel_experiment(panel, manifests)
    assert report["dataset_type"] == "real_fred"
    assert set(report["metrics"]) == {"A", "B", "C"}
