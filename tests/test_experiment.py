import json

from asm.experiment import run_regime_experiment, run_synthetic_experiment, write_json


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
