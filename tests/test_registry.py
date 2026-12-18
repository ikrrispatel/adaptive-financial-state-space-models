from pathlib import Path

import pytest

from asm.registry import ExperimentRegistry, fingerprint


def test_registry_round_trip_and_fingerprint_is_stable(tmp_path: Path) -> None:
    config = {"seed": 3, "model": "kalman"}
    first = fingerprint(config, "dataset-sha")
    assert first == fingerprint({"model": "kalman", "seed": 3}, "dataset-sha")
    registry = ExperimentRegistry(tmp_path / "runs.sqlite")
    registry.record("run-1", config, {"mae": 0.2}, "dataset-sha")
    assert registry.get("run-1")["result"]["mae"] == 0.2
    assert registry.list()[0]["experiment_id"] == "run-1"
    with pytest.raises(ValueError, match="already exists"):
        registry.record("run-1", config, {"mae": 0.3}, "dataset-sha")
    registry.close()
