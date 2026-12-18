import json
from pathlib import Path

from asm.cli import main


def test_cli_writes_and_registers_synthetic_run(tmp_path: Path) -> None:
    output = tmp_path / "run.json"
    database = tmp_path / "registry.sqlite"
    assert (
        main(
            [
                "experiment",
                "--synthetic",
                "--seed",
                "2",
                "--output",
                str(output),
                "--registry",
                str(database),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    assert report["dataset_type"] == "synthetic"
    assert main(["registry", str(database)]) == 0
