import json
from pathlib import Path

import pytest

from asm.security import contained_path, load_json_object, validate_config


def test_bounded_json_and_allowlist_validation(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"seed": 4}))
    assert load_json_object(path)["seed"] == 4
    assert validate_config({"seed": 4}, {"seed"})["seed"] == 4
    with pytest.raises(ValueError, match="unknown"):
        validate_config({"command": "rm"}, {"seed"})


def test_contained_path_rejects_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        contained_path(tmp_path, tmp_path / ".." / "outside.json")
