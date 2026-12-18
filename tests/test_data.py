from pathlib import Path

import numpy as np
import pytest

from asm.data import FinancialPanel, align_series, parse_fred_csv


def test_parse_and_align_preserves_missing_observations() -> None:
    first, count = parse_fred_csv("observation_date,DGS10\n2020-01-02,1.8\n2020-01-03,.\n", "DGS10")
    second, _ = parse_fred_csv(
        "observation_date,VIXCLS\n2020-01-02,14.2\n2020-01-04,15.0\n", "VIXCLS"
    )
    panel = align_series({"DGS10": first, "VIXCLS": second})
    assert count == 2
    assert panel.dates.tolist() == [
        np.datetime64("2020-01-02"),
        np.datetime64("2020-01-03"),
        np.datetime64("2020-01-04"),
    ]
    assert panel.missing.tolist() == [[False, False], [True, True], [True, False]]
    assert panel.complete_rows().n_observations == 1


def test_panel_rejects_unsorted_dates() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        FinancialPanel(
            np.array(["2020-01-02", "2020-01-01"], dtype="datetime64[D]"),
            np.ones((2, 1)),
            ("X",),
            np.zeros((2, 1), dtype=bool),
        )


def test_parse_rejects_wrong_schema() -> None:
    with pytest.raises(ValueError, match="observation_date"):
        parse_fred_csv("date,DGS10\n2020-01-01,1.0\n", "DGS10")


def test_raw_path_is_explicit(tmp_path: Path) -> None:
    assert not (tmp_path / "raw").exists()
