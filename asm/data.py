"""Provenance-first acquisition and validation for small FRED panels.

Raw downloads are intentionally kept outside Git. The parser accepts local text
in tests, while the acquisition helper records enough metadata to reproduce the
exact request and detect a changed upstream response.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

FRED_GRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
ALFRED_GRAPH_URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"


@dataclass(frozen=True)
class SeriesManifest:
    series_id: str
    url: str
    retrieved_at: str
    raw_sha256: str
    row_count: int
    vintage_date: str | None = None


@dataclass(frozen=True)
class FinancialPanel:
    """Aligned observations; missing values remain NaN until a model handles them."""

    dates: np.ndarray
    values: np.ndarray
    series_ids: tuple[str, ...]
    missing: np.ndarray

    def __post_init__(self) -> None:
        dates = np.asarray(self.dates, dtype="datetime64[D]")
        values = np.asarray(self.values, dtype=float)
        missing = np.asarray(self.missing, dtype=bool)
        if values.ndim != 2 or dates.ndim != 1 or missing.shape != values.shape:
            raise ValueError("panel dimensions are inconsistent")
        if values.shape[0] != dates.shape[0] or values.shape[1] != len(self.series_ids):
            raise ValueError("panel dates, values, and series IDs are inconsistent")
        if len(dates) == 0:
            raise ValueError("panel cannot be empty")
        if np.any(np.diff(dates.astype("int64")) <= 0):
            raise ValueError("dates must be strictly increasing and unique")
        if np.any(missing != ~np.isfinite(values)):
            raise ValueError("missing mask must exactly match non-finite values")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "missing", missing)

    @property
    def n_observations(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_series(self) -> int:
        return int(self.values.shape[1])

    def complete_rows(self) -> FinancialPanel:
        keep = ~self.missing.any(axis=1)
        return FinancialPanel(
            self.dates[keep], self.values[keep], self.series_ids, self.missing[keep]
        )


def _parse_value(value: str) -> float:
    value = value.strip()
    if value in {"", ".", "NA", "NaN", "nan"}:
        return math.nan
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"non-numeric observation {value!r}") from exc


def parse_fred_csv(text: str, series_id: str) -> tuple[dict[str, float], int]:
    """Parse one FRED graph CSV and return date-to-value data plus row count."""

    rows = csv.DictReader(io.StringIO(text))
    if not rows.fieldnames or rows.fieldnames[0] != "observation_date":
        raise ValueError("FRED CSV must start with observation_date")
    value_column = series_id if series_id in rows.fieldnames else rows.fieldnames[-1]
    result: dict[str, float] = {}
    for row in rows:
        date = (row.get("observation_date") or "").strip()
        if not date:
            raise ValueError("FRED row has an empty observation date")
        if date in result:
            raise ValueError(f"duplicate observation date: {date}")
        result[date] = _parse_value(row.get(value_column, ""))
    if not result:
        raise ValueError(f"FRED series {series_id} has no observations")
    return result, len(result)


def align_series(series: dict[str, dict[str, float]]) -> FinancialPanel:
    """Align series on the union of dates without silently filling missing data."""

    if not series:
        raise ValueError("at least one series is required")
    ids = tuple(series)
    date_strings = sorted({date for observations in series.values() for date in observations})
    dates = np.asarray(date_strings, dtype="datetime64[D]")
    values = np.full((len(dates), len(ids)), math.nan, dtype=float)
    for column, series_id in enumerate(ids):
        for row, date in enumerate(date_strings):
            if date in series[series_id]:
                values[row, column] = series[series_id][date]
    return FinancialPanel(dates, values, ids, ~np.isfinite(values))


def download_fred_panel(
    series_ids: tuple[str, ...],
    raw_dir: Path,
    manifest_path: Path | None = None,
    timeout: float = 30.0,
    vintage_date: str | None = None,
) -> tuple[FinancialPanel, tuple[SeriesManifest, ...]]:
    """Download selected FRED series and write raw responses only under ``raw_dir``."""

    if not series_ids or len(set(series_ids)) != len(series_ids):
        raise ValueError("series_ids must be non-empty and unique")
    raw_dir.mkdir(parents=True, exist_ok=True)
    if vintage_date is not None:
        try:
            datetime.strptime(vintage_date, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("vintage_date must use YYYY-MM-DD") from exc
    observations: dict[str, dict[str, float]] = {}
    manifests: list[SeriesManifest] = []
    for series_id in series_ids:
        if not series_id.isascii() or not series_id.isalnum() or len(series_id) > 32:
            raise ValueError(f"invalid FRED series ID: {series_id!r}")
        base_url = ALFRED_GRAPH_URL if vintage_date else FRED_GRAPH_URL
        query = {"id": series_id}
        if vintage_date:
            query["vintage_date"] = vintage_date
        url = f"{base_url}?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = response.read()
        text = payload.decode("utf-8")
        path = raw_dir / f"{series_id}.csv"
        path.write_bytes(payload)
        parsed, row_count = parse_fred_csv(text, series_id)
        observations[series_id] = parsed
        manifests.append(
            SeriesManifest(
                series_id=series_id,
                url=url,
                retrieved_at=datetime.now(UTC).isoformat(),
                raw_sha256=hashlib.sha256(payload).hexdigest(),
                row_count=row_count,
                vintage_date=vintage_date,
            )
        )
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps([asdict(item) for item in manifests], indent=2) + "\n")
    return align_series(observations), tuple(manifests)
