"""Small SQLite registry for reproducible experiment configurations and results."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def fingerprint(config: dict[str, Any], dataset_fingerprint: str) -> str:
    if not dataset_fingerprint or not isinstance(config, dict):
        raise ValueError("config and dataset fingerprint are required")
    payload = json.dumps(
        {"config": config, "dataset": dataset_fingerprint}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class ExperimentRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                fingerprint TEXT NOT NULL,
                created_at TEXT NOT NULL,
                config_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('completed', 'failed'))
            )"""
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def record(
        self,
        experiment_id: str,
        config: dict[str, Any],
        result: dict[str, Any],
        dataset_fingerprint: str,
        status: str = "completed",
    ) -> str:
        if not experiment_id or status not in {"completed", "failed"}:
            raise ValueError("experiment_id and status are invalid")
        if self.get(experiment_id) is not None:
            raise ValueError(f"experiment_id already exists: {experiment_id}")
        run_fingerprint = fingerprint(config, dataset_fingerprint)
        self.connection.execute(
            "INSERT INTO experiments VALUES (?, ?, ?, ?, ?, ?)",
            (
                experiment_id,
                run_fingerprint,
                datetime.now(UTC).isoformat(),
                json.dumps(config, sort_keys=True),
                json.dumps(result, sort_keys=True),
                status,
            ),
        )
        self.connection.commit()
        return run_fingerprint

    def get(self, experiment_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT experiment_id, fingerprint, created_at, config_json, result_json, status FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "experiment_id": row[0],
            "fingerprint": row[1],
            "created_at": row[2],
            "config": json.loads(row[3]),
            "result": json.loads(row[4]),
            "status": row[5],
        }

    def list(self) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT experiment_id, fingerprint, created_at, status FROM experiments ORDER BY created_at"
        ).fetchall()
        return [
            {"experiment_id": row[0], "fingerprint": row[1], "created_at": row[2], "status": row[3]}
            for row in rows
        ]
