"""SQLite storage for device profiles and scored readings."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    age REAL,
    sex INTEGER
);
CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,          -- UTC ISO 8601, so text order is time order
    reading TEXT NOT NULL,            -- JSON
    result TEXT NOT NULL,             -- JSON
    risk_score REAL NOT NULL,
    prediction INTEGER NOT NULL,
    alert INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS readings_by_device ON readings (device_id, timestamp);
"""


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with closing(self._connect()) as db:
            return db.execute(sql, args).fetchall()

    def _write(self, sql: str, args: tuple) -> None:
        with closing(self._connect()) as db, db:
            db.execute(sql, args)

    def save_profile(self, device_id: str, age: float | None, sex: int | None) -> None:
        self._write(
            "INSERT INTO devices VALUES (?, ?, ?) ON CONFLICT(device_id) DO UPDATE SET "
            "age = COALESCE(excluded.age, age), sex = COALESCE(excluded.sex, sex)",
            (device_id, age, sex),
        )

    def profile(self, device_id: str) -> dict:
        rows = self._query("SELECT age, sex FROM devices WHERE device_id = ?", (device_id,))
        return dict(rows[0]) if rows else {"age": None, "sex": None}

    def save(self, device_id: str, timestamp: str, reading: dict, result: dict) -> None:
        self._write(
            "INSERT INTO readings (device_id, timestamp, reading, result, risk_score, prediction, alert) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (device_id, timestamp, json.dumps(reading), json.dumps(result),
             result["risk_score"], result["prediction"], int(result["alert"])),
        )

    def find(self, device_id: str, timestamp: str, reading: dict) -> dict | None:
        """The result already stored for exactly this reading, if any."""
        # shortcut: check-then-insert, so two copies arriving at the same instant are both kept.
        rows = self._query(
            "SELECT reading, result FROM readings WHERE device_id = ? AND timestamp = ?",
            (device_id, timestamp),
        )
        return next((json.loads(r["result"]) for r in rows if json.loads(r["reading"]) == reading), None)

    def earlier(self, device_id: str, since: str, until: str) -> list[dict]:
        """Readings after `since` and up to `until`, oldest first."""
        rows = self._query(
            "SELECT reading FROM readings WHERE device_id = ? AND timestamp > ? AND timestamp <= ? "
            "ORDER BY timestamp, id",
            (device_id, since, until),
        )
        return [json.loads(r["reading"]) for r in rows]

    def history(self, device_id: str, limit: int) -> list[dict]:
        """Newest first."""
        rows = self._query(
            "SELECT timestamp, reading, result FROM readings WHERE device_id = ? "
            "ORDER BY timestamp DESC, id DESC LIMIT ?",
            (device_id, limit),
        )
        return [
            {"timestamp": r["timestamp"], "reading": json.loads(r["reading"]),
             "result": json.loads(r["result"])}
            for r in rows
        ]

    def devices(self) -> list[dict]:
        return [dict(r) for r in self._query(
            "SELECT device_id, COUNT(*) AS readings, MAX(timestamp) AS last_seen "
            "FROM readings GROUP BY device_id ORDER BY last_seen DESC"
        )]

    def stats(self, device_id: str) -> dict:
        return dict(self._query(
            "SELECT COUNT(*) AS readings, COALESCE(SUM(prediction), 0) AS flagged, "
            "COALESCE(SUM(alert), 0) AS alerts, AVG(risk_score) AS average_risk "
            "FROM readings WHERE device_id = ?",
            (device_id,),
        )[0])
