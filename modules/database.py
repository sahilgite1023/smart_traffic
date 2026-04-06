from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple


class TrafficDatabase:
    """SQLite helper for storing and reading traffic logs."""

    def __init__(self, db_path: str = "data/traffic_logs.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS traffic_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    total_vehicles INTEGER NOT NULL,
                    density TEXT NOT NULL,
                    signal_time INTEGER NOT NULL,
                    active_lane INTEGER NOT NULL,
                    emergency_override INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def log_event(
        self,
        total_vehicles: int,
        density: str,
        signal_time: int,
        active_lane: int,
        emergency_override: bool,
        timestamp: str | None = None,
    ) -> None:
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO traffic_logs
                (timestamp, total_vehicles, density, signal_time, active_lane, emergency_override)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, total_vehicles, density, signal_time, active_lane, int(emergency_override)),
            )
            conn.commit()

    def fetch_recent(self, limit: int = 200) -> List[Tuple]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT timestamp, total_vehicles, density, signal_time, active_lane, emergency_override
                FROM traffic_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            return cursor.fetchall()

    def bulk_log(self, rows: Iterable[Tuple[str, int, str, int, int, int]]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO traffic_logs
                (timestamp, total_vehicles, density, signal_time, active_lane, emergency_override)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
