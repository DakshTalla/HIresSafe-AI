"""
db_manager.py

SQLite persistence layer for HireSafe AI. Stores every prediction made
through the dashboard so users can review history, audit past
decisions, and regenerate PDF reports later.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from src.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DatabaseManager:
    """Manages the SQLite database storing job-posting prediction history."""

    def __init__(self, db_path=Config.DATABASE_PATH):
        self.db_path = db_path
        Config.ensure_directories()
        self._initialize_schema()

    @contextmanager
    def _connect(self):
        """Yield a connection, always closing it afterward."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _initialize_schema(self) -> None:
        """Create the predictions table if it doesn't already exist."""
        with self._connect() as conn:
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {Config.PREDICTIONS_TABLE} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    job_title TEXT,
                    input_data TEXT NOT NULL,
                    fraud_probability REAL NOT NULL,
                    is_fraudulent INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    top_factors TEXT
                )
            """)

    def insert_prediction(
        self,
        job_title: str,
        input_data: dict,
        fraud_probability: float,
        is_fraudulent: bool,
        risk_level: str,
        top_factors: list = None,
    ) -> int:
        """
        Persist a single prediction result.

        Returns:
            int: the auto-generated row ID of the inserted prediction.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                INSERT INTO {Config.PREDICTIONS_TABLE}
                    (created_at, job_title, input_data, fraud_probability,
                     is_fraudulent, risk_level, top_factors)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    job_title,
                    json.dumps(input_data),
                    float(fraud_probability),
                    int(is_fraudulent),
                    risk_level,
                    json.dumps(top_factors or []),
                ),
            )
            return cursor.lastrowid

    def fetch_all(self, limit: int = 100) -> list:
        """Return the most recent `limit` predictions, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM {Config.PREDICTIONS_TABLE} ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def fetch_by_id(self, record_id: int) -> dict | None:
        """Return a single prediction record by its ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM {Config.PREDICTIONS_TABLE} WHERE id = ?",
                (record_id,),
            ).fetchone()
            return dict(row) if row else None

    def delete_all(self) -> None:
        """Clear all prediction history (used by the dashboard's reset action)."""
        with self._connect() as conn:
            conn.execute(f"DELETE FROM {Config.PREDICTIONS_TABLE}")
