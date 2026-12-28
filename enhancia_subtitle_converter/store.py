"""SQLite job store and per-job filesystem state."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path

from .config import Config
from .errors import ConflictError, NotFoundError
from .utils import remove_path, utc_now

STATES = (
    "queued",
    "running",
    "paused",
    "suspended",
    "completed",
    "failed",
    "cancelled",
)
TERMINAL_STATES = frozenset({"completed", "failed", "cancelled"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    parameters TEXT NOT NULL,
    state TEXT NOT NULL,
    percent INTEGER NOT NULL DEFAULT 0,
    eta_seconds INTEGER,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_state_seq ON jobs(state, seq);
"""


class JobStore:
    """Durable single-worker job queue backed by SQLite in WAL mode."""

    def __init__(self, config: Config):
        self.config = config
        self.state_dir = Path(config.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "worker.db"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path, check_same_thread=False, timeout=30.0
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    def checkpoint_dir(self, job_id: str) -> Path:
        return self.state_dir / "checkpoints" / job_id

    def checkpoint_file(self, job_id: str) -> Path:
        return self.checkpoint_dir(job_id) / "checkpoint.json"

    def work_dir(self, job_id: str) -> Path:
        return self.state_dir / "work" / job_id

    def cleanup_job_files(self, job_id: str) -> None:
        remove_path(self.checkpoint_dir(job_id))
        remove_path(self.work_dir(job_id))

    def cleanup_orphaned_files(self) -> list[str]:
        """Remove work/checkpoint dirs for terminal or deleted jobs."""
        with self._lock:
            active = {
                row["id"]
                for row in self._conn.execute(
                    "SELECT id FROM jobs WHERE state IN "
                    "('queued', 'running', 'paused', 'suspended')"
                )
            }
        removed: list[str] = []
        for root in (self.state_dir / "checkpoints", self.state_dir / "work"):
            if not root.is_dir():
                continue
            for child in sorted(root.iterdir()):
                if child.name not in active:
                    remove_path(child)
                    removed.append(str(child))
        return removed

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------
    @staticmethod
    def _record(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "parameters": json.loads(row["parameters"]),
            "state": row["state"],
            "progress": {
                "percent": int(row["percent"]),
                "eta_seconds": row["eta_seconds"],
            },
            "error": row["error"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
        }

    def get_job(self, job_id: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"job not found: {job_id}")
        return self._record(row)

    def list_jobs(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY seq ASC"
            ).fetchall()
        return [self._record(row) for row in rows]

    def first_in_states(self, states: tuple[str, ...]) -> dict | None:
        if not states:
            return None
        marks = ",".join("?" for _ in states)
        with self._lock:
            row = self._conn.execute(
                f"SELECT * FROM jobs WHERE state IN ({marks}) ORDER BY seq ASC LIMIT 1",
                states,
            ).fetchone()
        return self._record(row) if row is not None else None

    def has_state(self, state: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE state = ? LIMIT 1", (state,)
            ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------
    def create_job(self, parameters: dict) -> dict:
        job_id = "job_" + uuid.uuid4().hex
        payload = json.dumps(parameters, ensure_ascii=False, separators=(",", ":"))
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO jobs (id, parameters, state, percent, created_at) "
                "VALUES (?, ?, 'queued', 0, ?)",
                (job_id, payload, utc_now()),
            )
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            return self._record(row)

    def _transition(
        self,
        job_id: str,
        allowed_states: tuple[str, ...],
        new_state: str,
        **updates,
    ) -> dict:
        fields = {"state": new_state}
        fields.update(updates)
        assignments = ", ".join(f"{key} = ?" for key in fields)
        marks = ",".join("?" for _ in allowed_states)
        with self._lock, self._conn:
            cursor = self._conn.execute(
                f"UPDATE jobs SET {assignments} WHERE id = ? "
                f"AND state IN ({marks})",
                (*fields.values(), job_id, *allowed_states),
            )
            if cursor.rowcount != 1:
                row = self._conn.execute(
                    "SELECT state FROM jobs WHERE id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    raise NotFoundError(f"job not found: {job_id}")
                raise ConflictError(
                    f"job {job_id} is {row['state']}; cannot transition to {new_state}"
                )
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            return self._record(row)

    def claim_queued(self, job_id: str) -> dict:
        return self._transition(
            job_id,
            ("queued",),
            "running",
            started_at=utc_now(),
            eta_seconds=None,
        )

    def resume_paused(self, job_id: str) -> dict:
        return self._transition(job_id, ("paused",), "running", eta_seconds=None)

    def pause_running(self, job_id: str) -> dict:
        return self._transition(job_id, ("running",), "paused", eta_seconds=None)

    def suspend_running(self, job_id: str) -> dict:
        return self._transition(job_id, ("running",), "suspended", eta_seconds=None)

    def resume_suspended(self, job_id: str) -> dict:
        return self._transition(job_id, ("suspended",), "running", eta_seconds=None)

    def complete_running(self, job_id: str) -> dict:
        return self._transition(
            job_id,
            ("running",),
            "completed",
            percent=100,
            eta_seconds=None,
            error=None,
            finished_at=utc_now(),
        )

    def fail_running(self, job_id: str, error: str) -> dict:
        return self._transition(
            job_id,
            ("running",),
            "failed",
            eta_seconds=None,
            error=str(error),
            finished_at=utc_now(),
        )

    def cancel_job(self, job_id: str) -> dict:
        return self._transition(
            job_id,
            ("queued", "running", "paused", "suspended"),
            "cancelled",
            eta_seconds=None,
            error=None,
            finished_at=utc_now(),
        )

    def update_progress(self, job_id: str, percent: int, eta_seconds: int | None) -> None:
        pct = max(0, min(99, int(percent)))
        eta = None if eta_seconds is None else max(0, int(eta_seconds))
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE jobs SET percent = MAX(percent, ?), eta_seconds = ? "
                "WHERE id = ? AND state = 'running'",
                (pct, eta, job_id),
            )

    def delete_job(self, job_id: str) -> None:
        terminal = tuple(sorted(TERMINAL_STATES))
        marks = ",".join("?" for _ in terminal)
        with self._lock, self._conn:
            cursor = self._conn.execute(
                f"DELETE FROM jobs WHERE id = ? AND state IN ({marks})",
                (job_id, *terminal),
            )
            if cursor.rowcount == 0:
                row = self._conn.execute(
                    "SELECT state FROM jobs WHERE id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    raise NotFoundError(f"job not found: {job_id}")
                raise ConflictError(
                    f"job {job_id} is {row['state']}; only finished jobs can be deleted"
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
