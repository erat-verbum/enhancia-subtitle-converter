"""Single-worker job manager: FIFO queue, pause/resume/cancel, crash recovery."""
from __future__ import annotations

import threading

from .config import Config
from .control import JobControl
from .converter import RunOutcome, run_conversion
from .errors import ConflictError, NotFoundError
from .jobspec import resolve_submission
from .store import JobStore


class JobManager:
    """Owns the job store, one worker thread and the active job's control flags."""

    def __init__(self, config: Config, store: JobStore | None = None, converter=None):
        self.config = config
        self.store = store or JobStore(config)
        self.converter = converter or run_conversion
        self._cond = threading.Condition(threading.RLock())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_control: JobControl | None = None
        self._active_job_id: str | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        self.store.cleanup_orphaned_files()
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="subtitle-worker", daemon=True
            )
            self._thread.start()

    def shutdown(self, timeout: float = 30.0) -> None:
        with self._cond:
            self._stop_event.set()
            if self._active_control is not None:
                self._active_control.request_shutdown()
            self._cond.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def close(self) -> None:
        self.shutdown()
        self.store.close()

    # ------------------------------------------------------------------
    # API operations
    # ------------------------------------------------------------------
    def submit(self, payload: dict) -> dict:
        resolve_submission(payload, self.config, check_existing=True)
        record = self.store.create_job(payload)
        with self._cond:
            self._cond.notify_all()
        return record

    def list_jobs(self) -> list[dict]:
        return self.store.list_jobs()

    def get_job(self, job_id: str) -> dict:
        return self.store.get_job(job_id)

    def pause(self, job_id: str) -> dict:
        with self._cond:
            job = self.store.get_job(job_id)
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only running jobs can be paused"
                )
            control = self._active_control
            if control is None or self._active_job_id != job_id:
                raise ConflictError(f"job {job_id} is not running")
            control.request_pause()
            while job["state"] == "running":
                self._cond.wait(timeout=0.1)
                job = self.store.get_job(job_id)
            if job["state"] != "paused":
                raise ConflictError(
                    f"job {job_id} became {job['state']} before it could pause"
                )
            return job

    def resume(self, job_id: str) -> dict:
        with self._cond:
            record = self.store.resume_paused(job_id)
            self._cond.notify_all()
            return record

    def cancel(self, job_id: str) -> dict:
        with self._cond:
            job = self.store.get_job(job_id)
            if job["state"] == "queued":
                record = self.store.cancel_job(job_id)
                self.store.cleanup_job_files(job_id)
                self._cond.notify_all()
                return record
            if job["state"] == "paused":
                record = self.store.cancel_job(job_id)
                self.store.cleanup_job_files(job_id)
                self._cond.notify_all()
                return record
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only active jobs can be cancelled"
                )
            control = self._active_control
            if control is None or self._active_job_id != job_id:
                raise ConflictError(f"job {job_id} is not running")
            control.request_cancel()
            while job["state"] == "running":
                self._cond.wait(timeout=0.1)
                job = self.store.get_job(job_id)
            if job["state"] != "cancelled":
                raise ConflictError(
                    f"job {job_id} became {job['state']} before it could be cancelled"
                )
            return job

    def delete(self, job_id: str) -> None:
        self.store.delete_job(job_id)
        self.store.cleanup_job_files(job_id)

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop_event.is_set():
            job = self.store.first_in_states(("running",))
            if job is None:
                if self.store.has_state("paused"):
                    self._idle_wait()
                    continue
                queued = self.store.first_in_states(("queued",))
                if queued is None:
                    self._idle_wait()
                    continue
                if self._stop_event.is_set():
                    break
                try:
                    job = self.store.claim_queued(queued["id"])
                except (ConflictError, NotFoundError):
                    continue

            job_id = job["id"]
            control = JobControl()
            with self._cond:
                if self._stop_event.is_set():
                    break
                self._active_control = control
                self._active_job_id = job_id

            def on_progress(percent: int, eta_seconds: int | None, jid=job_id) -> None:
                self.store.update_progress(jid, percent, eta_seconds)

            outcome = None
            error: Exception | None = None
            try:
                outcome = self.converter(
                    job_id,
                    job["parameters"],
                    self.config,
                    control,
                    on_progress,
                )
            except Exception as exc:  # noqa: BLE001
                error = exc

            with self._cond:
                try:
                    if control.cancel_requested:
                        if self.store.get_job(job_id)["state"] == "running":
                            self.store.cancel_job(job_id)
                        self.store.cleanup_job_files(job_id)
                    elif control.shutdown_requested or self._stop_event.is_set():
                        # Leave state running: next start resumes from the checkpoint.
                        pass
                    elif error is not None:
                        if self.store.get_job(job_id)["state"] == "running":
                            self.store.fail_running(job_id, str(error))
                        self.store.cleanup_job_files(job_id)
                    elif control.pause_requested:
                        if self.store.get_job(job_id)["state"] == "running":
                            self.store.pause_running(job_id)
                    elif outcome == RunOutcome.COMPLETED or getattr(
                        outcome, "value", None
                    ) == "completed":
                        if self.store.get_job(job_id)["state"] == "running":
                            self.store.complete_running(job_id)
                        self.store.cleanup_job_files(job_id)
                    else:
                        if self.store.get_job(job_id)["state"] == "running":
                            self.store.fail_running(
                                job_id, "conversion stopped unexpectedly"
                            )
                        self.store.cleanup_job_files(job_id)
                finally:
                    self._active_control = None
                    self._active_job_id = None
                    self._cond.notify_all()

    def _idle_wait(self) -> None:
        with self._cond:
            if not self._stop_event.is_set():
                self._cond.wait(timeout=0.25)
