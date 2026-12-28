"""Single-worker job manager: FIFO queue, pause/suspend/resume/cancel, crash recovery."""
from __future__ import annotations

import logging
import threading

from .config import Config
from .control import JobControl
from .converter import RunOutcome, run_conversion
from .errors import ConflictError, NotFoundError
from .jobspec import resolve_submission
from .store import JobStore

log = logging.getLogger(__name__)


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
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self.store.cleanup_orphaned_files()
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="subtitle-worker", daemon=True
            )
            self._thread.start()

    def shutdown(self, timeout: float = 30.0) -> bool:
        with self._cond:
            self._stop_event.set()
            if self._active_control is not None:
                self._active_control.request_shutdown()
            self._cond.notify_all()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
            return not thread.is_alive()
        return True

    def close(self, timeout: float = 30.0) -> None:
        if not self.shutdown(timeout=timeout):
            log.warning(
                "worker thread is still running; keeping the job store open"
            )
            return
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

    def _control_for_running_locked(self, job_id: str) -> JobControl:
        """Wait briefly for the worker loop to attach a control object to a running job."""
        while self._active_control is None or self._active_job_id != job_id:
            job = self.store.get_job(job_id)
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only running jobs can be controlled"
                )
            if (
                self._stop_event.is_set()
                or self._thread is None
                or not self._thread.is_alive()
            ):
                raise ConflictError(f"worker is not controlling job {job_id}")
            self._cond.wait(timeout=0.05)
        return self._active_control

    def pause(self, job_id: str) -> dict:
        with self._cond:
            job = self.store.get_job(job_id)
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only running jobs can be paused"
                )
            control = self._control_for_running_locked(job_id)
            control.request_pause()
            while job["state"] == "running":
                if self._stop_event.is_set() and (
                    self._active_control is None or self._active_job_id != job_id
                ):
                    raise ConflictError(
                        f"worker shut down before job {job_id} could pause"
                    )
                self._cond.wait(timeout=0.1)
                job = self.store.get_job(job_id)
            if job["state"] != "paused":
                raise ConflictError(
                    f"job {job_id} became {job['state']} before it could pause"
                )
            return job

    def suspend(self, job_id: str) -> dict:
        with self._cond:
            job = self.store.get_job(job_id)
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only running jobs can be suspended"
                )
            control = self._control_for_running_locked(job_id)
            control.request_suspend()
            while job["state"] == "running":
                if self._stop_event.is_set() and (
                    self._active_control is None or self._active_job_id != job_id
                ):
                    raise ConflictError(
                        f"worker shut down before job {job_id} could suspend"
                    )
                self._cond.wait(timeout=0.1)
                job = self.store.get_job(job_id)
            if job["state"] != "suspended":
                raise ConflictError(
                    f"job {job_id} became {job['state']} before it could suspend"
                )
            return job

    def resume(self, job_id: str) -> dict:
        with self._cond:
            if self._stop_event.is_set():
                raise ConflictError("worker is shutting down")
            job = self.store.get_job(job_id)
            if job["state"] == "paused":
                record = self.store.resume_paused(job_id)
            elif job["state"] == "suspended":
                if self.store.has_state("running") or self.store.has_state("paused"):
                    raise ConflictError(f"job {job_id} cannot resume: worker slot is busy")
                record = self.store.resume_suspended(job_id)
            else:
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only paused or suspended jobs "
                    "can be resumed"
                )
            self._cond.notify_all()
            return record

    def cancel(self, job_id: str) -> dict:
        with self._cond:
            job = self.store.get_job(job_id)
            if job["state"] in ("queued", "paused", "suspended"):
                self._cleanup_job_files(job_id)
                record = self.store.cancel_job(job_id)
                self._cond.notify_all()
                return record
            if job["state"] != "running":
                raise ConflictError(
                    f"job {job_id} is {job['state']}; only active jobs can be cancelled"
                )
            if self._active_control is None or self._active_job_id != job_id:
                if self._stop_event.is_set() or not (
                    self._thread is not None and self._thread.is_alive()
                ):
                    self._cleanup_job_files(job_id)
                    record = self.store.cancel_job(job_id)
                    self._cond.notify_all()
                    return record
            control = self._control_for_running_locked(job_id)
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
        with self._cond:
            self.store.delete_job(job_id)
            self._cleanup_job_files(job_id)

    def _cleanup_job_files(self, job_id: str) -> None:
        try:
            self.store.cleanup_job_files(job_id)
        except Exception:  # noqa: BLE001
            log.exception("failed to clean state files for job %s", job_id)

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop_event.is_set():
            job = None
            control = None
            with self._cond:
                if self._stop_event.is_set():
                    break
                try:
                    running = self.store.first_in_states(("running",))
                    if running is not None:
                        job = running
                        control = JobControl()
                    elif not self.store.has_state("paused"):
                        queued = self.store.first_in_states(("queued",))
                        if queued is not None:
                            try:
                                job = self.store.claim_queued(queued["id"])
                            except (ConflictError, NotFoundError):
                                continue
                            control = JobControl()
                except Exception:  # noqa: BLE001
                    log.exception("failed to select next job")
                    job = None
                    control = None
                if job is not None and control is not None:
                    self._active_control = control
                    self._active_job_id = job["id"]
                    self._cond.notify_all()

            if job is None or control is None:
                self._idle_wait()
                continue

            job_id = job["id"]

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
                    state = self.store.get_job(job_id)["state"]
                    if outcome == RunOutcome.COMPLETED:
                        if state == "running":
                            self.store.complete_running(job_id)
                        self._cleanup_job_files(job_id)
                    elif control.cancel_requested:
                        self._cleanup_job_files(job_id)
                        if state == "running":
                            self.store.cancel_job(job_id)
                    elif control.shutdown_requested or self._stop_event.is_set():
                        # Leave state running: next start resumes from the checkpoint.
                        pass
                    elif error is not None:
                        if state == "running":
                            self.store.fail_running(job_id, str(error))
                        self._cleanup_job_files(job_id)
                    elif control.pause_requested:
                        if state == "running":
                            self.store.pause_running(job_id)
                    elif control.suspend_requested:
                        if state == "running":
                            self.store.suspend_running(job_id)
                    else:
                        if state == "running":
                            self.store.fail_running(
                                job_id, "conversion stopped unexpectedly"
                            )
                        self._cleanup_job_files(job_id)
                except Exception:  # noqa: BLE001
                    log.exception("failed to finalize job %s", job_id)
                    try:
                        if self.store.get_job(job_id)["state"] == "running":
                            self.store.fail_running(
                                job_id, "worker failed to finalize job"
                            )
                    except Exception:  # noqa: BLE001
                        log.exception("failed to mark job %s failed", job_id)
                finally:
                    self._active_control = None
                    self._active_job_id = None
                    self._cond.notify_all()

    def _idle_wait(self) -> None:
        with self._cond:
            if not self._stop_event.is_set():
                self._cond.wait(timeout=0.25)
