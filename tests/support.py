"""Shared helpers for worker/API tests."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from enhancia_subtitle_converter.config import Config
from enhancia_subtitle_converter.converter import RunOutcome
from enhancia_subtitle_converter.utils import read_json, write_json_atomic


def require_media_deps(testcase):
    """Import cv2/numpy, skipping only when those packages are not installed."""
    import importlib.util

    if importlib.util.find_spec("cv2") is None or importlib.util.find_spec("numpy") is None:
        testcase.skipTest("cv2/numpy media dependencies are not installed")
    import cv2
    import numpy

    return cv2, numpy


def make_config(root: Path, **overrides) -> Config:
    input_dir = root / "input"
    output_dir = root / "output"
    state_dir = root / "state"
    for path in (input_dir, output_dir, state_dir):
        path.mkdir(parents=True, exist_ok=True)
    values = {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "state_dir": state_dir,
        "default_workers": 4,
    }
    values.update(overrides)
    return Config(**values)


def make_mkv(config: Config, name: str = "movie.mkv", content: bytes = b"mkv") -> Path:
    path = Path(config.input_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


class FakeConverter:
    """Deterministic converter test double supporting pause/suspend/cancel/failure."""

    def __init__(
        self,
        *,
        complete_event: threading.Event | None = None,
        fail_with: str | None = None,
        write_output: bool = False,
        write_checkpoint: bool = True,
        complete_after: int = 1,
    ):
        self.complete_event = complete_event
        self.fail_with = fail_with
        self.write_output = write_output
        self.write_checkpoint = write_checkpoint
        self.complete_after = complete_after
        self.calls: list[dict] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def __call__(self, job_id, parameters, config, control, on_progress):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            call_number = len(self.calls) + 1
            self.calls.append(
                {
                    "job_id": job_id,
                    "parameters": parameters,
                    "call_number": call_number,
                }
            )
        try:
            work_dir = Path(config.state_dir) / "work" / job_id
            checkpoint = Path(config.state_dir) / "checkpoints" / job_id / "checkpoint.json"
            work_dir.mkdir(parents=True, exist_ok=True)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            existing = read_json(checkpoint) or {}
            with self._lock:
                self.calls[-1]["previous_calls"] = int(existing.get("calls", 0))
            if self.write_checkpoint:
                existing.update(
                    {
                        "version": 1,
                        "job_id": job_id,
                        "calls": int(existing.get("calls", 0)) + 1,
                    }
                )
                write_json_atomic(checkpoint, existing)
                (work_dir / "progress.txt").write_text(
                    str(existing["calls"]), encoding="utf-8"
                )
            on_progress(25, 40)

            if self.fail_with is not None:
                raise RuntimeError(self.fail_with)

            deadline = time.monotonic() + 5.0
            while True:
                if control.stop_requested:
                    return RunOutcome.STOPPED
                if call_number >= self.complete_after and (
                    self.complete_event is None or self.complete_event.is_set()
                ):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("fake converter was not released")
                time.sleep(0.005)

            on_progress(90, 2)
            if self.write_output:
                from enhancia_subtitle_converter.jobspec import resolve_submission

                resolved = resolve_submission(
                    parameters, config, check_existing=False
                )
                resolved.output_path.parent.mkdir(parents=True, exist_ok=True)
                resolved.output_path.write_bytes(b"output mkv")
            return RunOutcome.COMPLETED
        finally:
            with self._lock:
                self.active -= 1
