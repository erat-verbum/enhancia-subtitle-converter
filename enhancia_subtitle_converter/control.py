"""Cooperative control flags for a running job."""
from __future__ import annotations

import threading


class JobControl:
    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()
        self.suspend_event = threading.Event()
        self.shutdown_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def request_pause(self) -> None:
        self.pause_event.set()

    def request_suspend(self) -> None:
        self.suspend_event.set()

    def request_shutdown(self) -> None:
        self.shutdown_event.set()

    @property
    def cancel_requested(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def pause_requested(self) -> bool:
        return self.pause_event.is_set()

    @property
    def suspend_requested(self) -> bool:
        return self.suspend_event.is_set()

    @property
    def shutdown_requested(self) -> bool:
        return self.shutdown_event.is_set()

    @property
    def stop_requested(self) -> bool:
        return (
            self.cancel_requested
            or self.pause_requested
            or self.suspend_requested
            or self.shutdown_requested
        )
