"""Job manager lifecycle, pause/resume/cancel and restart recovery tests."""
import tempfile
import threading
import time
import unittest
from pathlib import Path

from enhancia_subtitle_converter.converter import RunOutcome
from enhancia_subtitle_converter.errors import ConflictError, NotFoundError
from enhancia_subtitle_converter.jobs import JobManager
from enhancia_subtitle_converter.store import JobStore
from enhancia_subtitle_converter.utils import write_json_atomic
from tests.support import FakeConverter, make_config, make_mkv


def wait_until(predicate, timeout=5.0, message="condition not reached"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception:
            pass
        time.sleep(0.01)
    raise AssertionError(message)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.mkv = make_mkv(self.config)
        self.managers = []

    def tearDown(self):
        for manager in self.managers:
            manager.close()
        self.tmp.cleanup()

    def new_manager(self, converter):
        manager = JobManager(self.config, converter=converter)
        self.managers.append(manager)
        return manager

    def test_runs_jobs_fifo_one_at_a_time_and_cleans_state(self):
        output_dir = Path(self.config.output_dir)
        fake = FakeConverter(write_output=True)
        manager = self.new_manager(fake)
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(output_dir / "custom.mkv")}
        )
        manager.start()
        wait_until(
            lambda: all(
                manager.get_job(job["id"])["state"] == "completed"
                and not manager.store.work_dir(job["id"]).exists()
                and not manager.store.checkpoint_dir(job["id"]).exists()
                for job in (job1, job2)
            )
        )

        self.assertEqual([c["job_id"] for c in fake.calls], [job1["id"], job2["id"]])
        self.assertEqual(fake.max_active, 1)
        self.assertEqual(fake.active, 0)
        for job in (job1, job2):
            record = manager.get_job(job["id"])
            self.assertEqual(record["state"], "completed")
            self.assertEqual(
                record["progress"], {"percent": 100, "eta_seconds": None}
            )
            self.assertIsNone(record["error"])
            self.assertIsNotNone(record["started_at"])
            self.assertIsNotNone(record["finished_at"])
            self.assertFalse(manager.store.work_dir(job["id"]).exists())
            self.assertFalse(manager.store.checkpoint_dir(job["id"]).exists())
        self.assertTrue((output_dir / "movie - Text Subs.mkv").is_file())
        self.assertTrue((output_dir / "custom.mkv").is_file())

    def test_pause_holds_slot_releases_resources_and_resume_continues(self):
        gate = threading.Event()
        fake = FakeConverter(complete_event=gate)
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "options": {"save_srts": True}}
        )
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        wait_until(
            lambda: manager.get_job(job1["id"])["progress"]["percent"] == 25
        )
        self.assertEqual(
            manager.get_job(job1["id"])["progress"],
            {"percent": 25, "eta_seconds": 40},
        )

        paused = manager.pause(job1["id"])
        self.assertEqual(paused["state"], "paused")
        self.assertEqual(
            paused["progress"], {"percent": 25, "eta_seconds": None}
        )
        self.assertEqual(fake.active, 0)
        self.assertTrue(manager.store.work_dir(job1["id"]).exists())
        self.assertTrue(manager.store.checkpoint_file(job1["id"]).exists())
        # A paused job holds the single slot: queued work must not start.
        time.sleep(0.15)
        self.assertEqual(manager.get_job(job2["id"])["state"], "queued")
        self.assertEqual(len(fake.calls), 1)

        gate.set()
        resumed = manager.resume(job1["id"])
        self.assertEqual(resumed["state"], "running")
        wait_until(
            lambda: manager.get_job(job1["id"])["state"] == "completed"
            and manager.get_job(job2["id"])["state"] == "completed"
            and not manager.store.work_dir(job1["id"]).exists()
            and not manager.store.checkpoint_dir(job1["id"]).exists()
        )
        self.assertEqual(
            [c["job_id"] for c in fake.calls], [job1["id"], job1["id"], job2["id"]]
        )
        self.assertEqual(fake.calls[1]["previous_calls"], 1)
        self.assertEqual(fake.calls[2]["previous_calls"], 0)
        self.assertEqual(
            manager.get_job(job1["id"])["progress"],
            {"percent": 100, "eta_seconds": None},
        )
        self.assertFalse(manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job1["id"]).exists())

    def test_suspend_releases_slot_and_resume_continues(self):
        gate = threading.Event()
        fake = FakeConverter(complete_event=gate)
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "options": {"save_srts": True}}
        )
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        wait_until(
            lambda: manager.get_job(job1["id"])["progress"]["percent"] == 25
        )

        suspended = manager.suspend(job1["id"])
        self.assertEqual(suspended["state"], "suspended")
        self.assertEqual(
            suspended["progress"], {"percent": 25, "eta_seconds": None}
        )
        self.assertTrue(manager.store.work_dir(job1["id"]).exists())
        self.assertTrue(manager.store.checkpoint_file(job1["id"]).exists())

        # Suspending releases the single slot: queued work starts while job1 stays parked.
        wait_until(lambda: manager.get_job(job2["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        self.assertEqual(manager.get_job(job1["id"])["state"], "suspended")
        with self.assertRaises(ConflictError):
            manager.resume(job1["id"])

        gate.set()
        wait_until(lambda: manager.get_job(job2["id"])["state"] == "completed")
        wait_until(lambda: fake.active == 0)
        resumed = manager.resume(job1["id"])
        self.assertEqual(resumed["state"], "running")
        wait_until(
            lambda: manager.get_job(job1["id"])["state"] == "completed"
            and not manager.store.work_dir(job1["id"]).exists()
            and not manager.store.checkpoint_dir(job1["id"]).exists()
        )
        self.assertEqual(
            [c["job_id"] for c in fake.calls], [job1["id"], job2["id"], job1["id"]]
        )
        self.assertEqual(fake.calls[2]["previous_calls"], 1)
        self.assertEqual(
            manager.get_job(job1["id"])["progress"],
            {"percent": 100, "eta_seconds": None},
        )

    def test_cancel_suspended_job_cleans_files_and_does_not_disturb_running(self):
        gate = threading.Event()
        fake = FakeConverter(complete_event=gate)
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        manager.suspend(job1["id"])
        self.assertEqual(fake.active, 0)
        self.assertTrue(manager.store.work_dir(job1["id"]).exists())

        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        wait_until(lambda: manager.get_job(job2["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        cancelled = manager.cancel(job1["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertFalse(manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job1["id"]).exists())
        self.assertEqual(manager.get_job(job2["id"])["state"], "running")
        self.assertEqual(fake.active, 1)
        with self.assertRaises(ConflictError):
            manager.resume(job1["id"])
        with self.assertRaises(ConflictError):
            manager.cancel(job1["id"])
        manager.cancel(job2["id"])

    def test_cancel_queued_and_running_jobs_with_cleanup(self):
        fake = FakeConverter(complete_event=threading.Event())  # stays running
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)

        cancelled_queued = manager.cancel(job2["id"])
        self.assertEqual(cancelled_queued["state"], "cancelled")
        self.assertIsNotNone(cancelled_queued["finished_at"])

        cancelled_running = manager.cancel(job1["id"])
        self.assertEqual(cancelled_running["state"], "cancelled")
        self.assertEqual(fake.active, 0)
        self.assertEqual([c["job_id"] for c in fake.calls], [job1["id"]])
        self.assertFalse(manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job1["id"]).exists())
        with self.assertRaises(ConflictError):
            manager.cancel(job1["id"])

    def test_cancel_paused_job_cleans_files_and_releases_slot(self):
        fake = FakeConverter(complete_event=threading.Event())
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        manager.pause(job1["id"])
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        time.sleep(0.1)
        self.assertEqual(manager.get_job(job2["id"])["state"], "queued")

        cancelled = manager.cancel(job1["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertFalse(manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job1["id"]).exists())
        wait_until(lambda: manager.get_job(job2["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        manager.cancel(job2["id"])
        self.assertEqual(manager.get_job(job2["id"])["state"], "cancelled")

    def test_failure_marks_job_failed_cleans_up_and_continues(self):
        fake = FakeConverter(fail_with="boom")
        manager = self.new_manager(fake)
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        manager.start()
        wait_until(
            lambda: all(
                manager.get_job(job["id"])["state"] == "failed"
                and not manager.store.work_dir(job["id"]).exists()
                and not manager.store.checkpoint_dir(job["id"]).exists()
                for job in (job1, job2)
            )
        )
        for job in (job1, job2):
            record = manager.get_job(job["id"])
            self.assertEqual(record["error"], "boom")
            self.assertIsNone(record["progress"]["eta_seconds"])
            self.assertIsNotNone(record["finished_at"])
            self.assertFalse(manager.store.work_dir(job["id"]).exists())
            self.assertFalse(manager.store.checkpoint_dir(job["id"]).exists())

    def test_invalid_and_missing_operations_raise_domain_errors(self):
        fake = FakeConverter(complete_event=threading.Event())
        manager = self.new_manager(fake)
        manager.start()
        with self.assertRaises(NotFoundError):
            manager.get_job("job_missing")
        with self.assertRaises(NotFoundError):
            manager.pause("job_missing")
        with self.assertRaises(NotFoundError):
            manager.resume("job_missing")
        with self.assertRaises(NotFoundError):
            manager.cancel("job_missing")
        with self.assertRaises(NotFoundError):
            manager.delete("job_missing")
        job = manager.submit({"input": str(self.mkv)})
        time.sleep(0.1)
        # It may already be running (blocked) or queued; pause/resume only valid for running.
        wait_until(lambda: manager.get_job(job["id"])["state"] == "running")
        with self.assertRaises(ConflictError):
            manager.resume(job["id"])
        with self.assertRaises(ConflictError):
            manager.delete(job["id"])
        manager.cancel(job["id"])

    def test_delete_terminal_job_removes_record_but_not_outputs(self):
        fake = FakeConverter(write_output=True)
        manager = self.new_manager(fake)
        job = manager.submit({"input": str(self.mkv)})
        manager.start()
        wait_until(lambda: manager.get_job(job["id"])["state"] == "completed")
        output = Path(self.config.output_dir) / "movie - Text Subs.mkv"
        self.assertTrue(output.is_file())
        manager.delete(job["id"])
        with self.assertRaises(NotFoundError):
            manager.get_job(job["id"])
        self.assertTrue(output.is_file())

    def test_pause_suspend_and_cancel_racing_completion_keep_completed_state(self):
        for action in ("pause", "suspend", "cancel"):
            with self.subTest(action=action):
                started = threading.Event()

                class CompletingConverter:
                    def __call__(self, job_id, parameters, config, control, progress):
                        started.set()
                        deadline = time.monotonic() + 2.0
                        while time.monotonic() < deadline:
                            if getattr(control, action + "_requested"):
                                break
                            time.sleep(0.005)
                        # Finish normally after the stop request arrives: completion
                        # must win over a pause/cancel that missed its safe point.
                        return RunOutcome.COMPLETED

                manager = self.new_manager(CompletingConverter())
                job = manager.submit({"input": str(self.mkv)})
                manager.start()
                self.assertTrue(started.wait(2))
                outcome = []

                def do_action():
                    try:
                        outcome.append(("ok", getattr(manager, action)(job["id"])))
                    except Exception as exc:  # noqa: BLE001
                        outcome.append(("error", exc))

                thread = threading.Thread(target=do_action)
                thread.start()
                thread.join(3)
                self.assertFalse(thread.is_alive(), "pause/cancel call hung")
                self.assertEqual(manager.get_job(job["id"])["state"], "completed")
                self.assertEqual(outcome[0][0], "error")
                self.assertIsInstance(outcome[0][1], ConflictError)
                manager.close()
                self.managers.remove(manager)

    def test_suspend_waiting_shutdown_returns_conflict(self):
        started = threading.Event()

        class Converter:
            def __call__(self, job_id, parameters, config, control, progress):
                started.set()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not control.suspend_requested:
                    time.sleep(0.005)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not control.shutdown_requested:
                    time.sleep(0.005)
                return RunOutcome.STOPPED

        manager = self.new_manager(Converter())
        job = manager.submit({"input": str(self.mkv)})
        manager.start()
        self.assertTrue(started.wait(2))
        outcome = []

        def do_suspend():
            try:
                outcome.append(("ok", manager.suspend(job["id"])))
            except Exception as exc:  # noqa: BLE001
                outcome.append(("error", exc))

        thread = threading.Thread(target=do_suspend)
        thread.start()
        time.sleep(0.05)
        manager.shutdown()
        thread.join(3)
        self.assertFalse(thread.is_alive(), "suspend hung during shutdown")
        self.assertEqual(outcome[0][0], "error")
        self.assertIsInstance(outcome[0][1], ConflictError)
        self.assertEqual(manager.get_job(job["id"])["state"], "running")
        manager.close()
        self.managers.remove(manager)

    def test_shutdown_while_pause_waiting_returns_conflict_without_hanging(self):
        started = threading.Event()

        class Converter:
            def __call__(self, job_id, parameters, config, control, progress):
                started.set()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not control.pause_requested:
                    time.sleep(0.005)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not control.shutdown_requested:
                    time.sleep(0.005)
                return RunOutcome.STOPPED

        manager = self.new_manager(Converter())
        job = manager.submit({"input": str(self.mkv)})
        manager.start()
        self.assertTrue(started.wait(2))
        outcome = []

        def do_pause():
            try:
                outcome.append(("ok", manager.pause(job["id"])))
            except Exception as exc:  # noqa: BLE001
                outcome.append(("error", exc))

        thread = threading.Thread(target=do_pause)
        thread.start()
        time.sleep(0.05)
        manager.shutdown()
        thread.join(3)
        self.assertFalse(thread.is_alive(), "pause hung during shutdown")
        self.assertEqual(outcome[0][0], "error")
        self.assertIsInstance(outcome[0][1], ConflictError)
        self.assertEqual(manager.get_job(job["id"])["state"], "running")

    def test_start_removes_orphaned_state_files_for_terminal_jobs(self):
        store = JobStore(self.config)
        cancelled = store.create_job({"input": str(self.mkv)})
        store.cancel_job(cancelled["id"])
        store.close()
        for job_id in (cancelled["id"], "job_unknown"):
            (self.config.state_dir / "work" / job_id).mkdir(parents=True)
            (self.config.state_dir / "checkpoints" / job_id).mkdir(parents=True)

        fake = FakeConverter()
        manager = self.new_manager(fake)
        manager.start()
        self.assertFalse(manager.store.work_dir(cancelled["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(cancelled["id"]).exists())
        self.assertFalse(manager.store.work_dir("job_unknown").exists())

    def test_cleanup_error_does_not_kill_worker_loop(self):
        fake = FakeConverter(write_output=True)
        manager = self.new_manager(fake)
        original = manager.store.cleanup_job_files
        calls = {"n": 0}

        def flaky_cleanup(job_id):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("cleanup denied")
            return original(job_id)

        manager.store.cleanup_job_files = flaky_cleanup
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        with self.assertLogs("enhancia_subtitle_converter.jobs", level="ERROR"):
            manager.start()
            wait_until(
                lambda: manager.get_job(job1["id"])["state"] == "completed"
                and manager.get_job(job2["id"])["state"] == "completed"
            )
        self.assertTrue(manager._thread.is_alive())

    def test_shutdown_timeout_keeps_store_open_for_live_worker(self):
        started = threading.Event()

        class SlowConverter:
            def __call__(self, job_id, parameters, config, control, progress):
                started.set()
                time.sleep(0.25)
                return RunOutcome.STOPPED

        manager = self.new_manager(SlowConverter())
        job = manager.submit({"input": str(self.mkv)})
        manager.start()
        self.assertTrue(started.wait(2))
        self.assertFalse(manager.shutdown(timeout=0.01))
        with self.assertLogs("enhancia_subtitle_converter.jobs", level="WARNING"):
            manager.close(timeout=0.01)
        # The database must remain usable while the worker thread is still alive.
        self.assertEqual(manager.get_job(job["id"])["state"], "running")
        wait_until(lambda: not manager._thread.is_alive())
        self.assertEqual(manager.get_job(job["id"])["state"], "running")
        manager.close()
        self.managers.remove(manager)

    def test_restart_resumes_interrupted_running_job_from_checkpoint(self):
        store = JobStore(self.config)
        running = store.create_job({"input": str(self.mkv)})
        store.claim_queued(running["id"])
        store.close()
        write_json_atomic(
            self.config.state_dir / "checkpoints" / running["id"] / "checkpoint.json",
            {"version": 1, "job_id": running["id"], "calls": 1},
        )
        work = self.config.state_dir / "work" / running["id"]
        work.mkdir(parents=True)
        (work / "partial").write_text("x")

        fake = FakeConverter()
        manager = self.new_manager(fake)
        queued = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "next.mkv")}
        )
        manager.start()
        wait_until(
            lambda: manager.get_job(running["id"])["state"] == "completed"
            and manager.get_job(queued["id"])["state"] == "completed"
            and not manager.store.work_dir(running["id"]).exists()
            and not manager.store.checkpoint_dir(running["id"]).exists()
        )
        self.assertEqual(
            [c["job_id"] for c in fake.calls], [running["id"], queued["id"]]
        )
        self.assertEqual(fake.calls[0]["previous_calls"], 1)
        self.assertFalse(manager.store.work_dir(running["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(running["id"]).exists())

    def test_restart_keeps_paused_job_paused_and_queued_job_waiting(self):
        blocking_fake = FakeConverter(complete_event=threading.Event())
        manager1 = self.new_manager(blocking_fake)
        manager1.start()
        job1 = manager1.submit({"input": str(self.mkv)})
        wait_until(lambda: manager1.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: blocking_fake.active == 1)
        manager1.pause(job1["id"])
        job2 = manager1.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "next.mkv")}
        )
        time.sleep(0.1)
        self.assertEqual(manager1.get_job(job2["id"])["state"], "queued")
        manager1.shutdown()
        manager1.store.close()
        self.managers.remove(manager1)

        fake2 = FakeConverter()
        manager2 = self.new_manager(fake2)
        manager2.start()
        time.sleep(0.15)
        self.assertEqual(manager2.get_job(job1["id"])["state"], "paused")
        self.assertEqual(manager2.get_job(job2["id"])["state"], "queued")
        self.assertEqual(fake2.calls, [])

        manager2.resume(job1["id"])
        wait_until(
            lambda: manager2.get_job(job1["id"])["state"] == "completed"
            and manager2.get_job(job2["id"])["state"] == "completed"
        )
        self.assertEqual(
            [c["job_id"] for c in fake2.calls], [job1["id"], job2["id"]]
        )
        self.assertEqual(fake2.calls[0]["previous_calls"], 1)

    def test_restart_keeps_suspended_job_parked_and_runs_queue(self):
        blocking_fake = FakeConverter(complete_event=threading.Event())
        manager1 = self.new_manager(blocking_fake)
        manager1.start()
        job1 = manager1.submit({"input": str(self.mkv)})
        wait_until(lambda: manager1.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: blocking_fake.active == 1)
        manager1.suspend(job1["id"])
        manager1.shutdown()
        manager1.store.close()
        self.managers.remove(manager1)

        fake2 = FakeConverter()
        manager2 = self.new_manager(fake2)
        manager2.start()
        time.sleep(0.15)
        self.assertEqual(manager2.get_job(job1["id"])["state"], "suspended")
        self.assertEqual(fake2.calls, [])

        job2 = manager2.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "next.mkv")}
        )
        wait_until(lambda: manager2.get_job(job2["id"])["state"] == "completed")
        self.assertEqual(manager2.get_job(job1["id"])["state"], "suspended")
        manager2.resume(job1["id"])
        wait_until(
            lambda: manager2.get_job(job1["id"])["state"] == "completed"
            and manager2.get_job(job2["id"])["state"] == "completed"
        )
        self.assertEqual(
            [c["job_id"] for c in fake2.calls], [job2["id"], job1["id"]]
        )
        self.assertEqual(fake2.calls[1]["previous_calls"], 1)

    def test_shutdown_checkpoints_running_job_and_next_start_resumes(self):
        blocking_fake = FakeConverter(complete_event=threading.Event())
        manager1 = self.new_manager(blocking_fake)
        manager1.start()
        job1 = manager1.submit({"input": str(self.mkv)})
        job2 = manager1.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "next.mkv")}
        )
        wait_until(lambda: manager1.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: blocking_fake.active == 1)
        manager1.shutdown()
        self.assertEqual(blocking_fake.active, 0)
        self.assertEqual(manager1.get_job(job1["id"])["state"], "running")
        self.assertEqual(manager1.get_job(job2["id"])["state"], "queued")
        self.assertTrue(manager1.store.checkpoint_file(job1["id"]).exists())
        manager1.store.close()
        self.managers.remove(manager1)

        fake2 = FakeConverter()
        manager2 = self.new_manager(fake2)
        manager2.start()
        wait_until(
            lambda: manager2.get_job(job1["id"])["state"] == "completed"
            and manager2.get_job(job2["id"])["state"] == "completed"
        )
        self.assertEqual(
            [c["job_id"] for c in fake2.calls], [job1["id"], job2["id"]]
        )
        self.assertEqual(fake2.calls[0]["previous_calls"], 1)


if __name__ == "__main__":
    unittest.main()
