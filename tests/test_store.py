"""Tests for the SQLite job store and per-job filesystem cleanup."""
import tempfile
import unittest
from pathlib import Path

from enhancia_subtitle_converter.errors import ConflictError, NotFoundError
from enhancia_subtitle_converter.store import JobStore
from tests.support import make_config


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.store = JobStore(self.config)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_create_list_get_and_parameters_roundtrip(self):
        params = {
            "input": "/input/movie.mkv",
            "options": {"langs": ["eng", "spa"], "workers": 3},
        }
        record = self.store.create_job(params)
        self.assertEqual(
            list(record),
            [
                "id",
                "parameters",
                "state",
                "progress",
                "error",
                "created_at",
                "started_at",
                "finished_at",
            ],
        )
        self.assertTrue(record["id"].startswith("job_"))
        self.assertEqual(record["parameters"], params)
        self.assertEqual(record["state"], "queued")
        self.assertEqual(record["progress"], {"percent": 0, "eta_seconds": None})
        self.assertIsNone(record["error"])
        self.assertIsNone(record["started_at"])
        self.assertIsNone(record["finished_at"])
        self.assertEqual(self.store.get_job(record["id"]), record)

        second = self.store.create_job({"input": "/input/other.mkv"})
        self.assertEqual(
            [job["id"] for job in self.store.list_jobs()],
            [record["id"], second["id"]],
        )

    def test_wal_mode_and_persistence_across_reopen(self):
        record = self.store.create_job({"input": "/input/movie.mkv"})
        self.store.claim_queued(record["id"])
        self.store.update_progress(record["id"], 37, 12)
        mode = self.store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")
        self.store.close()

        reopened = JobStore(self.config)
        try:
            loaded = reopened.get_job(record["id"])
            self.assertEqual(loaded["state"], "running")
            self.assertEqual(loaded["progress"], {"percent": 37, "eta_seconds": 12})
            self.assertIsNotNone(loaded["started_at"])
        finally:
            reopened.close()
        self.store = JobStore(self.config)

    def test_transitions_and_invalid_state_errors(self):
        job = self.store.create_job({"input": "/input/movie.mkv"})
        running = self.store.claim_queued(job["id"])
        self.assertEqual(running["state"], "running")
        self.assertIsNotNone(running["started_at"])

        with self.assertRaises(ConflictError):
            self.store.claim_queued(job["id"])
        with self.assertRaises(ConflictError):
            self.store.resume_paused(job["id"])

        paused = self.store.pause_running(job["id"])
        self.assertEqual(paused["state"], "paused")
        self.assertIsNone(paused["progress"]["eta_seconds"])
        with self.assertRaises(ConflictError):
            self.store.pause_running(job["id"])

        resumed = self.store.resume_paused(job["id"])
        self.assertEqual(resumed["state"], "running")
        completed = self.store.complete_running(job["id"])
        self.assertEqual(completed["state"], "completed")
        self.assertEqual(completed["progress"], {"percent": 100, "eta_seconds": None})
        self.assertIsNotNone(completed["finished_at"])
        self.assertIsNone(completed["error"])
        with self.assertRaises(ConflictError):
            self.store.cancel_job(job["id"])
        with self.assertRaises(NotFoundError):
            self.store.get_job("job_missing")

    def test_suspend_resume_and_cancel_suspended(self):
        job = self.store.create_job({"input": "/input/movie.mkv"})
        self.store.claim_queued(job["id"])
        self.store.update_progress(job["id"], 40, 20)
        suspended = self.store.suspend_running(job["id"])
        self.assertEqual(suspended["state"], "suspended")
        self.assertEqual(suspended["progress"], {"percent": 40, "eta_seconds": None})
        with self.assertRaises(ConflictError):
            self.store.suspend_running(job["id"])
        # Suspended jobs do not accept progress updates.
        self.store.update_progress(job["id"], 80, 5)
        self.assertEqual(
            self.store.get_job(job["id"])["progress"],
            {"percent": 40, "eta_seconds": None},
        )

        resumed = self.store.resume_suspended(job["id"])
        self.assertEqual(resumed["state"], "running")
        self.assertEqual(resumed["progress"], {"percent": 40, "eta_seconds": None})
        with self.assertRaises(ConflictError):
            self.store.resume_suspended(job["id"])

        self.store.suspend_running(job["id"])
        cancelled = self.store.cancel_job(job["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertIsNotNone(cancelled["finished_at"])
        with self.assertRaises(ConflictError):
            self.store.resume_suspended(job["id"])

    def test_failure_and_cancel(self):
        failed_job = self.store.create_job({"input": "/input/a.mkv"})
        self.store.claim_queued(failed_job["id"])
        failed = self.store.fail_running(failed_job["id"], "boom")
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["error"], "boom")
        self.assertIsNotNone(failed["finished_at"])

        queued = self.store.create_job({"input": "/input/b.mkv"})
        cancelled = self.store.cancel_job(queued["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertIsNone(cancelled["started_at"])
        self.assertIsNotNone(cancelled["finished_at"])
        with self.assertRaises(ConflictError):
            self.store.cancel_job(queued["id"])

    def test_progress_is_monotonic_clamped_and_running_only(self):
        job = self.store.create_job({"input": "/input/movie.mkv"})
        self.store.update_progress(job["id"], 50, 10)
        self.assertEqual(
            self.store.get_job(job["id"])["progress"],
            {"percent": 0, "eta_seconds": None},
        )
        self.store.claim_queued(job["id"])
        self.store.update_progress(job["id"], 42, 100)
        self.assertEqual(
            self.store.get_job(job["id"])["progress"],
            {"percent": 42, "eta_seconds": 100},
        )
        self.store.update_progress(job["id"], 10, 50)
        self.assertEqual(
            self.store.get_job(job["id"])["progress"],
            {"percent": 42, "eta_seconds": 50},
        )
        self.store.update_progress(job["id"], 150, -3)
        self.assertEqual(
            self.store.get_job(job["id"])["progress"],
            {"percent": 99, "eta_seconds": 0},
        )
        self.store.pause_running(job["id"])
        self.store.update_progress(job["id"], 80, 5)
        self.assertEqual(
            self.store.get_job(job["id"])["progress"],
            {"percent": 99, "eta_seconds": None},
        )

    def test_delete_only_terminal_jobs(self):
        job = self.store.create_job({"input": "/input/movie.mkv"})
        with self.assertRaises(ConflictError):
            self.store.delete_job(job["id"])
        self.store.cancel_job(job["id"])
        self.store.delete_job(job["id"])
        with self.assertRaises(NotFoundError):
            self.store.get_job(job["id"])
        with self.assertRaises(NotFoundError):
            self.store.delete_job(job["id"])

    def test_two_store_instances_cannot_claim_same_queued_job(self):
        job = self.store.create_job({"input": "/input/movie.mkv"})
        other = JobStore(self.config)
        try:
            claimed = self.store.claim_queued(job["id"])
            self.assertEqual(claimed["state"], "running")
            with self.assertRaises(ConflictError):
                other.claim_queued(job["id"])
            with self.assertRaises(ConflictError):
                other.delete_job(job["id"])
        finally:
            other.close()

    def test_filesystem_cleanup_keeps_active_and_removes_terminal_orphans(self):
        queued = self.store.create_job({"input": "/input/a.mkv"})
        running = self.store.create_job({"input": "/input/b.mkv"})
        self.store.claim_queued(running["id"])
        paused = self.store.create_job({"input": "/input/c.mkv"})
        self.store.claim_queued(paused["id"])
        self.store.pause_running(paused["id"])
        suspended = self.store.create_job({"input": "/input/e.mkv"})
        self.store.claim_queued(suspended["id"])
        self.store.suspend_running(suspended["id"])
        done = self.store.create_job({"input": "/input/d.mkv"})
        self.store.cancel_job(done["id"])

        for job_id in (
            queued["id"],
            running["id"],
            paused["id"],
            suspended["id"],
            done["id"],
            "job_unknown",
        ):
            work = self.store.work_dir(job_id)
            work.mkdir(parents=True)
            (work / "file").write_text("x")
            cp = self.store.checkpoint_dir(job_id)
            cp.mkdir(parents=True)
            (cp / "checkpoint.json").write_text("{}")

        removed = self.store.cleanup_orphaned_files()
        self.assertEqual(len(removed), 4)  # terminal job + unknown job, both roots
        for job_id in (queued["id"], running["id"], paused["id"], suspended["id"]):
            self.assertTrue(self.store.work_dir(job_id).exists())
            self.assertTrue(self.store.checkpoint_dir(job_id).exists())
        for job_id in (done["id"], "job_unknown"):
            self.assertFalse(self.store.work_dir(job_id).exists())
            self.assertFalse(self.store.checkpoint_dir(job_id).exists())

        self.store.cleanup_job_files(paused["id"])
        self.assertFalse(self.store.work_dir(paused["id"]).exists())
        self.assertFalse(self.store.checkpoint_dir(paused["id"]).exists())


if __name__ == "__main__":
    unittest.main()
