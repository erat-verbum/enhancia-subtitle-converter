"""HTTP API contract tests against a real ephemeral server and fake converter."""
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from enhancia_subtitle_converter.api import make_server
from enhancia_subtitle_converter.jobs import JobManager
from tests.support import FakeConverter, make_config, make_mkv


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception:
            pass
        time.sleep(0.01)
    raise AssertionError("condition not reached")


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.mkv = make_mkv(self.config)
        self.manager = None
        self.server = None
        self.thread = None

    def start_server(self, converter):
        self.manager = JobManager(self.config, converter=converter)
        self.manager.start()
        self.server = make_server("127.0.0.1", 0, self.manager)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()

    def tearDown(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=3)
        if self.manager is not None:
            self.manager.close()
        self.tmp.cleanup()

    def request(self, method, path, payload=None, raw_body=None):
        data = raw_body
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers=headers
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                body = response.read()
                return response.status, json.loads(body) if body else None
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read()
            finally:
                exc.close()
            return exc.code, json.loads(body) if body else None

    def test_health_submit_list_get_and_validation(self):
        self.start_server(FakeConverter(complete_event=threading.Event()))
        status, body = self.request("GET", "/health")
        self.assertEqual((status, body), (200, {"status": "ok"}))

        status, body = self.request("POST", "/jobs", {"input": str(self.mkv)})
        self.assertEqual(status, 201)
        job = body
        self.assertEqual(job["parameters"], {"input": str(self.mkv)})
        self.assertEqual(job["state"], "queued")
        self.assertEqual(job["progress"], {"percent": 0, "eta_seconds": None})

        status, listed = self.request("GET", "/jobs")
        self.assertEqual(status, 200)
        self.assertEqual([item["id"] for item in listed], [job["id"]])
        status, fetched = self.request("GET", f"/jobs/{job['id']}")
        self.assertEqual(status, 200)
        self.assertEqual(fetched["id"], job["id"])
        self.assertEqual(fetched["parameters"], job["parameters"])
        self.assertIn(fetched["state"], {"queued", "running"})

        for raw, expected in (
            (b"{", 400),
            (b"[]", 400),
            (json.dumps({"input": "relative.mkv"}).encode(), 400),
            (json.dumps({"input": str(self.mkv), "bad": 1}).encode(), 400),
            (
                json.dumps(
                    {"input": str(self.mkv), "options": {"bad": True}}
                ).encode(),
                400,
            ),
        ):
            status, body = self.request("POST", "/jobs", raw_body=raw)
            self.assertEqual(status, expected, raw)
            self.assertIn("error", body)

        status, body = self.request("GET", "/jobs/job_missing")
        self.assertEqual(status, 404)
        self.assertIn("error", body)
        status, body = self.request("GET", "/unknown")
        self.assertEqual(status, 404)

    def test_pause_resume_cancel_transitions_and_conflicts(self):
        self.start_server(FakeConverter(complete_event=threading.Event()))
        job = self.manager.submit({"input": str(self.mkv)})
        wait_until(lambda: self.manager.get_job(job["id"])["state"] == "running")

        status, paused = self.request("POST", f"/jobs/{job['id']}/pause")
        self.assertEqual(status, 200)
        self.assertEqual(paused["state"], "paused")
        self.assertEqual(paused["progress"]["eta_seconds"], None)
        status, body = self.request("POST", f"/jobs/{job['id']}/pause")
        self.assertEqual(status, 409)
        self.assertIn("error", body)
        status, body = self.request("DELETE", f"/jobs/{job['id']}")
        self.assertEqual(status, 409)
        status, body = self.request("POST", f"/jobs/{job['id']}/cancel", {})
        self.assertEqual(status, 200)
        self.assertEqual(body["state"], "cancelled")
        status, body = self.request("POST", f"/jobs/{job['id']}/resume")
        self.assertEqual(status, 409)
        status, body = self.request("DELETE", f"/jobs/{job['id']}")
        self.assertEqual(status, 204)
        self.assertIsNone(body)
        status, _ = self.request("POST", f"/jobs/{job['id']}/pause")
        self.assertEqual(status, 404)

    def test_resume_and_delete_completed_job_keeps_output(self):
        self.start_server(FakeConverter(write_output=True))
        job = self.manager.submit({"input": str(self.mkv)})
        wait_until(lambda: self.manager.get_job(job["id"])["state"] == "completed")
        output = Path(self.config.output_dir) / "movie - Text Subs.mkv"
        self.assertTrue(output.is_file())
        status, body = self.request("DELETE", f"/jobs/{job['id']}")
        self.assertEqual(status, 204)
        self.assertTrue(output.is_file())
        status, body = self.request("GET", f"/jobs/{job['id']}")
        self.assertEqual(status, 404)

        active = self.manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "x.mkv")}
        )
        wait_until(lambda: self.manager.get_job(active["id"])["state"] == "completed")
        status, _ = self.request("DELETE", f"/jobs/{active['id']}")
        self.assertEqual(status, 204)

    def test_suspend_releases_slot_and_cancel_suspended(self):
        gate = threading.Event()
        self.start_server(FakeConverter(complete_event=gate))
        job1 = self.manager.submit({"input": str(self.mkv)})
        wait_until(lambda: self.manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: self.manager.get_job(job1["id"])["progress"]["percent"] == 25)

        status, suspended = self.request("POST", f"/jobs/{job1['id']}/suspend")
        self.assertEqual(status, 200)
        self.assertEqual(suspended["state"], "suspended")
        self.assertIsNone(suspended["progress"]["eta_seconds"])
        # Suspending an already suspended job conflicts without changing its state.
        status, body = self.request("POST", f"/jobs/{job1['id']}/suspend")
        self.assertEqual(status, 409)
        self.assertIn("error", body)
        self.assertEqual(self.manager.get_job(job1["id"])["state"], "suspended")
        status, body = self.request("POST", f"/jobs/{job1['id']}/pause")
        self.assertEqual(status, 409)
        self.assertIn("error", body)

        # A suspended job frees the slot: new submissions are accepted and start.
        status, job2 = self.request(
            "POST",
            "/jobs",
            {
                "input": str(self.mkv),
                "output": str(Path(self.config.output_dir) / "b.mkv"),
            },
        )
        self.assertEqual(status, 201)
        wait_until(lambda: self.manager.get_job(job2["id"])["state"] == "running")
        status, body = self.request("POST", f"/jobs/{job1['id']}/resume")
        self.assertEqual(status, 409)
        self.assertIn("slot is busy", body["error"])

        gate.set()
        wait_until(lambda: self.manager.get_job(job2["id"])["state"] == "completed")
        gate.clear()
        status, resumed = self.request("POST", f"/jobs/{job1['id']}/resume")
        self.assertEqual(status, 200)
        self.assertEqual(resumed["state"], "running")
        self.assertEqual(resumed["progress"]["percent"], 25)

        status, suspended = self.request("POST", f"/jobs/{job1['id']}/suspend")
        self.assertEqual(status, 200)
        self.assertEqual(suspended["state"], "suspended")
        status, cancelled = self.request("POST", f"/jobs/{job1['id']}/cancel", {})
        self.assertEqual(status, 200)
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertFalse(self.manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(self.manager.store.checkpoint_dir(job1["id"]).exists())
        status, _ = self.request("POST", f"/jobs/{job1['id']}/resume")
        self.assertEqual(status, 409)
        status, _ = self.request("POST", f"/jobs/{job1['id']}/suspend")
        self.assertEqual(status, 409)

    def test_resume_running_returns_conflict(self):
        gate = threading.Event()
        self.start_server(FakeConverter(complete_event=gate))
        job = self.manager.submit({"input": str(self.mkv)})
        wait_until(lambda: self.manager.get_job(job["id"])["state"] == "running")
        status, _ = self.request("POST", f"/jobs/{job['id']}/resume")
        self.assertEqual(status, 409)
        self.request("POST", f"/jobs/{job['id']}/pause")
        status, resumed = self.request("POST", f"/jobs/{job['id']}/resume")
        self.assertEqual(status, 200)
        self.assertEqual(resumed["state"], "running")
        gate.set()
        wait_until(lambda: self.manager.get_job(job["id"])["state"] == "completed")


if __name__ == "__main__":
    unittest.main()
