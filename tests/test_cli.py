"""Tests for the thin CLI client against the real API server."""
import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from enhancia_subtitle_converter import cli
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


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.mkv = make_mkv(self.config)
        self.server = None
        self.manager = None
        self.thread = None

    def start_server(self, converter):
        self.manager = JobManager(self.config, converter=converter)
        self.manager.start()
        self.server = make_server("127.0.0.1", 0, self.manager)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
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

    def run_cli(self, *args):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["--url", self.base, *args])
        return code, out.getvalue(), err.getvalue()

    def test_submit_list_status_and_delete(self):
        self.start_server(FakeConverter(write_output=True))
        code, out, err = self.run_cli(
            "submit",
            str(self.mkv),
            "--output",
            str(Path(self.config.output_dir) / "cli.mkv"),
            "--langs",
            "eng,spa",
            "--tracks",
            "2,3",
            "--all-languages",
            "--keep-non-western",
            "--save-srts",
            "--no-nocr-italics",
            "--no-consensus",
            "--workers",
            "3",
        )
        self.assertEqual(code, 0, err)
        job = json.loads(out)
        self.assertEqual(
            job["parameters"],
            {
                "input": str(self.mkv),
                "output": str(Path(self.config.output_dir) / "cli.mkv"),
                "options": {
                    "langs": ["eng", "spa"],
                    "tracks": [2, 3],
                    "all_languages": True,
                    "keep_non_western": True,
                    "save_srts": True,
                    "no_nocr_italics": True,
                    "no_consensus": True,
                    "workers": 3,
                },
            },
        )
        wait_until(lambda: self.manager.get_job(job["id"])["state"] == "completed")

        code, out, err = self.run_cli("list")
        self.assertEqual(code, 0, err)
        self.assertEqual([j["id"] for j in json.loads(out)], [job["id"]])
        code, out, err = self.run_cli("status", job["id"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["state"], "completed")
        code, out, err = self.run_cli("delete", job["id"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out), {"deleted": True})
        self.assertTrue((Path(self.config.output_dir) / "cli.mkv").is_file())

    def test_pause_resume_cancel_and_errors(self):
        gate = threading.Event()
        self.start_server(FakeConverter(complete_event=gate))
        job = self.manager.submit({"input": str(self.mkv)})
        wait_until(lambda: self.manager.get_job(job["id"])["state"] == "running")

        code, out, err = self.run_cli("pause", job["id"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["state"], "paused")
        code, out, err = self.run_cli("resume", job["id"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["state"], "running")
        code, out, err = self.run_cli("cancel", job["id"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["state"], "cancelled")

        code, out, err = self.run_cli("status", "job_missing")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("HTTP 404", json.loads(err)["error"])

        code, out, err = self.run_cli("submit", str(self.mkv), "--tracks", "x")
        self.assertEqual(code, 1)
        self.assertIn("--tracks", json.loads(err)["error"])


if __name__ == "__main__":
    unittest.main()
