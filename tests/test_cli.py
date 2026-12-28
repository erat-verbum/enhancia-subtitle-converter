"""Tests for the thin CLI client against the real API server."""
import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from enhancia_subtitle_converter import cli
from enhancia_subtitle_converter.api import make_server
from enhancia_subtitle_converter.config import Config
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

    def test_run_server_closes_manager_and_server_on_exit(self):
        server = mock.Mock()
        manager = mock.Mock()
        args = mock.Mock(host=None, port=None)
        with mock.patch.object(cli, "Config") as config_cls, \
                mock.patch.object(cli, "ensure_runtime_dirs"), \
                mock.patch.object(cli, "JobManager", return_value=manager), \
                mock.patch.object(cli, "make_server", return_value=server), \
                mock.patch.object(cli.signal, "signal"):
            config_cls.return_value = mock.Mock()
            self.assertEqual(cli._run_server(args), 0)
        manager.start.assert_called_once_with()
        manager.close.assert_called_once_with()
        server.server_close.assert_called_once_with()

    def test_environment_defaults_and_client_transport_errors(self):
        with mock.patch.dict(
            os.environ,
            {
                "WORKER_STATE_DIR": "",
                "WORKER_PORT": "9090",
                "WORKER_DEFAULT_WORKERS": "3",
                "WORKER_URL": "",
            },
        ):
            config = Config()
            self.assertEqual(config.state_dir, Path("/state"))
            self.assertEqual(config.port, 9090)
            self.assertEqual(config.default_workers, 3)
            args = cli._build_parser().parse_args(["list"])
            self.assertEqual(args.url, "http://127.0.0.1:8080")
        with mock.patch.dict(os.environ, {"WORKER_URL": "http://worker:9999"}):
            args = cli._build_parser().parse_args(["list"])
            self.assertEqual(args.url, "http://worker:9999")

        class BadResponse:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b"not json"

        with mock.patch("urllib.request.urlopen", return_value=BadResponse()):
            with self.assertRaisesRegex(RuntimeError, "request failed"):
                cli._request("http://worker", "GET", "/jobs")
        with mock.patch(
            "urllib.request.urlopen", side_effect=ConnectionResetError("reset")
        ):
            with self.assertRaisesRegex(RuntimeError, "request failed"):
                cli._request("http://worker", "GET", "/jobs")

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
        code, out, err = self.run_cli("suspend", job["id"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["state"], "suspended")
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
