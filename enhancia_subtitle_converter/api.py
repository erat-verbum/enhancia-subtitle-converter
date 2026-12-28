"""HTTP control API for the subtitle worker (standard library only)."""
from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .errors import ConflictError, NotFoundError, ValidationError
from .jobs import JobManager


class WorkerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, manager: JobManager):
        super().__init__(server_address, JobRequestHandler)
        self.manager = manager


class JobRequestHandler(BaseHTTPRequestHandler):
    server: WorkerServer
    server_version = "enhancia-subtitle-converter"

    def log_message(self, fmt, *args):  # keep worker logs focused
        return

    def _json_body(self):
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValidationError("request body is required")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValidationError("invalid Content-Length") from exc
        if length <= 0:
            raise ValidationError("request body is required")
        if length > 10 * 1024 * 1024:
            raise ValidationError("request body too large")
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("request body must be valid JSON") from exc

    def _send_json(self, status: int, payload) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_empty(self, status: int) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _segments(self) -> list[str]:
        path = urllib.parse.urlsplit(self.path).path
        return [urllib.parse.unquote(part) for part in path.split("/") if part]

    def _handle(self, method: str) -> None:
        manager = self.server.manager
        try:
            parts = self._segments()
            if method == "GET" and parts == ["health"]:
                self._send_json(200, {"status": "ok"})
                return
            if parts == ["jobs"]:
                if method == "POST":
                    record = manager.submit(self._json_body())
                    self._send_json(201, record)
                    return
                if method == "GET":
                    self._send_json(200, manager.list_jobs())
                    return
                self._send_json(405, {"error": "method not allowed"})
                return

            if len(parts) == 2 and parts[0] == "jobs":
                job_id = parts[1]
                if method == "GET":
                    self._send_json(200, manager.get_job(job_id))
                    return
                if method == "DELETE":
                    manager.delete(job_id)
                    self._send_empty(204)
                    return
                self._send_json(405, {"error": "method not allowed"})
                return

            if len(parts) == 3 and parts[0] == "jobs":
                job_id, action = parts[1], parts[2]
                if method != "POST":
                    self._send_json(405, {"error": "method not allowed"})
                    return
                if action == "pause":
                    self._send_json(200, manager.pause(job_id))
                    return
                if action == "suspend":
                    self._send_json(200, manager.suspend(job_id))
                    return
                if action == "resume":
                    self._send_json(200, manager.resume(job_id))
                    return
                if action == "cancel":
                    self._send_json(200, manager.cancel(job_id))
                    return

            raise NotFoundError("not found")
        except ValidationError as exc:
            self._send_json(400, {"error": str(exc)})
        except NotFoundError as exc:
            self._send_json(404, {"error": str(exc)})
        except ConflictError as exc:
            self._send_json(409, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001
            self._send_json(500, {"error": str(exc)})

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_DELETE(self):
        self._handle("DELETE")


def make_server(host: str, port: int, manager: JobManager) -> WorkerServer:
    return WorkerServer((host, port), manager)
