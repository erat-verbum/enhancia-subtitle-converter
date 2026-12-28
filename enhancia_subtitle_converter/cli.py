"""Command-line entry point: worker server and thin HTTP client."""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import os
import signal
import sys
import threading
import urllib.error
import urllib.request

from .api import make_server
from .config import Config, ensure_runtime_dirs
from .jobs import JobManager


def _request(base_url: str, method: str, path: str, payload=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        base_url.rstrip("/") + path, data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            body = response.read()
            return response.status, json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
            try:
                detail = json.loads(body).get("error", body.decode("utf-8", "replace"))
            except Exception:
                detail = body.decode("utf-8", "replace")
        finally:
            exc.close()
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"request failed: {exc.reason}") from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise RuntimeError(f"request failed: {exc}") from exc


def _parse_csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    items = [part.strip() for part in value.split(",") if part.strip()]
    return items


def _submit_payload(args) -> dict:
    payload: dict = {"input": args.input}
    if args.output is not None:
        payload["output"] = args.output
    options: dict = {}
    langs = _parse_csv(args.langs)
    if langs is not None:
        options["langs"] = langs
    if args.tracks is not None:
        tracks = _parse_csv(args.tracks)
        try:
            options["tracks"] = [int(x) for x in (tracks or [])]
        except ValueError as exc:
            raise ValueError("--tracks must be comma-separated integers") from exc
    for flag, key in (
        (args.all_languages, "all_languages"),
        (args.keep_non_western, "keep_non_western"),
        (args.save_srts, "save_srts"),
        (args.no_mux, "no_mux"),
        (args.no_nocr_italics, "no_nocr_italics"),
        (args.no_consensus, "no_consensus"),
    ):
        if flag:
            options[key] = True
    if args.workers is not None:
        options["workers"] = args.workers
    if options:
        payload["options"] = options
    return payload


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="enhancia-subtitle-converter")
    ap.add_argument(
        "--url",
        default=os.getenv("WORKER_URL") or "http://127.0.0.1:8080",
        help="worker API base URL",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the worker and HTTP API")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)

    submit = sub.add_parser("submit", help="submit one MKV conversion job")
    submit.add_argument("input")
    submit.add_argument("-o", "--output", default=None)
    submit.add_argument("--langs", default=None)
    submit.add_argument("--tracks", default=None)
    submit.add_argument("--all-languages", action="store_true")
    submit.add_argument("--keep-non-western", action="store_true")
    submit.add_argument("--save-srts", action="store_true")
    submit.add_argument("--no-mux", action="store_true")
    submit.add_argument("--no-nocr-italics", action="store_true")
    submit.add_argument("--no-consensus", action="store_true")
    submit.add_argument("--workers", type=int, default=None)

    sub.add_parser("list", help="list jobs")
    for name in ("status", "pause", "suspend", "resume", "cancel", "delete"):
        cmd = sub.add_parser(name, help=f"{name} a job")
        cmd.add_argument("job_id")
    return ap


def _run_client(args) -> int:
    base = args.url
    try:
        if args.command == "submit":
            try:
                payload = _submit_payload(args)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
            _status, data = _request(base, "POST", "/jobs", payload)
        elif args.command == "list":
            _status, data = _request(base, "GET", "/jobs")
        elif args.command == "status":
            _status, data = _request(base, "GET", f"/jobs/{args.job_id}")
        elif args.command in ("pause", "suspend", "resume", "cancel"):
            _status, data = _request(
                base, "POST", f"/jobs/{args.job_id}/{args.command}"
            )
        elif args.command == "delete":
            _status, data = _request(base, "DELETE", f"/jobs/{args.job_id}")
            if data is None:
                data = {"deleted": True}
        else:  # pragma: no cover - argparse enforces subcommands
            raise RuntimeError(f"unknown command: {args.command}")
    except RuntimeError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(data, ensure_ascii=False))
    return 0


def _run_server(args) -> int:
    config = Config()
    changes = {}
    if args.host is not None:
        changes["host"] = args.host
    if args.port is not None:
        changes["port"] = args.port
    if changes:
        config = dataclasses.replace(config, **changes)
    ensure_runtime_dirs(config)
    manager = JobManager(config)
    server = make_server(config.host, config.port, manager)
    manager.start()

    def stop_handler(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        manager.close()
        server.server_close()
    return 0


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _run_server(args)
    return _run_client(args)
