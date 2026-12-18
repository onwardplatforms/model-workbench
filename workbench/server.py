"""HTTP server: the web app and JSON API, plus an optional runner-only gateway.

Security model
--------------
* The app binds to 127.0.0.1 by default and rejects requests whose Host header is not
  an allowed host (protects against DNS rebinding).
* State-changing API calls must carry ``X-Workbench: 1``. Browsers cannot add that
  header cross-site without a CORS preflight, which this server never approves.
* Runner endpoints require a per-run HMAC token. A token stops working when its run ends.
* The gateway port serves only runner endpoints and /api/health. Expose that port (not the
  app) through a tunnel when you use RunPod.
"""

from __future__ import annotations

import json
import mimetypes
import re
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from workbench import hf
from workbench.datasets import DatasetError
from workbench.demo import load_demo
from workbench.events import TERMINAL_STATUSES, EventError, verify_runner_token
from workbench.platform import ValidationError, Workbench
from workbench.providers.base import ProviderDisabled, ProviderError, TransientProviderError
from workbench.recipes import EXECUTORS

WEB_ROOT = Path(__file__).resolve().parent / "web"
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
MAX_ARTIFACT_BYTES = 200 * 1024 * 1024 * 1024


class HttpError(Exception):
    def __init__(self, status: int, message: str, issues: list | None = None):
        super().__init__(message)
        self.status = status
        self.issues = issues or []


Route = tuple[str, re.Pattern[str], Callable[..., Any]]


class Api:
    """Maps routes to Workbench calls. Returns plain data; the handler serializes it."""

    def __init__(self, wb: Workbench):
        self.wb = wb
        self.routes: list[Route] = []
        self.runner_routes: list[Route] = []
        add = self._add
        add("GET", r"/api/health", lambda h: {"ok": True})
        add("GET", r"/api/system", lambda h: wb.system())
        add("POST", r"/api/demo", self.demo)
        add("GET", r"/api/executors", lambda h: [item.describe() for item in EXECUTORS.values() if item.selectable])
        add("GET", r"/api/models", lambda h: wb.models())
        add("POST", r"/api/models", self.add_model)
        add("GET", r"/api/models/(?P<id>\w+)", lambda h, id: self._found(wb.model(id)))
        add("DELETE", r"/api/models/(?P<id>\w+)", lambda h, id: wb.delete_model(id) or {"ok": True})
        add("GET", r"/api/datasets", lambda h: wb.datasets.list())
        add("POST", r"/api/datasets", self.upload_dataset)
        add("POST", r"/api/datasets/import-hf", self.import_dataset)
        add("GET", r"/api/datasets/(?P<id>\w+)", lambda h, id: self._found(wb.datasets.get(id)))
        add("GET", r"/api/datasets/(?P<id>\w+)/items", self.dataset_items)
        add("GET", r"/api/suites", lambda h: wb.suites.list())
        add("POST", r"/api/suites", self.upload_suite)
        add("GET", r"/api/suites/(?P<id>\w+)", self.suite_detail)
        add("GET", r"/api/recipes", lambda h: wb.recipes.list())
        add("POST", r"/api/recipes", lambda h: wb.recipes.create(h.json()))
        add("GET", r"/api/recipes/(?P<id>\w+)", lambda h, id: self._found(wb.recipes.get(id)))
        add("PUT", r"/api/recipes/(?P<id>\w+)", lambda h, id: wb.recipes.update(id, h.json()))
        add("DELETE", r"/api/recipes/(?P<id>\w+)", lambda h, id: wb.recipes.delete(id) or {"ok": True})
        add("POST", r"/api/compatibility", self.compatibility)
        add("GET", r"/api/providers/runpod/gpus", self.gpus)
        add("GET", r"/api/runs", lambda h: wb.runs(h.query.get("kind")))
        add("POST", r"/api/runs", lambda h: wb.create_run(h.json()))
        add("GET", r"/api/runs/(?P<id>\w+)", lambda h, id: self._found(wb.run_detail(id)))
        add("POST", r"/api/runs/(?P<id>\w+)/stop", lambda h, id: wb.request_stop(id))
        add("POST", r"/api/runs/(?P<id>\w+)/publish", lambda h, id: wb.request_publication(id, h.json()))
        add("GET", r"/api/runs/(?P<id>\w+)/events", self.run_events)
        add("GET", r"/api/runs/(?P<id>\w+)/stream", self.run_stream)
        add("POST", r"/api/evaluations", lambda h: wb.create_evaluation(h.json()))
        add("GET", r"/api/evaluations", self.evaluations)
        add("GET", r"/api/deployments", lambda h: wb.deployments())
        add("POST", r"/api/deployments", lambda h: wb.create_deployment(h.json()))
        add("POST", r"/api/deployments/(?P<id>\w+)/stop", lambda h, id: wb.stop_deployment(id))
        add("POST", r"/api/deployments/(?P<id>\w+)/chat", lambda h, id: wb.chat(id, h.json()))
        add("GET", r"/api/resources", lambda h: wb.resources(h.query.get("untracked", "1") == "1"))
        add("POST", r"/api/resources/terminate", self.terminate_resource)
        runner = self._add_runner
        runner("POST", r"/api/runner/runs/(?P<id>\w+)/events", self.runner_events)
        runner("GET", r"/api/runner/runs/(?P<id>\w+)/bundle", self.runner_bundle)
        runner("GET", r"/api/runner/runs/(?P<id>\w+)/bootstrap", self.runner_bootstrap)
        runner("PUT", r"/api/runner/runs/(?P<id>\w+)/artifacts", self.runner_artifact)

    def _add(self, method: str, pattern: str, handler: Callable[..., Any]) -> None:
        self.routes.append((method, re.compile(f"^{pattern}$"), handler))

    def _add_runner(self, method: str, pattern: str, handler: Callable[..., Any]) -> None:
        self.runner_routes.append((method, re.compile(f"^{pattern}$"), handler))

    @staticmethod
    def _found(value: Any) -> Any:
        if value is None:
            raise HttpError(404, "Not found.")
        return value

    # ------------------------------------------------------------------ app
    def demo(self, h: "Handler") -> Any:
        body = h.json()
        return load_demo(self.wb, body.get("model") or None, bool(body.get("offline")))

    def add_model(self, h: "Handler") -> Any:
        body = h.json()
        return self.wb.add_model(str(body.get("repo") or ""), str(body.get("revision") or "main"), offline=bool(body.get("offline")))

    def upload_dataset(self, h: "Handler") -> Any:
        q = h.query
        return self.wb.datasets.create(q.get("name", ""), h.raw(MAX_UPLOAD_BYTES), filename=q.get("filename", "data.jsonl"),
                                       fmt=q.get("format") or None, eval_fraction=float(q.get("eval_fraction", "0.1")),
                                       source="upload", description=q.get("description", ""))

    def import_dataset(self, h: "Handler") -> Any:
        body = h.json()
        repo, filename = str(body.get("repo") or ""), str(body.get("file") or "")
        content = hf.download_dataset_file(repo, filename, str(body.get("revision") or "main"), token=self.wb.settings.hf_token)
        return self.wb.datasets.create(str(body.get("name") or repo.split("/")[-1]), content, filename=filename,
                                       fmt=body.get("format") or None, eval_fraction=float(body.get("eval_fraction", 0.1)),
                                       source=f"hf:{repo}/{filename}", description=str(body.get("description") or ""))

    def dataset_items(self, h: "Handler", id: str) -> Any:
        q = h.query
        try:
            return self.wb.datasets.items(id, q.get("split", "train"), int(q.get("offset", 0)), min(int(q.get("limit", 50)), 500), q.get("q", ""))
        except KeyError:
            raise HttpError(404, "Not found.") from None

    def upload_suite(self, h: "Handler") -> Any:
        q = h.query
        return self.wb.suites.create(q.get("name", ""), h.raw(MAX_UPLOAD_BYTES), filename=q.get("filename", "suite.jsonl"),
                                     description=q.get("description", ""))

    def suite_detail(self, h: "Handler", id: str) -> Any:
        suite = self._found(self.wb.suites.get(id))
        items = []
        with open(suite["path"], encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index >= 50:
                    break
                items.append(json.loads(line))
        return {**suite, "preview": items}

    def compatibility(self, h: "Handler") -> Any:
        body = h.json()
        return self.wb.compatibility(body.get("model_id"), body.get("recipe_id"), body.get("dataset_id"), str(body.get("provider") or "local"))

    def gpus(self, h: "Handler") -> Any:
        return self.wb.runpod.gpu_catalog(float(h.query.get("min_vram", 0) or 0))

    def run_events(self, h: "Handler", id: str) -> Any:
        types = [item for item in h.query.get("types", "").split(",") if item]
        return self.wb.events.events(id, int(h.query.get("after", 0)), min(int(h.query.get("limit", 5000)), 20000), types or None)

    def run_stream(self, h: "Handler", id: str) -> None:
        if not self.wb.run(id):
            raise HttpError(404, "Not found.")
        h.stream_events(id, int(h.query.get("after", 0)))

    def evaluations(self, h: "Handler") -> Any:
        sql = ("SELECT e.*, r.name AS run_name, r.kind AS run_kind, r.status AS run_status, m.repo AS model_repo,"
               " s.name AS suite_name, s.version AS suite_version FROM evaluations e JOIN runs r ON r.id=e.run_id"
               " LEFT JOIN models m ON m.id=e.model_id LEFT JOIN suites s ON s.id=e.suite_id")
        params: list[Any] = []
        if h.query.get("suite_id"):
            sql += " WHERE e.suite_id=?"
            params.append(h.query["suite_id"])
        rows = self.wb.db.all(sql + " ORDER BY e.created_at DESC LIMIT 1000", params)
        for row in rows:
            row.pop("samples", None)
        return rows

    def terminate_resource(self, h: "Handler") -> Any:
        body = h.json()
        self.wb.terminate_resource(str(body.get("provider") or ""), str(body.get("id") or ""), str(body.get("confirm") or ""))
        return {"ok": True}

    # ---------------------------------------------------------------- runner
    def _authorize_runner(self, h: "Handler", run_id: str) -> dict[str, Any]:
        token = h.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        run = self.wb.run(run_id)
        if not run or not verify_runner_token(self.wb.settings.runner_secret, run_id, token):
            raise HttpError(401, "Invalid runner token.")
        if run["status"] in TERMINAL_STATUSES:
            raise HttpError(409, "This run has ended; its runner token is no longer accepted.")
        return run

    def runner_events(self, h: "Handler", id: str) -> Any:
        self._authorize_runner(h, id)
        body = h.json()
        return self.wb.events.ingest(id, body.get("events") or [])

    def runner_bundle(self, h: "Handler", id: str) -> None:
        self._authorize_runner(h, id)
        h.send_bytes(200, self.wb.bundle(id), "application/gzip")

    def runner_bootstrap(self, h: "Handler", id: str) -> None:
        self._authorize_runner(h, id)
        h.send_bytes(200, self.wb.bootstrap_script().encode(), "text/x-python")

    def runner_artifact(self, h: "Handler", id: str) -> Any:
        self._authorize_runner(h, id)
        q = h.query
        length = int(h.headers.get("Content-Length") or -1)
        if length < 0 or length > MAX_ARTIFACT_BYTES:
            raise HttpError(411, "Content-Length is required.")
        return self.wb.receive_artifact(id, q.get("name", ""), q.get("sha256", ""), int(q.get("bytes", -1)), h.rfile, length)


class Handler(BaseHTTPRequestHandler):
    server_version = "ModelWorkbench/0.1"
    protocol_version = "HTTP/1.1"
    api: Api
    gateway_only = False
    allowed_hosts: set[str] = set()

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        sys.stderr.write("[http] %s %s\n" % (self.address_string(), fmt % args))

    # ------------------------------------------------------------ helpers
    @property
    def parsed(self) -> urllib.parse.SplitResult:
        return urllib.parse.urlsplit(self.path)

    @property
    def query(self) -> dict[str, str]:
        return {key: values[-1] for key, values in urllib.parse.parse_qs(self.parsed.query).items()}

    def raw(self, limit: int) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length > limit:
            raise HttpError(413, "The request is too large.")
        return self.rfile.read(length) if length else b""

    def json(self) -> dict[str, Any]:
        data = self.raw(MAX_JSON_BYTES)
        if not data:
            return {}
        try:
            value = json.loads(data)
        except json.JSONDecodeError:
            raise HttpError(400, "The request body is not valid JSON.") from None
        if not isinstance(value, dict):
            raise HttpError(400, "The request body must be a JSON object.")
        return value

    def send_bytes(self, status: int, data: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status: int, value: Any) -> None:
        extra = {"Cache-Control": "no-store"}
        if status >= 400:
            # The request body may be unread, so do not reuse this connection.
            extra["Connection"] = "close"
            self.close_connection = True
        self.send_bytes(status, json.dumps(value, default=str).encode(), "application/json", extra)

    def stream_events(self, run_id: str, after: int) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        wb = self.api.wb
        version = wb.broadcaster.version
        last_ping = time.time()
        try:
            while True:
                events = wb.events.events(run_id, after, 1000)
                for event in events:
                    after = event["seq"]
                    self.wfile.write(f"id: {after}\ndata: {json.dumps(event, default=str)}\n\n".encode())
                run = wb.run(run_id)
                state = {k: run[k] for k in ("status", "phase", "progress", "cost_usd", "best_step", "error", "heartbeat_at", "stop_requested_at")}
                self.wfile.write(f"event: run\ndata: {json.dumps(state)}\n\n".encode())
                self.wfile.flush()
                if run["status"] in TERMINAL_STATUSES and not events:
                    self.wfile.write(b"event: end\ndata: {}\n\n")
                    self.wfile.flush()
                    return
                version = wb.broadcaster.wait(version, 2.0)
                if time.time() - last_ping > 15:
                    self.wfile.write(b": ping\n\n")
                    last_ping = time.time()
        except (BrokenPipeError, ConnectionResetError):
            return

    # ------------------------------------------------------------ dispatch
    def _host_allowed(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
        return name in self.allowed_hosts

    def _dispatch(self) -> None:
        path = self.parsed.path
        try:
            is_runner = path.startswith("/api/runner/")
            if self.gateway_only and not (is_runner or path == "/api/health"):
                raise HttpError(404, "Not found.")
            if not self.gateway_only and not is_runner and not self._host_allowed():
                raise HttpError(421, "Unexpected Host header. Add the host to WORKBENCH_ALLOWED_HOSTS if this is intended.")
            if self.command in ("POST", "PUT", "DELETE") and not is_runner and self.headers.get("X-Workbench") != "1":
                raise HttpError(403, "Missing X-Workbench header.")
            routes = self.api.runner_routes if is_runner else self.api.routes
            if path.startswith("/api/"):
                for method, pattern, handler in routes:
                    match = pattern.match(path)
                    if match and method == self.command:
                        result = handler(self, **match.groupdict())
                        if result is not None:  # streaming handlers write their own response
                            self.send_json(200, result)
                        return
                raise HttpError(404, "Not found.")
            if self.command not in ("GET", "HEAD"):
                raise HttpError(405, "Method not allowed.")
            self._static(path)
        except HttpError as error:
            self.send_json(error.status, {"error": str(error), "issues": error.issues})
        except ValidationError as error:
            self.send_json(400, {"error": str(error), "issues": error.issues})
        except DatasetError as error:
            self.send_json(400, {"error": str(error), "issues": [{"field": "file", "message": text} for text in error.errors]})
        except hf.HubError as error:
            self.send_json(400, {"error": str(error)})
        except (EventError, ValueError) as error:
            self.send_json(400, {"error": str(error)})
        except KeyError:
            self.send_json(404, {"error": "Not found."})
        except ProviderDisabled as error:
            self.send_json(409, {"error": str(error)})
        except TransientProviderError as error:
            self.send_json(503, {"error": f"The provider is temporarily unavailable: {error}"})
        except ProviderError as error:
            self.send_json(502, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:  # pragma: no cover - last resort
            traceback.print_exc()
            self.send_json(500, {"error": f"Internal error: {type(error).__name__}"})

    def _static(self, path: str) -> None:
        if self.gateway_only:
            raise HttpError(404, "Not found.")
        relative = "index.html" if path in ("/", "") or not path.startswith("/static/") else path[len("/static/"):]
        target = (WEB_ROOT / relative).resolve()
        if WEB_ROOT.resolve() not in target.parents or not target.is_file():
            raise HttpError(404, "Not found.")
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript",):
            content_type += "; charset=utf-8"
        self.send_bytes(200, target.read_bytes(), content_type, {
            "Cache-Control": "no-cache",
            "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'",
            "X-Frame-Options": "DENY",
        })

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = _dispatch  # type: ignore[assignment]


def make_server(wb: Workbench, host: str, port: int, *, gateway_only: bool = False, quiet: bool = False) -> ThreadingHTTPServer:
    allowed = {"127.0.0.1", "localhost", "[::1]", *(item.lower() for item in wb.settings.allowed_hosts)}
    if host not in ("0.0.0.0", "::", ""):
        allowed.add(host.lower())
    handler = type("BoundHandler", (Handler,), {"api": Api(wb), "gateway_only": gateway_only, "allowed_hosts": allowed})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    server.quiet = quiet  # type: ignore[attr-defined]
    return server


def serve(wb: Workbench, *, quiet: bool = False, with_worker: bool = True) -> None:
    settings = wb.settings
    app = make_server(wb, settings.host, settings.port, quiet=quiet)
    threads = [threading.Thread(target=app.serve_forever, name="app", daemon=True)]
    gateway = None
    if settings.gateway_port:
        gateway = make_server(wb, settings.host if settings.host != "127.0.0.1" else "127.0.0.1", settings.gateway_port,
                              gateway_only=True, quiet=quiet)
        threads.append(threading.Thread(target=gateway.serve_forever, name="gateway", daemon=True))
    for thread in threads:
        thread.start()
    if with_worker:
        wb.start_worker()
    print(f"Model Workbench is running at {settings.local_url}", flush=True)
    if gateway:
        print(f"Runner gateway (for remote pods) on port {settings.gateway_port}", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\nShutting down. Running jobs keep going and are picked up on the next start.", flush=True)
    finally:
        wb.stop_worker()
        app.shutdown()
        if gateway:
            gateway.shutdown()
