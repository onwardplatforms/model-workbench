from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from workbench.config import load_settings
from workbench.platform import Workbench

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "workbench" / "examples"

MODEL_API = {
    "id": "example-org/tiny-chat",
    "sha": "a" * 40,
    "pipeline_tag": "text-generation",
    "tags": ["transformers", "license:apache-2.0"],
    "cardData": {"license": "apache-2.0"},
    "gated": False,
    "config": {"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
    "safetensors": {"total": 494_000_000},
    "siblings": [{"rfilename": "config.json"}, {"rfilename": "model.safetensors"}],
}


def fake_hub(payload: dict | None = None, status: int = 200):
    calls: list[str] = []

    def fetch(url: str, headers: dict[str, str]):
        calls.append(url)
        return status, json.dumps(payload or MODEL_API).encode()

    fetch.calls = calls  # type: ignore[attr-defined]
    return fetch


class TempHome:
    def __init__(self, **env: str):
        self.path = Path(tempfile.mkdtemp(prefix="wb-test-"))
        self.env = {"WORKBENCH_HOME": str(self.path), "WORKBENCH_WORKER_INTERVAL": "0.1", **env}

    def settings(self, **extra: str):
        return load_settings(environ={**self.env, **extra})

    def workbench(self, runpod=None, **extra: str) -> Workbench:
        return Workbench(self.settings(**extra), runpod=runpod)

    def cleanup(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(base: str, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None, raw: bytes | None = None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    merged = {"Content-Type": "application/json", "X-Workbench": "1", **(headers or {})}
    req = urllib.request.Request(base + path, data=data, method=method, headers=merged)
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            text = response.read()
            if "json" not in (response.headers.get("Content-Type") or ""):
                return response.status, text
            return response.status, json.loads(text) if text else None
    except urllib.error.HTTPError as error:
        text = error.read()
        try:
            return error.code, json.loads(text)
        except json.JSONDecodeError:
            return error.code, text


def wait_for(predicate, timeout: float = 60.0, interval: float = 0.1):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met in time")


class RunningServer:
    """Starts the app (and optionally the gateway) plus the worker in this process."""

    def __init__(self, wb: Workbench, gateway: bool = False):
        from workbench.server import make_server

        self.wb = wb
        self.app = make_server(wb, "127.0.0.1", wb.settings.port, quiet=True)
        self.gateway = make_server(wb, "127.0.0.1", wb.settings.gateway_port, gateway_only=True, quiet=True) if gateway else None
        self.threads = [threading.Thread(target=self.app.serve_forever, daemon=True)]
        if self.gateway:
            self.threads.append(threading.Thread(target=self.gateway.serve_forever, daemon=True))

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        self.wb.start_worker()
        return self

    def __exit__(self, *exc):
        self.wb.stop_worker()
        self.app.shutdown()
        if self.gateway:
            self.gateway.shutdown()

    @property
    def base(self) -> str:
        return self.wb.settings.local_url
