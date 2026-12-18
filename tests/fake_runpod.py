"""An in-memory stand-in for the RunPod REST v2 API.

With ``execute=True`` a created pod really runs its start command (``args``) as a local
process with the pod's environment, so tests exercise the same bootstrap a real pod runs.
No network calls are made and nothing is billed.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import uuid

CATALOG = {"gpus": [
    {"id": "NVIDIA RTX A4000", "name": "RTX A4000", "memory": 16, "availability": "HIGH", "secure": True,
     "price": {"secure": 0.25, "community": 0.17}, "maxCount": {"secure": 4}},
    {"id": "NVIDIA A100 80GB PCIe", "name": "A100 80GB", "memory": 80, "availability": "LOW", "secure": True,
     "price": {"secure": 1.64}, "maxCount": {"secure": 8}},
    {"id": "NVIDIA H200", "name": "H200", "memory": 141, "availability": "NONE", "secure": True, "price": {"secure": 3.99}},
]}


class FakeRunpod:
    def __init__(self, execute: bool = False, home: str = "", flaky: int = 0):
        self.execute = execute
        self.home = home
        self.flaky = flaky
        self.pods: dict[str, dict] = {}
        self.processes: dict[str, subprocess.Popen] = {}
        self.requests: list[tuple[str, str, dict | None, dict[str, str]]] = []

    def __call__(self, method: str, url: str, headers: dict[str, str], body: bytes | None):
        payload = json.loads(body) if body else None
        path = url.split("/v2", 1)[1]
        self.requests.append((method, path, payload, headers))
        if self.flaky > 0:
            self.flaky -= 1
            return 503, {"Retry-After": "0"}, b"busy"
        if method == "GET" and path.startswith("/catalog/gpus"):
            return 200, {}, json.dumps(CATALOG).encode()
        if method == "GET" and path == "/pods":
            return 200, {}, json.dumps({"pods": list(self.pods.values())}).encode()
        if method == "POST" and path == "/pods":
            pod_id = uuid.uuid4().hex[:14]
            pod = {"id": pod_id, "name": payload["name"], "desiredStatus": "RUNNING", "costPerHr": 0.25,
                   "gpu": payload["gpu"], "image": payload["image"], "runtime": {"uptimeInSeconds": 1}}
            self.pods[pod_id] = pod
            if self.execute:
                env = {**os.environ, **payload["env"], "HOME": self.home, "TMPDIR": self.home}
                env.pop("PYTHONPATH", None)  # a pod only has what the bundle brings
                self.processes[pod_id] = subprocess.Popen(
                    ["sh", "-c", payload["args"]],
                    env=env, cwd=self.home, stdout=open(os.path.join(self.home, f"pod-{pod_id}.log"), "w"),
                    stderr=subprocess.STDOUT, start_new_session=True)
            return 201, {}, json.dumps(pod).encode()
        if path.startswith("/pods/"):
            parts = path.split("/")
            pod_id = parts[2]
            pod = self.pods.get(pod_id)
            if pod is None:
                return 404, {}, b'{"error":"not found"}'
            if method == "GET":
                process = self.processes.get(pod_id)
                if process and process.poll() is not None and pod["desiredStatus"] == "RUNNING":
                    pod["desiredStatus"] = "EXITED"
                return 200, {}, json.dumps(pod).encode()
            if method == "POST" and parts[-1] == "action":
                pod["desiredStatus"] = "EXITED"
                self._kill(pod_id)
                return 200, {}, json.dumps(pod).encode()
            if method == "DELETE":
                self._kill(pod_id)
                del self.pods[pod_id]
                return 204, {}, b""
        return 404, {}, b"{}"

    def _kill(self, pod_id: str) -> None:
        process = self.processes.get(pod_id)
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    def close(self) -> None:
        for pod_id in list(self.processes):
            self._kill(pod_id)
