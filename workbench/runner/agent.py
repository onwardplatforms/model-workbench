"""Runner agent: wraps one trainer process and delivers its events durably.

* Parses ``@@wb`` protocol lines from the trainer's stdout; other lines become logs.
* Numbers every event and appends it to an on-disk spool before sending, so nothing is
  lost if the control plane is briefly unreachable.
* Sends unacknowledged events in order and retries with backoff until acknowledged.
* In upload mode (remote pods) it uploads each artifact file and waits for the server
  to verify its SHA-256 before the artifact event is sent.
* When the control plane asks for a stop, it sends SIGTERM to the trainer, then SIGKILL
  after a grace period. SIGTERM/SIGINT sent to the agent are forwarded the same way.

Usage: python -m workbench.runner.agent --api URL --run ID --workdir DIR [--upload] -- <trainer command>
The runner token is read from the WB_TOKEN environment variable.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from workbench.runner.protocol import parse  # noqa: E402

USER_AGENT = "model-workbench-runner/0.1"
IMMEDIATE = {"phase", "checkpoint", "evaluation", "selection", "artifact", "completed", "failed", "cancelled"}
TERMINAL = {"completed", "failed", "cancelled"}
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}


class Agent:
    def __init__(self, api: str, run_id: str, token: str, workdir: Path, command: list[str], *, upload: bool = False,
                 output_dir: Path | None = None, heartbeat_seconds: float = 30.0, stop_grace_seconds: float = 90.0,
                 flush_timeout: float = 600.0, retry_base: float = 0.5):
        self.api = api.rstrip("/")
        self.run_id = run_id
        self.token = token
        self.workdir = workdir
        self.command = command
        self.upload = upload
        self.output_dir = output_dir or workdir / "output"
        self.heartbeat_seconds = heartbeat_seconds
        self.stop_grace_seconds = stop_grace_seconds
        self.flush_timeout = flush_timeout
        self.retry_base = retry_base
        self.spool_path = workdir / "events.jsonl"
        self.lock = threading.Condition()
        self.pending: deque[dict[str, Any]] = deque()
        self.seq = 0
        self.acked = 0
        self.terminal_seen = False
        self.stop_requested_at: float | None = None
        self.process: subprocess.Popen[str] | None = None
        self.recent_lines: deque[str] = deque(maxlen=30)
        self.closed = False
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._restore_spool()

    # ---------------------------------------------------------------- spool
    def _restore_spool(self) -> None:
        if not self.spool_path.exists():
            return
        ack_path = self.workdir / "events.ack"
        self.acked = int(ack_path.read_text() or 0) if ack_path.exists() else 0
        for line in self.spool_path.read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            self.seq = max(self.seq, event["seq"])
            if event["type"] in TERMINAL:
                self.terminal_seen = True
            if event["seq"] > self.acked:
                self.pending.append(event)

    def record(self, kind: str, payload: dict[str, Any] | None = None, ts: float | None = None) -> None:
        with self.lock:
            if self.terminal_seen:
                return  # the server closes a run's token once it ends, so nothing after it could be delivered
            self.seq += 1
            event = {"seq": self.seq, "type": kind, "ts": ts or time.time(), "payload": payload or {}}
            with self.spool_path.open("a") as handle:
                handle.write(json.dumps(event) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.pending.append(event)
            if kind in TERMINAL:
                self.terminal_seen = True
            if kind in IMMEDIATE:
                self.lock.notify_all()

    # --------------------------------------------------------------- transport
    def _request(self, method: str, path: str, data: bytes | None, content_type: str = "application/json") -> dict[str, Any]:
        request = urllib.request.Request(
            self.api + path, data=data, method=method,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": content_type, "User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
            return json.loads(body) if body else {}

    def _with_retries(self, operation, describe: str, deadline_seconds: float = 3600.0):
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                return operation()
            except urllib.error.HTTPError as error:
                retry = error.code in RETRYABLE_STATUS
                detail = error.read()[:300].decode(errors="replace")
                error.close()
                if not retry:
                    raise RuntimeError(f"{describe} was rejected (HTTP {error.code}): {detail}") from None
            except (OSError, TimeoutError):
                pass
            attempt += 1
            if time.monotonic() - started > deadline_seconds:
                raise TimeoutError(f"{describe} kept failing for {deadline_seconds:.0f} seconds")
            time.sleep(min(30.0, self.retry_base * 2 ** min(attempt, 6)) * random.uniform(0.75, 1.25))

    def send_pending(self) -> None:
        with self.lock:
            batch = list(self.pending)[:200]
        if not batch:
            return
        body = json.dumps({"events": batch}).encode()
        result = self._with_retries(lambda: self._request("POST", f"/api/runner/runs/{self.run_id}/events", body), "sending events")
        ack = int(result.get("ack", 0))
        with self.lock:
            while self.pending and self.pending[0]["seq"] <= ack:
                self.pending.popleft()
            self.acked = max(self.acked, ack)
            (self.workdir / "events.ack").write_text(str(self.acked))
            self.lock.notify_all()
        if result.get("stop"):
            self.request_stop("the control plane asked the run to stop")

    def upload_artifact(self, payload: dict[str, Any]) -> None:
        path = (self.output_dir / payload["name"]).resolve()
        if self.output_dir.resolve() not in path.parents:
            raise RuntimeError(f"artifact outside output folder: {payload['name']}")
        query = urllib.parse.urlencode({"name": payload["name"], "sha256": payload["sha256"], "bytes": payload["bytes"]})

        def put() -> dict[str, Any]:
            request = urllib.request.Request(
                f"{self.api}/api/runner/runs/{self.run_id}/artifacts?{query}", data=path.open("rb"), method="PUT",
                headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/octet-stream",
                         "Content-Length": str(path.stat().st_size), "User-Agent": USER_AGENT},
            )
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    return json.loads(response.read() or b"{}")
            finally:
                request.data.close()  # type: ignore[union-attr]

        self._with_retries(put, f"uploading {payload['name']}", deadline_seconds=1800)

    def sender_loop(self) -> None:
        last_heartbeat = time.monotonic()
        while not self.closed:
            with self.lock:
                self.lock.wait(timeout=1.0)
            if time.monotonic() - last_heartbeat >= self.heartbeat_seconds and not self.terminal_seen:
                self.record("heartbeat")
                last_heartbeat = time.monotonic()
            try:
                self.send_pending()
            except Exception as error:  # keep the trainer running; delivery resumes on the next pass
                print(f"[agent] event delivery failed: {error}", file=sys.stderr, flush=True)
                time.sleep(5)
            self._enforce_stop_grace()

    # ------------------------------------------------------------------ control
    def request_stop(self, reason: str) -> None:
        if self.stop_requested_at is not None:
            return
        self.stop_requested_at = time.monotonic()
        self.record("log", {"message": f"Stopping: {reason}", "level": "warning"})
        self._signal(signal.SIGTERM)

    def _signal(self, sig: int) -> None:
        if self.process and self.process.poll() is None:
            try:
                if sys.platform != "win32":
                    os.killpg(self.process.pid, sig)
                else:
                    self.process.send_signal(sig)
            except ProcessLookupError:
                pass

    def _enforce_stop_grace(self) -> None:
        if self.stop_requested_at and time.monotonic() - self.stop_requested_at > self.stop_grace_seconds:
            self._signal(signal.SIGKILL if sys.platform != "win32" else signal.SIGTERM)

    def handle_line(self, line: str, log_handle) -> None:
        log_handle.write(line)
        log_handle.flush()
        event = parse(line.rstrip("\n"))
        if event is None:
            text = line.rstrip()
            if text:
                self.recent_lines.append(text)
                self.record("log", {"message": text[:2000]})
            return
        kind, payload = event["type"], event.get("payload") or {}
        if kind == "artifact" and self.upload:
            try:
                self.upload_artifact(payload)
            except Exception as error:
                self.record("log", {"message": f"Artifact upload failed for {payload.get('name')}: {error}", "level": "error"})
                return
        self.record(kind, payload, event.get("ts"))

    def run(self) -> int:
        environment = {**os.environ, "WB_OUTPUT_DIR": str(self.output_dir)}
        environment.pop("WB_TOKEN", None)  # the trainer never needs the runner token
        sender = threading.Thread(target=self.sender_loop, name="event-sender", daemon=True)
        sender.start()
        if self.terminal_seen:
            # Restarted after the trainer already finished: only deliver what is left.
            return self.finish(0)
        self.record("phase", {"phase": "starting", "progress": 0.0})
        with (self.workdir / "trainer.log").open("a") as log_handle:
            self.process = subprocess.Popen(
                self.command, cwd=self.workdir, env=environment, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                start_new_session=sys.platform != "win32",
            )
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self.handle_line(line, log_handle)
            code = self.process.wait()
        return self.finish(code)

    def finish(self, code: int) -> int:
        if not self.terminal_seen:
            if self.stop_requested_at is not None:
                self.record("cancelled", {"reason": "stopped by request"})
            elif code == 0:
                self.record("failed", {"error": "The trainer exited without reporting completion."})
            else:
                tail = "\n".join(list(self.recent_lines)[-12:])
                self.record("failed", {"error": f"The trainer exited with code {code}.\n{tail}".strip()})
        deadline = time.monotonic() + self.flush_timeout
        with self.lock:
            self.lock.notify_all()
        while time.monotonic() < deadline:
            with self.lock:
                if not self.pending:
                    break
                self.lock.wait(timeout=1.0)
        self.closed = True
        with self.lock:
            undelivered = len(self.pending)
        if undelivered:
            print(f"[agent] {undelivered} event(s) were not acknowledged; they remain in {self.spool_path}", file=sys.stderr)
            return 3
        return 0 if code == 0 else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: agent.py [options] -- <trainer command>", file=sys.stderr)
        return 2
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--upload", action="store_true", help="upload artifacts (remote machines)")
    parser.add_argument("--heartbeat", type=float, default=30.0)
    parser.add_argument("--flush-timeout", type=float, default=600.0)
    options = parser.parse_args(argv[:split])
    token = os.environ.get("WB_TOKEN", "")
    if not token:
        print("WB_TOKEN is not set", file=sys.stderr)
        return 2
    agent = Agent(options.api, options.run, token, Path(options.workdir), argv[split + 1:], upload=options.upload,
                  output_dir=Path(options.output_dir) if options.output_dir else None,
                  heartbeat_seconds=options.heartbeat, flush_timeout=options.flush_timeout)

    def forward(signum, _frame):
        agent.request_stop(f"the runner received signal {signum}")

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    return agent.run()


if __name__ == "__main__":
    raise SystemExit(main())
