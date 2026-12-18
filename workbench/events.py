"""The runner event contract (``workbench.events/v1``) and its ingestion.

Every executor reports through the same normalized stream, whether it runs on this
computer or on a RunPod pod. The runner agent numbers events from 1 and retries until
they are acknowledged; ingestion is idempotent on (run, sequence), so a retried or
duplicated delivery never applies twice.

Event types and their payloads:

``phase``        {"phase": str, "progress": 0..1, "message"?: str}
``log``          {"message": str, "level"?: "info"|"warning"|"error"}
``metric``       {"step": int, "epoch"?: float, "values": {name: number}}
``resource``     {"device": str, ...}  telemetry such as GPU name and memory
``heartbeat``    {}
``checkpoint``   {"step": int, "path": str (relative to the run output), "eval_loss"?: float}
``evaluation``   {"target": "base"|"checkpoint:<step>"|"final"|..., "step"?: int,
                  "suite_digest"?: str, "metrics": {...}, "samples"?: [...]}
``selection``    {"best_step": int, "metric": str, "value": number}
``artifact``     {"name": str (relative path), "kind": str, "bytes": int, "sha256": str}
``completed``    {"summary"?: {...}}
``failed``       {"error": str}
``cancelled``    {"reason"?: str}
"""

from __future__ import annotations

import hashlib
import hmac
import threading
from pathlib import Path
from typing import Any

from workbench.db import Database
from workbench.util import dumps, new_id, now, sha256_file

PROTOCOL = "workbench.events/v1"
EVENT_TYPES = {
    "phase", "log", "metric", "resource", "heartbeat", "checkpoint", "evaluation",
    "selection", "artifact", "completed", "failed", "cancelled",
}
TERMINAL_EVENTS = {"completed": "completed", "failed": "failed", "cancelled": "cancelled"}
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
MAX_PAYLOAD_BYTES = 256 * 1024


class EventError(ValueError):
    pass


# ------------------------------------------------------------------- runner tokens

def runner_token(secret: str, run_id: str) -> str:
    return hmac.new(secret.encode(), f"run:{run_id}".encode(), hashlib.sha256).hexdigest()


def verify_runner_token(secret: str, run_id: str, presented: str | None) -> bool:
    if not presented:
        return False
    return hmac.compare_digest(runner_token(secret, run_id), presented)


# ---------------------------------------------------------------------- broadcast

class Broadcaster:
    """Wakes server-sent-event streams when new events arrive in this process."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self.version = 0

    def notify(self) -> None:
        with self._condition:
            self.version += 1
            self._condition.notify_all()

    def wait(self, since: int, timeout: float) -> int:
        with self._condition:
            if self.version == since:
                self._condition.wait(timeout)
            return self.version


# ---------------------------------------------------------------------- ingestion

def safe_output_path(output_dir: Path, relative: str) -> Path:
    relative = str(relative or "").replace("\\", "/")
    if not relative or relative.startswith("/") or any(part in ("..", "") for part in relative.split("/")):
        raise EventError(f"invalid artifact path '{relative}'")
    path = (output_dir / relative).resolve()
    if output_dir.resolve() not in path.parents:
        raise EventError(f"artifact path escapes the run folder: '{relative}'")
    return path


class EventIngestor:
    def __init__(self, db: Database, runs_dir: Path, broadcaster: Broadcaster | None = None):
        self.db = db
        self.runs_dir = runs_dir
        self.broadcaster = broadcaster or Broadcaster()

    def output_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id / "output"

    def ingest(self, run_id: str, events: list[dict[str, Any]]) -> dict[str, Any]:
        run = self.db.one("SELECT * FROM runs WHERE id=?", (run_id,))
        if not run:
            raise KeyError(run_id)
        if not isinstance(events, list):
            raise EventError("events must be a list")
        applied = 0
        with self.db.transaction() as tx:
            for event in sorted(events, key=lambda item: int(item.get("seq", 0)) if isinstance(item, dict) else 0):
                if self._apply(tx, run, event):
                    applied += 1
            # Acknowledge the highest contiguous sequence we hold.
            last = run["last_seq"]
            while tx.execute("SELECT 1 FROM events WHERE run_id=? AND seq=?", (run_id, last + 1)).fetchone():
                last += 1
            tx.execute("UPDATE runs SET last_seq=?, heartbeat_at=? WHERE id=?", (last, now(), run_id))
        if applied:
            self.broadcaster.notify()
        current = self.db.one("SELECT status, stop_requested_at FROM runs WHERE id=?", (run_id,))
        return {"ack": last, "applied": applied, "stop": bool(current and current["stop_requested_at"])}

    def _apply(self, tx, run: dict[str, Any], event: dict[str, Any]) -> bool:
        if not isinstance(event, dict):
            raise EventError("each event must be an object")
        try:
            seq = int(event["seq"])
        except (KeyError, TypeError, ValueError):
            raise EventError("each event needs an integer 'seq'") from None
        kind = str(event.get("type", ""))
        if seq < 1:
            raise EventError("'seq' starts at 1")
        if kind not in EVENT_TYPES:
            raise EventError(f"unknown event type '{kind}'")
        payload = event.get("payload") or {}
        if not isinstance(payload, dict):
            raise EventError("'payload' must be an object")
        encoded = dumps(payload)
        if len(encoded) > MAX_PAYLOAD_BYTES:
            raise EventError("event payload is too large")
        timestamp = float(event.get("ts") or now())
        inserted = tx.execute(
            "INSERT OR IGNORE INTO events (run_id,seq,type,ts,received_at,payload) VALUES (?,?,?,?,?,?)",
            (run["id"], seq, kind, timestamp, now(), encoded),
        ).rowcount
        if not inserted:
            return False
        current = tx.execute("SELECT status, started_at FROM runs WHERE id=?", (run["id"],)).fetchone()
        status = current["status"]
        if status in TERMINAL_STATUSES:
            return True  # late events are kept for the record but do not reopen a run
        updates: dict[str, Any] = {}
        if status in ("queued", "starting"):
            updates["status"] = "running"
            if not current["started_at"]:
                updates["started_at"] = now()
        if kind == "phase":
            updates["phase"] = str(payload.get("phase") or "")[:64]
            if payload.get("progress") is not None:
                updates["progress"] = max(0.0, min(1.0, float(payload["progress"])))
        elif kind == "checkpoint":
            step = int(payload["step"])
            tx.execute(
                "INSERT INTO checkpoints (run_id,step,path,eval_loss,created_at) VALUES (?,?,?,?,?)"
                " ON CONFLICT(run_id,step) DO UPDATE SET path=excluded.path, eval_loss=COALESCE(excluded.eval_loss, checkpoints.eval_loss)",
                (run["id"], step, str(payload.get("path") or f"checkpoint-{step}"), payload.get("eval_loss"), now()),
            )
        elif kind == "evaluation":
            target = str(payload.get("target") or "final")[:64]
            metrics = payload.get("metrics") or {}
            step = payload.get("step")
            snapshot = run["snapshot"] or {}
            evaluated = snapshot.get("target") or {}
            tx.execute(
                "INSERT INTO evaluations (id,run_id,target,model_id,source_run_id,checkpoint_step,suite_id,suite_digest,metrics,samples,created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(run_id,target) DO UPDATE SET metrics=excluded.metrics, samples=excluded.samples",
                (new_id(), run["id"], target, run["model_id"], evaluated.get("run_id") or (run["id"] if run["kind"] == "train" else None),
                 step if step is not None else evaluated.get("step"), run["suite_id"],
                 payload.get("suite_digest") or (snapshot.get("suite") or {}).get("digest"),
                 dumps(metrics), dumps((payload.get("samples") or [])[:200]), now()),
            )
            if step is not None and run["kind"] == "train" and "score" in metrics:
                tx.execute("UPDATE checkpoints SET score=? WHERE run_id=? AND step=?", (float(metrics["score"]), run["id"], int(step)))
        elif kind == "selection":
            best = int(payload["best_step"])
            tx.execute("UPDATE checkpoints SET is_best=(step=?) WHERE run_id=?", (best, run["id"]))
            updates["best_step"] = best
        elif kind == "artifact":
            name = str(payload.get("name") or "")
            path = safe_output_path(self.output_dir(run["id"]), name)
            verified = path.is_file() and path.stat().st_size == int(payload.get("bytes", -1)) and sha256_file(path) == payload.get("sha256")
            tx.execute(
                "INSERT INTO artifacts (id,run_id,kind,name,path,bytes,sha256,verified,created_at) VALUES (?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(run_id,name) DO UPDATE SET bytes=excluded.bytes, sha256=excluded.sha256, verified=excluded.verified",
                (new_id(), run["id"], str(payload.get("kind") or "file")[:64], name, str(path), int(payload.get("bytes", 0)),
                 str(payload.get("sha256") or ""), int(verified), now()),
            )
        elif kind in TERMINAL_EVENTS:
            updates["status"] = TERMINAL_EVENTS[kind]
            updates["finished_at"] = now()
            if kind == "failed":
                updates["error"] = str(payload.get("error") or "The runner reported a failure.")[:4000]
            if kind == "completed":
                updates["progress"] = 1.0
                updates["phase"] = "done"
        if updates:
            assignments = ",".join(f"{key}=?" for key in updates)
            tx.execute(f"UPDATE runs SET {assignments} WHERE id=?", [*updates.values(), run["id"]])
        return True

    def events(self, run_id: str, after: int = 0, limit: int = 2000, types: list[str] | None = None) -> list[dict[str, Any]]:
        if types:
            marks = ",".join("?" for _ in types)
            return self.db.all(
                f"SELECT seq,type,ts,payload FROM events WHERE run_id=? AND seq>? AND type IN ({marks}) ORDER BY seq LIMIT ?",
                [run_id, after, *types, limit],
            )
        return self.db.all("SELECT seq,type,ts,payload FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?", (run_id, after, limit))
