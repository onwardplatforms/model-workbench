"""How a trainer talks to the runner agent.

A trainer prints one line per event to stdout, prefixed with ``@@wb``. Any other output
is treated as a log line. This keeps trainers independent of HTTP, retries and auth::

    from workbench.runner.protocol import emit
    emit("metric", step=10, values={"loss": 1.23})
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

PREFIX = "@@wb "


def emit(event_type: str, /, **payload: Any) -> None:
    line = json.dumps({"type": event_type, "ts": time.time(), "payload": payload}, default=str)
    sys.stdout.write(PREFIX + line + "\n")
    sys.stdout.flush()


def parse(line: str) -> dict[str, Any] | None:
    if not line.startswith(PREFIX):
        return None
    try:
        event = json.loads(line[len(PREFIX):])
    except json.JSONDecodeError:
        return None
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        return None
    if not isinstance(event.get("payload", {}), dict):
        return None
    return event
