"""Minimal local inference server with an OpenAI-style chat endpoint.

Loads the base model (and an adapter or fine-tuned folder if given) and serves:

* ``GET  /health``
* ``GET  /v1/models``
* ``POST /v1/chat/completions``  {"messages": [...], "max_tokens"?: int, "temperature"?: float}

It binds to 127.0.0.1 and requires ``Authorization: Bearer $WB_SERVE_KEY``. For
production traffic use the RunPod deployment, which runs vLLM.

Run: python -m workbench.trainers.serve --repo R --revision SHA [--adapter PATH] --port N
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from workbench.trainers import common


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--name", default="workbench-model")
    options = parser.parse_args()
    key = os.environ.get("WB_SERVE_KEY", "")
    if not key:
        print("WB_SERVE_KEY is required", file=sys.stderr)
        return 2
    device = common.pick_device()
    tokenizer = common.load_tokenizer(options.repo, options.revision)
    model = common.load_model(options.repo, options.revision, device, common.pick_dtype(device), adapter_path=options.adapter)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stdout.write("[serve] " + fmt % args + "\n")

        def _json(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            presented = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            return hmac.compare_digest(presented, key)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"ok": True, "device": device})
            if not self._authorized():
                return self._json(401, {"error": "unauthorized"})
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": options.name, "object": "model"}]})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._authorized():
                return self._json(401, {"error": "unauthorized"})
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 1_000_000:
                    return self._json(413, {"error": "request too large"})
                body = json.loads(self.rfile.read(length) or b"{}")
                messages = body["messages"]
                max_tokens = max(1, min(int(body.get("max_tokens") or 256), 4096))
                temperature = max(0.0, min(float(body.get("temperature") or 0.0), 2.0))
            except (KeyError, ValueError, TypeError) as error:
                return self._json(400, {"error": f"bad request: {error}"})
            prompt = common.render_prompt(tokenizer, {"messages": messages})
            started = time.time()
            with lock:
                text = common.generate(model, tokenizer, [prompt], device, max_tokens, batch_size=1, temperature=temperature)[0]
            self._json(200, {
                "object": "chat.completion",
                "model": options.name,
                "created": int(started),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"latency_seconds": round(time.time() - started, 3)},
            })

    server = ThreadingHTTPServer(("127.0.0.1", options.port), Handler)
    print(f"[serve] ready on http://127.0.0.1:{options.port} ({device})", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
