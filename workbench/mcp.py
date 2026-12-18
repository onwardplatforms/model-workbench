"""Model Context Protocol (MCP) server, so any agent can drive the workbench.

Run ``workbench mcp``. It speaks MCP over stdio (newline-delimited JSON-RPC 2.0) and is a
thin client of the workbench HTTP API, so agents and the browser share the same models,
data, runs and deployments. If no workbench is running at ``WORKBENCH_URL`` (default
http://127.0.0.1:8420), it starts one inside this process (app, worker and, if configured,
the runner gateway), so a run started by an agent actually runs.

Billable actions keep the same safeguards as the UI: RunPod launches must be enabled in
configuration, and the tool call must include ``confirm: "LAUNCH"``. Agents should only
send that after the person has agreed to the quoted price.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import workbench

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
TERMINAL = {"completed", "failed", "cancelled"}


class ToolError(Exception):
    pass


class Client:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")

    def request(self, method: str, path: str, body: Any = None, raw: bytes | None = None) -> Any:
        headers = {"X-Workbench": "1", "User-Agent": f"model-workbench-mcp/{workbench.__version__}"}
        data = None
        if raw is not None:
            data, headers["Content-Type"] = raw, "application/octet-stream"
        elif body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        request = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                text = response.read()
                return json.loads(text) if text else None
        except urllib.error.HTTPError as error:
            try:
                payload = json.loads(error.read())
            except (json.JSONDecodeError, ValueError):
                payload = {"error": f"HTTP {error.code}"}
            issues = payload.get("issues") or []
            details = "".join(f"\n- {i.get('field', '')}: {i.get('message', '')}" for i in issues)
            raise ToolError(f"{payload.get('error', 'Request failed')}{details}") from None
        except urllib.error.URLError as error:
            raise ToolError(f"Cannot reach the workbench at {self.base}: {error.reason}") from None

    def get(self, path: str) -> Any:
        return self.request("GET", path)

    def post(self, path: str, body: Any = None) -> Any:
        return self.request("POST", path, body if body is not None else {})

    def healthy(self) -> bool:
        try:
            return bool(self.get("/api/health"))
        except ToolError:
            return False


# ----------------------------------------------------------------------- tools

def _schema(properties: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties or {}, "required": required or [], "additionalProperties": False}


STR = {"type": "string"}
NUM = {"type": "number"}
INT = {"type": "integer"}
BOOL = {"type": "boolean"}


def _run_summary(run: dict[str, Any]) -> dict[str, Any]:
    snapshot = run.get("snapshot") or {}
    checkpoints = [{k: c.get(k) for k in ("step", "eval_loss", "score", "is_best")} for c in run.get("checkpoints") or []]
    evaluations = [{"target": e["target"], "metrics": e["metrics"]} for e in run.get("evaluations") or []]
    return {
        "id": run["id"], "name": run["name"], "kind": run["kind"], "status": run["status"], "phase": run.get("phase"),
        "progress": run.get("progress"), "provider": run["provider"], "executor": run["executor"],
        "error": run.get("error"), "best_step": run.get("best_step"), "cost_usd": run.get("cost_usd"),
        "cost_cap_usd": run.get("cost_cap_usd"), "created_at": run.get("created_at"), "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at"), "model": (snapshot.get("model") or {}).get("repo"),
        "recipe": (snapshot.get("recipe") or {}).get("name"), "config": snapshot.get("config"),
        "dataset": {k: (snapshot.get("dataset") or {}).get(k) for k in ("name", "version", "digest")} if snapshot.get("dataset") else None,
        "checkpoints": checkpoints, "evaluations": evaluations,
        "artifacts": [{k: a[k] for k in ("name", "kind", "bytes", "verified")} for a in (run.get("artifacts") or []) if a["kind"] == "final"],
    }


class Tools:
    def __init__(self, client: Client):
        self.client = client
        self.registry: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], Any]]] = {}
        c = client
        read = {"readOnlyHint": True, "openWorldHint": False}
        self.add("workbench_status", "Check this workbench: version, data folder, whether local training libraries are installed, Hugging Face and RunPod readiness, and the available training methods with their settings.",
                 _schema(), lambda a: c.get("/api/system"), read)
        self.add("load_examples", "Load the synthetic example dataset (order extraction), its evaluation suite and two starter recipes. Optionally also add a Hugging Face model.",
                 _schema({"model": {**STR, "description": "Optional model id to add, e.g. Qwen/Qwen2.5-0.5B-Instruct"},
                          "offline": {**BOOL, "description": "Read the model from the local Hugging Face cache only"}}),
                 lambda a: c.post("/api/demo", a))
        self.add("list_models", "List base models that have been added, with commit, size, architecture and whether they can be trained.",
                 _schema(), lambda a: [{k: m[k] for k in ("id", "repo", "sha", "interface", "parameters", "architecture", "license", "gated")} for m in c.get("/api/models")], read)
        self.add("add_model", "Add a Hugging Face model by id. The revision (branch, tag or commit) is pinned to an exact commit. Only metadata is fetched; weights download when a run starts.",
                 _schema({"repo": {**STR, "description": "e.g. Qwen/Qwen2.5-0.5B-Instruct"}, "revision": {**STR, "default": "main"},
                          "offline": {**BOOL, "description": "Use only the local Hugging Face cache"}}, ["repo"]),
                 lambda a: c.post("/api/models", a))
        self.add("list_datasets", "List training dataset versions with format, record counts and content digest.",
                 _schema(), lambda a: c.get("/api/datasets"), read)
        self.add("create_dataset", "Create a new immutable training dataset version from JSONL/JSON/CSV content or a local file. Formats: chat ({'messages': [...]} ending with an assistant message), prompt/completion, or text. Invalid records are reported with their position.",
                 _schema({"name": STR, "content": {**STR, "description": "The file content (JSONL recommended). Use this or path."},
                          "path": {**STR, "description": "Path to a file on the workbench machine. Use this or content."},
                          "format": {"type": "string", "enum": ["chat/v1", "instruction/v1", "text/v1"]},
                          "eval_fraction": {**NUM, "default": 0.1, "description": "Share held out from training"},
                          "description": STR}, ["name"]),
                 self.create_dataset)
        self.add("import_dataset_from_hub", "Import one .jsonl/.json/.csv file from a Hugging Face dataset repository as a new dataset version.",
                 _schema({"repo": STR, "file": STR, "name": STR, "revision": STR, "format": STR, "eval_fraction": NUM}, ["repo", "file"]),
                 lambda a: c.post("/api/datasets/import-hf", a))
        self.add("browse_dataset", "Read records from a dataset version, optionally filtered by a search string.",
                 _schema({"dataset_id": STR, "split": {"type": "string", "enum": ["train", "eval"]}, "offset": INT, "limit": INT, "query": STR}, ["dataset_id"]),
                 lambda a: c.get(f"/api/datasets/{a['dataset_id']}/items?" + urllib.parse.urlencode(
                     {"split": a.get("split", "train"), "offset": a.get("offset", 0), "limit": min(int(a.get("limit", 20)), 100), "q": a.get("query", "")})), read)
        self.add("list_suites", "List evaluation suites.", _schema(), lambda a: c.get("/api/suites"), read)
        self.add("create_suite", "Create an evaluation suite. Each JSONL line needs 'prompt' or 'messages' (ending with a user turn), 'expected', and optionally 'scorer' (exact, contains, regex or json) and 'id'.",
                 _schema({"name": STR, "content": STR, "path": STR, "description": STR}, ["name"]), self.create_suite)
        self.add("list_recipes", "List recipes (reusable training settings).", _schema(), lambda a: c.get("/api/recipes"), read)
        self.add("create_recipe", "Create a recipe. executor 'sft' fine-tunes with LoRA or full training; 'simulate' runs a no-GPU simulation. config keys are the executor's settings from workbench_status (e.g. method, epochs, learning_rate, batch_size, max_length, checkpoints, lora_r). Attach suite_id to score every checkpoint and pick the best.",
                 _schema({"name": STR, "executor": {"type": "string", "enum": ["sft", "simulate"]}, "config": {"type": "object"},
                          "providers": {"type": "array", "items": {"type": "string", "enum": ["local", "runpod"]}},
                          "suite_id": STR, "default_dataset_id": STR, "default_model_id": STR, "description": STR}, ["name"]),
                 lambda a: c.post("/api/recipes", a))
        self.add("update_recipe", "Change a recipe. Past runs keep the settings they started with.",
                 _schema({"recipe_id": STR, "name": STR, "config": {"type": "object"}, "providers": {"type": "array", "items": STR},
                          "suite_id": STR, "description": STR}, ["recipe_id"]),
                 lambda a: c.request("PUT", f"/api/recipes/{a['recipe_id']}", {k: v for k, v in a.items() if k != "recipe_id"}))
        self.add("check_compatibility", "Check whether a model, recipe, dataset and provider can run together, with reasons and a rough memory estimate.",
                 _schema({"model_id": STR, "recipe_id": STR, "dataset_id": STR, "provider": {"type": "string", "enum": ["local", "runpod"]}},
                         ["model_id", "recipe_id", "dataset_id"]),
                 lambda a: c.post("/api/compatibility", {"provider": "local", **a}), read)
        self.add("list_runpod_gpus", "List RunPod GPU types with memory, hourly price and current stock.",
                 _schema({"min_vram_gb": NUM}), lambda a: c.get(f"/api/providers/runpod/gpus?min_vram={a.get('min_vram_gb', 0)}"),
                 {"readOnlyHint": True, "openWorldHint": True})
        self.add("start_training_run", "Start a training run. provider 'local' trains on the workbench machine. provider 'runpod' rents a GPU and COSTS MONEY: it needs gpu_type, cost_cap_usd, and confirm='LAUNCH', which you may only send after the person approved the GPU and price shown by list_runpod_gpus. Returns the run; follow it with wait_for_run or get_run.",
                 _schema({"model_id": STR, "recipe_id": STR, "dataset_id": STR, "provider": {"type": "string", "enum": ["local", "runpod"]},
                          "name": STR, "config_overrides": {"type": "object", "description": "Override recipe settings for this run only"},
                          "gpu_type": STR, "gpu_count": INT, "cost_cap_usd": NUM, "deadline_hours": NUM,
                          "accepted_hourly_rate_usd": {**NUM, "description": "Refuse to launch if the price is now higher"},
                          "share_hf_token": BOOL, "confirm": STR}, ["model_id", "recipe_id", "dataset_id"]),
                 lambda a: _run_summary(c.post("/api/runs", {"provider": "local", **a})), {"destructiveHint": False, "openWorldHint": True})
        self.add("list_runs", "List training and evaluation runs, active first.",
                 _schema({"kind": {"type": "string", "enum": ["train", "evaluate"]}}),
                 lambda a: c.get("/api/runs" + (f"?kind={a['kind']}" if a.get("kind") else "")), read)
        self.add("get_run", "Get a run's status, progress, cost, checkpoints with held-out loss and suite scores, evaluations, selected checkpoint and final files.",
                 _schema({"run_id": STR}, ["run_id"]), lambda a: _run_summary(c.get(f"/api/runs/{a['run_id']}")), read)
        self.add("get_run_metrics", "Get a run's training curve (step, loss, learning rate) and recent log lines.",
                 _schema({"run_id": STR, "log_lines": INT}, ["run_id"]), self.run_metrics, read)
        self.add("wait_for_run", "Wait until a run finishes (or the timeout passes) and return its summary.",
                 _schema({"run_id": STR, "timeout_seconds": {**NUM, "default": 600}}, ["run_id"]), self.wait_for_run, read)
        self.add("stop_run", "Stop a queued or running run. The trainer saves a checkpoint, and cloud resources are shut down.",
                 _schema({"run_id": STR}, ["run_id"]), lambda a: _run_summary(c.post(f"/api/runs/{a['run_id']}/stop") and c.get(f"/api/runs/{a['run_id']}")),
                 {"destructiveHint": True})
        self.add("evaluate", "Score a base model (target='base', model_id) or a trained checkpoint (target='checkpoint', run_id, optional step; default is the selected checkpoint) on a suite. Runs locally.",
                 _schema({"target": {"type": "string", "enum": ["base", "checkpoint"]}, "suite_id": STR, "model_id": STR, "run_id": STR, "step": INT,
                          "max_items": INT, "max_new_tokens": INT}, ["target", "suite_id"]),
                 self.evaluate)
        self.add("list_evaluation_results", "List evaluation results, optionally for one suite, to compare models and checkpoints.",
                 _schema({"suite_id": STR}), lambda a: [{k: v for k, v in e.items() if k not in ("samples", "details")}
                                    for e in c.get("/api/evaluations" + (f"?suite_id={a['suite_id']}" if a.get("suite_id") else ""))], read)
        self.add("deploy", "Serve a model. Pass run_id (a completed training run) or model_id (a base model). provider 'local' starts a local server for testing. provider 'runpod' COSTS MONEY and needs gpu_type, cost_cap_usd, auto_stop_hours and confirm='LAUNCH' after the person approved it; fine-tuned runs must be published to Hugging Face first.",
                 _schema({"run_id": STR, "model_id": STR, "provider": {"type": "string", "enum": ["local", "runpod"]}, "gpu_type": STR,
                          "cost_cap_usd": NUM, "auto_stop_hours": NUM, "share_hf_token": BOOL, "accepted_hourly_rate_usd": NUM, "confirm": STR}),
                 lambda a: c.post("/api/deployments", {"provider": "local", **a}), {"openWorldHint": True})
        self.add("list_deployments", "List deployments and their status.", _schema(), lambda a: c.get("/api/deployments"), read)
        self.add("chat", "Send a chat to a ready deployment and return the reply.",
                 _schema({"deployment_id": STR, "messages": {"type": "array", "items": {"type": "object"}}, "max_tokens": INT, "temperature": NUM},
                         ["deployment_id", "messages"]),
                 self.chat)
        self.add("stop_deployment", "Stop a deployment and release its resources.", _schema({"deployment_id": STR}, ["deployment_id"]),
                 lambda a: c.post(f"/api/deployments/{a['deployment_id']}/stop"), {"destructiveHint": True})
        self.add("publish_run", "Upload a completed run's selected model to a Hugging Face repository (private unless public=true). Needs confirm='PUBLISH' after the person approved the destination.",
                 _schema({"run_id": STR, "repo": STR, "public": BOOL, "confirm": STR}, ["run_id", "repo", "confirm"]),
                 lambda a: c.post(f"/api/runs/{a['run_id']}/publish", a), {"openWorldHint": True})
        self.add("list_resources", "List processes and cloud pods the workbench started, other RunPod pods on the account, and estimated spend.",
                 _schema(), lambda a: c.get("/api/resources"), read)

    def add(self, name: str, description: str, schema: dict[str, Any], handler: Callable[[dict[str, Any]], Any],
            annotations: dict[str, Any] | None = None) -> None:
        tool = {"name": name, "description": description, "inputSchema": schema}
        if annotations:
            tool["annotations"] = annotations
        self.registry[name] = (tool, handler)

    # ------------------------------------------------------------ handlers
    @staticmethod
    def _content(arguments: dict[str, Any]) -> tuple[bytes, str]:
        if arguments.get("content") and arguments.get("path"):
            raise ToolError("Pass content or path, not both.")
        if arguments.get("path"):
            path = Path(os.path.expanduser(arguments["path"]))
            if not path.is_file():
                raise ToolError(f"No such file: {path}")
            return path.read_bytes(), path.name
        if arguments.get("content"):
            return str(arguments["content"]).encode(), "data.jsonl"
        raise ToolError("Pass the file content or a path.")

    def create_dataset(self, a: dict[str, Any]) -> Any:
        raw, filename = self._content(a)
        query = {"name": a["name"], "filename": filename, "eval_fraction": a.get("eval_fraction", 0.1), "description": a.get("description", "")}
        if a.get("format"):
            query["format"] = a["format"]
        return self.client.request("POST", "/api/datasets?" + urllib.parse.urlencode(query), raw=raw)

    def create_suite(self, a: dict[str, Any]) -> Any:
        raw, filename = self._content(a)
        query = {"name": a["name"], "filename": filename, "description": a.get("description", "")}
        return self.client.request("POST", "/api/suites?" + urllib.parse.urlencode(query), raw=raw)

    def run_metrics(self, a: dict[str, Any]) -> Any:
        events = self.client.get(f"/api/runs/{a['run_id']}/events?types=metric,log,failed")
        metrics = [{"step": e["payload"]["step"], **{k: v for k, v in e["payload"]["values"].items() if k in ("loss", "learning_rate", "grad_norm")}}
                   for e in events if e["type"] == "metric"]
        if len(metrics) > 200:  # keep responses small: sample evenly, always keep the last point
            stride = len(metrics) / 200
            metrics = [metrics[int(i * stride)] for i in range(200)] + [metrics[-1]]
        logs = [e["payload"].get("message") or e["payload"].get("error") for e in events if e["type"] in ("log", "failed")]
        return {"metrics": metrics, "log": logs[-int(a.get("log_lines", 30)):]}

    def wait_for_run(self, a: dict[str, Any]) -> Any:
        deadline = time.time() + float(a.get("timeout_seconds", 600))
        while True:
            run = self.client.get(f"/api/runs/{a['run_id']}")
            if run["status"] in TERMINAL or time.time() >= deadline:
                summary = _run_summary(run)
                summary["finished"] = run["status"] in TERMINAL
                return summary
            time.sleep(2)

    def chat(self, a: dict[str, Any]) -> Any:
        response = self.client.post(f"/api/deployments/{a['deployment_id']}/chat", {k: v for k, v in a.items() if k != "deployment_id"})
        choice = (response.get("choices") or [{}])[0]
        return {"reply": (choice.get("message") or {}).get("content"), "finish_reason": choice.get("finish_reason"),
                "usage": response.get("usage")}

    def evaluate(self, a: dict[str, Any]) -> Any:
        body = {"target": a["target"], "suite_id": a["suite_id"], "provider": "local",
                "config": {k: a[k] for k in ("max_items", "max_new_tokens") if a.get(k) is not None}}
        for key in ("model_id", "run_id", "step"):
            if a.get(key) is not None:
                body[key] = a[key]
        return _run_summary(self.client.post("/api/evaluations", body))

    # ------------------------------------------------------------ protocol
    def list(self) -> list[dict[str, Any]]:
        return [tool for tool, _ in self.registry.values()]

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self.registry:
            raise KeyError(name)
        _, handler = self.registry[name]
        try:
            result = handler(arguments or {})
        except ToolError as error:
            return {"content": [{"type": "text", "text": str(error)}], "isError": True}
        except (KeyError, TypeError, ValueError) as error:
            return {"content": [{"type": "text", "text": f"Invalid arguments: {error}"}], "isError": True}
        text = json.dumps(result, indent=1, default=str)
        response: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": False}
        if isinstance(result, dict):
            response["structuredContent"] = result
        return response


class McpServer:
    def __init__(self, tools: Tools, write: Callable[[str], None]):
        self.tools = tools
        self.write = write
        self.lock = threading.Lock()
        self.pending: list[threading.Thread] = []

    def send(self, message: dict[str, Any]) -> None:
        with self.lock:
            self.write(json.dumps(message, default=str) + "\n")

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        message_id = message.get("id")
        params = message.get("params") or {}
        if message_id is None:
            return None  # notifications (initialized, cancelled) need no reply
        try:
            if method == "initialize":
                requested = params.get("protocolVersion")
                version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
                result = {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "model-workbench", "title": "Model Workbench", "version": workbench.__version__},
                    "instructions": ("Fine-tune Hugging Face language models: add_model, create_dataset (or load_examples), create_recipe, "
                                     "check_compatibility, start_training_run, wait_for_run, evaluate, deploy, chat. RunPod launches and "
                                     "Hugging Face publishing cost money or publish data: ask the person before sending confirm."),
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tools.list()}
            elif method == "tools/call":
                result = self.tools.call(str(params.get("name")), params.get("arguments") or {})
            else:
                return {"jsonrpc": "2.0", "id": message_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        except KeyError as error:
            return {"jsonrpc": "2.0", "id": message_id, "error": {"code": -32602, "message": f"Unknown tool: {error}"}}
        except Exception as error:  # never let one bad call kill the server
            traceback.print_exc(file=sys.stderr)
            return {"jsonrpc": "2.0", "id": message_id, "error": {"code": -32603, "message": f"Internal error: {error}"}}
        return {"jsonrpc": "2.0", "id": message_id, "result": result}

    def serve(self, lines) -> None:
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
                continue
            batch = message if isinstance(message, list) else [message]
            for item in batch:
                if not isinstance(item, dict):
                    continue
                # Long calls (waiting for a run) must not block pings, so each request gets a thread.
                thread = threading.Thread(target=self._respond, args=(item,), daemon=True)
                thread.start()
                self.pending = [t for t in self.pending if t.is_alive()] + [thread]
        # Input closed: finish the calls already in progress before exiting.
        for thread in self.pending:
            thread.join(timeout=30)

    def _respond(self, message: dict[str, Any]) -> None:
        reply = self.handle(message)
        if reply is not None:
            self.send(reply)


def ensure_backend(url: str | None) -> tuple[Client, Any]:
    """Connect to a running workbench, or start one in this process."""
    from workbench.config import load_settings

    settings = load_settings()
    client = Client(url or settings.local_url)
    if client.healthy():
        return client, None
    if url:
        raise SystemExit(f"No workbench is answering at {url}.")
    from workbench.platform import Workbench
    from workbench.server import make_server

    wb = Workbench(settings)
    app = make_server(wb, settings.host, settings.port, quiet=True)
    threading.Thread(target=app.serve_forever, daemon=True).start()
    if settings.gateway_port:
        gateway = make_server(wb, settings.host, settings.gateway_port, gateway_only=True, quiet=True)
        threading.Thread(target=gateway.serve_forever, daemon=True).start()
    wb.start_worker()
    print(f"[model-workbench mcp] started an embedded workbench at {settings.local_url}", file=sys.stderr, flush=True)
    return client, wb


def main(url: str | None = None) -> int:
    client, embedded = ensure_backend(url or os.environ.get("WORKBENCH_URL"))
    server = McpServer(Tools(client), lambda text: (sys.stdout.write(text), sys.stdout.flush()))
    try:
        server.serve(sys.stdin)
    except KeyboardInterrupt:
        pass
    if embedded:
        embedded.stop_worker()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
