"""RunPod pods through the RunPod REST v2 API (https://api.runpod.io/v2).

Safety rules:

* Nothing billable happens unless ``WORKBENCH_RUNPOD_ENABLED=1`` and ``RUNPOD_API_KEY`` are set.
* Every launch is also confirmed by the person in the UI or CLI (see ``runs.py``).
* Reads and idempotent writes retry rate limits, timeouts and 5xx with bounded backoff.
* The API key is only sent to RunPod, never to the browser or the pod.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from workbench.config import Settings
from workbench.providers.base import LaunchSpec, ProviderDisabled, ProviderError, Resource, TransientProviderError

Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, dict[str, str], bytes]]
RETRYABLE = {408, 425, 429, 500, 502, 503, 504}
STOPPED_STATES = {"exited", "stopped", "terminated", "dead"}


def default_transport(method: str, url: str, headers: dict[str, str], body: bytes | None) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers or {}), error.read()


class RunpodHttpError(ProviderError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_gpu_catalog(payload: Any, min_vram_gb: float = 0, cloud: str = "SECURE") -> list[dict[str, Any]]:
    rows = payload if isinstance(payload, list) else (payload or {}).get("gpus") or []
    key = "secure" if cloud == "SECURE" else "community"
    options = []
    for gpu in rows:
        if not isinstance(gpu, dict) or not gpu.get("id"):
            continue
        price = gpu.get("price") or {}
        rate = _number(price.get(key))
        memory = _number(gpu.get("memory"))
        availability = str(gpu.get("availability") or "NONE").upper()
        if min_vram_gb and (memory or 0) < min_vram_gb:
            continue
        options.append({
            "id": str(gpu["id"]),
            "name": str(gpu.get("name") or gpu["id"]),
            "memory_gb": memory,
            "hourly_rate_usd": rate,
            "availability": availability,
            "available": availability != "NONE" and rate is not None and bool(gpu.get(key, True)),
            "max_count": _number((gpu.get("maxCount") or {}).get(key)),
        })
    options.sort(key=lambda item: (not item["available"], item["memory_gb"] or 0, item["hourly_rate_usd"] or 1e9))
    return options


def pod_resource(raw: dict[str, Any]) -> Resource:
    state = str(raw.get("desiredStatus") or raw.get("status") or "unknown").lower()
    gpu = raw.get("gpu") or {}
    rate = _number(raw.get("costPerHr") or raw.get("cost") or raw.get("costPerHour"))
    runtime = raw.get("runtime")
    details = {
        "gpu": gpu.get("id") or raw.get("gpuTypeId"),
        "gpu_count": gpu.get("count") or raw.get("gpuCount"),
        "image": raw.get("image") or raw.get("imageName"),
        "data_center": raw.get("dataCenterId"),
        "created_at": raw.get("createdAt"),
        "last_status_change": raw.get("lastStatusChange"),
    }
    return Resource(
        provider="runpod",
        id=str(raw.get("id")),
        name=str(raw.get("name") or raw.get("id")),
        state="running" if state in ("running", "starting", "created") else state,
        billable=state not in STOPPED_STATES,
        hourly_rate_usd=rate,
        started=bool(runtime),
        details={key: value for key, value in details.items() if value is not None},
    )


class RunpodProvider:
    name = "runpod"

    def __init__(self, settings: Settings, transport: Transport | None = None,
                 sleep: Callable[[float], None] = time.sleep, retries: int = 4):
        self.settings = settings
        self.transport = transport or default_transport
        self.sleep = sleep
        self.retries = retries

    # ------------------------------------------------------------------ plumbing
    def _request(self, method: str, path: str, body: Any = None, idempotency_key: str = "") -> Any:
        if not self.settings.runpod_api_key:
            raise ProviderDisabled("RUNPOD_API_KEY is not configured.")
        headers = {"Authorization": f"Bearer {self.settings.runpod_api_key}", "Content-Type": "application/json",
                   "User-Agent": "model-workbench/0.1"}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        retryable = method in ("GET", "HEAD") or bool(idempotency_key)
        data = json.dumps(body).encode() if body is not None else None
        url = self.settings.runpod_api_url + path
        last_error = "unknown error"
        for attempt in range(self.retries + 1):
            try:
                status, response_headers, raw = self.transport(method, url, headers, data)
            except OSError as error:
                last_error = f"network error: {error}"
                if not retryable or attempt == self.retries:
                    break
                self.sleep(min(8.0, 0.5 * 2 ** attempt))
                continue
            if 200 <= status < 300:
                return json.loads(raw) if raw else {}
            message = f"RunPod {status}: {raw[:400].decode(errors='replace')}"
            if status not in RETRYABLE or not retryable:
                raise RunpodHttpError(status, message)
            last_error = message
            if attempt == self.retries:
                break
            retry_after = _number({k.lower(): v for k, v in response_headers.items()}.get("retry-after"))
            self.sleep(min(30.0, retry_after if retry_after is not None else 0.5 * 2 ** attempt))
        raise TransientProviderError(last_error)

    def _require_mutations(self) -> None:
        if not self.settings.runpod_enabled:
            raise ProviderDisabled("RunPod launches are switched off. Set WORKBENCH_RUNPOD_ENABLED=1 to allow them.")

    # ------------------------------------------------------------------- readiness
    def blockers(self, needs_callback: bool = True) -> list[str]:
        problems = []
        if not self.settings.runpod_api_key:
            problems.append("RUNPOD_API_KEY is not configured.")
        if not self.settings.runpod_enabled:
            problems.append("RunPod launches are switched off (set WORKBENCH_RUNPOD_ENABLED=1).")
        if needs_callback and not self.settings.public_url.startswith("https://"):
            problems.append("WORKBENCH_PUBLIC_URL must be an https:// address that reaches the runner gateway.")
        if needs_callback and not self.settings.gateway_port:
            problems.append("WORKBENCH_GATEWAY_PORT is not set, so pods have nothing to report to.")
        return problems

    # ------------------------------------------------------------------ catalog
    def gpu_catalog(self, min_vram_gb: float = 0) -> list[dict[str, Any]]:
        query = urllib.parse.urlencode({"include": "AVAILABILITY", "product": "POD", "cloud": self.settings.runpod_cloud})
        return normalize_gpu_catalog(self._request("GET", f"/catalog/gpus?{query}"), min_vram_gb, self.settings.runpod_cloud)

    def quote(self, gpu_type: str) -> dict[str, Any]:
        for option in self.gpu_catalog():
            if option["id"] == gpu_type:
                if not option["available"]:
                    raise ProviderError(f"{option['name']} is not available right now. Choose another GPU.")
                return option
        raise ProviderError(f"RunPod does not offer GPU type '{gpu_type}'.")

    # ---------------------------------------------------------------- lifecycle
    def list(self) -> list[Resource]:
        payload = self._request("GET", "/pods")
        rows = payload if isinstance(payload, list) else (payload or {}).get("pods") or []
        return [pod_resource(row) for row in rows if isinstance(row, dict)]

    def get(self, resource_id: str) -> Resource | None:
        try:
            return pod_resource(self._request("GET", f"/pods/{urllib.parse.quote(resource_id, safe='')}"))
        except RunpodHttpError as error:
            if error.status == 404:
                return None
            raise

    def launch(self, spec: LaunchSpec) -> Resource:
        self._require_mutations()
        if not spec.gpu_type:
            raise ProviderError("Choose a GPU type for RunPod.")
        if not spec.image:
            raise ProviderError("A container image is required.")
        # A retried launch must not create a second pod.
        for existing in self.list():
            if existing.name == spec.name and existing.state not in STOPPED_STATES:
                return existing
        body: dict[str, Any] = {
            "name": spec.name,
            "image": spec.image,
            "cloud": self.settings.runpod_cloud,
            "gpu": {"id": spec.gpu_type, "count": max(1, int(spec.gpu_count))},
            "disk": int(spec.disk_gb),
            "env": spec.env,
            "ports": spec.ports,
        }
        if spec.args:
            body["args"] = spec.args
        if self.settings.runpod_network_volume_id:
            body["mounts"] = {"network": [{"volumeId": self.settings.runpod_network_volume_id, "path": "/workspace"}]}
        raw = self._request("POST", "/pods", body, idempotency_key=spec.idempotency_key or spec.name)
        return pod_resource(raw)

    def stop(self, resource_id: str) -> None:
        self._require_mutations()
        self._request("POST", f"/pods/{urllib.parse.quote(resource_id, safe='')}/action", {"action": "stop"},
                      idempotency_key=f"stop-{resource_id}")

    def terminate(self, resource_id: str) -> None:
        self._require_mutations()
        try:
            self._request("DELETE", f"/pods/{urllib.parse.quote(resource_id, safe='')}", idempotency_key=f"terminate-{resource_id}")
        except RunpodHttpError as error:
            if error.status != 404:
                raise


def proxy_url(pod_id: str, port: int) -> str:
    return f"https://{pod_id}-{port}.proxy.runpod.net"
