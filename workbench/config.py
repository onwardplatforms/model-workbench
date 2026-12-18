"""Settings, read from the environment and optional .env files.

Precedence: real environment variables, then ``$WORKBENCH_HOME/.env``, then ``./.env``.
Secrets (Hugging Face and RunPod keys, the runner secret) are only ever read on the
server side and are never sent to the browser.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from workbench.util import random_token

DEFAULT_PORT = 8420
DEFAULT_TRAIN_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
DEFAULT_SERVE_IMAGE = "vllm/vllm-openai:latest"


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def _flag(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    home: Path
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    gateway_port: int | None = None
    public_url: str = ""
    allowed_hosts: list[str] = field(default_factory=list)
    python: str = sys.executable
    hf_token: str = ""
    hf_home: str = ""
    hf_publishing_enabled: bool = False
    runpod_api_key: str = ""
    runpod_api_url: str = "https://api.runpod.io/v2"
    runpod_enabled: bool = False
    runpod_network_volume_id: str = ""
    runpod_train_image: str = DEFAULT_TRAIN_IMAGE
    runpod_serve_image: str = DEFAULT_SERVE_IMAGE
    runpod_cloud: str = "SECURE"
    heartbeat_timeout: float = 600.0
    startup_timeout: float = 1800.0
    worker_interval: float = 1.0
    runner_secret: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def db_path(self) -> Path:
        return self.home / "workbench.db"

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    @property
    def datasets_dir(self) -> Path:
        return self.home / "datasets"

    @property
    def suites_dir(self) -> Path:
        return self.home / "suites"

    @property
    def deployments_dir(self) -> Path:
        return self.home / "deployments"

    @property
    def local_url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{host}:{self.port}"

    def env(self, key: str, default: str = "") -> str:
        return self.extra.get(key, default)

    def ensure_dirs(self) -> None:
        for path in (self.home, self.runs_dir, self.datasets_dir, self.suites_dir, self.deployments_dir):
            path.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.home, 0o700)
        except OSError:
            pass


def _runner_secret(home: Path, configured: str) -> str:
    if configured:
        return configured
    path = home / "runner-secret"
    if path.is_file():
        return path.read_text().strip()
    home.mkdir(parents=True, exist_ok=True)
    secret = random_token(32)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(secret)
    return secret


def load_settings(overrides: dict[str, str] | None = None, environ: dict[str, str] | None = None) -> Settings:
    environ = dict(os.environ if environ is None else environ)
    home = Path(os.path.expanduser(environ.get("WORKBENCH_HOME") or "~/.model-workbench")).resolve()
    merged: dict[str, str] = {}
    merged.update(_parse_env_file(Path.cwd() / ".env"))
    merged.update(_parse_env_file(home / ".env"))
    merged.update(environ)
    merged.update(overrides or {})

    def get(key: str, default: str = "") -> str:
        value = merged.get(key)
        return default if value is None or value == "" else value

    gateway = get("WORKBENCH_GATEWAY_PORT")
    hosts = [item.strip() for item in get("WORKBENCH_ALLOWED_HOSTS").split(",") if item.strip()]
    settings = Settings(
        home=home,
        host=get("WORKBENCH_HOST", "127.0.0.1"),
        port=int(get("WORKBENCH_PORT", str(DEFAULT_PORT))),
        gateway_port=int(gateway) if gateway else None,
        public_url=get("WORKBENCH_PUBLIC_URL").rstrip("/"),
        allowed_hosts=hosts,
        python=os.path.expanduser(get("WORKBENCH_PYTHON", sys.executable)),
        hf_token=get("HF_TOKEN"),
        hf_home=os.path.expanduser(get("HF_HOME")),
        hf_publishing_enabled=_flag(get("WORKBENCH_HF_PUBLISHING_ENABLED")),
        runpod_api_key=get("RUNPOD_API_KEY"),
        runpod_api_url=get("RUNPOD_API_URL", "https://api.runpod.io/v2").rstrip("/"),
        runpod_enabled=_flag(get("WORKBENCH_RUNPOD_ENABLED")),
        runpod_network_volume_id=get("RUNPOD_NETWORK_VOLUME_ID"),
        runpod_train_image=get("WORKBENCH_RUNPOD_TRAIN_IMAGE", DEFAULT_TRAIN_IMAGE),
        runpod_serve_image=get("WORKBENCH_RUNPOD_SERVE_IMAGE", DEFAULT_SERVE_IMAGE),
        runpod_cloud=get("WORKBENCH_RUNPOD_CLOUD", "SECURE").upper(),
        heartbeat_timeout=float(get("WORKBENCH_HEARTBEAT_TIMEOUT", "600")),
        startup_timeout=float(get("WORKBENCH_STARTUP_TIMEOUT", "1800")),
        worker_interval=float(get("WORKBENCH_WORKER_INTERVAL", "1.0")),
        extra=merged,
    )
    if settings.heartbeat_timeout <= 0 or settings.startup_timeout <= 0:
        raise ValueError("WORKBENCH_HEARTBEAT_TIMEOUT and WORKBENCH_STARTUP_TIMEOUT must be positive")
    settings.ensure_dirs()
    settings.runner_secret = _runner_secret(home, get("WORKBENCH_RUNNER_SECRET"))
    return settings
