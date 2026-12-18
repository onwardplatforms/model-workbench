"""Run jobs as child processes on this computer.

Processes start in their own session so they keep running if the control plane
restarts. The worker re-attaches to them by PID on startup.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from workbench.providers.base import LaunchSpec, ProviderError, Resource

# Never handed to trainers or model servers. HF_TOKEN is passed explicitly when configured.
SECRET_VARIABLES = {"RUNPOD_API_KEY", "WORKBENCH_RUNNER_SECRET", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WB_TOKEN", "WB_SERVE_KEY"}


def child_environment(extra: dict[str, str]) -> dict[str, str]:
    base = {key: value for key, value in os.environ.items() if key not in SECRET_VARIABLES}
    return {**base, **extra}


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        finished, _ = os.waitpid(pid, os.WNOHANG)
        if finished == pid:
            return False
    except ChildProcessError:
        pass  # not our child (started by an earlier control-plane process)
    except OSError:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class LocalProvider:
    name = "local"

    def launch(self, spec: LaunchSpec) -> Resource:
        if not spec.command:
            raise ProviderError("local launch needs a command")
        workdir = Path(spec.workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        log = open(workdir / "process.log", "ab")
        environment = child_environment(spec.env)
        try:
            process = subprocess.Popen(
                spec.command,
                cwd=workdir,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=sys.platform != "win32",
            )
        finally:
            log.close()
        return Resource(provider="local", id=str(process.pid), name=spec.name, state="running", billable=False,
                        hourly_rate_usd=0.0, started=True, details={"pid": process.pid})

    def get(self, resource_id: str) -> Resource | None:
        pid = int(resource_id)
        state = "running" if pid_alive(pid) else "terminated"
        return Resource(provider="local", id=resource_id, name=resource_id, state=state, billable=False, hourly_rate_usd=0.0, started=True)

    def signal(self, resource_id: str, sig: int = signal.SIGTERM) -> None:
        pid = int(resource_id)
        if not pid_alive(pid):
            return
        try:
            if sys.platform != "win32":
                os.killpg(os.getpgid(pid), sig)
            else:
                os.kill(pid, sig)
        except ProcessLookupError:
            pass

    def stop(self, resource_id: str) -> None:
        self.signal(resource_id, signal.SIGTERM)

    def terminate(self, resource_id: str) -> None:
        self.signal(resource_id, signal.SIGKILL if sys.platform != "win32" else signal.SIGTERM)
