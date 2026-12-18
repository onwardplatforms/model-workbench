"""The compute provider contract shared by Local and RunPod."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ProviderError(Exception):
    pass


class ProviderDisabled(ProviderError):
    """The provider is not configured or mutations are switched off."""


class ConfirmationRequired(ProviderError):
    """A billable or destructive action needs explicit confirmation."""


class TransientProviderError(ProviderError):
    """Temporary failure (rate limit, timeout, 5xx). Safe to retry later."""


@dataclass
class Resource:
    provider: str
    id: str
    name: str
    state: str  # starting | running | stopped | terminated | unknown
    billable: bool
    hourly_rate_usd: float | None = None
    started: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider, "id": self.id, "name": self.name, "state": self.state,
            "billable": self.billable, "hourly_rate_usd": self.hourly_rate_usd, "started": self.started,
            "details": self.details,
        }


@dataclass
class LaunchSpec:
    """Everything a provider needs to start one runner or server."""

    owner_kind: str  # run | deployment
    owner_id: str
    name: str
    env: dict[str, str]
    command: list[str] = field(default_factory=list)
    gpu_type: str = ""
    gpu_count: int = 1
    image: str = ""
    args: str = ""
    ports: list[str] = field(default_factory=list)
    disk_gb: int = 40
    workdir: str = ""
    idempotency_key: str = ""
