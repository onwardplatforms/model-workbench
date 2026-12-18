"""Hugging Face Hub metadata, read with the standard library.

Only metadata is read here. Weights are downloaded later by the trainer on the machine
that actually runs the job (your computer or a RunPod pod), into the normal HF cache.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

HUB = "https://huggingface.co"
REPO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
USER_AGENT = "model-workbench/0.1"

Fetch = Callable[[str, dict[str, str]], tuple[int, bytes]]


class HubError(Exception):
    pass


def default_fetch(url: str, headers: dict[str, str]) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **headers})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def normalize_repo(value: str) -> str:
    value = value.strip()
    for prefix in (f"{HUB}/", "hf.co/", "huggingface.co/"):
        if value.startswith(prefix):
            value = value[len(prefix):]
    value = value.split("/tree/")[0].strip("/")
    if not REPO_PATTERN.match(value):
        raise HubError("Enter a model id like 'Qwen/Qwen2.5-0.5B-Instruct'.")
    return value


@dataclass
class ModelInfo:
    repo: str
    revision: str
    sha: str
    interface: str
    architecture: str
    parameters: int | None
    parameters_estimated: bool
    license: str
    gated: bool
    pipeline_tag: str
    source: str
    metadata: dict[str, Any]


def detect_interface(architectures: list[str], pipeline_tag: str) -> str:
    if any(name.endswith("ForCausalLM") for name in architectures):
        return "causal-lm"
    if pipeline_tag == "text-generation" and not architectures:
        return "causal-lm"
    return "unsupported"


def estimate_parameters(config: dict[str, Any]) -> int | None:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    try:
        hidden = int(text["hidden_size"])
        layers = int(text["num_hidden_layers"])
        vocab = int(text.get("vocab_size") or 32000)
        intermediate = int(text.get("intermediate_size") or 4 * hidden)
    except (KeyError, TypeError, ValueError):
        return None
    embeddings = vocab * hidden * (1 if text.get("tie_word_embeddings", True) else 2)
    return layers * (4 * hidden * hidden + 3 * hidden * intermediate) + embeddings


def _token_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def lookup_model(repo: str, revision: str = "main", *, token: str = "", fetch: Fetch | None = None,
                 hf_home: str = "", offline: bool = False) -> ModelInfo:
    """Resolve a repo and branch/tag/commit to an immutable commit and basic facts."""
    repo = normalize_repo(repo)
    revision = (revision or "main").strip()
    if not offline:
        fetch = fetch or default_fetch
        url = f"{HUB}/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}"
        try:
            status, body = fetch(url, _token_headers(token))
        except OSError as error:
            cached = lookup_cached_model(repo, revision, hf_home)
            if cached:
                return cached
            raise HubError(f"Could not reach Hugging Face ({error}). Check your connection.") from None
        if status == 401 or status == 403:
            raise HubError("This repository is private or gated. Add an HF_TOKEN that has access, then try again.")
        if status == 404:
            raise HubError(f"Hugging Face has no model '{repo}' at revision '{revision}'.")
        if status != 200:
            raise HubError(f"Hugging Face returned HTTP {status}.")
        return _model_info_from_api(repo, revision, json.loads(body))
    cached = lookup_cached_model(repo, revision, hf_home)
    if not cached:
        raise HubError(f"'{repo}' is not in the local Hugging Face cache and offline mode is on.")
    return cached


def _model_info_from_api(repo: str, revision: str, data: dict[str, Any]) -> ModelInfo:
    config = data.get("config") or {}
    architectures = list(config.get("architectures") or [])
    card = data.get("cardData") or {}
    tags = data.get("tags") or []
    license_name = card.get("license") or next((tag.split(":", 1)[1] for tag in tags if tag.startswith("license:")), "")
    safetensors = data.get("safetensors") or {}
    parameters = safetensors.get("total")
    estimated = False
    if not parameters:
        parameters = estimate_parameters(config)
        estimated = parameters is not None
    pipeline_tag = data.get("pipeline_tag") or ""
    files = [item.get("rfilename") for item in data.get("siblings") or [] if item.get("rfilename")]
    return ModelInfo(
        repo=data.get("id") or repo,
        revision=revision,
        sha=data.get("sha") or revision,
        interface=detect_interface(architectures, pipeline_tag),
        architecture=architectures[0] if architectures else (config.get("model_type") or ""),
        parameters=int(parameters) if parameters else None,
        parameters_estimated=estimated,
        license=str(license_name or ""),
        gated=bool(data.get("gated")),
        pipeline_tag=pipeline_tag,
        source="hub",
        metadata={"tags": tags[:40], "files": files[:200], "model_type": config.get("model_type")},
    )


def hub_cache_dir(hf_home: str = "") -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    base = hf_home or os.environ.get("HF_HOME") or "~/.cache/huggingface"
    return Path(base).expanduser() / "hub"


def lookup_cached_model(repo: str, revision: str, hf_home: str = "") -> ModelInfo | None:
    folder = hub_cache_dir(hf_home) / ("models--" + repo.replace("/", "--"))
    if not folder.is_dir():
        return None
    sha = revision
    ref = folder / "refs" / revision
    if ref.is_file():
        sha = ref.read_text().strip()
    snapshot = folder / "snapshots" / sha
    config_path = snapshot / "config.json"
    if not config_path.is_file():
        return None
    config = json.loads(config_path.read_text())
    architectures = list(config.get("architectures") or [])
    parameters = estimate_parameters(config)
    return ModelInfo(
        repo=repo, revision=revision, sha=sha,
        interface=detect_interface(architectures, ""),
        architecture=architectures[0] if architectures else (config.get("model_type") or ""),
        parameters=parameters, parameters_estimated=parameters is not None,
        license="", gated=False, pipeline_tag="", source="cache",
        metadata={"files": sorted(p.name for p in snapshot.iterdir())[:200], "model_type": config.get("model_type")},
    )


DATASET_FILE_TYPES = (".jsonl", ".json", ".csv")


def download_dataset_file(repo: str, filename: str, revision: str = "main", *, token: str = "",
                          fetch: Fetch | None = None, max_bytes: int = 512 * 1024 * 1024) -> bytes:
    """Fetch one JSONL/JSON/CSV file from a Hugging Face dataset repository."""
    repo = normalize_repo(repo)
    if not filename.lower().endswith(DATASET_FILE_TYPES) or ".." in filename.split("/"):
        raise HubError("Only .jsonl, .json and .csv dataset files can be imported directly.")
    fetch = fetch or default_fetch
    url = f"{HUB}/datasets/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(filename)}"
    status, body = fetch(url, _token_headers(token))
    if status in (401, 403):
        raise HubError("This dataset is private or gated. Add an HF_TOKEN that has access.")
    if status == 404:
        raise HubError(f"'{filename}' was not found in dataset '{repo}'.")
    if status != 200:
        raise HubError(f"Hugging Face returned HTTP {status}.")
    if len(body) > max_bytes:
        raise HubError("The dataset file is larger than the import limit.")
    return body
