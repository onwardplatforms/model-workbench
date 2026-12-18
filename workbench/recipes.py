"""Executors, recipes and compatibility checks.

An *executor* is reviewed code that knows how to train (or evaluate) a kind of model.
Executors are allowlisted here; a recipe can configure one but cannot run an arbitrary
command. A *recipe* is a named, editable set of executor settings. A run snapshots the
recipe, so editing a recipe later never changes a past run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from workbench.db import Database
from workbench.util import dumps, new_id, now


@dataclass(frozen=True)
class Param:
    name: str
    kind: str  # int | float | str | bool | choice
    default: Any
    label: str
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    advanced: bool = False

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "default": self.default, "label": self.label, "help": self.help,
            "minimum": self.minimum, "maximum": self.maximum, "choices": list(self.choices), "advanced": self.advanced,
        }

    def coerce(self, value: Any) -> Any:
        if value is None or value == "":
            return self.default
        if self.kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if self.kind == "int":
            number = float(value)
            if not number.is_integer():
                raise ValueError(f"{self.label} must be a whole number")
            value = int(number)
        elif self.kind == "float":
            value = float(value)
        elif self.kind == "choice":
            value = str(value)
            if value not in self.choices:
                raise ValueError(f"{self.label} must be one of: {', '.join(self.choices)}")
            return value
        else:
            return str(value)
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"{self.label} must be at least {self.minimum:g}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{self.label} must be at most {self.maximum:g}")
        return value


@dataclass(frozen=True)
class Executor:
    id: str
    title: str
    description: str
    interfaces: tuple[str, ...]
    formats: tuple[str, ...]
    providers: tuple[str, ...]
    params: tuple[Param, ...]
    module: str
    requires_ml: bool = True
    selectable: bool = True
    extras: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "description": self.description,
            "interfaces": list(self.interfaces), "formats": list(self.formats), "providers": list(self.providers),
            "params": [param.describe() for param in self.params], "requires_ml": self.requires_ml,
        }

    def validate(self, config: dict[str, Any]) -> dict[str, Any]:
        known = {param.name: param for param in self.params}
        unknown = sorted(set(config) - set(known))
        if unknown:
            raise ValueError(f"Unknown setting(s) for {self.title}: {', '.join(unknown)}")
        resolved = {}
        for param in self.params:
            resolved[param.name] = param.coerce(config.get(param.name))
        return resolved


TEXT_FORMATS = ("chat/v1", "instruction/v1", "text/v1")

SFT = Executor(
    id="sft",
    title="Supervised fine-tuning (LoRA or full)",
    description=(
        "Fine-tunes a causal language model with Hugging Face Transformers. LoRA trains a small adapter and "
        "fits on modest hardware; full fine-tuning updates every weight and needs much more memory."
    ),
    interfaces=("causal-lm",),
    formats=TEXT_FORMATS,
    providers=("local", "runpod"),
    module="workbench.trainers.sft",
    params=(
        Param("method", "choice", "lora", "Method", "LoRA trains a small adapter. Full updates all weights.", choices=("lora", "full")),
        Param("epochs", "float", 1.0, "Epochs", "Passes over the training split.", 0.01, 100),
        Param("max_steps", "int", 0, "Max steps", "Stop after this many optimizer steps. 0 uses epochs.", 0, 1_000_000),
        Param("learning_rate", "float", 2e-4, "Learning rate", "2e-4 is a good LoRA start; use ~1e-5 for full.", 1e-8, 1.0),
        Param("batch_size", "int", 4, "Batch size", "Examples per device step.", 1, 1024),
        Param("gradient_accumulation", "int", 1, "Gradient accumulation", "Steps to accumulate before an update.", 1, 1024),
        Param("max_length", "int", 1024, "Max sequence length", "Longer examples are truncated.", 32, 131072),
        Param("loss_on", "choice", "completion", "Learn from", "Only the answer tokens, or every token.", choices=("completion", "all")),
        Param("checkpoints", "int", 4, "Checkpoints", "Evenly spaced checkpoints to save and score.", 1, 50),
        Param("lora_r", "int", 16, "LoRA rank", "Adapter size. Higher learns more but uses more memory.", 1, 1024, advanced=True),
        Param("lora_alpha", "int", 32, "LoRA alpha", "Adapter scaling, often 2 x rank.", 1, 4096, advanced=True),
        Param("lora_dropout", "float", 0.05, "LoRA dropout", minimum=0, maximum=0.9, advanced=True),
        Param("target_modules", "str", "all-linear", "LoRA target modules", "'all-linear' or a comma list such as q_proj,v_proj.", advanced=True),
        Param("lr_scheduler", "choice", "cosine", "LR schedule", choices=("cosine", "linear", "constant"), advanced=True),
        Param("warmup_ratio", "float", 0.03, "Warmup ratio", minimum=0, maximum=0.5, advanced=True),
        Param("weight_decay", "float", 0.0, "Weight decay", minimum=0, maximum=1, advanced=True),
        Param("precision", "choice", "auto", "Precision", "auto picks bf16 on capable GPUs, fp32 elsewhere.", choices=("auto", "bf16", "fp16", "fp32"), advanced=True),
        Param("gradient_checkpointing", "bool", False, "Gradient checkpointing", "Saves memory at some speed cost.", advanced=True),
        Param("seed", "int", 42, "Seed", minimum=0, maximum=2**31 - 1, advanced=True),
        Param("suite_max_items", "int", 200, "Suite items per checkpoint", "Cap for scoring each checkpoint on the recipe's suite.", 1, 100000, advanced=True),
        Param("max_new_tokens", "int", 256, "Max new tokens (scoring)", minimum=1, maximum=8192, advanced=True),
    ),
)

SIMULATE = Executor(
    id="simulate",
    title="Simulated training (no GPU, no downloads)",
    description="Produces realistic-looking progress, metrics and checkpoints without loading a model. Use it to try the platform.",
    interfaces=("causal-lm", "unsupported"),
    formats=TEXT_FORMATS,
    providers=("local", "runpod"),  # on RunPod it is a cheap end-to-end check of your setup
    module="workbench.trainers.simulate",
    requires_ml=False,
    params=(
        Param("steps", "int", 60, "Steps", minimum=1, maximum=100000),
        Param("checkpoints", "int", 3, "Checkpoints", minimum=1, maximum=50),
        Param("seconds_per_step", "float", 0.05, "Seconds per step", minimum=0, maximum=60),
        Param("fail_at_step", "int", 0, "Fail at step", "Simulate a crash at this step. 0 never fails.", minimum=0, maximum=100000, advanced=True),
        Param("seed", "int", 7, "Seed", minimum=0, maximum=2**31 - 1, advanced=True),
    ),
)

EVALUATE = Executor(
    id="evaluate",
    title="Evaluate on a suite",
    description="Generates answers for every suite item and scores them.",
    interfaces=("causal-lm",),
    formats=(),
    providers=("local", "runpod"),
    module="workbench.trainers.evaluate",
    selectable=False,
    params=(
        Param("max_items", "int", 0, "Max items", "0 evaluates every item.", 0, 1_000_000),
        Param("max_new_tokens", "int", 256, "Max new tokens", minimum=1, maximum=8192),
        Param("precision", "choice", "auto", "Precision", choices=("auto", "bf16", "fp16", "fp32")),
    ),
)

EXECUTORS: dict[str, Executor] = {item.id: item for item in (SFT, SIMULATE, EVALUATE)}
PROVIDERS = ("local", "runpod")


def executor(executor_id: str) -> Executor:
    try:
        return EXECUTORS[executor_id]
    except KeyError:
        raise ValueError(f"Unknown executor '{executor_id}'") from None


# --------------------------------------------------------------------------- recipes

class RecipeStore:
    def __init__(self, db: Database):
        self.db = db

    def list(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT * FROM recipes ORDER BY updated_at DESC")

    def get(self, recipe_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM recipes WHERE id=? OR name=?", (recipe_id, recipe_id))

    def _clean(self, data: dict[str, Any]) -> dict[str, Any]:
        item = executor(str(data.get("executor") or "sft"))
        if not item.selectable:
            raise ValueError(f"{item.title} cannot be used in a recipe")
        name = str(data.get("name") or "").strip()
        if not name:
            raise ValueError("Give the recipe a name.")
        config = data.get("config") or {}
        if isinstance(config, str):
            config = json.loads(config or "{}")
        providers = data.get("providers") or list(item.providers)
        if isinstance(providers, str):
            providers = [value.strip() for value in providers.split(",") if value.strip()]
        bad = [value for value in providers if value not in item.providers]
        if bad or not providers:
            raise ValueError(f"{item.title} supports providers: {', '.join(item.providers)}")
        for key, table in (("default_model_id", "models"), ("default_dataset_id", "datasets"), ("suite_id", "suites")):
            if data.get(key) and not self.db.one(f"SELECT id FROM {table} WHERE id=?", (data[key],)):
                raise ValueError(f"{key.replace('_', ' ')} does not exist")
        return {
            "name": name,
            "description": str(data.get("description") or ""),
            "executor": item.id,
            "config": dumps(item.validate(config)),
            "providers": dumps(sorted(set(providers))),
            "default_model_id": data.get("default_model_id") or None,
            "default_dataset_id": data.get("default_dataset_id") or None,
            "suite_id": data.get("suite_id") or None,
        }

    def create(self, data: dict[str, Any]) -> dict[str, Any]:
        values = self._clean(data)
        if self.db.one("SELECT id FROM recipes WHERE name=?", (values["name"],)):
            raise ValueError(f"A recipe named '{values['name']}' already exists.")
        recipe_id = new_id()
        stamp = now()
        self.db.insert("recipes", {"id": recipe_id, **values, "revision": 1, "created_at": stamp, "updated_at": stamp})
        return self.get(recipe_id)  # type: ignore[return-value]

    def update(self, recipe_id: str, data: dict[str, Any]) -> dict[str, Any]:
        current = self.get(recipe_id)
        if not current:
            raise KeyError(recipe_id)
        merged = {**current, **data}
        values = self._clean(merged)
        clash = self.db.one("SELECT id FROM recipes WHERE name=? AND id<>?", (values["name"], current["id"]))
        if clash:
            raise ValueError(f"A recipe named '{values['name']}' already exists.")
        self.db.update("recipes", current["id"], {**values, "revision": current["revision"] + 1, "updated_at": now()})
        return self.get(current["id"])  # type: ignore[return-value]

    def delete(self, recipe_id: str) -> None:
        self.db.execute("DELETE FROM recipes WHERE id=?", (recipe_id,))


# --------------------------------------------------------------------- compatibility

def estimate_memory_gb(parameters: int | None, method: str = "lora", batch_size: int = 4, max_length: int = 1024) -> float | None:
    """A deliberately rough training-memory estimate, used for guidance only."""
    if not parameters:
        return None
    billions = parameters / 1e9
    activations = 0.25 * batch_size * max_length / 1024 * max(1.0, billions ** 0.5)
    if method == "full":
        return round(billions * 16 * 1.1 + activations + 2, 1)
    return round(billions * 2 * 1.15 + activations + 2, 1)


def check_compatibility(*, model: dict | None, recipe: dict | None, dataset: dict | None, provider: str,
                        runpod_blockers: list[str] | None = None, ml_ready: bool | None = None) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    warnings: list[str] = []
    if not recipe:
        issues.append({"field": "recipe", "message": "Choose a recipe."})
        return {"ok": False, "issues": issues, "warnings": warnings}
    item = executor(recipe["executor"])
    if not model:
        issues.append({"field": "model", "message": "Choose a model."})
    elif model["interface"] not in item.interfaces:
        issues.append({"field": "model", "message": f"{item.title} cannot train {model['repo']} (interface '{model['interface']}')."})
    if not dataset:
        issues.append({"field": "dataset", "message": "Choose a dataset."})
    elif dataset["format"] not in item.formats:
        issues.append({"field": "dataset", "message": f"{item.title} cannot read {dataset['format']} data."})
    providers = recipe.get("providers") or []
    if provider not in PROVIDERS:
        issues.append({"field": "provider", "message": "Choose Local or RunPod."})
    elif provider not in providers or provider not in item.providers:
        issues.append({"field": "provider", "message": f"This recipe does not allow the {provider} provider."})
    elif provider == "runpod":
        for blocker in runpod_blockers or []:
            issues.append({"field": "provider", "message": blocker})
    elif provider == "local" and item.requires_ml and ml_ready is False:
        issues.append({"field": "provider", "message": "Local training needs the ML extras. Run: pip install 'model-workbench[train]' (or set WORKBENCH_PYTHON)."})
    memory = None
    if model and item.id == "sft":
        config = recipe.get("config") or {}
        memory = estimate_memory_gb(model.get("parameters"), config.get("method", "lora"), int(config.get("batch_size", 4)), int(config.get("max_length", 1024)))
        if model.get("gated"):
            warnings.append("This model is gated on Hugging Face. The machine that trains needs an HF_TOKEN with access.")
        if config.get("method") == "full" and (model.get("parameters") or 0) > 3e9:
            warnings.append("Full fine-tuning a model this size needs a large GPU. LoRA is usually the better choice.")
    return {"ok": not issues, "issues": issues, "warnings": warnings, "estimated_memory_gb": memory}
