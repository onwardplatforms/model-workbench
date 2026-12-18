"""Load the synthetic example dataset, evaluation suite and starter recipes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from workbench.platform import Workbench

EXAMPLES = Path(__file__).resolve().parent / "examples"


def load_demo(wb: Workbench, model_repo: str | None = None, offline: bool = False) -> dict[str, Any]:
    created: dict[str, Any] = {}
    dataset = next((d for d in wb.datasets.list() if d["name"] == "Order extraction (synthetic)"), None)
    if not dataset:
        dataset = wb.datasets.create("Order extraction (synthetic)", (EXAMPLES / "order-extraction.train.jsonl").read_bytes(),
                                     eval_fraction=0.1, source="example",
                                     description="Synthetic chat examples: turn a short order message into JSON.")
    created["dataset"] = dataset["id"]
    suite = next((s for s in wb.suites.list() if s["name"] == "Order extraction checks"), None)
    if not suite:
        suite = wb.suites.create("Order extraction checks", (EXAMPLES / "order-extraction.suite.jsonl").read_bytes(),
                                 description="Held-out synthetic orders scored field by field.")
    created["suite"] = suite["id"]
    if not wb.recipes.get("Try it: simulated run"):
        wb.recipes.create({"name": "Try it: simulated run", "executor": "simulate", "providers": ["local"],
                           "description": "No downloads or GPU. Shows the full run lifecycle.", "suite_id": suite["id"],
                           "default_dataset_id": dataset["id"]})
    if not wb.recipes.get("LoRA quick start"):
        wb.recipes.create({"name": "LoRA quick start", "executor": "sft", "providers": ["local", "runpod"], "suite_id": suite["id"],
                           "default_dataset_id": dataset["id"],
                           "description": "Small LoRA run that fits a laptop GPU for models up to about 1.5B parameters.",
                           "config": {"method": "lora", "epochs": 2, "learning_rate": 2e-4, "batch_size": 4, "max_length": 512,
                                      "checkpoints": 3, "suite_max_items": 40, "max_new_tokens": 96}})
    created["recipes"] = [r["name"] for r in wb.recipes.list()]
    if model_repo:
        created["model"] = wb.add_model(model_repo, offline=offline)["id"]
    return created
