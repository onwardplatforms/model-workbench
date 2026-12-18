"""Evaluation executor: score a base model or a trained checkpoint on a suite.

Run: python -m workbench.trainers.evaluate spec.json
"""

from __future__ import annotations

import sys
from typing import Any

from workbench.runner.protocol import emit
from workbench.trainers import common


def evaluate(spec: dict[str, Any]) -> None:
    common.StopFlag()
    config = spec["config"]
    target = spec.get("target") or {}
    emit("phase", phase="preparing", progress=0.01)
    device = common.pick_device()
    common.report_resources(device)
    model_spec = spec["model"]
    emit("phase", phase="loading model", progress=0.05)
    tokenizer = common.load_tokenizer(model_spec["repo"], model_spec["sha"])
    model = common.load_model(model_spec["repo"], model_spec["sha"], device, common.pick_dtype(device, config["precision"]),
                              adapter_path=target.get("adapter_path"))
    items = common.read_jsonl(spec["suite"]["path"], limit=config["max_items"])
    if not items:
        raise RuntimeError("The evaluation suite is empty.")

    def progress(done: int, total: int) -> None:
        emit("phase", phase="generating", progress=round(0.1 + 0.85 * done / total, 4), message=f"{done}/{total} items")

    metrics, samples = common.score_suite(model, tokenizer, items, device, config["max_new_tokens"], progress)
    label = "base" if target.get("kind") == "base" else f"checkpoint:{target.get('step')}"
    emit("evaluation", target=label, step=target.get("step"), metrics=metrics, samples=samples[:200],
         suite_digest=spec["suite"].get("digest"))
    emit("completed", summary=metrics)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m workbench.trainers.evaluate spec.json", file=sys.stderr)
        return 2
    try:
        evaluate(common.load_spec(sys.argv[1]))
    except Exception as error:
        import traceback

        traceback.print_exc()
        emit("failed", error=f"{type(error).__name__}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
