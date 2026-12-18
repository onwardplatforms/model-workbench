"""Simulated training: realistic progress without a model, GPU or downloads.

Useful for trying the interface, for tests, and for checking a RunPod-free setup.
Run: python -m workbench.trainers.simulate spec.json
"""

from __future__ import annotations

import json
import math
import random
import sys
import time

from workbench.runner.protocol import emit
from workbench.trainers.common import StopFlag, emit_artifacts, load_spec, output_dir, read_jsonl
from workbench.trainers.sft import choose_best, plan_checkpoints


def simulate(spec: dict) -> int:
    stop = StopFlag()
    config = spec["config"]
    rng = random.Random(config["seed"])
    out = output_dir()
    steps = config["steps"]
    emit("phase", phase="preparing", progress=0.01)
    emit("resource", device="simulated", note="No model is loaded in simulation mode.")
    rows = read_jsonl(spec["dataset"]["train_path"])
    emit("log", message=f"Simulating {steps} steps over {len(rows)} training records.")
    suite = spec.get("suite") or {}
    if suite.get("path"):
        emit("evaluation", target="base", metrics={"score": 0.2, "items": int(suite.get("items") or 0), "simulated": True},
             suite_digest=suite.get("digest"))
    plan = plan_checkpoints(steps, config["checkpoints"])
    checkpoints = []
    for step in range(1, steps + 1):
        if stop.stopped:
            emit("cancelled", reason="stopped by request")
            return 0
        if config["fail_at_step"] and step == config["fail_at_step"]:
            print("Simulated failure: CUDA out of memory (not really).", flush=True)
            return 1
        progress = step / steps
        loss = 2.2 * math.exp(-3.0 * progress) + 0.35 + rng.uniform(-0.05, 0.05)
        emit("metric", step=step, epoch=round(progress, 3),
             values={"loss": round(loss, 4), "learning_rate": 2e-4 * (1 - progress), "grad_norm": round(rng.uniform(0.3, 1.2), 3)})
        emit("phase", phase="training", progress=round(0.05 + 0.85 * progress, 4))
        if step in plan:
            folder = out / f"checkpoint-{step}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "adapter_config.json").write_text(json.dumps({"simulated": True, "step": step}))
            eval_loss = round(loss + 0.08 + rng.uniform(0, 0.04) + (0.25 if progress > 0.9 else 0), 4)
            checkpoints.append({"step": step, "path": folder.name, "eval_loss": eval_loss})
            emit("checkpoint", step=step, path=folder.name, eval_loss=eval_loss)
        time.sleep(config["seconds_per_step"])
    for item in checkpoints:
        item["score"] = round(max(0.0, min(1.0, 1.2 - item["eval_loss"] / 2)), 4)
        if suite.get("path"):
            emit("evaluation", target=f"checkpoint:{item['step']}", step=item["step"],
                 metrics={"score": item["score"], "eval_loss": item["eval_loss"], "simulated": True}, suite_digest=suite.get("digest"))
    best_step, metric, value = choose_best(checkpoints)
    emit("selection", best_step=best_step, metric=metric, value=value)
    final = out / "final"
    final.mkdir(exist_ok=True)
    (final / "workbench-manifest.json").write_text(json.dumps({"simulated": True, "best_step": best_step}, indent=2))
    for item in checkpoints:
        emit_artifacts(out / item["path"], out, "checkpoint")
    emit_artifacts(final, out, "final")
    emit("completed", summary={"best_step": best_step, "selected_by": metric, "value": value, "simulated": True})
    return 0


def main() -> int:
    return simulate(load_spec(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
