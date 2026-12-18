"""Supervised fine-tuning executor (LoRA or full) for causal language models.

Lifecycle, reported through workbench.events/v1:

1. Load the pinned model revision and the dataset splits.
2. Optionally score the untouched base model on the recipe's evaluation suite.
3. Train, saving evenly spaced checkpoints with held-out loss. Training does not pause
   to generate text, so checkpoints are cheap.
4. After training, score every LoRA checkpoint on the suite, pick the best (suite score,
   then held-out loss), and copy it to ``final/``.
5. Emit artifacts and a manifest, then ``completed``.

Run: python -m workbench.trainers.sft spec.json
"""

from __future__ import annotations

import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from workbench.runner.protocol import emit
from workbench.trainers import common


def plan_checkpoints(total_steps: int, count: int) -> list[int]:
    count = max(1, min(count, total_steps))
    return sorted({max(1, round(total_steps * (index + 1) / count)) for index in range(count)})


def choose_best(checkpoints: list[dict[str, Any]]) -> tuple[int, str, float] | None:
    scored = [item for item in checkpoints if item.get("score") is not None]
    if scored:
        best = max(scored, key=lambda item: (item["score"], -(item.get("eval_loss") if item.get("eval_loss") is not None else math.inf), item["step"]))
        return best["step"], "suite_score", best["score"]
    with_loss = [item for item in checkpoints if item.get("eval_loss") is not None]
    if with_loss:
        best = min(with_loss, key=lambda item: (item["eval_loss"], -item["step"]))
        return best["step"], "eval_loss", best["eval_loss"]
    if checkpoints:
        last = max(checkpoints, key=lambda item: item["step"])
        return last["step"], "last_step", float(last["step"])
    return None


def train(spec: dict[str, Any]) -> None:
    import torch
    from transformers import get_scheduler

    stop = common.StopFlag()
    config = spec["config"]
    out = common.output_dir()
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    emit("phase", phase="preparing", progress=0.01)
    device = common.pick_device()
    dtype = common.pick_dtype(device, config["precision"])
    common.report_resources(device)
    model_spec = spec["model"]

    emit("phase", phase="loading model", progress=0.02, message=f"{model_spec['repo']}@{model_spec['sha'][:12]}")
    tokenizer = common.load_tokenizer(model_spec["repo"], model_spec["sha"])
    model = common.load_model(model_spec["repo"], model_spec["sha"], device, dtype)
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    train_rows = common.read_jsonl(spec["dataset"]["train_path"])
    eval_rows = common.read_jsonl(spec["dataset"]["eval_path"], limit=500)
    encode = lambda rows: [item for item in (common.encode_record(tokenizer, row, config["max_length"], config["loss_on"]) for row in rows) if item]
    train_set, eval_set = encode(train_rows), encode(eval_rows)
    if not train_set:
        raise RuntimeError("No training examples remain after tokenization. Increase the max sequence length.")
    emit("log", message=f"Tokenized {len(train_set)} training and {len(eval_set)} held-out examples on {device}.")

    suite_items = common.read_jsonl((spec.get("suite") or {}).get("path"), limit=config["suite_max_items"])
    suite_digest = (spec.get("suite") or {}).get("digest")
    if suite_items:
        emit("phase", phase="scoring base model", progress=0.04)
        metrics, samples = common.score_suite(model, tokenizer, suite_items, device, config["max_new_tokens"])
        emit("evaluation", target="base", metrics=metrics, samples=samples[:50], suite_digest=suite_digest)
        if stop.stopped:
            emit("cancelled", reason="stopped before training")
            return

    if config["method"] == "lora":
        from peft import LoraConfig, get_peft_model

        targets: Any = config["target_modules"].strip() or "all-linear"
        if targets != "all-linear":
            targets = [name.strip() for name in targets.split(",") if name.strip()]
        lora = LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
                          target_modules=targets, task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    emit("log", message=f"Training {trainable:,} of {total_params:,} parameters ({100 * trainable / total_params:.2f}%).")

    per_update = config["batch_size"] * config["gradient_accumulation"]
    steps_per_epoch = max(1, math.ceil(len(train_set) / per_update))
    total_steps = config["max_steps"] or max(1, math.ceil(steps_per_epoch * config["epochs"]))
    checkpoint_steps = plan_checkpoints(total_steps, config["checkpoints"])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    scheduler = get_scheduler(config["lr_scheduler"], optimizer, num_warmup_steps=int(total_steps * config["warmup_ratio"]),
                              num_training_steps=total_steps)
    emit("log", message=f"{total_steps} optimizer steps, checkpoints at {checkpoint_steps}.")

    def batches_forever():
        epoch = 0
        while True:
            order = list(range(len(train_set)))
            random.Random(config["seed"] + epoch).shuffle(order)
            for start in range(0, len(order), config["batch_size"]):
                yield epoch, [train_set[i] for i in order[start:start + config["batch_size"]]]
            epoch += 1

    stream = batches_forever()
    checkpoints: list[dict[str, Any]] = []
    model.train()
    started = time.time()
    tokens_seen = 0
    for step in range(1, total_steps + 1):
        if stop.stopped:
            break
        step_loss = 0.0
        for _ in range(config["gradient_accumulation"]):
            epoch, chunk = next(stream)
            batch = {key: value.to(device) for key, value in common.collate(chunk, tokenizer.pad_token_id).items()}
            tokens_seen += int(batch["attention_mask"].sum())
            loss = model(**batch).loss / config["gradient_accumulation"]
            loss.backward()
            step_loss += loss.detach().item()
        grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        elapsed = max(time.time() - started, 1e-6)
        values = {"loss": round(step_loss, 5), "learning_rate": scheduler.get_last_lr()[0], "grad_norm": round(float(grad_norm), 4),
                  "tokens_per_second": round(tokens_seen / elapsed, 1), **common.memory_snapshot(device)}
        emit("metric", step=step, epoch=round(step / steps_per_epoch, 3), values=values)
        emit("phase", phase="training", progress=round(0.05 + 0.75 * step / total_steps, 4))
        if step in checkpoint_steps:
            path = out / f"checkpoint-{step}"
            loss_value = common.eval_loss(model, tokenizer, eval_set, device, config["batch_size"])
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            checkpoints.append({"step": step, "path": path.name, "eval_loss": loss_value})
            emit("checkpoint", step=step, path=path.name, eval_loss=loss_value)
            if config["method"] == "full" and suite_items:
                # Full checkpoints are too large to reload cheaply, so they are scored in place.
                metrics, samples = common.score_suite(model, tokenizer, suite_items, device, config["max_new_tokens"])
                checkpoints[-1]["score"] = metrics["score"]
                emit("evaluation", target=f"checkpoint:{step}", step=step, metrics={**metrics, "eval_loss": loss_value},
                     samples=samples[:50], suite_digest=suite_digest)
                model.train()

    if stop.stopped:
        if not any(item["step"] == step for item in checkpoints) and step > 1:
            path = out / f"checkpoint-{step}"
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            emit("checkpoint", step=step, path=path.name)
        emit("cancelled", reason="stopped by request; the latest checkpoint was saved")
        return

    if config["method"] == "lora" and suite_items:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        for index, item in enumerate(checkpoints):
            if stop.stopped:
                break
            emit("phase", phase="scoring checkpoints", progress=round(0.82 + 0.13 * index / len(checkpoints), 4),
                 message=f"checkpoint {item['step']}")
            weights = out / item["path"] / "adapter_model.safetensors"
            set_peft_model_state_dict(model, load_file(str(weights), device=device if device != "mps" else "cpu"))
            metrics, samples = common.score_suite(model, tokenizer, suite_items, device, config["max_new_tokens"])
            item["score"] = metrics["score"]
            emit("evaluation", target=f"checkpoint:{item['step']}", step=item["step"], metrics={**metrics, "eval_loss": item["eval_loss"]},
                 samples=samples[:50], suite_digest=suite_digest)

    best = choose_best(checkpoints)
    if best is None:
        raise RuntimeError("Training produced no checkpoints.")
    best_step, metric, value = best
    emit("selection", best_step=best_step, metric=metric, value=value)

    emit("phase", phase="saving", progress=0.96)
    final = out / "final"
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(out / f"checkpoint-{best_step}", final)
    manifest = {
        "protocol": "workbench.events/v1",
        "run_id": spec["run_id"],
        "base_model": {"repo": model_spec["repo"], "revision": model_spec["sha"]},
        "method": config["method"],
        "config": config,
        "dataset": {key: spec["dataset"].get(key) for key in ("name", "version", "digest", "format")},
        "suite": {key: (spec.get("suite") or {}).get(key) for key in ("name", "version", "digest")},
        "checkpoints": checkpoints,
        "best": {"step": best_step, "metric": metric, "value": value},
    }
    (final / "workbench-manifest.json").write_text(json.dumps(manifest, indent=2))
    if config["method"] == "lora":
        for item in checkpoints:
            common.emit_artifacts(out / item["path"], out, "checkpoint")
    common.emit_artifacts(final, out, "final")
    emit("completed", summary={"best_step": best_step, "selected_by": metric, "value": value, "steps": total_steps,
                               "seconds": round(time.time() - started, 1)})


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m workbench.trainers.sft spec.json", file=sys.stderr)
        return 2
    spec = common.load_spec(sys.argv[1])
    try:
        train(spec)
    except Exception as error:  # report, then exit non-zero
        import traceback

        traceback.print_exc()
        emit("failed", error=f"{type(error).__name__}: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
