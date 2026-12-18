"""Helpers shared by the ML executors (training, evaluation, serving).

Imports of torch/transformers/peft happen inside functions so this module can be
imported (and its pure-Python parts tested) without the ML extras installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import signal
from pathlib import Path
from typing import Any, Iterable

from workbench.runner.protocol import emit
from workbench.scoring import score as score_answer, summarize


class StopFlag:
    """Set when the runner asks the trainer to stop (SIGTERM/SIGINT)."""

    def __init__(self) -> None:
        self.stopped = False
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGINT, self._handle)

    def _handle(self, _signum, _frame) -> None:
        self.stopped = True


def load_spec(path: str) -> dict[str, Any]:
    spec = json.loads(Path(path).read_text())
    base = Path(path).resolve().parent
    for section in ("dataset", "suite", "target"):
        block = spec.get(section) or {}
        for key in ("train_path", "eval_path", "path", "adapter_path"):
            if block.get(key) and not os.path.isabs(block[key]):
                block[key] = str((base / block[key]).resolve())
    return spec


def output_dir() -> Path:
    path = Path(os.environ.get("WB_OUTPUT_DIR") or "output")
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_jsonl(path: str | None, limit: int = 0) -> list[dict[str, Any]]:
    if not path or not Path(path).is_file():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


# ------------------------------------------------------------------- devices

def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str, precision: str = "auto"):
    import torch

    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision == "fp32":
        return torch.float32
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def report_resources(device: str) -> None:
    import torch

    details: dict[str, Any] = {"device": device, "torch": torch.__version__, "platform": platform.platform()}
    try:
        import transformers

        details["transformers"] = transformers.__version__
    except ImportError:
        pass
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        details.update(gpu=props.name, gpu_count=torch.cuda.device_count(), gpu_memory_gb=round(props.total_memory / 2**30, 1))
    elif device == "mps":
        details.update(gpu="Apple GPU (MPS)", note="GPU memory telemetry is not available on MPS.")
    emit("resource", **details)


def memory_snapshot(device: str) -> dict[str, float]:
    import torch

    if device == "cuda":
        return {"gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        return {"gpu_memory_gb": round(torch.mps.current_allocated_memory() / 2**30, 2)}
    return {}


# -------------------------------------------------------------- model loading

def load_tokenizer(repo: str, revision: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, token=os.environ.get("HF_TOKEN") or None)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(repo: str, revision: str, device: str, dtype, adapter_path: str | None = None, trainable: bool = False):
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"revision": revision, "token": os.environ.get("HF_TOKEN") or None}
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=dtype, **kwargs)
    if adapter_path:
        if (Path(adapter_path) / "adapter_config.json").is_file():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=trainable)
        else:
            try:
                model = AutoModelForCausalLM.from_pretrained(adapter_path, dtype=dtype)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(adapter_path, torch_dtype=dtype)
    model.to(device)
    return model


# ------------------------------------------------------------ formatting

def has_chat_template(tokenizer) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


def render_prompt(tokenizer, item: dict[str, Any]) -> str:
    """Text the model should continue, for a suite item or a chat request."""
    if "messages" in item:
        messages = item["messages"]
    else:
        messages = [{"role": "user", "content": item["prompt"]}]
    if has_chat_template(tokenizer):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages)
    return text + "Assistant: "


def as_messages(record: dict[str, Any]) -> list[dict[str, str]] | None:
    if "messages" in record:
        return record["messages"]
    if "prompt" in record:
        return [{"role": "user", "content": record["prompt"]}, {"role": "assistant", "content": record["completion"]}]
    return None


def encode_record(tokenizer, record: dict[str, Any], max_length: int, loss_on: str = "completion") -> dict[str, list[int]] | None:
    """Token ids and labels for one training record. Prompt tokens get label -100 when
    training on completions only."""
    eos = tokenizer.eos_token or ""
    messages = as_messages(record)
    if messages is None:
        full_text, prompt_text = record["text"] + eos, ""
    elif has_chat_template(tokenizer):
        full_text = tokenizer.apply_chat_template(messages, tokenize=False)
        prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = render_prompt(tokenizer, {"messages": messages[:-1]})
        full_text = prompt_text + messages[-1]["content"] + eos
    # Chat templates already contain any special tokens the model expects.
    ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = list(ids)
    if loss_on == "completion" and prompt_text and full_text.startswith(prompt_text):
        prompt_len = min(len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"]), len(ids))
        labels = [-100] * prompt_len + ids[prompt_len:]
    ids, labels = ids[:max_length], labels[:max_length]
    if all(label == -100 for label in labels):
        return None  # the answer was truncated away entirely
    return {"input_ids": ids, "labels": labels}


def collate(batch: list[dict[str, list[int]]], pad_id: int):
    import torch

    width = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for row, item in enumerate(batch):
        length = len(item["input_ids"])
        input_ids[row, :length] = torch.tensor(item["input_ids"])
        labels[row, :length] = torch.tensor(item["labels"])
        attention[row, :length] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention}


def batches(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


# ------------------------------------------------------------- generation

def generate(model, tokenizer, prompts: list[str], device: str, max_new_tokens: int = 256, batch_size: int = 8,
             temperature: float = 0.0) -> list[str]:
    import torch

    outputs: list[str] = []
    original_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        model.eval()
        for chunk in batches(prompts, batch_size):
            encoded = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            options: dict[str, Any] = {"max_new_tokens": max_new_tokens, "pad_token_id": tokenizer.pad_token_id}
            if temperature > 0:
                options.update(do_sample=True, temperature=temperature)
            else:
                options.update(do_sample=False)
            with torch.no_grad():
                generated = model.generate(**encoded, **options)
            for row in generated[:, encoded["input_ids"].shape[1]:]:
                outputs.append(tokenizer.decode(row, skip_special_tokens=True).strip())
    finally:
        tokenizer.padding_side = original_side
    return outputs


def score_suite(model, tokenizer, items: list[dict[str, Any]], device: str, max_new_tokens: int,
                on_progress=None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prompts = [render_prompt(tokenizer, item) for item in items]
    answers: list[str] = []
    for index, chunk in enumerate(batches(prompts, 8)):
        answers.extend(generate(model, tokenizer, chunk, device, max_new_tokens))
        if on_progress:
            on_progress(min(len(prompts), (index + 1) * 8), len(prompts))
    scores, exact, samples = [], [], []
    for item, answer in zip(items, answers):
        value = score_answer(answer, item["expected"], item.get("scorer", "exact"))
        scores.append(value)
        exact.append(value >= 1.0)
        samples.append({"id": item.get("id"), "output": answer[:2000], "expected": item["expected"], "score": value})
    return summarize(scores, exact), samples


def eval_loss(model, tokenizer, encoded: list[dict[str, list[int]]], device: str, batch_size: int) -> float | None:
    import torch

    if not encoded:
        return None
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for chunk in batches(encoded, batch_size):
            batch = {key: value.to(device) for key, value in collate(chunk, tokenizer.pad_token_id).items()}
            tokens = int((batch["labels"] != -100).sum())
            loss = model(**batch).loss
            total += loss.detach().item() * tokens
            count += tokens
    model.train()
    return round(total / max(count, 1), 5)


# -------------------------------------------------------------- artifacts

def emit_artifacts(folder: Path, root: Path, kind: str) -> list[dict[str, Any]]:
    emitted = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        payload = {"name": path.relative_to(root).as_posix(), "kind": kind, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
        emit("artifact", **payload)
        emitted.append(payload)
    return emitted
