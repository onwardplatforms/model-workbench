"""Training datasets and evaluation suites.

A dataset version is immutable. Importing normalizes records into one of three
formats, validates every row, splits it deterministically into train and eval files,
and records a SHA-256 digest. Importing the same name again creates the next version.

Formats (the "input contract" a trainer declares it can read):

* ``chat/v1``         {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}]}
* ``instruction/v1``  {"prompt": "...", "completion": "..."}  (also accepts Alpaca-style
                      instruction/input/output columns)
* ``text/v1``         {"text": "..."}
"""

from __future__ import annotations

import csv
import shutil
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Iterable

from workbench.db import Database
from workbench.util import new_id, now, sha256_file, slug

FORMATS = ("chat/v1", "instruction/v1", "text/v1")
ROLES = {"system", "user", "assistant"}
MAX_ERRORS = 20


class DatasetError(ValueError):
    def __init__(self, message: str, errors: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or []


def parse_records(content: bytes | str, filename: str = "data.jsonl") -> list[dict[str, Any]]:
    text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
    lower = filename.lower()
    if lower.endswith(".csv"):
        return [dict(row) for row in csv.DictReader(io.StringIO(text))]
    stripped = text.lstrip()
    if lower.endswith(".json") or stripped.startswith("["):
        value = json.loads(text)
        if isinstance(value, dict):
            value = value.get("data") or value.get("rows") or []
        if not isinstance(value, list):
            raise DatasetError("A JSON file must contain a list of records.")
        return [item for item in value if isinstance(item, dict)]
    records = []
    errors = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            errors.append(f"line {number}: invalid JSON ({error.msg})")
            continue
        if not isinstance(item, dict):
            errors.append(f"line {number}: expected a JSON object")
            continue
        records.append(item)
        if len(errors) >= MAX_ERRORS:
            break
    if errors:
        raise DatasetError("Some lines could not be read.", errors)
    return records


def detect_format(records: list[dict[str, Any]]) -> str:
    sample = records[:20]
    if not sample:
        raise DatasetError("The dataset is empty.")
    if all("messages" in row for row in sample):
        return "chat/v1"
    if all(("prompt" in row and "completion" in row) or ("instruction" in row and "output" in row) for row in sample):
        return "instruction/v1"
    if all("text" in row for row in sample):
        return "text/v1"
    def kind(row: dict[str, Any]) -> str:
        if "messages" in row:
            return "chat ('messages')"
        if ("prompt" in row and "completion" in row) or ("instruction" in row and "output" in row):
            return "prompt and completion"
        if "text" in row:
            return "text"
        return "unknown"

    kinds = [kind(row) for row in sample]
    if "unknown" not in kinds and len(set(kinds)) > 1:
        first = kinds[0]
        position = next(i for i, k in enumerate(kinds) if k != first) + 1
        raise DatasetError(f"Records mix formats: record 1 is {first}, but record {position} is {kinds[position - 1]}. "
                           "Use one format for the whole file.")
    unknown = kinds.index("unknown") if "unknown" in kinds else 0
    keys = sorted(sample[unknown].keys())
    raise DatasetError(
        f"Could not tell the format of record {unknown + 1}. Use 'messages', 'prompt'+'completion', or 'text' fields "
        f"(found: {', '.join(keys) or 'none'})."
    )


def normalize_record(row: dict[str, Any], fmt: str) -> dict[str, Any]:
    if fmt == "chat/v1":
        messages = row.get("messages")
        if isinstance(messages, str):
            messages = json.loads(messages)
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list")
        clean = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("each message must be an object")
            role = str(message.get("role", "")).strip()
            content = message.get("content")
            if role not in ROLES:
                raise ValueError(f"unknown role '{role}'")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("each message needs non-empty text 'content'")
            clean.append({"role": role, "content": content})
        if clean[-1]["role"] != "assistant":
            raise ValueError("the last message must be from the assistant (that is what the model learns)")
        return {"messages": clean}
    if fmt == "instruction/v1":
        if "prompt" in row:
            prompt, completion = row.get("prompt"), row.get("completion")
        else:
            prompt = str(row.get("instruction") or "")
            extra = str(row.get("input") or "").strip()
            prompt = f"{prompt}\n\n{extra}" if extra else prompt
            completion = row.get("output")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("'prompt' must be non-empty text")
        if not isinstance(completion, str) or not completion.strip():
            raise ValueError("'completion' must be non-empty text")
        return {"prompt": prompt, "completion": completion}
    if fmt == "text/v1":
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("'text' must be non-empty text")
        return {"text": text}
    raise ValueError(f"unsupported format {fmt}")


def is_eval_row(canonical_line: str, fraction: float) -> bool:
    if fraction <= 0:
        return False
    bucket = int(hashlib.sha256(canonical_line.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < fraction


def prepare(records: Iterable[dict[str, Any]], fmt: str | None, eval_fraction: float) -> tuple[str, list[str], list[str]]:
    records = list(records)
    fmt = fmt or detect_format(records)
    if fmt not in FORMATS:
        raise DatasetError(f"Unknown format '{fmt}'. Choose one of {', '.join(FORMATS)}.")
    if not 0 <= eval_fraction < 0.9:
        raise DatasetError("The evaluation share must be between 0 and 0.9.")
    errors: list[str] = []
    lines: list[str] = []
    seen: set[str] = set()
    for index, row in enumerate(records, 1):
        try:
            line = json.dumps(normalize_record(row, fmt), sort_keys=True, ensure_ascii=False)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            if len(errors) < MAX_ERRORS:
                errors.append(f"record {index}: {error}")
            continue
        if line in seen:
            continue
        seen.add(line)
        lines.append(line)
    if errors:
        raise DatasetError(f"{len(errors)} record(s) are invalid.", errors)
    if len(lines) < 2:
        raise DatasetError("A dataset needs at least two distinct records.")
    train = [line for line in lines if not is_eval_row(line, eval_fraction)]
    held_out = [line for line in lines if is_eval_row(line, eval_fraction)]
    if eval_fraction > 0 and not held_out:
        held_out, train = train[-1:], train[:-1]
    if not train:
        raise DatasetError("Every record landed in the evaluation split. Lower the evaluation share.")
    return fmt, train, held_out


def _fresh_folder(folder: Path) -> Path:
    # A folder without a database row is left over from an interrupted import.
    if folder.exists():
        for child in folder.iterdir():
            child.chmod(0o644)
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


class DatasetStore:
    def __init__(self, db: Database, root: Path):
        self.db = db
        self.root = root

    def list(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT * FROM datasets ORDER BY name, version DESC")

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM datasets WHERE id=?", (dataset_id,))

    def create(self, name: str, content: bytes | str, *, filename: str = "data.jsonl", fmt: str | None = None,
               eval_fraction: float = 0.1, source: str = "upload", description: str = "") -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise DatasetError("Give the dataset a name.")
        records = parse_records(content, filename)
        fmt, train, held_out = prepare(records, fmt, eval_fraction)
        with self.db.transaction() as tx:
            row = tx.execute("SELECT COALESCE(MAX(version),0)+1 AS v FROM datasets WHERE name=?", (name,)).fetchone()
            version = row["v"]
            folder = _fresh_folder(self.root / slug(name) / f"v{version}")
            (folder / "train.jsonl").write_text("".join(line + "\n" for line in train), encoding="utf-8")
            (folder / "eval.jsonl").write_text("".join(line + "\n" for line in held_out), encoding="utf-8")
            manifest = {
                "name": name, "version": version, "format": fmt,
                "train": {"rows": len(train), "sha256": sha256_file(folder / "train.jsonl")},
                "eval": {"rows": len(held_out), "sha256": sha256_file(folder / "eval.jsonl")},
            }
            # The digest identifies the content, so identical data has the same digest in any version.
            digest = hashlib.sha256(json.dumps({"format": fmt, "train": manifest["train"]["sha256"],
                                                "eval": manifest["eval"]["sha256"]}, sort_keys=True).encode()).hexdigest()
            manifest["digest"] = digest
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
            dataset_id = new_id()
            tx.execute(
                "INSERT INTO datasets (id,name,version,format,path,digest,rows,train_rows,eval_rows,eval_fraction,source,description,created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (dataset_id, name, version, fmt, str(folder), digest, len(train) + len(held_out), len(train),
                 len(held_out), eval_fraction, source, description, now()),
            )
        for path in folder.iterdir():
            path.chmod(0o444)
        return self.get(dataset_id)  # type: ignore[return-value]

    def items(self, dataset_id: str, split: str = "train", offset: int = 0, limit: int = 50, query: str = "") -> dict[str, Any]:
        dataset = self.get(dataset_id)
        if not dataset:
            raise KeyError(dataset_id)
        if split not in ("train", "eval"):
            raise DatasetError("split must be 'train' or 'eval'")
        rows: list[dict[str, Any]] = []
        total = 0
        query = query.lower().strip()
        with open(Path(dataset["path"]) / f"{split}.jsonl", encoding="utf-8") as handle:
            for line in handle:
                if query and query not in line.lower():
                    continue
                if offset <= total < offset + limit:
                    rows.append(json.loads(line))
                total += 1
        return {"total": total, "offset": offset, "items": rows}


# ---------------------------------------------------------------- evaluation suites

SCORERS = ("exact", "contains", "regex", "json")


def normalize_suite_item(row: dict[str, Any]) -> dict[str, Any]:
    if "messages" in row:
        messages = row["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list")
        if messages[-1].get("role") == "assistant":
            raise ValueError("suite prompts must end with a user message; put the answer in 'expected'")
        prompt: Any = {"messages": [{"role": m["role"], "content": m["content"]} for m in messages]}
    elif isinstance(row.get("prompt"), str) and row["prompt"].strip():
        prompt = {"prompt": row["prompt"]}
    else:
        raise ValueError("each item needs 'prompt' or 'messages'")
    if "expected" not in row:
        raise ValueError("each item needs an 'expected' answer")
    scorer = row.get("scorer", "exact")
    if scorer not in SCORERS:
        raise ValueError(f"scorer must be one of {', '.join(SCORERS)}")
    item = {**prompt, "expected": row["expected"], "scorer": scorer}
    if row.get("id") is not None:
        item["id"] = str(row["id"])
    return item


class SuiteStore:
    def __init__(self, db: Database, root: Path):
        self.db = db
        self.root = root

    def list(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT * FROM suites ORDER BY name, version DESC")

    def get(self, suite_id: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM suites WHERE id=?", (suite_id,))

    def create(self, name: str, content: bytes | str, *, filename: str = "suite.jsonl", description: str = "") -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise DatasetError("Give the suite a name.")
        records = parse_records(content, filename)
        errors, items = [], []
        for index, row in enumerate(records, 1):
            try:
                item = normalize_suite_item(row)
            except (ValueError, KeyError, TypeError) as error:
                if len(errors) < MAX_ERRORS:
                    errors.append(f"item {index}: {error}")
                continue
            item.setdefault("id", str(index))
            items.append(item)
        if errors:
            raise DatasetError(f"{len(errors)} suite item(s) are invalid.", errors)
        if not items:
            raise DatasetError("The suite is empty.")
        with self.db.transaction() as tx:
            version = tx.execute("SELECT COALESCE(MAX(version),0)+1 AS v FROM suites WHERE name=?", (name,)).fetchone()["v"]
            folder = _fresh_folder(self.root / slug(name) / f"v{version}")
            path = folder / "suite.jsonl"
            path.write_text("".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
            path.chmod(0o444)
            suite_id = new_id()
            tx.execute(
                "INSERT INTO suites (id,name,version,path,digest,items,description,created_at) VALUES (?,?,?,?,?,?,?,?)",
                (suite_id, name, version, str(path), sha256_file(path), len(items), description, now()),
            )
        return self.get(suite_id)  # type: ignore[return-value]
