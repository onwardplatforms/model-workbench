"""Scorers for evaluation suites. Standard library only, so the trainer and the tests share them."""

from __future__ import annotations

import json
import re
from typing import Any


def _normalize(text: str) -> str:
    return " ".join(str(text).strip().split()).lower()


def extract_json(text: str) -> Any:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


def score(output: str, expected: Any, scorer: str = "exact") -> float:
    """Return a score in [0, 1] for one generated answer."""
    if scorer == "exact":
        return float(_normalize(output) == _normalize(expected))
    if scorer == "contains":
        options = expected if isinstance(expected, list) else [expected]
        return float(any(_normalize(option) in _normalize(output) for option in options))
    if scorer == "regex":
        return float(re.search(str(expected), output, re.S) is not None)
    if scorer == "json":
        actual = extract_json(output)
        if isinstance(expected, str):
            try:
                expected = json.loads(expected)
            except json.JSONDecodeError:
                return 0.0
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or not expected:
                return 0.0
            hits = sum(1 for key, value in expected.items() if _normalize(json.dumps(actual.get(key))) == _normalize(json.dumps(value)))
            return hits / len(expected)
        return float(actual == expected)
    raise ValueError(f"unknown scorer {scorer}")


def summarize(scores: list[float], exact: list[bool] | None = None) -> dict[str, float]:
    if not scores:
        return {"score": 0.0, "items": 0}
    result = {"score": round(sum(scores) / len(scores), 4), "items": len(scores)}
    if exact is not None:
        result["fully_correct"] = round(sum(exact) / len(exact), 4)
    return result
