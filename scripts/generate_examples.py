#!/usr/bin/env python3
"""Generate the synthetic example dataset and evaluation suite.

Everything here is invented from templates with a fixed seed, so the files are
reproducible and contain no real customer, company or personal data.

The task: turn a short, informal order message into JSON with the keys
item, color, quantity, city and deadline (null when not mentioned).

Usage: python scripts/generate_examples.py [output_dir]
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

SYSTEM = ("Extract the order from the message. Reply with only JSON using the keys "
          "item, color, quantity, city and deadline. Use null for anything not mentioned.")
ITEMS = ["mug", "notebook", "backpack", "lamp", "umbrella", "scarf", "water bottle", "desk chair", "kettle", "phone case",
         "picture frame", "yoga mat", "candle", "tea towel", "plant pot", "headphones", "wall clock", "pillow", "blanket", "toolbox"]
COLORS = ["red", "blue", "green", "black", "white", "yellow", "grey", "orange", "purple", "pink", "navy", "teal"]
CITIES = ["Lisbon", "Denver", "Osaka", "Nairobi", "Toronto", "Melbourne", "Oslo", "Lima", "Austin", "Dublin", "Seoul",
          "Porto", "Calgary", "Accra", "Valencia", "Leeds", "Hobart", "Quito", "Tallinn", "Boise"]
DEADLINES = ["Friday", "Monday", "tomorrow", "next week", "the 14th", "end of month", "Wednesday", "this weekend"]
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten", 12: "twelve"}

TRAIN_TEMPLATES = [
    "Hi, can you send {qty} {color} {items} to {city} by {deadline}?",
    "I'd like {qty} {items} in {color}, shipping to {city}.",
    "Please ship {qty} {color} {items} to our {city} office.",
    "Order: {qty} x {color} {item}, deliver to {city} before {deadline}.",
    "need {qty} {items} asap, {color} if possible. address is in {city}",
    "Could I get {qty} {items}? Any color is fine. Send to {city} by {deadline}.",
    "We want {qty} {color} {items}. No rush.",
    "Hello! {qty} {items} please, {color} ones, for delivery in {city}.",
    "Can {city} get {qty} {color} {items} by {deadline}?",
    "Requesting {qty} {items} ({color}) for our team in {city}, needed {deadline}.",
]
# Held-out phrasings so the suite checks generalization, not memorized templates.
SUITE_TEMPLATES = [
    "Quick one: {qty} {color} {items} to {city}, must arrive {deadline}.",
    "Our {city} store is out of {items}. Send {qty} more in {color}.",
    "{qty} {items} for {city} please. We prefer {color}.",
    "Put me down for {qty} {color} {items}, by {deadline} if you can.",
]


def plural(item: str, quantity: int) -> str:
    if quantity == 1:
        return item
    if item.endswith(("ch", "sh", "s", "x")):
        return item + "es"
    return item + "s"


def make_example(rng: random.Random, template: str) -> tuple[str, dict]:
    quantity = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25])
    item = rng.choice(ITEMS)
    answer = {"item": item, "color": None, "quantity": quantity, "city": None, "deadline": None}
    values = {"item": item, "items": plural(item, quantity), "qty": quantity}
    if quantity in NUMBER_WORDS and rng.random() < 0.3:
        values["qty"] = NUMBER_WORDS[quantity]
    if "{color}" in template and "Any color" not in template:
        values["color"] = answer["color"] = rng.choice(COLORS)
    if "{city}" in template:
        values["city"] = answer["city"] = rng.choice(CITIES)
    if "{deadline}" in template:
        values["deadline"] = answer["deadline"] = rng.choice(DEADLINES)
    return template.format(**values), answer


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "workbench" / "examples"
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261217)
    seen = set()
    train = []
    while len(train) < 600:
        message, answer = make_example(rng, rng.choice(TRAIN_TEMPLATES))
        if message in seen:
            continue
        seen.add(message)
        train.append({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": message},
            {"role": "assistant", "content": json.dumps(answer)},
        ]})
    suite = []
    while len(suite) < 60:
        message, answer = make_example(rng, rng.choice(SUITE_TEMPLATES))
        if message in seen:
            continue
        seen.add(message)
        suite.append({"id": f"order-{len(suite) + 1:03d}", "messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": message}],
            "expected": answer, "scorer": "json"})
    (output / "order-extraction.train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in train))
    (output / "order-extraction.suite.jsonl").write_text("".join(json.dumps(row) + "\n" for row in suite))
    print(f"wrote {len(train)} training records and {len(suite)} suite items to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
