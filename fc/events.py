"""Append-only infra event log (what the fault injector did, and when)."""
import json
import os
import time

from .config import DATA_DIR

PATH = os.path.join(DATA_DIR, "events.jsonl")


def log_event(type_, **detail):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    e = {"ts": time.time(), "type": type_, "detail": detail}
    with open(PATH, "a") as f:
        f.write(json.dumps(e) + "\n")
    return e


def load_events(path=PATH):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
