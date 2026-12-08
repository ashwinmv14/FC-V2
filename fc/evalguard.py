"""EvalGuard (live): run the golden set against a vLLM OpenAI-compatible endpoint and persist a run.

Scoring is a PROXY, same family as EvalGuard V1:
  accuracy    = share of answers with cosine(answer, reference) >= pass_threshold
  halluc_rate = share of non-empty answers with cosine < halluc_threshold (semantically off-topic)
Swap in your V1 grounding logic if you want a stricter hallucination metric.
"""
import json
import os
import time
import uuid

import numpy as np
import requests

from . import config as C

_EMB = None


def _embedder():
    global _EMB
    if _EMB is None:
        from sentence_transformers import SentenceTransformer
        _EMB = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMB


def _cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def load_golden(path="golden/golden.jsonl"):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _ask(item, model, base_url, timeout=90):
    q = item["question"]
    if item.get("context"):
        q = f"Context:\n{item['context']}\n\nQuestion: {q}"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer concisely in one or two sentences."},
            {"role": "user", "content": q},
        ],
        "max_tokens": 128,
        "temperature": 0,
    }
    t0 = time.time()
    try:
        r = requests.post(f"{base_url}/v1/chat/completions", json=body, timeout=timeout)
        lat = time.time() - t0
        if r.status_code != 200:
            return None, lat, f"http_{r.status_code}"
        return r.json()["choices"][0]["message"]["content"].strip(), lat, None
    except requests.RequestException as e:
        return None, time.time() - t0, type(e).__name__


def run_eval(scenario, model, base_url=None, golden_path="golden/golden.jsonl",
             pass_threshold=0.55, halluc_threshold=0.35):
    base_url = base_url or C.VLLM_URL
    items = load_golden(golden_path)
    start = time.time()
    rows, lats, errors = [], [], 0
    for it in items:
        ans, lat, err = _ask(it, model, base_url)
        lats.append(lat)
        if err or not ans:
            errors += 1
            rows.append({"id": it["id"], "error": err or "empty"})
            continue
        e = _embedder().encode([ans, it["reference"]])
        rows.append({"id": it["id"], "category": it["category"], "cos": _cos(e[0], e[1]), "answer": ans})
    end = time.time()

    scored = [r for r in rows if "cos" in r]
    n = len(items)
    run = {
        "run_id": uuid.uuid4().hex[:8],
        "scenario": scenario,
        "model": model,
        "start": start,
        "end": end,
        "n": n,
        "errors": errors,
        "error_rate": errors / n,
        "accuracy": sum(r["cos"] >= pass_threshold for r in scored) / n,  # errors count as failures
        "halluc_rate": (sum(r["cos"] < halluc_threshold for r in scored) / len(scored)) if scored else 0.0,
        "p95_latency_s": float(np.percentile(lats, 95)),
        "mean_latency_s": float(np.mean(lats)),
        "rows": rows,
    }
    save_run(run)
    return run


def save_run(run):
    d = os.path.join(C.DATA_DIR, "runs")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{int(run['start'])}_{run['run_id']}.json"), "w") as f:
        json.dump(run, f, indent=2)


def load_runs():
    d = os.path.join(C.DATA_DIR, "runs")
    if not os.path.isdir(d):
        return []
    runs = []
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json"):
            with open(os.path.join(d, fn)) as f:
                runs.append(json.load(f))
    return sorted(runs, key=lambda r: r["start"])
