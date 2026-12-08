"""Load generator used for the KV-cache-pressure scenario."""
import threading
import time

import requests

from . import config as C

LONG_PROMPT = ("Write a very detailed, multi-section technical essay on how distributed systems fail, "
               "covering networking, storage, scheduling, and human factors. Be exhaustive.")


def _worker(stop_at, model, base_url):
    while time.time() < stop_at:
        try:
            requests.post(
                f"{base_url}/v1/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": LONG_PROMPT}],
                      "max_tokens": 512, "temperature": 0.7},
                timeout=120,
            )
        except requests.RequestException:
            time.sleep(0.5)


def start_spike(model, duration_s=90, concurrency=64, base_url=None):
    """Start background load; returns a join() callable."""
    base_url = base_url or C.VLLM_URL
    stop_at = time.time() + duration_s
    threads = [threading.Thread(target=_worker, args=(stop_at, model, base_url), daemon=True)
               for _ in range(concurrency)]
    for t in threads:
        t.start()

    def join():
        for t in threads:
            t.join(timeout=duration_s + 130)

    return join
