"""Thin Prometheus HTTP API client + per-window summary stats."""
import requests

from . import config as C


def query_range(q, start, end, step=5):
    r = requests.get(
        f"{C.PROM_URL}/api/v1/query_range",
        params={"query": q, "start": start, "end": end, "step": step},
        timeout=15,
    )
    r.raise_for_status()
    pts = []
    for series in r.json()["data"]["result"]:
        pts.extend((float(t), float(v)) for t, v in series["values"])
    return sorted(pts)


def first_available(queries, start, end):
    for q in queries:
        try:
            pts = query_range(q, start, end)
        except requests.RequestException:
            continue
        if pts:
            return pts
    return []


def window_stats(start, end):
    """Summarise infra signals over [start, end]. None means 'no data' (not zero)."""
    kv = first_available(C.KV_USAGE_QUERIES, start, end)
    wait = first_available(C.WAITING_QUERIES, start, end)
    run = first_available(C.RUNNING_QUERIES, start, end)
    pre = first_available(C.PREEMPT_QUERIES, start, end)
    mem = first_available(C.GPU_MEM_QUERIES, start, end)
    return {
        "kv_usage_max": max(v for _, v in kv) if kv else None,
        "waiting_max": max(v for _, v in wait) if wait else None,
        "running_max": max(v for _, v in run) if run else None,
        "preemptions": (pre[-1][1] - pre[0][1]) if len(pre) > 1 else None,
        "gpu_mem_max_gb": (max(v for _, v in mem) / 1e9) if mem else None,
    }
