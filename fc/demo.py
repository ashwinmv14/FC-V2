"""Offline demo: synthetic runs/events/metrics through the real correlator. No GPU, Prometheus or Neo4j needed.

    python -m fc.demo            # print report
    python -m fc.demo --graph    # also write to Neo4j

Everything here is SIMULATED. Say so on stage; the point is the correlation logic, not the numbers.
"""
import argparse

from .correlator import analyze
from .report import render_markdown

T0 = 1_700_000_000.0


def _run(i, scenario, start, acc, hal, p95, err):
    return {"run_id": f"r{i:02d}", "scenario": scenario, "model": "demo", "start": start, "end": start + 60,
            "n": 14, "errors": int(err * 14), "error_rate": err, "accuracy": acc, "halluc_rate": hal,
            "p95_latency_s": p95, "mean_latency_s": p95 / 2}


def synthetic():
    runs = [
        _run(0, "baseline", T0, 0.86, 0.04, 2.0, 0.0),
        _run(1, "load_spike", T0 + 200, 0.85, 0.04, 9.5, 0.0),
        _run(2, "recovery", T0 + 400, 0.86, 0.04, 2.1, 0.0),
        _run(3, "quantization_change", T0 + 600, 0.70, 0.07, 1.9, 0.0),
        _run(4, "recovery", T0 + 800, 0.86, 0.04, 2.0, 0.0),
        _run(5, "model_swap", T0 + 1000, 0.35, 0.40, 0.8, 0.0),
        _run(6, "recovery", T0 + 1200, 0.86, 0.04, 2.0, 0.0),
        _run(7, "context_limit_change", T0 + 1400, 0.55, 0.05, 1.8, 0.21),
        _run(8, "recovery", T0 + 1600, 0.86, 0.04, 2.0, 0.0),
        _run(9, "process_kill", T0 + 1800, 0.0, 0.0, 3.0, 1.0),
    ]
    events = [
        {"ts": T0 + 195, "type": "load_spike", "detail": {}},
        {"ts": T0 + 595, "type": "quantization_change", "detail": {"to": "awq"}},
        {"ts": T0 + 995, "type": "model_swap", "detail": {"to": "0.5B"}},
        {"ts": T0 + 1395, "type": "context_limit_change", "detail": {"max_model_len": 256}},
        {"ts": T0 + 1795, "type": "process_kill", "detail": {}},
    ]

    def stats(start, end):
        if abs(start - (T0 + 200)) < 1:  # load spike window
            return {"kv_usage_max": 0.97, "waiting_max": 38, "running_max": 64, "preemptions": 112, "gpu_mem_max_gb": 22.1}
        return {"kv_usage_max": 0.35, "waiting_max": 0, "running_max": 2, "preemptions": 0, "gpu_mem_max_gb": 19.0}

    return runs, events, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", action="store_true")
    a = ap.parse_args()
    runs, events, stats = synthetic()
    report = analyze(runs, events, stats)
    print(render_markdown(report, synthetic=True))
    if a.graph:
        from .graph import write_report
        write_report(report)
        print("graph written to Neo4j")
