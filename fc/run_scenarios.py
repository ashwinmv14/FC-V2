"""Orchestrate fault injection -> live eval -> correlation -> graph.

Sequence per fault:  [healthy baseline run] -> inject -> [eval under fault] -> restore -> [recovery run]
Each fault is compared against the healthy run immediately before it.

Usage (on the control node, tunnel up, stack up, pod set up):
    python -m fc.run_scenarios            # run everything, write report + Neo4j graph
    python -m fc.run_scenarios --no-graph # skip Neo4j
"""
import argparse
import os
import time

import requests

from . import config as C
from .correlator import analyze
from .events import load_events, log_event
from .evalguard import load_runs, run_eval
from .graph import write_report
from .loadgen import start_spike
from .prom import window_stats
from .report import render_markdown

BASE_CFG = {"model": C.BASE_MODEL, "max_model_len": 4096, "gpu_util": 0.85}


def apply_cfg(cfg):
    requests.post(f"{C.AGENT_URL}/apply", json=cfg, timeout=30).raise_for_status()
    wait_ready()


def kill():
    requests.post(f"{C.AGENT_URL}/kill", timeout=30).raise_for_status()
    time.sleep(3)


def wait_ready(timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(f"{C.VLLM_URL}/health", timeout=3).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    raise TimeoutError("vLLM did not become healthy")


def healthy_run(name):
    return run_eval(name, BASE_CFG["model"])


def scenario_load_spike():
    log_event("load_spike", concurrency=64, duration_s=90)
    join = start_spike(BASE_CFG["model"], duration_s=90, concurrency=64)
    time.sleep(10)                      # let the queue build before measuring
    run = run_eval("load_spike", BASE_CFG["model"])
    join()
    return run


def scenario_quantization():
    log_event("quantization_change", to="awq", model=C.AWQ_MODEL)
    apply_cfg({**BASE_CFG, "model": C.AWQ_MODEL, "quantization": "awq"})
    return run_eval("quantization_change", C.AWQ_MODEL)


def scenario_model_swap():
    log_event("model_swap", to=C.SMALL_MODEL)
    apply_cfg({**BASE_CFG, "model": C.SMALL_MODEL})
    return run_eval("model_swap", C.SMALL_MODEL)


def scenario_context_limit():
    log_event("context_limit_change", max_model_len=256)
    apply_cfg({**BASE_CFG, "max_model_len": 256})
    return run_eval("context_limit_change", BASE_CFG["model"])


def scenario_process_kill():
    log_event("process_kill", target="vllm")
    kill()
    return run_eval("process_kill", BASE_CFG["model"])


SCENARIOS = [scenario_load_spike, scenario_quantization, scenario_model_swap,
             scenario_context_limit, scenario_process_kill]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args()

    apply_cfg(BASE_CFG)
    healthy_run("baseline")
    for fn in SCENARIOS:
        print(f"== {fn.__name__}")
        fn()
        log_event("restore_baseline")
        apply_cfg(BASE_CFG)
        healthy_run("recovery")
        # a fault compares against the healthy run before it; recovery doubles as the next baseline

    report = analyze(load_runs(), load_events(), window_stats)
    md = render_markdown(report)
    os.makedirs("reports", exist_ok=True)
    with open("reports/latest_report.md", "w") as f:
        f.write(md)
    print(md)
    if not args.no_graph:
        write_report(report)
        print("graph written to Neo4j (http://localhost:7474)")


if __name__ == "__main__":
    main()
