"""Cross-layer correlator: quality/latency regressions (EvalGuard) <-> infra events + serving metrics.

This is RULE-BASED, not learned. Each rule encodes a mechanism we believe in:
  * quality drop            <- quantization / model swap / context-limit change  (config changes)
  * latency up              <- KV-cache pressure (high cache usage, waiting queue, preemptions)
  * error-rate up           <- process kill, context-limit change (requests rejected)
Scores are heuristic confidences, not probabilities. Say so when you present this.
"""
from dataclasses import dataclass, field

QUALITY_CAUSES = {"quantization_change", "model_swap", "context_limit_change"}


@dataclass
class Thresholds:
    acc_drop: float = 0.10
    halluc_rise: float = 0.10
    latency_ratio: float = 1.5
    error_rise: float = 0.05
    kv_high: float = 0.90


def detect_regressions(runs, t: Thresholds = Thresholds()):
    """Compare consecutive runs; return one regression record per degraded transition."""
    out = []
    for prev, cur in zip(runs, runs[1:]):
        # Only fault runs can regress. Returning to a healthy config isn't a regression
        # (e.g. restoring the 7B after the 0.5B swap is slower, which is expected).
        if cur.get("scenario") in ("baseline", "recovery"):
            continue
        flags = []
        if prev["accuracy"] - cur["accuracy"] >= t.acc_drop:
            flags.append("accuracy_drop")
        if cur["halluc_rate"] - prev["halluc_rate"] >= t.halluc_rise:
            flags.append("halluc_rise")
        if prev["p95_latency_s"] > 0 and cur["p95_latency_s"] / prev["p95_latency_s"] >= t.latency_ratio:
            flags.append("latency_up")
        if cur["error_rate"] - prev["error_rate"] >= t.error_rise:
            flags.append("errors_up")
        if flags:
            out.append({"prev": prev, "cur": cur, "flags": flags})
    return out


@dataclass
class Hypothesis:
    cause: str
    score: float
    evidence: list = field(default_factory=list)
    event_ids: list = field(default_factory=list)


def explain(reg, events, stats_fn, t: Thresholds = Thresholds(), slack=5.0):
    prev, cur, flags = reg["prev"], reg["cur"], set(reg["flags"])
    w0, w1 = prev["end"] - slack, cur["end"]
    evs = [e for e in events if w0 <= e["ts"] <= w1]
    stats = stats_fn(cur["start"], cur["end"]) or {}
    hyps = []

    quality = bool(flags & {"accuracy_drop", "halluc_rise"})
    for i, e in enumerate(evs):
        et = e["type"]
        if quality and et in QUALITY_CAUSES:
            hyps.append(Hypothesis(
                f"config_change:{et}", 0.8,
                [f"{et} logged {cur['start'] - e['ts']:.0f}s before the run", f"flags: {sorted(flags)}"], [i]))
        if "errors_up" in flags and et == "process_kill":
            hyps.append(Hypothesis("process_failure:vllm_killed", 0.9,
                                   [f"process_kill event in window; error_rate {cur['error_rate']:.2f}"], [i]))
        if "errors_up" in flags and et == "context_limit_change":
            hyps.append(Hypothesis("config_change:context_limit_change", 0.75,
                                   [f"max_model_len reduced; requests rejected (error_rate {cur['error_rate']:.2f})"], [i]))

    if "latency_up" in flags and stats:
        kv, wait, pre = stats.get("kv_usage_max"), stats.get("waiting_max"), stats.get("preemptions")
        score, ev = 0.3, []
        if kv is not None and kv >= t.kv_high:
            score += 0.3
            ev.append(f"KV cache usage peaked at {kv:.0%}")
        if pre is not None and pre > 0:
            score += 0.25
            ev.append(f"{pre:.0f} preemptions in window")
        if wait is not None and wait > 0:
            score += 0.1
            ev.append(f"request queue depth up to {wait:.0f}")
        spike_ids = [i for i, e in enumerate(evs) if e["type"] == "load_spike"]
        if spike_ids:
            score += 0.1
            ev.append("load_spike event in window")
        if ev:
            hyps.append(Hypothesis("resource_pressure:kv_cache", min(score, 0.95), ev, spike_ids))

    # One hypothesis per cause: keep the highest score, merge evidence and event ids.
    merged = {}
    for h in hyps:
        if h.cause in merged:
            m = merged[h.cause]
            m.score = max(m.score, h.score)
            m.evidence += [x for x in h.evidence if x not in m.evidence]
            m.event_ids += [x for x in h.event_ids if x not in m.event_ids]
        else:
            merged[h.cause] = h
    hyps = list(merged.values())
    if not hyps:
        hyps.append(Hypothesis("unexplained", 0.1, [f"flags: {sorted(flags)}; no matching event or metric signal"]))
    hyps.sort(key=lambda h: h.score, reverse=True)
    return {"events": evs, "stats": stats, "hypotheses": hyps}


def analyze(runs, events, stats_fn, t: Thresholds = Thresholds()):
    report = []
    for reg in detect_regressions(runs, t):
        report.append({**reg, **explain(reg, events, stats_fn, t)})
    return report
