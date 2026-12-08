"""Markdown rendering + ground-truth scoring of the correlator against injected faults."""

# Which hypothesis prefix we expect for each injected scenario (ground truth for self-evaluation).
EXPECTED = {
    "load_spike": "resource_pressure",
    "quantization_change": "config_change:quantization_change",
    "model_swap": "config_change:model_swap",
    "context_limit_change": "config_change:context_limit_change",
    "process_kill": "process_failure",
}


def score_against_truth(report):
    hits, total, rows = 0, 0, []
    for r in report:
        truth = EXPECTED.get(r["cur"].get("scenario"))
        if not truth:
            continue
        total += 1
        top = r["hypotheses"][0].cause
        ok = top.startswith(truth)
        hits += ok
        rows.append((r["cur"]["scenario"], top, ok))
    return hits, total, rows


def render_markdown(report, synthetic=False):
    lines = ["# FailureChain V2 report", ""]
    if synthetic:
        lines += ["> **SYNTHETIC DATA.** Runs, events and metrics below are simulated to exercise the "
                  "correlator. The match rate is circular (same author wrote data and rules) and is not evidence of accuracy.", ""]
    if not report:
        return "\n".join(lines + ["No regressions detected."])
    for r in report:
        p, c = r["prev"], r["cur"]
        lines += [
            f"## {p.get('scenario', p['run_id'])} -> {c.get('scenario', c['run_id'])}",
            f"- accuracy {p['accuracy']:.2f} -> {c['accuracy']:.2f}; hallucination {p['halluc_rate']:.2f} -> {c['halluc_rate']:.2f}",
            f"- p95 latency {p['p95_latency_s']:.1f}s -> {c['p95_latency_s']:.1f}s; error rate {p['error_rate']:.2f} -> {c['error_rate']:.2f}",
            f"- flags: {', '.join(r['flags'])}",
            f"- infra window: {r['stats']}",
            "",
            "Ranked hypotheses:",
        ]
        for i, h in enumerate(r["hypotheses"], 1):
            lines.append(f"{i}. **{h.cause}** (score {h.score:.2f}): " + "; ".join(h.evidence))
        lines.append("")
    hits, total, _ = score_against_truth(report)
    if total and not synthetic:
        lines.append(f"**Correlator top-1 matched the injected fault in {hits}/{total} regressions.**")
    return "\n".join(lines)
