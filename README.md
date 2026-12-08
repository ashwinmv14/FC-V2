# FailureChain V2: cross-layer failure correlation for LLM serving

When an LLM service gets slower or worse, which layer broke? FailureChain V2 injects faults into a real vLLM
server, measures **quality** (EvalGuard golden-set runs) and **infra** (vLLM + GPU metrics in Prometheus),
then correlates regressions with the events that preceded them and writes the chain to Neo4j.

```
GPU pod (RunPod/Vast.ai)                     Control node (Hetzner CX32 or your Mac)
  vLLM :8000 /metrics   --ssh tunnel-->        Prometheus  (scrapes vLLM + GPU)
  gpu_exporter :9835                           Neo4j       (failure chain graph)
  agent :9000 (restart/kill vLLM)              Grafana
                                               fc/ : injector -> EvalGuard -> correlator -> graph
```

## What it detects (and the mechanism behind each rule)

| Injected fault | Expected signature | Hypothesis emitted |
|---|---|---|
| Load spike (64 concurrent long generations) | p95 latency up; KV cache ~100%, queue, preemptions | `resource_pressure:kv_cache` |
| AWQ quantization swap | accuracy down (often small!) | `config_change:quantization_change` |
| Model swap to 0.5B | accuracy down, off-topic answers up | `config_change:model_swap` |
| `max_model_len` cut to 256 | long-context requests rejected, error rate up | `config_change:context_limit_change` |
| vLLM SIGKILL | all requests fail | `process_failure:vllm_killed` |

Note: KV-cache preemption in vLLM costs **latency**, not wrong answers (preempted requests are recomputed).
Quality regressions come from config changes (quantization, model, context limit), not cache pressure.

## Honest limitations (say these out loud)

- The correlator is **rule-based**, not learned. Scores are heuristics, not probabilities.
- Faults are **injected by us**, so top-1 match rate measures rule coverage, not real-world diagnosis ability.
- Hallucination rate is a **proxy** (low semantic similarity to reference), not a grounded-fact check.
- 14 golden examples is a smoke test. Grow it to 50+ before trusting any quality number.
- AWQ vs fp16 usually shows a *small* quality delta; if the threshold doesn't fire, that is a real finding.
- One GPU, one model, one engine (vLLM). No multi-node or tensor-parallel failure modes yet.
- Verify metric names against your vLLM version (`curl localhost:18000/metrics | grep ^vllm:`) and edit `fc/config.py`.

## Quickstart

```bash
# 0. No hardware? Run the synthetic demo (simulated data, exercises the correlator only)
pip install -r requirements.txt
python -m fc.demo

# 1. Control node
docker compose up -d                      # Prometheus, Neo4j, Grafana (all bound to 127.0.0.1)

# 2. GPU pod (RTX 4090 24GB is enough). Copy gpu/ to the pod, then on the pod:
bash gpu/setup.sh

# 3. Control node: tunnel to the pod (keep running)
POD_HOST=root@<pod-ip> POD_PORT=<ssh-port> bash scripts/tunnel.sh

# 4. Sanity checks before the full run
curl localhost:18000/metrics | grep ^vllm: | head     # metrics flowing?
curl localhost:9090/api/v1/targets                    # both scrape jobs UP?
python -c "from fc.evalguard import run_eval; r=run_eval('smoke','Qwen/Qwen2.5-7B-Instruct'); print(r['accuracy'], r['p95_latency_s'])"

# 5. Full run (~30-45 min with model reloads)
python -m fc.run_scenarios
# -> reports/latest_report.md, graph at http://localhost:7474 (neo4j / failurechain)
```

Neo4j query to show on screen:
```cypher
MATCH (e:Event)-[:PRECEDES]->(r:Run)<-[x:EXPLAINS]-(h:Hypothesis)
RETURN e, r, h, x ORDER BY x.score DESC
```

## Cost
GPU 4090 ~ $0.35-0.70/hr (stop the pod when idle; delete the volume), Hetzner CX32 ~ $8/mo. Budget ~$30-50.

## Roadmap
k3s multi-node control plane, DCGM metrics, tensor-parallel (2 GPU) failure modes, SGLang comparison,
learned/causal ranking instead of rules, remediation suggestions.
# FC-V2
