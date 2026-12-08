import os

# Everything is reached on localhost: Prometheus/Neo4j run on this box, the GPU pod via scripts/tunnel.sh.
PROM_URL = os.getenv("FC_PROM_URL", "http://127.0.0.1:9090")
VLLM_URL = os.getenv("FC_VLLM_URL", "http://127.0.0.1:18000")
AGENT_URL = os.getenv("FC_AGENT_URL", "http://127.0.0.1:19000")
NEO4J_URI = os.getenv("FC_NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USER = os.getenv("FC_NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("FC_NEO4J_PASS", "failurechain")

DATA_DIR = os.getenv("FC_DATA_DIR", "data")

BASE_MODEL = os.getenv("FC_BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
AWQ_MODEL = os.getenv("FC_AWQ_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ")
SMALL_MODEL = os.getenv("FC_SMALL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

# vLLM renamed some metrics across versions. VERIFY against `curl localhost:18000/metrics | grep ^vllm:`
# and edit these if your version differs. First query that returns data wins.
KV_USAGE_QUERIES = ["max(vllm:kv_cache_usage_perc)", "max(vllm:gpu_cache_usage_perc)"]
WAITING_QUERIES = ["max(vllm:num_requests_waiting)"]
RUNNING_QUERIES = ["max(vllm:num_requests_running)"]
PREEMPT_QUERIES = ["sum(vllm:num_preemptions_total)", "sum(vllm:num_preemptions)"]
GPU_MEM_QUERIES = ["max(gpu_memory_used_bytes)"]
