#!/usr/bin/env bash
# Run ON the rented GPU pod (RunPod/Vast.ai). Assumes an image with CUDA + python3 (e.g. a PyTorch template).
set -euo pipefail

pip install --quiet vllm prometheus_client

nohup python3 gpu/gpu_exporter.py > /tmp/gpu_exporter.log 2>&1 &
nohup python3 gpu/agent.py        > /tmp/agent.log        2>&1 &

# Boot vLLM with the baseline config (the injector will restart it with other configs later).
curl -s -X POST localhost:9000/apply -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","max_model_len":4096,"gpu_util":0.85}'

echo "Agent :9000, exporter :9835, vLLM :8000 (all localhost-only). Logs: /tmp/vllm.log /tmp/agent.log"
