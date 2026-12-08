#!/usr/bin/env bash
# Run ON the rented GPU pod (RunPod/Vast.ai), from the folder that contains gpu/.
# Assumes an image with CUDA + python3 (e.g. a PyTorch template).
set -euo pipefail

# Pinned on purpose: vLLM flags and metric names change across versions (handoff weakness 7).
# Fallback if this version cannot start the model: the previous minor version; record both in RUN_NOTES.md.
VLLM_VERSION="${VLLM_VERSION:-0.34.0}"   # fallback: 0.33.0
PROM_CLIENT_VERSION="0.26.0"   # same as requirements.txt on the Mac

# vllm 0.33.0/0.34.0 pull torch 2.14.0 built for CUDA 13.0 (pip ships the CUDA libraries),
# so the pod needs an NVIDIA driver >= 580 and Python >= 3.11. Fail fast before a long install.
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ "${DRIVER%%.*}" -lt 580 ]; then
  echo "NVIDIA driver $DRIVER is too old for CUDA 13 (need >= 580). Pick another pod/host." >&2
  exit 1
fi
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
  echo "python3 is $(python3 --version 2>&1); vllm ${VLLM_VERSION} needs >= 3.11." >&2
  exit 1
}

pip install --quiet "vllm==${VLLM_VERSION}" "prometheus_client==${PROM_CLIENT_VERSION}"

# Record the environment for RUN_NOTES.md.
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "vllm --version: $(vllm --version 2>&1 | tail -1)"
  echo "python: $(python3 --version 2>&1)"
  echo "torch: $(python3 -c 'import torch; print(torch.__version__, "cuda", torch.version.cuda)' 2>&1)"
  echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  echo "cuda (driver max): $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | head -1)"
  echo "nvcc: $(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' || echo 'not installed')"
  echo "gpus: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd ';' -)"
  echo "--- nvidia-smi"
  nvidia-smi
} > /tmp/env.txt 2>&1
cat /tmp/env.txt

nohup python3 gpu/gpu_exporter.py > /tmp/gpu_exporter.log 2>&1 &
nohup python3 gpu/agent.py        > /tmp/agent.log        2>&1 &

# Wait for the agent to listen before sending it the baseline config.
for _ in $(seq 1 30); do
  curl -s -o /dev/null localhost:9000/status && break
  sleep 1
done

# Boot vLLM with the baseline config (the injector will restart it with other configs later).
curl -s -X POST localhost:9000/apply -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","max_model_len":4096,"gpu_util":0.85}'
echo

echo "Agent :9000, exporter :9835, vLLM :8000 (all localhost-only). Logs: /tmp/vllm.log /tmp/agent.log. Env: /tmp/env.txt"
