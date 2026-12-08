#!/usr/bin/env bash
# Run on the control node. Forwards the GPU pod's localhost-only ports to localhost here.
#   POD_HOST / POD_PORT come from the pod's "SSH over exposed TCP" connection string.
#   pod:8000 (vLLM) -> :18000   pod:9000 (agent) -> :19000   pod:9835 (gpu exporter) -> :19835
#   Reverse: pod 127.0.0.1:4317 -> this Mac's OTel collector on 127.0.0.1:4317 (vLLM OTLP traces).
set -euo pipefail
: "${POD_HOST:?set POD_HOST, e.g. root@203.0.113.10}"
: "${POD_PORT:=22}"

exec ssh -N \
  -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes \
  -p "$POD_PORT" \
  -L 127.0.0.1:18000:127.0.0.1:8000 \
  -L 127.0.0.1:19000:127.0.0.1:9000 \
  -L 127.0.0.1:19835:127.0.0.1:9835 \
  -R 127.0.0.1:4317:127.0.0.1:4317 \
  "$POD_HOST"
