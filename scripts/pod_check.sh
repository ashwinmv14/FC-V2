#!/usr/bin/env bash
# Run on the Mac once scripts/tunnel.sh is up and gpu/setup.sh has run on the pod.
#   bash scripts/pod_check.sh          # read-only checklist
#   bash scripts/pod_check.sh kill     # kill test: POST /kill, then wait for GPU memory to free
# If set, POD_HOST / POD_PORT (as for tunnel.sh) also checks the pod side of the OTLP reverse tunnel.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FAIL=0
mkdir -p data/cache
ok()   { echo "  PASS  $*"; }
bad()  { echo "  FAIL  $*"; FAIL=1; }
hdr()  { echo; echo "== $*"; }

if [ "${1:-}" = "kill" ]; then
  hdr "Kill test"
  curl -s -X POST 127.0.0.1:19000/kill; echo
  for i in $(seq 1 70); do
    st=$(curl -s 127.0.0.1:19000/status)
    done_=$(echo "$st" | $PY -c 'import json,sys; print((json.load(sys.stdin).get("last_kill") or {}).get("done"))')
    [ "$done_" = "True" ] && break
    sleep 1
  done
  echo "$st" | $PY -c '
import json, sys
s = json.load(sys.stdin); k = s.get("last_kill") or {}
print("  last_kill:", json.dumps(k))
print("  now: gpu_mem_used_mib =", s["gpu_mem_used_mib"], " vllm_pids =", s["vllm_pids"])
ok = k.get("gpu_freed") is True and not s["vllm_pids"] and not s["running"]
print("  PASS  GPU memory freed, no vllm processes left" if ok else "  FAIL  memory not freed or vllm processes remain")
sys.exit(0 if ok else 1)' || FAIL=1
  exit $FAIL
fi

hdr "Tunnel ports on this Mac"
for p in 18000 19000 19835; do
  nc -z 127.0.0.1 $p 2>/dev/null && ok "127.0.0.1:$p listening" || bad "127.0.0.1:$p not listening (tunnel down?)"
done

hdr "Agent /status"
st=$(curl -s -m 5 127.0.0.1:19000/status) && echo "  $st" && ok "agent answered" || bad "agent did not answer"

hdr "vLLM"
code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' 127.0.0.1:18000/health)
[ "$code" = "200" ] && ok "/health 200" || bad "/health returned $code (still loading? see /tmp/vllm.log on the pod)"
curl -s -m 5 127.0.0.1:18000/v1/models | $PY -c 'import json,sys; print("  models:", [m["id"] for m in json.load(sys.stdin)["data"]])' 2>/dev/null

hdr "Metric names: fc/config.py queries vs live /metrics"
curl -s -m 10 127.0.0.1:18000/metrics > data/cache/vllm_metrics.txt
curl -s -m 10 127.0.0.1:19835/metrics > data/cache/gpu_metrics.txt
$PY - <<'EOF' || FAIL=1
import re, sys
from fc import config as C
names = set()
for f in ("data/cache/vllm_metrics.txt", "data/cache/gpu_metrics.txt"):
    for line in open(f):
        m = re.match(r"([a-zA-Z_:][a-zA-Z0-9_:]*)", line)
        if m and not line.startswith("#"):
            names.add(m.group(1))
print("  vllm: metrics exposed:", len([n for n in names if n.startswith("vllm:")]))
fail = False
for group in ("KV_USAGE_QUERIES", "WAITING_QUERIES", "RUNNING_QUERIES", "PREEMPT_QUERIES", "GPU_MEM_QUERIES"):
    found = []
    for q in getattr(C, group):
        metric = re.search(r"\(([a-zA-Z_:][a-zA-Z0-9_:]*)", q).group(1)
        hit = metric in names or any(n.startswith(metric + "_") for n in names)
        found.append(f"{metric}={'yes' if hit else 'no'}")
    good = any(s.endswith("=yes") for s in found)
    fail |= not good
    print(f"  {'PASS' if good else 'FAIL'}  {group}: {', '.join(found)}")
print("  (full list: grep ^vllm: data/cache/vllm_metrics.txt | cut -d'{' -f1 | cut -d' ' -f1 | sort -u)")
sys.exit(1 if fail else 0)
EOF

hdr "Prometheus targets"
curl -s -m 5 127.0.0.1:9090/api/v1/targets | $PY -c '
import json, sys
bad = 0
for t in json.load(sys.stdin)["data"]["activeTargets"]:
    up = t["health"] == "up"; bad += not up
    print("  %s  %s: %s %s" % ("PASS" if up else "FAIL", t["labels"]["job"], t["health"], t["lastError"][:80]))
sys.exit(1 if bad else 0)' || FAIL=1

hdr "OTel collector reachable from the pod (reverse tunnel)"
nc -z 127.0.0.1 4317 2>/dev/null && ok "collector listening on Mac 127.0.0.1:4317" || bad "collector not listening on the Mac"
if [ -n "${POD_HOST:-}" ]; then
  ssh -p "${POD_PORT:-22}" -o BatchMode=yes "$POD_HOST" \
    'python3 -c "import socket; socket.create_connection((\"127.0.0.1\", 4317), 3)"' 2>/dev/null \
    && ok "pod 127.0.0.1:4317 reaches the collector" || bad "pod cannot reach 127.0.0.1:4317 (reverse forward missing?)"
  echo "  pod /tmp/env.txt:"
  ssh -p "${POD_PORT:-22}" -o BatchMode=yes "$POD_HOST" 'head -8 /tmp/env.txt' 2>/dev/null | sed 's/^/    /'
else
  echo "  SKIP  pod side (set POD_HOST and POD_PORT to check it)"
fi

echo
[ $FAIL = 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"
exit $FAIL
