"""Tiny control agent that runs ON the GPU pod.

It owns the vLLM subprocess so the fault injector (on the control node) can
restart it with a different model / context length / quantization, or kill it.

Endpoints (JSON over HTTP, stdlib only, reached through the SSH tunnel):
  POST /apply  {"model": "...", "max_model_len": 4096, "gpu_util": 0.85, "quantization": "awq"|null,
                "extra_args": ["--kv-cache-dtype", "fp8", ...]}
  POST /kill
  GET  /status

Killing: vLLM is started in its own session (process group), and every stop kills the whole
group with SIGKILL, so engine/worker children cannot keep holding GPU memory. After a kill a
background thread polls nvidia-smi for up to GPU_FREE_TIMEOUT_S until GPU memory drops to
GPU_FREE_MIB or less; the result is in /status under "last_kill". /apply waits for that before
starting the new vLLM (in the background, so the HTTP call returns quickly; poll vLLM /health).
"""
import json
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GPU_FREE_MIB = int(os.getenv("GPU_FREE_MIB", "1024"))        # "freed" = total used at or below this
GPU_FREE_TIMEOUT_S = int(os.getenv("GPU_FREE_TIMEOUT_S", "60"))

LOCK = threading.Lock()
STATE = {"proc": None, "cfg": None, "gen": 0, "pending_cfg": None, "last_kill": None, "start_error": None}


def gpu_mem_used_mib():
    """List of memory.used (MiB) per GPU, or None if nvidia-smi is unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        return [int(float(x)) for x in out.split()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def vllm_pids():
    """PIDs (other than this agent) whose command line mentions vllm, e.g. VLLM::EngineCore."""
    me, found = os.getpid(), []
    for d in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not d.isdigit() or int(d) == me:
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "vllm" in cmd.lower():
            found.append({"pid": int(d), "cmd": cmd.strip()[:200]})
    return found


def wait_gpu_free(gen):
    """Poll GPU memory after a kill; record the outcome in STATE['last_kill']."""
    t0 = time.time()
    mem = gpu_mem_used_mib()
    while mem is not None and sum(mem) > GPU_FREE_MIB and time.time() - t0 < GPU_FREE_TIMEOUT_S:
        time.sleep(1)
        mem = gpu_mem_used_mib()
    result = {
        "done": True,
        "gpu_freed": None if mem is None else sum(mem) <= GPU_FREE_MIB,
        "gpu_mem_used_mib": mem,
        "seconds_waited": round(time.time() - t0, 1),
        "vllm_pids_left": vllm_pids(),
    }
    with LOCK:
        if STATE["gen"] == gen and STATE["last_kill"]:
            STATE["last_kill"].update(result)
    return result


def stop():
    """Kill the vLLM process group. Caller holds LOCK. Returns the new generation number."""
    STATE["gen"] += 1
    gen = STATE["gen"]
    p = STATE["proc"]
    killed = None
    if p and p.poll() is None:
        # SIGKILL on purpose: this is also our "process_kill" fault.
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        killed = p.pid
    STATE["proc"] = None
    STATE["cfg"] = None
    STATE["last_kill"] = {"done": False, "at": time.time(), "killed_pid": killed}
    return gen


def build_cmd(cfg):
    cmd = [
        "vllm", "serve", cfg["model"],
        "--port", "8000",
        "--max-model-len", str(cfg.get("max_model_len", 4096)),
        "--gpu-memory-utilization", str(cfg.get("gpu_util", 0.85)),
    ]
    if cfg.get("quantization"):
        cmd += ["--quantization", cfg["quantization"]]
    cmd += [str(a) for a in cfg.get("extra_args") or []]
    return cmd


def start_after_free(cfg, gen):
    """Wait for the GPU to free up, then start vLLM unless a newer /apply or /kill came in."""
    wait_gpu_free(gen)
    with LOCK:
        if STATE["gen"] != gen:
            return
        STATE["pending_cfg"] = None
        log = open("/tmp/vllm.log", "ab")
        log.write(f"\n=== {time.ctime()} {' '.join(build_cmd(cfg))}\n".encode())
        log.flush()
        try:
            STATE["proc"] = subprocess.Popen(
                build_cmd(cfg), stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            STATE["cfg"] = cfg
        except OSError as e:
            STATE["start_error"] = str(e)


def validate(cfg):
    if not isinstance(cfg.get("model"), str) or not cfg["model"]:
        return "model (string) is required"
    extra = cfg.get("extra_args", [])
    if not isinstance(extra, list) or not all(isinstance(a, (str, int, float)) for a in extra):
        return "extra_args must be a list of strings"
    return None


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/status":
            with LOCK:
                p = STATE["proc"]
                body = {
                    "running": bool(p and p.poll() is None),
                    "exit_code": None if not p else p.poll(),
                    "pid": p.pid if p else None,
                    "cfg": STATE["cfg"],
                    "pending_cfg": STATE["pending_cfg"],
                    "start_error": STATE["start_error"],
                    "last_kill": STATE["last_kill"],
                }
            body["gpu_mem_used_mib"] = gpu_mem_used_mib()
            body["vllm_pids"] = vllm_pids()
            self._send(200, body)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "invalid JSON"})
        with LOCK:
            if self.path == "/apply":
                err = validate(body)
                if err:
                    return self._send(400, {"error": err})
                gen = stop()
                STATE["pending_cfg"] = body
                STATE["start_error"] = None
                threading.Thread(target=start_after_free, args=(body, gen), daemon=True).start()
                self._send(200, {"ok": True, "cfg": body, "cmd": build_cmd(body)})
            elif self.path == "/kill":
                gen = stop()
                STATE["pending_cfg"] = None
                threading.Thread(target=wait_gpu_free, args=(gen,), daemon=True).start()
                self._send(200, {"ok": True, "killed_pid": STATE["last_kill"]["killed_pid"]})
            else:
                self._send(404, {"error": "not found"})

    def log_message(self, *a):  # quiet
        pass


if __name__ == "__main__":
    # Bind to localhost only; reach it via the SSH tunnel. Threaded so /status answers during waits.
    ThreadingHTTPServer(("127.0.0.1", 9000), Handler).serve_forever()
