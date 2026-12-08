"""Tiny control agent that runs ON the GPU pod.

It owns the vLLM subprocess so the fault injector (on the control node) can
restart it with a different model / context length / quantization, or kill it.

Endpoints (JSON over HTTP, stdlib only, reached through the SSH tunnel):
  POST /apply  {"model": "...", "max_model_len": 4096, "gpu_util": 0.85, "quantization": "awq"|null}
  POST /kill
  GET  /status
"""
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

LOCK = threading.Lock()
STATE = {"proc": None, "cfg": None}


def stop():
    p = STATE["proc"]
    if p and p.poll() is None:
        p.kill()  # SIGKILL on purpose: this is also our "process_kill" fault
        p.wait()
    STATE["proc"] = None


def start(cfg):
    stop()
    cmd = [
        "vllm", "serve", cfg["model"],
        "--port", "8000",
        "--max-model-len", str(cfg.get("max_model_len", 4096)),
        "--gpu-memory-utilization", str(cfg.get("gpu_util", 0.85)),
    ]
    if cfg.get("quantization"):
        cmd += ["--quantization", cfg["quantization"]]
    log = open("/tmp/vllm.log", "ab")
    STATE["proc"] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    STATE["cfg"] = cfg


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
            p = STATE["proc"]
            self._send(200, {"running": bool(p and p.poll() is None), "cfg": STATE["cfg"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        with LOCK:
            if self.path == "/apply":
                start(body)
                self._send(200, {"ok": True, "cfg": body})
            elif self.path == "/kill":
                stop()
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "not found"})

    def log_message(self, *a):  # quiet
        pass


if __name__ == "__main__":
    # Bind to localhost only; reach it via the SSH tunnel.
    HTTPServer(("127.0.0.1", 9000), Handler).serve_forever()
