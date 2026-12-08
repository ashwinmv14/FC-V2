"""Minimal nvidia-smi -> Prometheus exporter (port 9835). Runs on the GPU pod.

Rented containers rarely have DCGM, so we shell out to nvidia-smi.
"""
import subprocess
import time

from prometheus_client import Gauge, start_http_server

FIELDS = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
g_util = Gauge("gpu_utilization_percent", "GPU utilization", ["gpu"])
g_mem_used = Gauge("gpu_memory_used_bytes", "GPU memory used", ["gpu"])
g_mem_total = Gauge("gpu_memory_total_bytes", "GPU memory total", ["gpu"])
g_temp = Gauge("gpu_temperature_celsius", "GPU temperature", ["gpu"])
g_power = Gauge("gpu_power_watts", "GPU power draw", ["gpu"])


def scrape():
    out = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits"], text=True
    )
    for i, line in enumerate(out.strip().splitlines()):
        util, used, total, temp, power = [x.strip() for x in line.split(",")]
        gpu = str(i)
        g_util.labels(gpu).set(float(util))
        g_mem_used.labels(gpu).set(float(used) * 1024 * 1024)
        g_mem_total.labels(gpu).set(float(total) * 1024 * 1024)
        g_temp.labels(gpu).set(float(temp))
        try:
            g_power.labels(gpu).set(float(power))
        except ValueError:
            pass


if __name__ == "__main__":
    start_http_server(9835, addr="127.0.0.1")
    while True:
        try:
            scrape()
        except Exception as e:  # keep running if nvidia-smi hiccups
            print("scrape error:", e)
        time.sleep(2)
