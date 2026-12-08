# RUN_NOTES

## Control node (recorded 2026-12-07, Block 0)

| Item | Value |
|---|---|
| Mac model | Mac16,1 (Apple M4), 16 GB RAM |
| macOS | 26.6.2 (build 25G83) |
| Docker Desktop | 4.40.0 (Engine 28.0.4) |
| Docker Desktop memory limit | 7.65 GiB (as reported by `docker info`) |
| Python | 3.11.18 (Homebrew python@3.11, venv in .venv/) |

## Images (pinned in docker-compose.yml)

| Service | Image |
|---|---|
| Prometheus | prom/prometheus:v3.16.0 |
| Neo4j | neo4j:5.26.34-community |
| Grafana | grafana/grafana:13.3.2 |
| OTel Collector | otel/opentelemetry-collector-contrib:0.166.0 |

## Networking notes

- Prometheus uses port mapping (127.0.0.1:9090) and scrapes `host.docker.internal:18000` / `:19835`.
  Checked 2026-12-07: a test server bound to the Mac's 127.0.0.1:18000 was reachable from the
  Prometheus container (connection succeeded; scrape failed only on the test server's content type).
- OTel Collector: OTLP gRPC on 127.0.0.1:4317, file exporter to ./data/otel/traces.jsonl.

## Pod sessions

| Date | Provider | GPU | $/h | Start | Stop | Minutes | Purpose |
|---|---|---|---|---|---|---|---|

## Repo notes

- TALK.md was deleted on purpose (2026-12-07) because it held private notes. It is not recreated
  here; Block 13 will write a new one.
