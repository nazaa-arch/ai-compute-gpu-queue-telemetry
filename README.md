# AI Compute & GPU Queue Telemetry Dashboard

[![CI](https://github.com/nazaa-arch/ai-compute-gpu-queue-telemetry/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/ai-compute-gpu-queue-telemetry/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Zero-dependency Python telemetry engine and Next.js observability dashboard for monitoring **GPU compute & VRAM utilization**, **RAG ingestion/retrieval job queues**, and **LLM token costs**, with native **Prometheus (`0.0.4`)** and **Grafana Loki** push/LogQL support.

## Purpose

AI infrastructure and MLOps teams running mixed self-hosted GPUs (A100/H100/L40S) alongside hosted LLM/embedding APIs need unified observability across three failure modes:
1. **GPU saturation & thermal throttling** causing tail-latency spikes.
2. **RAG queue backlogs & OOM failures** across vector stores (`qdrant`, `pgvector`, `milvus`).
3. **Unbounded token spend** when prompt caching drops or expensive models handle bulk workloads.

This starter repository provides a pure-stdlib Python core (`ai_compute_telemetry`) that runs anywhere with zero `pip install` requirements, paired with a Next.js App Router dashboard (`src/`).

## Key Features

- **GPU Node Telemetry (`ai_compute_telemetry/models.py`, `collector.py`)**: Tracks per-GPU compute utilization, VRAM allocation %, core temperature, power draw (Watts), and active jobs.
- **RAG Queue Analytics (`collector.py`)**: Computes queue depth (`queued + running`), failure rates, throughput (jobs/min), and linear-interpolated P50/P95 queue wait and processing latencies.
- **Token Cost & Cache Economics (`cost.py`)**: Calculates exact USD spend with cached prompt token discounts across OpenAI, Anthropic, Google Gemini, and self-hosted models (`llama-3.3-70b`, `bge-m3`), plus hourly/daily burn projections.
- **Prometheus Exporter & Alert Evaluator (`prometheus.py`)**: Emits `text/plain; version=0.0.4` metrics (`ai_gpu_utilization_percent`, `ai_gpu_memory_used_bytes`, `ai_rag_jobs_total`, `ai_token_cost_usd_total`) and evaluates threshold alerts (`GPUHighMemorySaturation`, `GPUThermalWarning`, `RAGQueueBacklogHigh`, `RAGJobFailed`, `TokenSpendBurnSpike`).
- **Grafana Loki Ready (`loki.py`)**: Formats structured RAG job & GPU heartbeat events into `/loki/api/v1/push` JSON streams with nanosecond Unix epochs and generates LogQL queries.
- **Built-in HTTP Server & CLI (`server.py`, `cli.py`)**: Serves `/metrics`, `/api/telemetry`, `/api/loki/preview`, `/api/jobs`, `/api/gpus`, and `/health` using Python's `ThreadingHTTPServer`.
- **Next.js Dashboard (`src/app/`, `src/components/`, `src/lib/`)**: Accessible dark-mode observability UI with live Python API sync and deterministic fallback demo mode.

## Architecture

```text
+--------------------------+       GET /metrics        +------------------+
|  Python Telemetry Core   | ------------------------> |    Prometheus    |
| (ai_compute_telemetry)   |                           +------------------+
|                          |   /loki/api/v1/push JSON  +------------------+
| - TelemetryRegistry      | ------------------------> |   Grafana Loki   |
| - Token Cost Calculator  |                           +------------------+
| - ThreadingHTTPServer    |       GET /api/telemetry  +------------------+
+--------------------------+ ------------------------> | Next.js Web UI   |
                                                       | (src/app/page)   |
                                                       +------------------+
```

## Installation & Quick Start

### 1. Python Core & CLI (Zero External Dependencies)

Requires Python 3.10+. No `pip install` needed:

```bash
# Print cluster telemetry summary
python -m ai_compute_telemetry report

# Print JSON snapshot
python -m ai_compute_telemetry report --json

# Print Prometheus 0.0.4 metrics
python -m ai_compute_telemetry metrics

# Print Grafana Loki push payload + recommended LogQL query
python -m ai_compute_telemetry loki-export --pipeline enterprise-kb-ingest

# Estimate USD cost for a model invocation
python -m ai_compute_telemetry estimate-cost \
  --model gemini-2.5-flash \
  --prompt-tokens 120000 \
  --completion-tokens 2500 \
  --cached-tokens 80000

# Start HTTP server on http://127.0.0.1:8000
python -m ai_compute_telemetry serve --port 8000
```

### 2. Next.js Dashboard (Optional UI)

```bash
npm install
npm run dev
```

Open `http://localhost:3000` and click **Refresh Telemetry** to sync from `http://127.0.0.1:8000/api/telemetry` (or set `NEXT_PUBLIC_TELEMETRY_API_URL`). If the Python server is offline, the dashboard displays the bundled demo snapshot.

### 3. Running Tests

```bash
python -m unittest discover -s tests -v
```

## Project Structure

```text
ai-compute-gpu-queue-telemetry/
├── ai_compute_telemetry/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── collector.py
│   ├── cost.py
│   ├── loki.py
│   ├── models.py
│   ├── prometheus.py
│   └── server.py
├── infra/
│   ├── loki-config.yml
│   └── prometheus.yml
├── src/
│   ├── app/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── components/
│   │   └── DashboardClient.tsx
│   └── lib/
│       ├── telemetry.ts
│       └── types.ts
├── tests/
│   ├── test_cli_and_server.py
│   ├── test_collector.py
│   ├── test_cost.py
│   ├── test_loki.py
│   └── test_prometheus.py
├── .gitignore
├── LICENSE
├── next.config.mjs
├── package.json
├── pyproject.toml
└── tsconfig.json
```

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).
