"""Grafana Loki Push API stream formatter and LogQL query builder."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Iterable

from .models import GPUNodeMetric, RAGJob


def iso_to_epoch_ns(timestamp: str) -> str:
    """Convert an ISO-8601 UTC string into a Loki nanosecond Unix epoch string."""
    normalized = timestamp.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ns = int(dt.timestamp() * 1_000_000_000)
    return str(ns)


def format_loki_streams(
    jobs: Iterable[RAGJob],
    gpus: Iterable[GPUNodeMetric] = (),
    service_name: str = "ai-compute-telemetry",
) -> dict[str, list[dict[str, object]]]:
    """Build a Grafana Loki `/loki/api/v1/push` compliant JSON payload."""
    streams: dict[tuple[tuple[str, str], ...], list[list[str]]] = {}

    for job in jobs:
        level = "error" if job.status == "failed" else ("warn" if job.queue_wait_ms >= 500 else "info")
        stream_labels = (
            ("service", service_name),
            ("component", "rag_queue"),
            ("pipeline", job.pipeline),
            ("status", job.status),
            ("level", level),
        )
        log_payload = {
            "event": "rag_job_telemetry",
            "job_id": job.job_id,
            "pipeline": job.pipeline,
            "status": job.status,
            "model": job.model,
            "vector_store": job.vector_store,
            "queue_wait_ms": job.queue_wait_ms,
            "processing_ms": job.processing_ms,
            "chunks_processed": job.chunks_processed,
            "prompt_tokens": job.prompt_tokens,
            "completion_tokens": job.completion_tokens,
            "error": job.error_message,
        }
        streams.setdefault(stream_labels, []).append(
            [iso_to_epoch_ns(job.timestamp), json.dumps(log_payload, sort_keys=True)]
        )

    for gpu in gpus:
        level = "warn" if gpu.temperature_c >= 80.0 or gpu.memory_utilization_pct >= 90.0 else "info"
        stream_labels = (
            ("service", service_name),
            ("component", "gpu_node"),
            ("node", gpu.node_id),
            ("level", level),
        )
        log_payload = {
            "event": "gpu_heartbeat",
            "node_id": gpu.node_id,
            "gpu_index": gpu.gpu_index,
            "model_name": gpu.model_name,
            "utilization_pct": gpu.utilization_pct,
            "memory_utilization_pct": gpu.memory_utilization_pct,
            "temperature_c": gpu.temperature_c,
            "power_watts": gpu.power_watts,
        }
        streams.setdefault(stream_labels, []).append(
            [iso_to_epoch_ns(gpu.timestamp), json.dumps(log_payload, sort_keys=True)]
        )

    formatted_streams: list[dict[str, object]] = []
    for label_tuple, values in streams.items():
        values.sort(key=lambda item: int(item[0]))
        formatted_streams.append(
            {
                "stream": dict(label_tuple),
                "values": values,
            }
        )

    return {"streams": formatted_streams}


def build_logql_query(
    *,
    service: str = "ai-compute-telemetry",
    component: str | None = None,
    pipeline: str | None = None,
    level: str | None = None,
    contains: str | None = None,
) -> str:
    """Construct a safe LogQL stream selector with optional line filter."""
    matchers = [f'service="{service}"']
    if component:
        matchers.append(f'component="{component}"')
    if pipeline:
        matchers.append(f'pipeline="{pipeline}"')
    if level:
        matchers.append(f'level="{level}"')

    query = "{" + ", ".join(matchers) + "} | json"
    if contains:
        escaped = contains.replace('"', '\\"')
        query += f' |= "{escaped}"'
    return query
