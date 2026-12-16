"""Prometheus 0.0.4 text exposition exporter and threshold alert evaluator."""

from __future__ import annotations

from typing import Iterable

from .models import GPUNodeMetric, RAGJob, TelemetryAlert


def escape_label_value(value: str) -> str:
    """Escape backslashes, double quotes, and newlines per Prometheus text format spec."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def format_labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    parts = [f'{k}="{escape_label_value(str(v))}"' for k, v in labels.items()]
    return "{" + ",".join(parts) + "}"


def export_prometheus_metrics(
    gpus: Iterable[GPUNodeMetric],
    jobs: Iterable[RAGJob],
    cost_summary: dict[str, object],
) -> str:
    """Render GPU, RAG queue, and token cost telemetry in Prometheus exposition format."""
    gpu_list = list(gpus)
    job_list = list(jobs)
    lines: list[str] = []

    # GPU metrics
    lines.extend([
        "# HELP ai_gpu_utilization_percent Current GPU compute utilization percentage.",
        "# TYPE ai_gpu_utilization_percent gauge",
    ])
    for gpu in gpu_list:
        lbl = format_labels({"node": gpu.node_id, "gpu": str(gpu.gpu_index), "model": gpu.model_name})
        lines.append(f"ai_gpu_utilization_percent{lbl} {gpu.utilization_pct}")

    lines.extend([
        "# HELP ai_gpu_memory_used_bytes GPU VRAM currently allocated in bytes.",
        "# TYPE ai_gpu_memory_used_bytes gauge",
    ])
    for gpu in gpu_list:
        lbl = format_labels({"node": gpu.node_id, "gpu": str(gpu.gpu_index), "model": gpu.model_name})
        lines.append(f"ai_gpu_memory_used_bytes{lbl} {int(gpu.memory_used_mb * 1024 * 1024)}")

    lines.extend([
        "# HELP ai_gpu_memory_total_bytes Total GPU VRAM capacity in bytes.",
        "# TYPE ai_gpu_memory_total_bytes gauge",
    ])
    for gpu in gpu_list:
        lbl = format_labels({"node": gpu.node_id, "gpu": str(gpu.gpu_index), "model": gpu.model_name})
        lines.append(f"ai_gpu_memory_total_bytes{lbl} {int(gpu.memory_total_mb * 1024 * 1024)}")

    lines.extend([
        "# HELP ai_gpu_temperature_celsius GPU core temperature in Celsius.",
        "# TYPE ai_gpu_temperature_celsius gauge",
    ])
    for gpu in gpu_list:
        lbl = format_labels({"node": gpu.node_id, "gpu": str(gpu.gpu_index)})
        lines.append(f"ai_gpu_temperature_celsius{lbl} {gpu.temperature_c}")

    lines.extend([
        "# HELP ai_gpu_power_watts GPU board power draw in Watts.",
        "# TYPE ai_gpu_power_watts gauge",
    ])
    for gpu in gpu_list:
        lbl = format_labels({"node": gpu.node_id, "gpu": str(gpu.gpu_index)})
        lines.append(f"ai_gpu_power_watts{lbl} {gpu.power_watts}")

    # RAG queue metrics grouped by pipeline & status
    status_counts: dict[tuple[str, str], int] = {}
    latency_by_pipeline: dict[str, list[float]] = {}
    for job in job_list:
        key = (job.pipeline, job.status)
        status_counts[key] = status_counts.get(key, 0) + 1
        latency_by_pipeline.setdefault(job.pipeline, []).append(job.total_latency_ms)

    lines.extend([
        "# HELP ai_rag_jobs_total Number of RAG jobs by pipeline and current status.",
        "# TYPE ai_rag_jobs_total gauge",
    ])
    for (pipeline, status), count in sorted(status_counts.items()):
        lbl = format_labels({"pipeline": pipeline, "status": status})
        lines.append(f"ai_rag_jobs_total{lbl} {count}")

    lines.extend([
        "# HELP ai_rag_pipeline_avg_latency_ms Average end-to-end RAG job latency in milliseconds.",
        "# TYPE ai_rag_pipeline_avg_latency_ms gauge",
    ])
    for pipeline, latencies in sorted(latency_by_pipeline.items()):
        avg_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        lbl = format_labels({"pipeline": pipeline})
        lines.append(f"ai_rag_pipeline_avg_latency_ms{lbl} {avg_ms}")

    # Token & cost metrics
    lines.extend([
        "# HELP ai_token_cost_usd_total Accumulated LLM and embedding token cost in USD.",
        "# TYPE ai_token_cost_usd_total counter",
    ])
    by_model = cost_summary.get("by_model", [])
    if isinstance(by_model, list):
        for entry in by_model:
            if isinstance(entry, dict):
                lbl = format_labels({
                    "model": str(entry.get("model", "unknown")),
                    "provider": str(entry.get("provider", "unknown")),
                })
                lines.append(f"ai_token_cost_usd_total{lbl} {entry.get('cost_usd', 0.0)}")

    lines.extend([
        "# HELP ai_tokens_processed_total Total tokens processed partitioned by kind.",
        "# TYPE ai_tokens_processed_total counter",
        f'ai_tokens_processed_total{{kind="prompt"}} {cost_summary.get("total_prompt_tokens", 0)}',
        f'ai_tokens_processed_total{{kind="completion"}} {cost_summary.get("total_completion_tokens", 0)}',
        f'ai_tokens_processed_total{{kind="cached"}} {cost_summary.get("total_cached_tokens", 0)}',
        f"ai_token_projected_daily_usd {cost_summary.get('projected_daily_usd', 0.0)}",
    ])

    return "\n".join(lines) + "\n"


def evaluate_alerts(
    gpus: Iterable[GPUNodeMetric],
    jobs: Iterable[RAGJob],
    cost_summary: dict[str, object],
    *,
    vram_threshold_pct: float = 90.0,
    temp_threshold_c: float = 80.0,
    queue_wait_threshold_ms: float = 500.0,
    daily_burn_threshold_usd: float = 50.0,
) -> list[TelemetryAlert]:
    """Evaluate operational alert rules matching Prometheus alerting thresholds."""
    alerts: list[TelemetryAlert] = []

    for gpu in gpus:
        target = f"{gpu.node_id}:gpu{gpu.gpu_index}"
        if gpu.memory_utilization_pct >= vram_threshold_pct:
            alerts.append(
                TelemetryAlert(
                    alert_name="GPUHighMemorySaturation",
                    severity="warning",
                    target=target,
                    message=f"VRAM saturation at {gpu.memory_utilization_pct}% on {target}",
                    value=gpu.memory_utilization_pct,
                    threshold=vram_threshold_pct,
                )
            )
        if gpu.temperature_c >= temp_threshold_c:
            alerts.append(
                TelemetryAlert(
                    alert_name="GPUThermalWarning",
                    severity="critical",
                    target=target,
                    message=f"GPU temperature reached {gpu.temperature_c}C on {target}",
                    value=gpu.temperature_c,
                    threshold=temp_threshold_c,
                )
            )

    for job in jobs:
        if job.status == "failed":
            alerts.append(
                TelemetryAlert(
                    alert_name="RAGJobFailed",
                    severity="critical",
                    target=job.job_id,
                    message=job.error_message or f"RAG job {job.job_id} failed in {job.pipeline}",
                    value=1.0,
                    threshold=0.0,
                )
            )
        elif job.status in {"queued", "running"} and job.queue_wait_ms >= queue_wait_threshold_ms:
            alerts.append(
                TelemetryAlert(
                    alert_name="RAGQueueBacklogHigh",
                    severity="warning",
                    target=f"{job.pipeline}/{job.job_id}",
                    message=f"Queue wait {job.queue_wait_ms}ms exceeds SLA on {job.pipeline}",
                    value=job.queue_wait_ms,
                    threshold=queue_wait_threshold_ms,
                )
            )

    projected_daily = float(cost_summary.get("projected_daily_usd", 0.0) or 0.0)
    if projected_daily >= daily_burn_threshold_usd:
        alerts.append(
            TelemetryAlert(
                alert_name="TokenSpendBurnSpike",
                severity="warning",
                target="cluster-llm-spend",
                message=f"Projected daily token spend ${projected_daily:.2f} exceeds ${daily_burn_threshold_usd:.2f}",
                value=projected_daily,
                threshold=daily_burn_threshold_usd,
            )
        )

    return alerts
