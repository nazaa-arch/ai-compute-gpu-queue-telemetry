"""Telemetry registry, percentile calculations, and demo data generator."""

from __future__ import annotations

import math
from typing import Iterable

from .cost import calculate_token_cost, resolve_pricing, summarize_token_costs
from .models import GPUNodeMetric, RAGJob, TelemetrySnapshot, TokenUsageRecord, utc_now_iso
from .prometheus import evaluate_alerts


def percentile(values: Iterable[float], pct: float) -> float:
    """Compute the linear-interpolated percentile (0-100) for a sequence of numbers."""
    if not 0.0 <= pct <= 100.0:
        raise ValueError("pct must be between 0 and 100")
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return round(float(ordered[lower]), 2)
    fraction = rank - lower
    interpolated = ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
    return round(float(interpolated), 2)


class TelemetryRegistry:
    """Thread-safe-friendly in-memory store for GPU nodes, RAG queues, and token spend."""

    def __init__(self, window_minutes: float = 60.0) -> None:
        if window_minutes <= 0:
            raise ValueError("window_minutes must be > 0")
        self.window_minutes = window_minutes
        self._gpus: dict[tuple[str, int], GPUNodeMetric] = {}
        self._jobs: dict[str, RAGJob] = {}
        self._token_records: list[TokenUsageRecord] = []

    def record_gpu(self, metric: GPUNodeMetric) -> None:
        """Upsert the latest GPU metric keyed by `(node_id, gpu_index)`."""
        self._gpus[(metric.node_id, metric.gpu_index)] = metric

    def record_job(self, job: RAGJob, *, track_tokens: bool = True) -> TokenUsageRecord | None:
        """Upsert a RAG job and optionally append a corresponding token cost record."""
        is_new_job = job.job_id not in self._jobs
        self._jobs[job.job_id] = job
        if track_tokens and is_new_job and (job.prompt_tokens > 0 or job.completion_tokens > 0):
            pricing = resolve_pricing(job.model)
            cost_usd = calculate_token_cost(
                model=job.model,
                prompt_tokens=job.prompt_tokens,
                completion_tokens=job.completion_tokens,
                cached_tokens=job.cached_tokens,
            )
            token_record = TokenUsageRecord(
                request_id=job.job_id,
                pipeline=job.pipeline,
                model=job.model,
                provider=pricing.provider,
                prompt_tokens=job.prompt_tokens,
                completion_tokens=job.completion_tokens,
                cached_tokens=job.cached_tokens,
                cost_usd=cost_usd,
                latency_ms=job.total_latency_ms,
                timestamp=job.timestamp,
            )
            self._token_records.append(token_record)
            return token_record
        return None

    def record_token_usage(
        self,
        *,
        request_id: str,
        pipeline: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        latency_ms: float = 0.0,
        timestamp: str | None = None,
    ) -> TokenUsageRecord:
        """Compute cost and record a standalone LLM or embedding token event."""
        pricing = resolve_pricing(model)
        cost_usd = calculate_token_cost(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )
        record = TokenUsageRecord(
            request_id=request_id,
            pipeline=pipeline,
            model=model,
            provider=pricing.provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            timestamp=timestamp or utc_now_iso(),
        )
        self._token_records.append(record)
        return record

    @property
    def gpus(self) -> list[GPUNodeMetric]:
        return sorted(self._gpus.values(), key=lambda g: (g.node_id, g.gpu_index))

    @property
    def jobs(self) -> list[RAGJob]:
        return list(self._jobs.values())

    @property
    def token_records(self) -> list[TokenUsageRecord]:
        return list(self._token_records)

    def summarize_gpus(self) -> dict[str, object]:
        gpus = self.gpus
        if not gpus:
            return {
                "total_gpus": 0,
                "avg_utilization_pct": 0.0,
                "peak_utilization_pct": 0.0,
                "total_vram_used_mb": 0.0,
                "total_vram_capacity_mb": 0.0,
                "vram_utilization_pct": 0.0,
                "max_temperature_c": 0.0,
                "total_power_watts": 0.0,
                "active_jobs": 0,
            }

        total_vram_used = sum(g.memory_used_mb for g in gpus)
        total_vram_cap = sum(g.memory_total_mb for g in gpus)
        return {
            "total_gpus": len(gpus),
            "avg_utilization_pct": round(sum(g.utilization_pct for g in gpus) / len(gpus), 2),
            "peak_utilization_pct": round(max(g.utilization_pct for g in gpus), 2),
            "total_vram_used_mb": round(total_vram_used, 1),
            "total_vram_capacity_mb": round(total_vram_cap, 1),
            "vram_utilization_pct": round((total_vram_used / total_vram_cap) * 100.0, 2),
            "max_temperature_c": round(max(g.temperature_c for g in gpus), 1),
            "total_power_watts": round(sum(g.power_watts for g in gpus), 1),
            "active_jobs": sum(g.active_jobs for g in gpus),
        }

    def summarize_queue(self) -> dict[str, object]:
        jobs = self.jobs
        counts = {"queued": 0, "running": 0, "completed": 0, "failed": 0}
        by_pipeline: dict[str, dict[str, int]] = {}
        wait_times: list[float] = []
        processing_times: list[float] = []
        total_chunks = 0

        for job in jobs:
            counts[job.status] += 1
            pipe = by_pipeline.setdefault(
                job.pipeline,
                {"queued": 0, "running": 0, "completed": 0, "failed": 0},
            )
            pipe[job.status] += 1
            wait_times.append(job.queue_wait_ms)
            if job.processing_ms > 0:
                processing_times.append(job.processing_ms)
            total_chunks += job.chunks_processed

        finished = counts["completed"] + counts["failed"]
        failure_rate_pct = round((counts["failed"] / finished) * 100.0, 2) if finished > 0 else 0.0
        throughput_jpm = round((counts["completed"] / self.window_minutes), 2)

        return {
            "total_jobs": len(jobs),
            "queued": counts["queued"],
            "running": counts["running"],
            "completed": counts["completed"],
            "failed": counts["failed"],
            "queue_depth": counts["queued"] + counts["running"],
            "failure_rate_pct": failure_rate_pct,
            "throughput_jobs_per_min": throughput_jpm,
            "chunks_processed": total_chunks,
            "queue_wait_p50_ms": percentile(wait_times, 50.0),
            "queue_wait_p95_ms": percentile(wait_times, 95.0),
            "processing_p50_ms": percentile(processing_times, 50.0),
            "processing_p95_ms": percentile(processing_times, 95.0),
            "by_pipeline": by_pipeline,
        }

    def snapshot(self) -> TelemetrySnapshot:
        """Build a full JSON-serializable snapshot including active threshold alerts."""
        gpus = self.gpus
        jobs = self.jobs
        cost_summary = summarize_token_costs(self._token_records, window_minutes=self.window_minutes)
        alerts = evaluate_alerts(gpus=gpus, jobs=jobs, cost_summary=cost_summary)
        return TelemetrySnapshot(
            generated_at=utc_now_iso(),
            gpu_summary=self.summarize_gpus(),
            queue_summary=self.summarize_queue(),
            cost_summary=cost_summary,
            gpus=[g.to_dict() for g in gpus],
            jobs=[j.to_dict() for j in jobs],
            alerts=[a.to_dict() for a in alerts],
        )


def seed_demo_data(registry: TelemetryRegistry | None = None) -> TelemetryRegistry:
    """Populate a registry with realistic multi-node GPU, RAG queue, and token telemetry."""
    reg = registry or TelemetryRegistry(window_minutes=60.0)

    demo_gpus = [
        GPUNodeMetric("gpu-node-a100-01", 0, "NVIDIA A100-SXM4-80GB", 87.4, 69400, 81920, 74.0, 342.5, 4),
        GPUNodeMetric("gpu-node-a100-01", 1, "NVIDIA A100-SXM4-80GB", 92.1, 76100, 81920, 81.5, 378.0, 5),
        GPUNodeMetric("gpu-node-h100-02", 0, "NVIDIA H100-80GB-HBM3", 64.8, 49200, 81920, 62.0, 415.0, 3),
        GPUNodeMetric("gpu-node-l40s-03", 0, "NVIDIA L40S-48GB", 78.2, 34800, 49152, 69.5, 268.0, 2),
    ]
    for gpu in demo_gpus:
        reg.record_gpu(gpu)

    demo_jobs = [
        RAGJob("rag-1041", "enterprise-kb-ingest", "completed", 120.0, 1840.0, 640, "qdrant", "bge-m3", 148000, 0, 12000),
        RAGJob("rag-1042", "support-copilot-qa", "completed", 85.0, 920.0, 24, "pgvector", "gpt-4o-mini", 14200, 840, 6000),
        RAGJob("rag-1043", "legal-contract-rag", "completed", 310.0, 2450.0, 52, "qdrant", "claude-3-5-sonnet", 28500, 1920, 14000),
        RAGJob("rag-1044", "financial-analyst-rag", "running", 410.0, 1100.0, 38, "milvus", "gemini-2.5-pro", 32000, 1100, 8000),
        RAGJob("rag-1045", "support-copilot-qa", "running", 190.0, 480.0, 18, "pgvector", "gemini-2.5-flash", 9800, 520, 4000),
        RAGJob("rag-1046", "enterprise-kb-ingest", "queued", 680.0, 0.0, 512, "qdrant", "text-embedding-3-large", 95000, 0, 0),
        RAGJob("rag-1047", "legal-contract-rag", "queued", 740.0, 0.0, 40, "qdrant", "gpt-4o", 21000, 0, 5000),
        RAGJob("rag-1048", "code-search-rag", "failed", 520.0, 1340.0, 16, "milvus", "llama-3.3-70b", 12400, 0, 0, error_message="CUDA out of memory while reranking batch"),
    ]
    for job in demo_jobs:
        reg.record_job(job)

    return reg
