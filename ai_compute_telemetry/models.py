"""Data models for GPU utilization, RAG job queues, token spend, and alerts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

VALID_JOB_STATUSES = frozenset({"queued", "running", "completed", "failed"})


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(slots=True)
class GPUNodeMetric:
    """Point-in-time telemetry reading for a single GPU device."""

    node_id: str
    gpu_index: int
    model_name: str
    utilization_pct: float
    memory_used_mb: float
    memory_total_mb: float
    temperature_c: float
    power_watts: float
    active_jobs: int = 0
    timestamp: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if self.gpu_index < 0:
            raise ValueError("gpu_index must be >= 0")
        if not 0.0 <= self.utilization_pct <= 100.0:
            raise ValueError("utilization_pct must be between 0 and 100")
        if self.memory_total_mb <= 0:
            raise ValueError("memory_total_mb must be > 0")
        if self.memory_used_mb < 0 or self.memory_used_mb > self.memory_total_mb:
            raise ValueError("memory_used_mb must be between 0 and memory_total_mb")
        if self.active_jobs < 0:
            raise ValueError("active_jobs must be >= 0")

    @property
    def memory_utilization_pct(self) -> float:
        """Return VRAM utilization percentage rounded to 2 decimal places."""
        return round((self.memory_used_mb / self.memory_total_mb) * 100.0, 2)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metric to a JSON-compatible dictionary."""
        data = asdict(self)
        data["memory_utilization_pct"] = self.memory_utilization_pct
        return data


@dataclass(slots=True)
class RAGJob:
    """Telemetry record for an ingestion, embedding, retrieval, or generation job."""

    job_id: str
    pipeline: str
    status: str
    queue_wait_ms: float
    processing_ms: float
    chunks_processed: int
    vector_store: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    error_message: str | None = None
    timestamp: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if self.status not in VALID_JOB_STATUSES:
            raise ValueError(
                f"Invalid job status '{self.status}'. Expected one of {sorted(VALID_JOB_STATUSES)}"
            )
        if self.queue_wait_ms < 0 or self.processing_ms < 0:
            raise ValueError("Latencies must be >= 0")
        if self.chunks_processed < 0:
            raise ValueError("chunks_processed must be >= 0")
        if self.prompt_tokens < 0 or self.completion_tokens < 0 or self.cached_tokens < 0:
            raise ValueError("Token counts must be >= 0")
        if self.cached_tokens > self.prompt_tokens:
            raise ValueError("cached_tokens cannot exceed prompt_tokens")

    @property
    def total_latency_ms(self) -> float:
        """Total end-to-end latency combining queue wait and execution time."""
        return round(self.queue_wait_ms + self.processing_ms, 2)

    def to_dict(self) -> dict[str, Any]:
        """Serialize job record to a JSON-compatible dictionary."""
        data = asdict(self)
        data["total_latency_ms"] = self.total_latency_ms
        return data


@dataclass(slots=True)
class TokenUsageRecord:
    """Token consumption and computed USD cost for a single inference or embedding call."""

    request_id: str
    pipeline: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float
    latency_ms: float
    timestamp: str = field(default_factory=utc_now_iso)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total_tokens"] = self.total_tokens
        return data


@dataclass(slots=True)
class TelemetryAlert:
    """Operational alert derived from GPU, queue, or token cost thresholds."""

    alert_name: str
    severity: str
    target: str
    message: str
    value: float
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TelemetrySnapshot:
    """Aggregated telemetry state consumed by CLI reports and the Next.js UI."""

    generated_at: str
    gpu_summary: dict[str, Any]
    queue_summary: dict[str, Any]
    cost_summary: dict[str, Any]
    gpus: list[dict[str, Any]]
    jobs: list[dict[str, Any]]
    alerts: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
