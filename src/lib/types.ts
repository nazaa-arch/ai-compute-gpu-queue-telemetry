export type JobStatus = "queued" | "running" | "completed" | "failed";

export interface GPUNodeMetric {
  node_id: string;
  gpu_index: number;
  model_name: string;
  utilization_pct: number;
  memory_used_mb: number;
  memory_total_mb: number;
  memory_utilization_pct: number;
  temperature_c: number;
  power_watts: number;
  active_jobs: number;
  timestamp: string;
}

export interface RAGJob {
  job_id: string;
  pipeline: string;
  status: JobStatus;
  queue_wait_ms: number;
  processing_ms: number;
  total_latency_ms: number;
  chunks_processed: number;
  vector_store: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  error_message: string | null;
  timestamp: string;
}

export interface ModelCostBreakdown {
  model: string;
  provider: string;
  requests: number;
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens: number;
  cost_usd: number;
}

export interface TelemetryAlert {
  alert_name: string;
  severity: "warning" | "critical" | string;
  target: string;
  message: string;
  value: number;
  threshold: number;
}

export interface TelemetrySnapshot {
  generated_at: string;
  gpu_summary: {
    total_gpus: number;
    avg_utilization_pct: number;
    peak_utilization_pct: number;
    total_vram_used_mb: number;
    total_vram_capacity_mb: number;
    vram_utilization_pct: number;
    max_temperature_c: number;
    total_power_watts: number;
    active_jobs: number;
  };
  queue_summary: {
    total_jobs: number;
    queued: number;
    running: number;
    completed: number;
    failed: number;
    queue_depth: number;
    failure_rate_pct: number;
    throughput_jobs_per_min: number;
    chunks_processed: number;
    queue_wait_p50_ms: number;
    queue_wait_p95_ms: number;
    processing_p50_ms: number;
    processing_p95_ms: number;
  };
  cost_summary: {
    total_requests: number;
    total_prompt_tokens: number;
    total_completion_tokens: number;
    total_cached_tokens: number;
    total_tokens: number;
    cache_hit_ratio_pct: number;
    total_cost_usd: number;
    projected_hourly_usd: number;
    projected_daily_usd: number;
    by_model: ModelCostBreakdown[];
  };
  gpus: GPUNodeMetric[];
  jobs: RAGJob[];
  alerts: TelemetryAlert[];
}
