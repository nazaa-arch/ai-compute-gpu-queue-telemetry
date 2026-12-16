import type { TelemetrySnapshot } from "./types";

export interface ModelPricing {
  model: string;
  provider: string;
  inputPer1MUsd: number;
  outputPer1MUsd: number;
  cachedInputPer1MUsd: number;
}

export const MODEL_PRICING: Record<string, ModelPricing> = {
  "gpt-4o": { model: "gpt-4o", provider: "openai", inputPer1MUsd: 2.5, outputPer1MUsd: 10.0, cachedInputPer1MUsd: 1.25 },
  "gpt-4o-mini": { model: "gpt-4o-mini", provider: "openai", inputPer1MUsd: 0.15, outputPer1MUsd: 0.6, cachedInputPer1MUsd: 0.075 },
  "claude-3-5-sonnet": { model: "claude-3-5-sonnet", provider: "anthropic", inputPer1MUsd: 3.0, outputPer1MUsd: 15.0, cachedInputPer1MUsd: 0.3 },
  "gemini-2.5-flash": { model: "gemini-2.5-flash", provider: "google", inputPer1MUsd: 0.15, outputPer1MUsd: 0.6, cachedInputPer1MUsd: 0.0375 },
  "gemini-2.5-pro": { model: "gemini-2.5-pro", provider: "google", inputPer1MUsd: 1.25, outputPer1MUsd: 10.0, cachedInputPer1MUsd: 0.3125 },
  "llama-3.3-70b": { model: "llama-3.3-70b", provider: "self-hosted", inputPer1MUsd: 0.22, outputPer1MUsd: 0.28, cachedInputPer1MUsd: 0.05 },
  "text-embedding-3-large": { model: "text-embedding-3-large", provider: "openai", inputPer1MUsd: 0.13, outputPer1MUsd: 0.0, cachedInputPer1MUsd: 0.065 },
  "bge-m3": { model: "bge-m3", provider: "self-hosted", inputPer1MUsd: 0.02, outputPer1MUsd: 0.0, cachedInputPer1MUsd: 0.005 },
};

export function calculateTokenCostUsd(
  model: string,
  promptTokens: number,
  completionTokens = 0,
  cachedTokens = 0,
): number {
  const pricing = MODEL_PRICING[model] ?? {
    model,
    provider: "custom",
    inputPer1MUsd: 0.5,
    outputPer1MUsd: 1.5,
    cachedInputPer1MUsd: 0.1,
  };
  const uncachedPrompt = Math.max(0, promptTokens - cachedTokens);
  const total =
    (uncachedPrompt / 1_000_000) * pricing.inputPer1MUsd +
    (cachedTokens / 1_000_000) * pricing.cachedInputPer1MUsd +
    (completionTokens / 1_000_000) * pricing.outputPer1MUsd;
  return Number(total.toFixed(6));
}

export function buildLogQLSelector(pipeline?: string, level?: string): string {
  const matchers = ['service="ai-compute-telemetry"', 'component="rag_queue"'];
  if (pipeline && pipeline !== "all") {
    matchers.push(`pipeline="${pipeline}"`);
  }
  if (level && level !== "all") {
    matchers.push(`level="${level}"`);
  }
  return `{${matchers.join(", ")}} | json`;
}

export function formatPromQLPreview(snapshot: TelemetrySnapshot): string {
  const lines = [
    "# HELP ai_gpu_utilization_percent Current GPU compute utilization percentage.",
    "# TYPE ai_gpu_utilization_percent gauge",
    ...snapshot.gpus.map(
      (g) =>
        `ai_gpu_utilization_percent{node="${g.node_id}",gpu="${g.gpu_index}",model="${g.model_name}"} ${g.utilization_pct}`,
    ),
    "# HELP ai_rag_queue_depth Active queued and running RAG jobs.",
    "# TYPE ai_rag_queue_depth gauge",
    `ai_rag_queue_depth ${snapshot.queue_summary.queue_depth}`,
    "# HELP ai_token_projected_daily_usd Projected daily token spend in USD.",
    "# TYPE ai_token_projected_daily_usd gauge",
    `ai_token_projected_daily_usd ${snapshot.cost_summary.projected_daily_usd}`,
  ];
  return lines.join("\n");
}

export const DEMO_SNAPSHOT: TelemetrySnapshot = {
  generated_at: "2026-12-16T18:24:00Z",
  gpu_summary: {
    total_gpus: 4,
    avg_utilization_pct: 80.63,
    peak_utilization_pct: 92.1,
    total_vram_used_mb: 229500,
    total_vram_capacity_mb: 294912,
    vram_utilization_pct: 77.82,
    max_temperature_c: 81.5,
    total_power_watts: 1403.5,
    active_jobs: 14,
  },
  queue_summary: {
    total_jobs: 8,
    queued: 2,
    running: 2,
    completed: 3,
    failed: 1,
    queue_depth: 4,
    failure_rate_pct: 25.0,
    throughput_jobs_per_min: 0.05,
    chunks_processed: 1340,
    queue_wait_p50_ms: 360.0,
    queue_wait_p95_ms: 719.0,
    processing_p50_ms: 1220.0,
    processing_p95_ms: 2297.5,
  },
  cost_summary: {
    total_requests: 8,
    total_prompt_tokens: 360900,
    total_completion_tokens: 4380,
    total_cached_tokens: 49000,
    total_tokens: 365280,
    cache_hit_ratio_pct: 13.58,
    total_cost_usd: 0.181131,
    projected_hourly_usd: 0.1811,
    projected_daily_usd: 4.35,
    by_model: [
      { model: "claude-3-5-sonnet", provider: "anthropic", requests: 1, prompt_tokens: 28500, completion_tokens: 1920, cached_tokens: 14000, cost_usd: 0.0765 },
      { model: "gpt-4o", provider: "openai", requests: 1, prompt_tokens: 21000, completion_tokens: 0, cached_tokens: 5000, cost_usd: 0.04625 },
      { model: "gemini-2.5-pro", provider: "google", requests: 1, prompt_tokens: 32000, completion_tokens: 1100, cached_tokens: 8000, cost_usd: 0.0435 },
      { model: "text-embedding-3-large", provider: "openai", requests: 1, prompt_tokens: 95000, completion_tokens: 0, cached_tokens: 0, cost_usd: 0.01235 },
      { model: "bge-m3", provider: "self-hosted", requests: 1, prompt_tokens: 148000, completion_tokens: 0, cached_tokens: 12000, cost_usd: 0.00278 },
      { model: "llama-3.3-70b", provider: "self-hosted", requests: 1, prompt_tokens: 12400, completion_tokens: 0, cached_tokens: 0, cost_usd: 0.002728 },
      { model: "gpt-4o-mini", provider: "openai", requests: 1, prompt_tokens: 14200, completion_tokens: 840, cached_tokens: 6000, cost_usd: 0.002184 },
      { model: "gemini-2.5-flash", provider: "google", requests: 1, prompt_tokens: 9800, completion_tokens: 520, cached_tokens: 4000, cost_usd: 0.001332 },
    ],
  },
  gpus: [
    { node_id: "gpu-node-a100-01", gpu_index: 0, model_name: "NVIDIA A100-SXM4-80GB", utilization_pct: 87.4, memory_used_mb: 69400, memory_total_mb: 81920, memory_utilization_pct: 84.72, temperature_c: 74.0, power_watts: 342.5, active_jobs: 4, timestamp: "2026-12-16T18:24:00Z" },
    { node_id: "gpu-node-a100-01", gpu_index: 1, model_name: "NVIDIA A100-SXM4-80GB", utilization_pct: 92.1, memory_used_mb: 76100, memory_total_mb: 81920, memory_utilization_pct: 92.9, temperature_c: 81.5, power_watts: 378.0, active_jobs: 5, timestamp: "2026-12-16T18:24:00Z" },
    { node_id: "gpu-node-h100-02", gpu_index: 0, model_name: "NVIDIA H100-80GB-HBM3", utilization_pct: 64.8, memory_used_mb: 49200, memory_total_mb: 81920, memory_utilization_pct: 60.06, temperature_c: 62.0, power_watts: 415.0, active_jobs: 3, timestamp: "2026-12-16T18:24:00Z" },
    { node_id: "gpu-node-l40s-03", gpu_index: 0, model_name: "NVIDIA L40S-48GB", utilization_pct: 78.2, memory_used_mb: 34800, memory_total_mb: 49152, memory_utilization_pct: 70.8, temperature_c: 69.5, power_watts: 268.0, active_jobs: 2, timestamp: "2026-12-16T18:24:00Z" },
  ],
  jobs: [
    { job_id: "rag-1041", pipeline: "enterprise-kb-ingest", status: "completed", queue_wait_ms: 120, processing_ms: 1840, total_latency_ms: 1960, chunks_processed: 640, vector_store: "qdrant", model: "bge-m3", prompt_tokens: 148000, completion_tokens: 0, cached_tokens: 12000, error_message: null, timestamp: "2026-12-16T18:22:00Z" },
    { job_id: "rag-1042", pipeline: "support-copilot-qa", status: "completed", queue_wait_ms: 85, processing_ms: 920, total_latency_ms: 1005, chunks_processed: 24, vector_store: "pgvector", model: "gpt-4o-mini", prompt_tokens: 14200, completion_tokens: 840, cached_tokens: 6000, error_message: null, timestamp: "2026-12-16T18:22:30Z" },
    { job_id: "rag-1043", pipeline: "legal-contract-rag", status: "completed", queue_wait_ms: 310, processing_ms: 2450, total_latency_ms: 2760, chunks_processed: 52, vector_store: "qdrant", model: "claude-3-5-sonnet", prompt_tokens: 28500, completion_tokens: 1920, cached_tokens: 14000, error_message: null, timestamp: "2026-12-16T18:23:00Z" },
    { job_id: "rag-1044", pipeline: "financial-analyst-rag", status: "running", queue_wait_ms: 410, processing_ms: 1100, total_latency_ms: 1510, chunks_processed: 38, vector_store: "milvus", model: "gemini-2.5-pro", prompt_tokens: 32000, completion_tokens: 1100, cached_tokens: 8000, error_message: null, timestamp: "2026-12-16T18:23:30Z" },
    { job_id: "rag-1045", pipeline: "support-copilot-qa", status: "running", queue_wait_ms: 190, processing_ms: 480, total_latency_ms: 670, chunks_processed: 18, vector_store: "pgvector", model: "gemini-2.5-flash", prompt_tokens: 9800, completion_tokens: 520, cached_tokens: 4000, error_message: null, timestamp: "2026-12-16T18:23:40Z" },
    { job_id: "rag-1046", pipeline: "enterprise-kb-ingest", status: "queued", queue_wait_ms: 680, processing_ms: 0, total_latency_ms: 680, chunks_processed: 512, vector_store: "qdrant", model: "text-embedding-3-large", prompt_tokens: 95000, completion_tokens: 0, cached_tokens: 0, error_message: null, timestamp: "2026-12-16T18:23:50Z" },
    { job_id: "rag-1047", pipeline: "legal-contract-rag", status: "queued", queue_wait_ms: 740, processing_ms: 0, total_latency_ms: 740, chunks_processed: 40, vector_store: "qdrant", model: "gpt-4o", prompt_tokens: 21000, completion_tokens: 0, cached_tokens: 5000, error_message: null, timestamp: "2026-12-16T18:23:55Z" },
    { job_id: "rag-1048", pipeline: "code-search-rag", status: "failed", queue_wait_ms: 520, processing_ms: 1340, total_latency_ms: 1860, chunks_processed: 16, vector_store: "milvus", model: "llama-3.3-70b", prompt_tokens: 12400, completion_tokens: 0, cached_tokens: 0, error_message: "CUDA out of memory while reranking batch", timestamp: "2026-12-16T18:23:58Z" },
  ],
  alerts: [
    { alert_name: "GPUHighMemorySaturation", severity: "warning", target: "gpu-node-a100-01:gpu1", message: "VRAM saturation at 92.9% on gpu-node-a100-01:gpu1", value: 92.9, threshold: 90.0 },
    { alert_name: "GPUThermalWarning", severity: "critical", target: "gpu-node-a100-01:gpu1", message: "GPU temperature reached 81.5C on gpu-node-a100-01:gpu1", value: 81.5, threshold: 80.0 },
    { alert_name: "RAGQueueBacklogHigh", severity: "warning", target: "enterprise-kb-ingest/rag-1046", message: "Queue wait 680.0ms exceeds SLA on enterprise-kb-ingest", value: 680.0, threshold: 500.0 },
    { alert_name: "RAGJobFailed", severity: "critical", target: "rag-1048", message: "CUDA out of memory while reranking batch", value: 1.0, threshold: 0.0 },
  ],
};
