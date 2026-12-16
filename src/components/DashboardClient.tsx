"use client";

import { useMemo, useState } from "react";
import { buildLogQLSelector, DEMO_SNAPSHOT, formatPromQLPreview } from "@/lib/telemetry";
import type { JobStatus, TelemetrySnapshot } from "@/lib/types";

const API_BASE = process.env.NEXT_PUBLIC_TELEMETRY_API_URL ?? "http://127.0.0.1:8000";

export function DashboardClient() {
  const [snapshot, setSnapshot] = useState<TelemetrySnapshot>(DEMO_SNAPSHOT);
  const [sourceMode, setSourceMode] = useState<"demo" | "live">("demo");
  const [statusFilter, setStatusFilter] = useState<JobStatus | "all">("all");
  const [pipelineFilter, setPipelineFilter] = useState<string>("all");
  const [syncMessage, setSyncMessage] = useState<string>("Loaded bundled cluster telemetry snapshot.");

  const pipelines = useMemo(
    () => Array.from(new Set(snapshot.jobs.map((j) => j.pipeline))).sort(),
    [snapshot.jobs],
  );

  const filteredJobs = useMemo(
    () =>
      snapshot.jobs.filter((job) => {
        if (statusFilter !== "all" && job.status !== statusFilter) return false;
        if (pipelineFilter !== "all" && job.pipeline !== pipelineFilter) return false;
        return true;
      }),
    [snapshot.jobs, statusFilter, pipelineFilter],
  );

  const promPreview = useMemo(() => formatPromQLPreview(snapshot), [snapshot]);
  const logqlQuery = useMemo(
    () => buildLogQLSelector(pipelineFilter, statusFilter === "failed" ? "error" : "all"),
    [pipelineFilter, statusFilter],
  );

  async function refreshFromPythonApi() {
    setSyncMessage("Fetching live snapshot from Python telemetry API...");
    try {
      const response = await fetch(`${API_BASE}/api/telemetry`, { cache: "no-store" });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = (await response.json()) as TelemetrySnapshot;
      setSnapshot(data);
      setSourceMode("live");
      setSyncMessage(`Synced live telemetry from ${API_BASE} at ${data.generated_at}`);
    } catch {
      setSnapshot(DEMO_SNAPSHOT);
      setSourceMode("demo");
      setSyncMessage(
        `Python API unavailable at ${API_BASE} — showing bundled demo snapshot (run: python -m ai_compute_telemetry serve).`,
      );
    }
  }

  return (
    <div className="shell">
      <a href="#main-dashboard" className="skip-link visually-hidden">
        Skip to dashboard content
      </a>

      <header className="topbar">
        <div>
          <h1 id="main-dashboard" tabIndex={-1}>
            AI Compute &amp; GPU Queue Telemetry
          </h1>
          <p className="subtitle">
            GPU utilization, RAG job queues, and token spend — Prometheus &amp; Grafana Loki ready
          </p>
        </div>
        <div className="controls">
          <span className={`pill ${sourceMode === "live" ? "ok" : "warning"}`}>
            Source: {sourceMode === "live" ? "Live Python API" : "Demo Snapshot"}
          </span>
          <button type="button" className="btn btn-primary" onClick={refreshFromPythonApi}>
            Refresh Telemetry
          </button>
        </div>
      </header>

      <main className="stack">
        <p aria-live="polite" className="subtitle" style={{ marginTop: "0.75rem" }}>
          {syncMessage}
        </p>

        <section aria-label="Cluster KPI summary" className="kpi-grid">
          <article className="card">
            <div className="kpi-label">Avg GPU Utilization</div>
            <div className="kpi-value">{snapshot.gpu_summary.avg_utilization_pct}%</div>
            <div className="kpi-meta">
              Peak {snapshot.gpu_summary.peak_utilization_pct}% across {snapshot.gpu_summary.total_gpus} GPUs
            </div>
          </article>

          <article className="card">
            <div className="kpi-label">Cluster VRAM</div>
            <div className="kpi-value">{snapshot.gpu_summary.vram_utilization_pct}%</div>
            <div className="kpi-meta">
              {(snapshot.gpu_summary.total_vram_used_mb / 1024).toFixed(1)} /{" "}
              {(snapshot.gpu_summary.total_vram_capacity_mb / 1024).toFixed(1)} GiB used
            </div>
          </article>

          <article className="card">
            <div className="kpi-label">RAG Queue Depth</div>
            <div className="kpi-value">{snapshot.queue_summary.queue_depth}</div>
            <div className="kpi-meta">
              Wait p95 {snapshot.queue_summary.queue_wait_p95_ms} ms · Fail rate{" "}
              {snapshot.queue_summary.failure_rate_pct}%
            </div>
          </article>

          <article className="card">
            <div className="kpi-label">Projected Daily Token Spend</div>
            <div className="kpi-value">${snapshot.cost_summary.projected_daily_usd.toFixed(2)}</div>
            <div className="kpi-meta">
              {snapshot.cost_summary.total_tokens.toLocaleString()} tokens · Cache hit{" "}
              {snapshot.cost_summary.cache_hit_ratio_pct}%
            </div>
          </article>
        </section>

        <section className="card" aria-labelledby="alerts-heading">
          <div className="section-header">
            <h2 id="alerts-heading">Active Prometheus &amp; Queue Alerts ({snapshot.alerts.length})</h2>
          </div>
          <ul className="alert-list">
            {snapshot.alerts.map((alert) => (
              <li key={`${alert.alert_name}-${alert.target}`} className="alert-item">
                <div>
                  <span className={`pill ${alert.severity === "critical" ? "critical" : "warning"}`}>
                    {alert.severity.toUpperCase()}
                  </span>{" "}
                  <strong>{alert.alert_name}</strong> — {alert.message}
                </div>
                <span className="kpi-meta">Target: {alert.target}</span>
              </li>
            ))}
          </ul>
        </section>

        <section aria-labelledby="gpu-table-caption">
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="gpu-table-caption"
            className="table-wrapper"
          >
            <table>
              <caption id="gpu-table-caption">GPU Node Compute &amp; VRAM Telemetry</caption>
              <thead>
                <tr>
                  <th scope="col">Node / GPU</th>
                  <th scope="col">Accelerator</th>
                  <th scope="col">Compute Util</th>
                  <th scope="col">VRAM Used</th>
                  <th scope="col">Temp</th>
                  <th scope="col">Power</th>
                  <th scope="col">Jobs</th>
                </tr>
              </thead>
              <tbody>
                {snapshot.gpus.map((gpu) => (
                  <tr key={`${gpu.node_id}-${gpu.gpu_index}`}>
                    <th scope="row">
                      {gpu.node_id} #{gpu.gpu_index}
                    </th>
                    <td data-label="Accelerator">{gpu.model_name}</td>
                    <td data-label="Compute Util">
                      <span className="meter" aria-hidden="true">
                        <span style={{ width: `${gpu.utilization_pct}%` }} />
                      </span>
                      {gpu.utilization_pct}%
                    </td>
                    <td data-label="VRAM Used">
                      {gpu.memory_used_mb.toLocaleString()} / {gpu.memory_total_mb.toLocaleString()} MB (
                      {gpu.memory_utilization_pct}%)
                    </td>
                    <td data-label="Temp">{gpu.temperature_c} °C</td>
                    <td data-label="Power">{gpu.power_watts} W</td>
                    <td data-label="Jobs">{gpu.active_jobs}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section aria-labelledby="rag-table-caption">
          <div className="section-header">
            <h2 id="rag-table-heading">RAG Job Queue &amp; Token Spend</h2>
            <div className="controls">
              <label htmlFor="pipeline-filter" className="visually-hidden">
                Filter by pipeline
              </label>
              <select
                id="pipeline-filter"
                className="filter-select"
                value={pipelineFilter}
                onChange={(e) => setPipelineFilter(e.target.value)}
              >
                <option value="all">All pipelines</option>
                {pipelines.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>

              <label htmlFor="status-filter" className="visually-hidden">
                Filter by job status
              </label>
              <select
                id="status-filter"
                className="filter-select"
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value as JobStatus | "all")}
              >
                <option value="all">All statuses</option>
                <option value="queued">Queued</option>
                <option value="running">Running</option>
                <option value="completed">Completed</option>
                <option value="failed">Failed</option>
              </select>
            </div>
          </div>

          <div
            tabIndex={0}
            role="region"
            aria-labelledby="rag-table-caption"
            className="table-wrapper"
          >
            <table>
              <caption id="rag-table-caption">RAG Ingestion &amp; Inference Queue</caption>
              <thead>
                <tr>
                  <th scope="col">Job ID</th>
                  <th scope="col">Pipeline</th>
                  <th scope="col">Status</th>
                  <th scope="col">Vector Store</th>
                  <th scope="col">Model</th>
                  <th scope="col">Wait / Proc</th>
                  <th scope="col">Tokens (Cached)</th>
                </tr>
              </thead>
              <tbody>
                {filteredJobs.map((job) => (
                  <tr key={job.job_id}>
                    <th scope="row">{job.job_id}</th>
                    <td data-label="Pipeline">{job.pipeline}</td>
                    <td data-label="Status">
                      <span
                        className={`pill ${
                          job.status === "failed"
                            ? "critical"
                            : job.status === "completed"
                              ? "ok"
                              : "warning"
                        }`}
                      >
                        {job.status}
                      </span>
                    </td>
                    <td data-label="Vector Store">{job.vector_store}</td>
                    <td data-label="Model">{job.model}</td>
                    <td data-label="Wait / Proc">
                      {job.queue_wait_ms}ms / {job.processing_ms}ms
                    </td>
                    <td data-label="Tokens">
                      {(job.prompt_tokens + job.completion_tokens).toLocaleString()} ({job.cached_tokens.toLocaleString()})
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="kpi-grid" aria-label="Prometheus and Loki exports">
          <article className="card">
            <div className="section-header">
              <h2>Prometheus Exposition Preview</h2>
            </div>
            <pre className="code-block">{promPreview}</pre>
          </article>

          <article className="card">
            <div className="section-header">
              <h2>Grafana Loki LogQL Query</h2>
            </div>
            <pre className="code-block">{logqlQuery}</pre>
            <p className="kpi-meta" style={{ marginTop: "0.75rem" }}>
              Run <code>python -m ai_compute_telemetry loki-export</code> or fetch{" "}
              <code>GET /api/loki/preview</code> for the full Loki push payload.
            </p>
          </article>
        </section>
      </main>
    </div>
  );
}
