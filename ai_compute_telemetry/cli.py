"""Command-line interface for AI Compute & GPU Queue Telemetry."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .collector import seed_demo_data
from .cost import calculate_token_cost
from .loki import build_logql_query, format_loki_streams
from .prometheus import export_prometheus_metrics
from .server import serve_telemetry


def format_human_report(snapshot_dict: dict[str, object]) -> str:
    """Render a concise terminal summary from a `TelemetrySnapshot` dictionary."""
    gpu = snapshot_dict["gpu_summary"]
    queue = snapshot_dict["queue_summary"]
    cost = snapshot_dict["cost_summary"]
    alerts = snapshot_dict["alerts"]

    assert isinstance(gpu, dict)
    assert isinstance(queue, dict)
    assert isinstance(cost, dict)
    assert isinstance(alerts, list)

    lines = [
        "=== AI Compute & GPU Queue Telemetry ===",
        f"Generated At       : {snapshot_dict['generated_at']}",
        f"GPUs Online        : {gpu['total_gpus']} (Avg Util: {gpu['avg_utilization_pct']}% | Peak: {gpu['peak_utilization_pct']}%)",
        f"Cluster VRAM       : {gpu['total_vram_used_mb']} / {gpu['total_vram_capacity_mb']} MB ({gpu['vram_utilization_pct']}%)",
        f"Max Temp / Power   : {gpu['max_temperature_c']} C / {gpu['total_power_watts']} W",
        (
            f"RAG Queue          : depth={queue['queue_depth']} "
            f"(queued={queue['queued']}, running={queue['running']}, "
            f"completed={queue['completed']}, failed={queue['failed']})"
        ),
        (
            f"Queue Latency      : wait p50={queue['queue_wait_p50_ms']}ms / p95={queue['queue_wait_p95_ms']}ms | "
            f"proc p50={queue['processing_p50_ms']}ms"
        ),
        (
            f"Token Spend        : ${cost['total_cost_usd']} total "
            f"(projected ${cost['projected_daily_usd']}/day, cache hit {cost['cache_hit_ratio_pct']}%)"
        ),
        f"Active Alerts      : {len(alerts)}",
    ]
    for alert in alerts:
        if isinstance(alert, dict):
            lines.append(f"  - [{str(alert['severity']).upper()}] {alert['alert_name']}: {alert['message']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-telemetry",
        description="GPU utilization, RAG job queue, and LLM token cost telemetry CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    report_cmd = sub.add_parser("report", help="Print a demo cluster telemetry report.")
    report_cmd.add_argument("--json", action="store_true", help="Output raw JSON snapshot.")

    sub.add_parser("metrics", help="Print Prometheus 0.0.4 metrics exposition output.")

    loki_cmd = sub.add_parser("loki-export", help="Print Grafana Loki push payload JSON.")
    loki_cmd.add_argument("--pipeline", default=None, help="Filter LogQL suggestion to a pipeline.")

    cost_cmd = sub.add_parser("estimate-cost", help="Estimate USD token cost for a single model call.")
    cost_cmd.add_argument("--model", required=True, help="Model name (e.g. gpt-4o-mini, gemini-2.5-flash).")
    cost_cmd.add_argument("--prompt-tokens", type=int, required=True, help="Prompt token count.")
    cost_cmd.add_argument("--completion-tokens", type=int, default=0, help="Completion token count.")
    cost_cmd.add_argument("--cached-tokens", type=int, default=0, help="Cached prompt token count.")

    serve_cmd = sub.add_parser("serve", help="Start the local Prometheus + JSON telemetry HTTP server.")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Listen port (default: 8000).")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    registry = seed_demo_data()

    if args.command == "report":
        snap = registry.snapshot().to_dict()
        if args.json:
            print(json.dumps(snap, indent=2))
        else:
            print(format_human_report(snap))
        return 0

    if args.command == "metrics":
        snap = registry.snapshot()
        print(
            export_prometheus_metrics(
                gpus=registry.gpus,
                jobs=registry.jobs,
                cost_summary=snap.cost_summary,
            ),
            end="",
        )
        return 0

    if args.command == "loki-export":
        payload = format_loki_streams(jobs=registry.jobs, gpus=registry.gpus)
        output = {
            "recommended_logql": build_logql_query(component="rag_queue", pipeline=args.pipeline),
            "push_payload": payload,
        }
        print(json.dumps(output, indent=2))
        return 0

    if args.command == "estimate-cost":
        usd = calculate_token_cost(
            model=args.model,
            prompt_tokens=args.prompt_tokens,
            completion_tokens=args.completion_tokens,
            cached_tokens=args.cached_tokens,
        )
        print(json.dumps({"model": args.model, "estimated_cost_usd": usd}, indent=2))
        return 0

    if args.command == "serve":
        httpd = serve_telemetry(host=args.host, port=args.port, registry=registry)
        print(f"Serving AI Compute Telemetry on http://{args.host}:{args.port} (/metrics, /api/telemetry, /api/loki/preview)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            httpd.server_close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
