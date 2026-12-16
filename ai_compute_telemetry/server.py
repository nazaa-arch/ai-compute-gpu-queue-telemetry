"""Zero-dependency HTTP server exposing Prometheus, Loki preview, and JSON telemetry APIs."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .collector import TelemetryRegistry, seed_demo_data
from .loki import format_loki_streams
from .models import GPUNodeMetric, RAGJob
from .prometheus import export_prometheus_metrics


def create_handler(registry: TelemetryRegistry) -> type[BaseHTTPRequestHandler]:
    """Bind a `TelemetryRegistry` instance to a request handler class."""

    class TelemetryHTTPHandler(BaseHTTPRequestHandler):
        server_version = "AIComputeTelemetry/0.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy stderr logging during embedded/test runs.
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, status: HTTPStatus, content_type: str, text: str) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return
            if path == "/metrics":
                snap = registry.snapshot()
                prom_text = export_prometheus_metrics(
                    gpus=registry.gpus,
                    jobs=registry.jobs,
                    cost_summary=snap.cost_summary,
                )
                self._send_text(HTTPStatus.OK, "text/plain; version=0.0.4; charset=utf-8", prom_text)
                return
            if path == "/api/telemetry":
                self._send_json(HTTPStatus.OK, registry.snapshot().to_dict())
                return
            if path == "/api/loki/preview":
                payload = format_loki_streams(jobs=registry.jobs, gpus=registry.gpus)
                self._send_json(HTTPStatus.OK, payload)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            try:
                data = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/jobs":
                try:
                    job = RAGJob(**data)
                    registry.record_job(job)
                except (TypeError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.CREATED, {"accepted": True, "job": job.to_dict()})
                return

            if path == "/api/gpus":
                try:
                    gpu = GPUNodeMetric(**data)
                    registry.record_gpu(gpu)
                except (TypeError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.CREATED, {"accepted": True, "gpu": gpu.to_dict()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})

    return TelemetryHTTPHandler


def serve_telemetry(
    host: str = "127.0.0.1",
    port: int = 8000,
    registry: TelemetryRegistry | None = None,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` ready to call `.serve_forever()`."""
    reg = registry or seed_demo_data()
    return ThreadingHTTPServer((host, port), create_handler(reg))
