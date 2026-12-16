import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ai_compute_telemetry.cli import main as cli_main
from ai_compute_telemetry.collector import seed_demo_data
from ai_compute_telemetry.server import serve_telemetry


class TestCliAndServer(unittest.TestCase):
    def test_cli_report_metrics_loki_and_cost(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["report", "--json"])
        self.assertEqual(code, 0)
        report_data = json.loads(buf.getvalue())
        self.assertIn("gpu_summary", report_data)
        self.assertIn("queue_summary", report_data)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["metrics"])
        self.assertEqual(code, 0)
        self.assertIn("ai_gpu_utilization_percent", buf.getvalue())

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["loki-export", "--pipeline", "enterprise-kb-ingest"])
        self.assertEqual(code, 0)
        loki_out = json.loads(buf.getvalue())
        self.assertIn("recommended_logql", loki_out)
        self.assertIn("push_payload", loki_out)

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["estimate-cost", "--model", "gpt-4o-mini", "--prompt-tokens", "1000000"])
        self.assertEqual(code, 0)
        cost_out = json.loads(buf.getvalue())
        self.assertEqual(cost_out["estimated_cost_usd"], 0.15)

    def test_http_server_endpoints(self) -> None:
        registry = seed_demo_data()
        server = serve_telemetry(host="127.0.0.1", port=0, registry=registry)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

            with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8")
                self.assertIn("ai_gpu_memory_used_bytes", body)

            with urlopen(f"http://127.0.0.1:{port}/api/telemetry", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                snap = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(snap["gpu_summary"]["total_gpus"], 4)

            with urlopen(f"http://127.0.0.1:{port}/api/loki/preview", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                loki = json.loads(resp.read().decode("utf-8"))
                self.assertIn("streams", loki)

            # Test POST /api/jobs ingestion
            new_job = {
                "job_id": "rag-9999",
                "pipeline": "docs-rag",
                "status": "completed",
                "queue_wait_ms": 50.0,
                "processing_ms": 300.0,
                "chunks_processed": 12,
                "vector_store": "qdrant",
                "model": "gpt-4o-mini",
                "prompt_tokens": 5000,
                "completion_tokens": 200,
                "cached_tokens": 1000,
            }
            req = Request(
                f"http://127.0.0.1:{port}/api/jobs",
                data=json.dumps(new_job).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 201)
                created = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(created["accepted"])

            # Verify invalid status returns 400
            bad_req = Request(
                f"http://127.0.0.1:{port}/api/jobs",
                data=json.dumps({**new_job, "job_id": "rag-bad", "status": "unknown"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(bad_req, timeout=3)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
