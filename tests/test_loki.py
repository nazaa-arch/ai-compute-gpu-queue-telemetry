import json
import unittest

from ai_compute_telemetry.loki import build_logql_query, format_loki_streams, iso_to_epoch_ns
from ai_compute_telemetry.models import GPUNodeMetric, RAGJob


class TestLokiFormatting(unittest.TestCase):
    def test_iso_to_epoch_ns(self) -> None:
        ns = iso_to_epoch_ns("2026-01-01T00:00:00Z")
        self.assertEqual(ns, "1767225600000000000")

    def test_format_loki_streams_structure(self) -> None:
        jobs = [
            RAGJob(
                "rag-1",
                "support-qa",
                "failed",
                200.0,
                500.0,
                10,
                "pgvector",
                "gpt-4o-mini",
                error_message="Timeout",
                timestamp="2026-01-01T00:00:01Z",
            ),
            RAGJob(
                "rag-2",
                "support-qa",
                "queued",
                650.0,
                0.0,
                20,
                "pgvector",
                "gpt-4o-mini",
                timestamp="2026-01-01T00:00:02Z",
            ),
        ]
        gpus = [
            GPUNodeMetric("n1", 0, "H100", 70.0, 40000, 81920, 64.0, 300.0, 2, timestamp="2026-01-01T00:00:03Z")
        ]
        payload = format_loki_streams(jobs=jobs, gpus=gpus)
        self.assertIn("streams", payload)
        self.assertEqual(len(payload["streams"]), 3)

        first_stream = payload["streams"][0]
        self.assertIn("stream", first_stream)
        self.assertIn("values", first_stream)
        ts, line = first_stream["values"][0]
        self.assertTrue(ts.isdigit())
        parsed = json.loads(line)
        self.assertIn("event", parsed)

    def test_build_logql_query(self) -> None:
        query = build_logql_query(
            component="rag_queue",
            pipeline="legal-rag",
            level="error",
            contains='CUDA "OOM"',
        )
        self.assertIn('component="rag_queue"', query)
        self.assertIn('pipeline="legal-rag"', query)
        self.assertIn('|= "CUDA \\"OOM\\""', query)


if __name__ == "__main__":
    unittest.main()
