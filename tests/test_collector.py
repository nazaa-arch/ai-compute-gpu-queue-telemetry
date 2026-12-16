import unittest

from ai_compute_telemetry.collector import TelemetryRegistry, percentile, seed_demo_data
from ai_compute_telemetry.models import GPUNodeMetric, RAGJob


class TestTelemetryCollector(unittest.TestCase):
    def test_percentile_interpolation_and_edge_cases(self) -> None:
        self.assertEqual(percentile([], 95), 0.0)
        self.assertEqual(percentile([42.0], 95), 42.0)
        self.assertEqual(percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        self.assertEqual(percentile([100.0, 200.0, 300.0, 400.0], 95), 385.0)
        with self.assertRaises(ValueError):
            percentile([1.0, 2.0], 105.0)

    def test_empty_registry_summary(self) -> None:
        reg = TelemetryRegistry()
        snap = reg.snapshot()
        self.assertEqual(snap.gpu_summary["total_gpus"], 0)
        self.assertEqual(snap.queue_summary["queue_depth"], 0)
        self.assertEqual(snap.cost_summary["total_cost_usd"], 0.0)
        self.assertEqual(snap.alerts, [])

    def test_gpu_upsert_and_validation(self) -> None:
        reg = TelemetryRegistry()
        reg.record_gpu(GPUNodeMetric("n1", 0, "A100", 50.0, 40000, 81920, 65.0, 250.0, 2))
        reg.record_gpu(GPUNodeMetric("n1", 0, "A100", 80.0, 60000, 81920, 72.0, 310.0, 3))
        self.assertEqual(len(reg.gpus), 1)
        self.assertEqual(reg.gpus[0].utilization_pct, 80.0)

        with self.assertRaises(ValueError):
            GPUNodeMetric("n1", 0, "A100", 120.0, 1000, 81920, 60.0, 200.0)
        with self.assertRaises(ValueError):
            GPUNodeMetric("n1", 0, "A100", 50.0, 90000, 81920, 60.0, 200.0)

    def test_job_update_does_not_double_bill_tokens(self) -> None:
        reg = TelemetryRegistry()
        queued = RAGJob("j1", "qa", "queued", 100.0, 0.0, 10, "qdrant", "gpt-4o-mini", 10000, 0, 0)
        completed = RAGJob("j1", "qa", "completed", 100.0, 500.0, 10, "qdrant", "gpt-4o-mini", 10000, 500, 0)
        reg.record_job(queued)
        reg.record_job(completed)
        self.assertEqual(len(reg.token_records), 1)
        self.assertEqual(reg.summarize_queue()["completed"], 1)
        self.assertEqual(reg.summarize_queue()["queue_depth"], 0)

    def test_invalid_job_status_raises(self) -> None:
        with self.assertRaises(ValueError):
            RAGJob("j-bad", "qa", "paused", 10.0, 10.0, 1, "qdrant", "gpt-4o")

    def test_seed_demo_data_populates_full_snapshot(self) -> None:
        reg = seed_demo_data()
        snap = reg.snapshot()
        self.assertEqual(snap.gpu_summary["total_gpus"], 4)
        self.assertEqual(snap.queue_summary["total_jobs"], 8)
        self.assertGreater(snap.cost_summary["total_cost_usd"], 0.0)
        self.assertGreaterEqual(len(snap.alerts), 3)


if __name__ == "__main__":
    unittest.main()
