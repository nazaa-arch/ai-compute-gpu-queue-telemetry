import unittest

from ai_compute_telemetry.collector import seed_demo_data
from ai_compute_telemetry.models import GPUNodeMetric, RAGJob
from ai_compute_telemetry.prometheus import escape_label_value, evaluate_alerts, export_prometheus_metrics


class TestPrometheusExporter(unittest.TestCase):
    def test_label_escaping(self) -> None:
        escaped = escape_label_value('a\\b"c\nd')
        self.assertEqual(escaped, 'a\\\\b\\"c\\nd')

    def test_export_prometheus_metrics_format(self) -> None:
        reg = seed_demo_data()
        snap = reg.snapshot()
        text = export_prometheus_metrics(reg.gpus, reg.jobs, snap.cost_summary)
        self.assertIn("# HELP ai_gpu_utilization_percent", text)
        self.assertIn("# TYPE ai_gpu_utilization_percent gauge", text)
        self.assertIn('ai_gpu_utilization_percent{node="gpu-node-a100-01",gpu="0",model="NVIDIA A100-SXM4-80GB"} 87.4', text)
        self.assertIn('ai_rag_jobs_total{pipeline="enterprise-kb-ingest",status="completed"} 1', text)
        self.assertIn('ai_tokens_processed_total{kind="prompt"}', text)

    def test_evaluate_alerts_triggers_expected_rules(self) -> None:
        gpus = [GPUNodeMetric("n1", 0, "A100", 95.0, 78000, 81920, 84.0, 390.0, 4)]
        jobs = [
            RAGJob("j-fail", "pipe-a", "failed", 100.0, 200.0, 5, "qdrant", "gpt-4o", error_message="OOM"),
            RAGJob("j-slow", "pipe-b", "queued", 950.0, 0.0, 12, "qdrant", "gpt-4o"),
        ]
        alerts = evaluate_alerts(gpus, jobs, {"projected_daily_usd": 120.0})
        names = {a.alert_name for a in alerts}
        self.assertEqual(
            names,
            {
                "GPUHighMemorySaturation",
                "GPUThermalWarning",
                "RAGJobFailed",
                "RAGQueueBacklogHigh",
                "TokenSpendBurnSpike",
            },
        )


if __name__ == "__main__":
    unittest.main()
