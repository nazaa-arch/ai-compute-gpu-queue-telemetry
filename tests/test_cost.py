import unittest

from ai_compute_telemetry.cost import calculate_token_cost, resolve_pricing, summarize_token_costs
from ai_compute_telemetry.models import TokenUsageRecord


class TestCostCalculation(unittest.TestCase):
    def test_exact_cost_with_cached_tokens(self) -> None:
        # gpt-4o: input $2.50/1M, cached $1.25/1M, output $10.00/1M
        # 500k uncached = $1.25; 500k cached = $0.625; 100k output = $1.00 => $2.875
        cost = calculate_token_cost(
            model="gpt-4o",
            prompt_tokens=1_000_000,
            completion_tokens=100_000,
            cached_tokens=500_000,
        )
        self.assertEqual(cost, 2.875)

    def test_case_insensitive_and_fallback_model_resolution(self) -> None:
        gemini = resolve_pricing("GEMINI-2.5-FLASH")
        self.assertEqual(gemini.provider, "google")

        unknown = resolve_pricing("mistral-custom-8x22b")
        self.assertEqual(unknown.provider, "custom")
        self.assertGreater(unknown.input_per_1m_usd, 0.0)

    def test_zero_tokens_returns_zero(self) -> None:
        self.assertEqual(calculate_token_cost("gpt-4o-mini", 0, 0, 0), 0.0)

    def test_invalid_token_counts_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            calculate_token_cost("gpt-4o", -1, 0, 0)
        with self.assertRaises(ValueError):
            calculate_token_cost("gpt-4o", 100, 0, 200)

    def test_summarize_token_costs_aggregates_by_model_and_pipeline(self) -> None:
        records = [
            TokenUsageRecord("r1", "ingest", "bge-m3", "self-hosted", 100_000, 0, 20_000, 0.0017, 120.0),
            TokenUsageRecord("r2", "qa", "gpt-4o-mini", "openai", 50_000, 1_000, 10_000, 0.00735, 340.0),
        ]
        summary = summarize_token_costs(records, window_minutes=30.0)
        self.assertEqual(summary["total_requests"], 2)
        self.assertEqual(summary["total_tokens"], 151_000)
        self.assertEqual(summary["cache_hit_ratio_pct"], 20.0)
        self.assertAlmostEqual(float(summary["total_cost_usd"]), 0.00905, places=6)
        self.assertAlmostEqual(float(summary["projected_hourly_usd"]), 0.0181, places=4)
        self.assertEqual(len(summary["by_model"]), 2)
        self.assertIn("ingest", summary["by_pipeline"])

    def test_summarize_rejects_non_positive_window(self) -> None:
        with self.assertRaises(ValueError):
            summarize_token_costs([], window_minutes=0)


if __name__ == "__main__":
    unittest.main()
