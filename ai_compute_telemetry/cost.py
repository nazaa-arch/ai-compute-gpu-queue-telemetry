"""Token pricing catalog and cost estimation utilities for LLM & RAG workloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import TokenUsageRecord


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """USD pricing per 1,000,000 tokens for a model."""

    model: str
    provider: str
    input_per_1m_usd: float
    output_per_1m_usd: float
    cached_input_per_1m_usd: float = 0.0


DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "gpt-4o": ModelPricing("gpt-4o", "openai", 2.50, 10.00, 1.25),
    "gpt-4o-mini": ModelPricing("gpt-4o-mini", "openai", 0.15, 0.60, 0.075),
    "claude-3-5-sonnet": ModelPricing("claude-3-5-sonnet", "anthropic", 3.00, 15.00, 0.30),
    "gemini-2.5-flash": ModelPricing("gemini-2.5-flash", "google", 0.15, 0.60, 0.0375),
    "gemini-2.5-pro": ModelPricing("gemini-2.5-pro", "google", 1.25, 10.00, 0.3125),
    "llama-3.3-70b": ModelPricing("llama-3.3-70b", "self-hosted", 0.22, 0.28, 0.05),
    "qwen-2.5-72b": ModelPricing("qwen-2.5-72b", "self-hosted", 0.20, 0.25, 0.05),
    "text-embedding-3-large": ModelPricing("text-embedding-3-large", "openai", 0.13, 0.00, 0.065),
    "bge-m3": ModelPricing("bge-m3", "self-hosted", 0.02, 0.00, 0.005),
}


def resolve_pricing(
    model: str,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> ModelPricing:
    """Return pricing entry for `model` or a conservative self-hosted fallback."""
    table = pricing_table or DEFAULT_MODEL_PRICING
    if model in table:
        return table[model]
    normalized = model.strip().lower()
    for key, value in table.items():
        if key.lower() == normalized:
            return value
    return ModelPricing(
        model=model,
        provider="custom",
        input_per_1m_usd=0.50,
        output_per_1m_usd=1.50,
        cached_input_per_1m_usd=0.10,
    )


def calculate_token_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    """Calculate exact USD cost for a token usage event.

    Cached prompt tokens are billed at `cached_input_per_1m_usd`, while remaining
    uncached prompt tokens are billed at `input_per_1m_usd`.
    """
    if prompt_tokens < 0 or completion_tokens < 0 or cached_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if cached_tokens > prompt_tokens:
        raise ValueError("cached_tokens cannot exceed prompt_tokens")

    pricing = resolve_pricing(model, pricing_table)
    uncached_prompt = prompt_tokens - cached_tokens

    input_cost = (uncached_prompt / 1_000_000.0) * pricing.input_per_1m_usd
    cached_cost = (cached_tokens / 1_000_000.0) * pricing.cached_input_per_1m_usd
    output_cost = (completion_tokens / 1_000_000.0) * pricing.output_per_1m_usd
    return round(input_cost + cached_cost + output_cost, 6)


def summarize_token_costs(
    records: Iterable[TokenUsageRecord],
    window_minutes: float = 60.0,
) -> dict[str, object]:
    """Aggregate token volume, USD spend, cache savings, and projected daily burn."""
    if window_minutes <= 0:
        raise ValueError("window_minutes must be > 0")

    record_list = list(records)
    total_prompt = sum(r.prompt_tokens for r in record_list)
    total_completion = sum(r.completion_tokens for r in record_list)
    total_cached = sum(r.cached_tokens for r in record_list)
    total_cost = round(sum(r.cost_usd for r in record_list), 6)

    by_model: dict[str, dict[str, float | int | str]] = {}
    by_pipeline: dict[str, dict[str, float | int]] = {}

    for rec in record_list:
        model_bucket = by_model.setdefault(
            rec.model,
            {
                "model": rec.model,
                "provider": rec.provider,
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cost_usd": 0.0,
            },
        )
        model_bucket["requests"] = int(model_bucket["requests"]) + 1
        model_bucket["prompt_tokens"] = int(model_bucket["prompt_tokens"]) + rec.prompt_tokens
        model_bucket["completion_tokens"] = int(model_bucket["completion_tokens"]) + rec.completion_tokens
        model_bucket["cached_tokens"] = int(model_bucket["cached_tokens"]) + rec.cached_tokens
        model_bucket["cost_usd"] = round(float(model_bucket["cost_usd"]) + rec.cost_usd, 6)

        pipe_bucket = by_pipeline.setdefault(
            rec.pipeline,
            {"requests": 0, "total_tokens": 0, "cost_usd": 0.0},
        )
        pipe_bucket["requests"] = int(pipe_bucket["requests"]) + 1
        pipe_bucket["total_tokens"] = int(pipe_bucket["total_tokens"]) + rec.total_tokens
        pipe_bucket["cost_usd"] = round(float(pipe_bucket["cost_usd"]) + rec.cost_usd, 6)

    hourly_rate = total_cost * (60.0 / window_minutes)
    daily_projected = hourly_rate * 24.0
    cache_hit_ratio = round((total_cached / total_prompt) * 100.0, 2) if total_prompt > 0 else 0.0

    return {
        "total_requests": len(record_list),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_cached_tokens": total_cached,
        "total_tokens": total_prompt + total_completion,
        "cache_hit_ratio_pct": cache_hit_ratio,
        "total_cost_usd": total_cost,
        "projected_hourly_usd": round(hourly_rate, 4),
        "projected_daily_usd": round(daily_projected, 2),
        "by_model": sorted(by_model.values(), key=lambda item: float(item["cost_usd"]), reverse=True),
        "by_pipeline": by_pipeline,
    }
