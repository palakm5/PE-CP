"""Configurable token price table and cost estimation utilities."""

from __future__ import annotations

import os
from typing import NamedTuple


class ModelPrice(NamedTuple):
    input_per_million: float
    output_per_million: float


# Default pricing per million tokens (USD)
DEFAULT_PRICE_TABLE: dict[str, ModelPrice] = {
    # Groq models
    "openai/gpt-oss-120b": ModelPrice(0.59, 0.79),
    "openai/gpt-oss-20b": ModelPrice(0.10, 0.15),
    "qwen/qwen3.8-27b": ModelPrice(0.20, 0.20),
    "llama-3.3-70b-versatile": ModelPrice(0.59, 0.79),
    "llama-3.1-70b-versatile": ModelPrice(0.59, 0.79),
    "llama-3.1-8b-instant": ModelPrice(0.05, 0.08),
    "mixtral-8x7b-32768": ModelPrice(0.24, 0.24),
    "gemma2-9b-it": ModelPrice(0.10, 0.10),
    # OpenAI models
    "gpt-4o": ModelPrice(2.50, 10.00),
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    # Gemini models
    "gemini-2.5-flash": ModelPrice(0.075, 0.30),
    "gemini-1.5-pro": ModelPrice(1.25, 5.00),
}


def estimate_cost(
    model: str,
    tokens_in: int,
    tokens_out: int,
    custom_table: dict[str, ModelPrice] | None = None,
) -> float:
    """Calculate estimated cost in USD based on model and token counts."""
    table = custom_table or DEFAULT_PRICE_TABLE

    # Try direct match or prefix match
    price = table.get(model)
    if price is None:
        for pattern, p in table.items():
            if pattern in model or model in pattern:
                price = p
                break

    # Fallback to general low-cost default if unknown model
    if price is None:
        price = ModelPrice(0.20, 0.20)

    cost = (tokens_in * price.input_per_million + tokens_out * price.output_per_million) / 1_000_000.0
    return round(cost, 8)
