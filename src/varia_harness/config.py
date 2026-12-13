"""Harness configuration. The same harness runs in training, evaluation and the demo."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HarnessConfig(BaseModel):
    model: str = "Qwen/Qwen3-1.7B"
    base_url: str = Field("http://localhost:8001/v1", description="Token proxy or vLLM server.")
    api_key: str = "EMPTY"
    temperature: float = 0.8
    tool_budget: int = 30
    max_rows: int = 50
    sql_timeout_s: float = 10.0
    max_output_chars: int = 4_000
    hard_mode: bool = True
    """Hard mode removes the ``decompose`` tool, which does the price/volume/mix split for you."""
    use_linker: bool = False
