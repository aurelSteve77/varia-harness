"""Harness configuration. The same harness runs in training, evaluation and the demo."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HarnessConfig(BaseModel):
    model: str = "Qwen/Qwen3.5-2B"
    base_url: str = Field("http://localhost:8001/v1", description="Token proxy or vLLM server.")
    api_key: str = "EMPTY"
    temperature: float = 0.8
    reasoning_effort: str | None = Field(
        None,
        description="Sent to the server when set, e.g. 'none' to turn Qwen3 thinking off on "
        "Ollama (with thinking on, Qwen3-0.6B tends to reason and then call no tool).",
    )
    max_nudges: int = Field(
        2,
        ge=0,
        description="Reminders to call submit when the agent stops without answering, before "
        "the forced final answer.",
    )
    tool_budget: int = 30
    max_rows: int = 50
    sql_timeout_s: float = 10.0
    max_output_chars: int = 4_000
    hard_mode: bool = True
    """Hard mode removes the ``decompose`` tool, which does the price/volume/mix split for you."""
    use_linker: bool = False
