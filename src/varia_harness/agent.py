"""LangGraph agent: a tool-calling loop over the MCP tools, on an OpenAI-compatible API."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from varia_harness.config import HarnessConfig

SYSTEM_PROMPT = """\
You are an FP&A analyst. A KPI deviates from its budget. Investigate the data warehouse with the
tools to find the cause, then call `submit` exactly once with a JSON answer:
{"verdict": "business" | "data" | "none", "cause": {"node": ..., "segment": {...}} | null,
 "impact_eur": number | null, "evidence": [...], "explanation": "<300 chars"}.
Use "data" when the variance comes from a pipeline problem, "none" when it is just noise.
Be efficient: you have a limited tool budget.
"""


def build_model(config: HarnessConfig) -> ChatOpenAI:
    """Chat model pointed at the token proxy (training) or any OpenAI-compatible server."""
    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        temperature=config.temperature,
    )


def build_agent(config: HarnessConfig, tools: list[Any]) -> Any:
    """LangChain's agent (a LangGraph graph under the hood). Swap for a custom StateGraph when a
    verify-before-submit node is needed."""
    return create_agent(build_model(config), tools, system_prompt=SYSTEM_PROMPT)
