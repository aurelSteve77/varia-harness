"""LangGraph agent: a tool-calling loop over the Varia tools, on an OpenAI-compatible API."""

from __future__ import annotations

from typing import Any

import openai
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from varia_harness.config import HarnessConfig

SYSTEM_PROMPT = """\
You are an FP&A analyst. A KPI deviates from its budget. Investigate the data warehouse with the
tools, find the single main cause, then call `submit` exactly once.

How the data is organised:
- `fct_sales` holds the order lines of the month (quantity, net_amount), `fct_budget` the budget
  per segment (budget_quantity, budget_amount); dimension tables map ids to names. Both fact
  tables only contain the month under review, so no date filter is needed.
- `raw_sales` is the source extract that `fct_sales` is built from (see the `lineage` tool).
- The driver graph (`driver_tree`) decomposes revenue into segments, then volume x price.

The main cause is the one that explains the revenue variance. Segments can also move in ways
that offset each other (one up, another down) and leave the totals unchanged: they are normal
business, not the cause. Check that a lead shows in the totals before naming it.

Possible verdicts:
- "business": a real price or volume change in one segment that drives the variance.
  cause.node is "price" or "volume".
- "data": a pipeline problem (duplicated rows, wrong unit...). cause.node is the lineage node
  where it happens ("raw_sales" or "fct_sales").
- "none": the variance stays within normal noise, in total and per dimension member (e.g. per
  region, per category). cause is null.
The segment is a dict of dimension name -> value, e.g. {"region": "South", "category": "toys"}.
Give the signed impact on revenue and the evidence you used. Be efficient: tool calls are limited.
"""


class ReasoningChatOpenAI(ChatOpenAI):
    """``ChatOpenAI`` that keeps the reasoning text some servers return beside the content
    (Ollama: ``reasoning``; vLLM, DeepSeek: ``reasoning_content``). LangChain drops it, yet it
    is the most telling part of a small model's trajectory. It lands in
    ``additional_kwargs["reasoning_content"]``."""

    def _create_chat_result(
        self,
        response: dict[str, Any] | openai.BaseModel,
        generation_info: dict[str, Any] | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        raw = response if isinstance(response, dict) else response.model_dump(warnings=False)
        for generation, choice in zip(result.generations, raw.get("choices") or [], strict=False):
            message = choice.get("message") or {}
            text = message.get("reasoning_content") or message.get("reasoning")
            if text and isinstance(generation.message, AIMessage):
                generation.message.additional_kwargs["reasoning_content"] = str(text)
        return result


def build_model(config: HarnessConfig) -> ChatOpenAI:
    """Chat model pointed at the token proxy (training) or any OpenAI-compatible server."""
    extra: dict[str, Any] = {}
    if config.reasoning_effort is not None:
        extra["reasoning_effort"] = config.reasoning_effort
    return ReasoningChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        temperature=config.temperature,
        timeout=600,
        **extra,
    )


def build_agent(config: HarnessConfig, tools: list[Any], model: BaseChatModel | None = None) -> Any:
    """LangChain's agent (a LangGraph graph under the hood). Swap for a custom StateGraph when a
    verify-before-submit node is needed."""
    return create_agent(model or build_model(config), tools, system_prompt=SYSTEM_PROMPT)


FORCE_SUBMIT = (
    "You have no tool calls left. Call `submit` now with your best answer, based on what you "
    "have seen so far."
)

FORCE_SUBMIT_JSON = (
    "You have no tool calls left. Reply with your final answer as one JSON object with the "
    "fields of the `submit` tool (verdict, cause, impact_eur, evidence, explanation), based on "
    "what you have seen so far."
)

NUDGE = (
    "You stopped without calling `submit`. Keep investigating with the tools if you need more "
    "evidence, then call `submit` with your answer: a reply in plain text is not recorded."
)
