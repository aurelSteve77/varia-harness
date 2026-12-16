"""Run one episode end to end and turn it into a varia-common Episode, scored if gold is given."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from varia_common.episode import Episode, ToolCall, TrajectorySource, Turn
from varia_common.scoring import compute_reward
from varia_common.task import GoldAnswer

from varia_harness import HARNESS_NAME
from varia_harness.agent import FORCE_SUBMIT, FORCE_SUBMIT_JSON, NUDGE, build_agent, build_model
from varia_harness.config import HarnessConfig
from varia_harness.tools.context import TaskContext
from varia_harness.tools.langchain_tools import SubmitArgs, build_tools


async def run_episode(
    task_dir: Path,
    task_id: str,
    question: str,
    config: HarnessConfig,
    *,
    gold: GoldAnswer | None = None,
    model: BaseChatModel | None = None,
) -> Episode:
    ctx = TaskContext.from_task_dir(task_dir, config)
    chat = model or build_model(config)
    tools = build_tools(ctx)
    agent = build_agent(config, tools, model=chat)
    episode_id = uuid.uuid4().hex
    started = datetime.now(UTC)
    error: str | None = None
    messages: list[AnyMessage] = []
    inputs: list[AnyMessage] = [HumanMessage(question)]
    nudges = 0
    while True:
        try:
            # Stream the state so that the messages survive a recursion-limit stop.
            async for state in agent.astream(
                {"messages": inputs},
                config={
                    "recursion_limit": 2 * config.tool_budget + 6,
                    "metadata": {"episode": episode_id},
                },
                stream_mode="values",
            ):
                messages = list(state["messages"])
        except Exception as exc:  # recursion limit, server errors...
            error = f"{type(exc).__name__}: {exc}"
            break
        # The agent loop ends when a reply has no tool call. Small models often answer in
        # prose instead of calling submit: remind them while budget remains.
        if ctx.answer is not None or nudges >= config.max_nudges:
            break
        if ctx.n_calls >= config.tool_budget:
            break
        nudges += 1
        inputs = [*messages, HumanMessage(NUDGE)]
    if ctx.answer is None and messages:
        messages += await _force_submit(ctx, chat, tools, messages)
    ctx.close()

    turns: list[Turn] = []
    if not messages:  # the run crashed: keep one turn per logged tool call
        turns = [Turn(index=i, tool_calls=[c]) for i, c in enumerate(ctx.calls)]
    pool = list(ctx.calls)
    for message in messages:
        if message.type != "ai":
            continue
        requested = getattr(message, "tool_calls", []) or []
        turns.append(
            Turn(
                index=len(turns),
                assistant_text=assistant_text(message),
                tool_calls=claim_calls(pool, [str(c["name"]) for c in requested]),
            )
        )
    episode = Episode(
        episode_id=episode_id,
        task_id=task_id,
        model=config.model,
        harness=HARNESS_NAME,
        source=TrajectorySource.ROLLOUT,
        started_at=started,
        turns=turns,
        answer=ctx.answer,
        format_error=ctx.format_error or error,
    )
    if gold is not None:
        episode.reward = compute_reward(
            ctx.answer,
            gold,
            consulted=ctx.consulted,
            n_tool_calls=ctx.n_calls,
            tool_budget=config.tool_budget,
            format_error=ctx.answer is None,
        )
    return episode


def claim_calls(pool: list[ToolCall], names: list[str]) -> list[ToolCall]:
    """Logged calls for the tool calls one reply requested, taken from ``pool`` by tool name.

    Parallel calls may run in any order, and a call to an unknown tool is never logged, so
    pairing by position alone could attach calls to the wrong turn.
    """
    claimed: list[ToolCall] = []
    for name in names:
        index = next((i for i, call in enumerate(pool) if call.name.value == name), None)
        if index is not None:
            claimed.append(pool.pop(index))
    return claimed


def assistant_text(message: AnyMessage) -> str:
    """Reply text, preceded by the model's reasoning as ``<think>...</think>`` when the server
    returned it separately (Qwen's own format, which the viewer splits back out)."""
    content = str(message.content)
    reasoning = str(message.additional_kwargs.get("reasoning_content") or "").strip()
    if not reasoning:
        return content
    return f"<think>\n{reasoning}\n</think>\n\n{content}".rstrip()


async def _force_submit(
    ctx: TaskContext, chat: BaseChatModel, tools: list[Any], messages: list[AnyMessage]
) -> list[AnyMessage]:
    """Last chance: ask for the answer with only the submit tool available.

    Servers such as Ollama ignore ``tool_choice``, and a small model may still reply in prose.
    Then the answer is requested as JSON constrained by the submit schema (structured output,
    which Ollama and vLLM enforce with a grammar), and passed to the submit tool as if called.
    """
    submit = next(t for t in tools if t.name == "submit")
    replies: list[AnyMessage] = []
    try:
        reply = await chat.bind_tools([submit], tool_choice="submit").ainvoke(
            [*messages, HumanMessage(FORCE_SUBMIT)]
        )
        replies.append(reply)
        for call in getattr(reply, "tool_calls", []) or []:
            if call["name"] == "submit":
                await submit.ainvoke(call["args"])
                return replies
    except Exception:
        pass
    try:
        structured = chat.with_structured_output(SubmitArgs, method="json_schema")
        answer = await structured.ainvoke([*messages, HumanMessage(FORCE_SUBMIT_JSON)])
    except Exception:
        return replies
    if not isinstance(answer, SubmitArgs):
        return replies
    args = answer.model_dump(mode="json")
    await submit.ainvoke(args)
    if ctx.answer is not None or ctx.format_error is not None:
        call = {"name": "submit", "args": args, "id": "forced-submit"}
        replies.append(AIMessage(content="", tool_calls=[call]))
    return replies
