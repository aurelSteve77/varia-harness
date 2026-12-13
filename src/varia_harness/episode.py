"""Run one episode end to end and turn it into a varia-common Episode, scored if gold is given."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from varia_common.episode import Episode, TrajectorySource, Turn
from varia_common.scoring import compute_reward
from varia_common.task import GoldAnswer

from varia_harness import HARNESS_NAME
from varia_harness.agent import build_agent
from varia_harness.config import HarnessConfig
from varia_harness.tools.context import TaskContext
from varia_harness.tools.langchain_tools import build_tools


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
    agent = build_agent(config, build_tools(ctx), model=model)
    episode_id = uuid.uuid4().hex
    started = datetime.now(UTC)
    error: str | None = None
    messages = []
    try:
        result = await agent.ainvoke(
            {"messages": [("user", question)]},
            config={
                "recursion_limit": 2 * config.tool_budget + 6,
                "metadata": {"episode": episode_id},
            },
        )
        messages = result["messages"]
    except Exception as exc:  # recursion limit, server errors...
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ctx.close()

    turns: list[Turn] = []
    calls = iter(ctx.calls)
    if not messages:  # the run crashed: keep one turn per logged tool call
        turns = [Turn(index=i, tool_calls=[c]) for i, c in enumerate(ctx.calls)]
    for message in messages:
        if message.type != "ai":
            continue
        n = len(getattr(message, "tool_calls", []) or [])
        turns.append(
            Turn(
                index=len(turns),
                assistant_text=str(message.content),
                tool_calls=[c for _, c in zip(range(n), calls, strict=False)],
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
