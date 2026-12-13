"""Run one episode end to end and turn the LangGraph messages into a varia-common Episode."""

from __future__ import annotations

import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from varia_common.episode import Episode, ToolCall, ToolName, Turn

from varia_harness import HARNESS_NAME
from varia_harness.agent import build_agent
from varia_harness.config import HarnessConfig


async def run_episode(
    task_dir: Path, task_id: str, question: str, config: HarnessConfig
) -> Episode:
    client = MultiServerMCPClient(
        {
            "varia": {
                "command": sys.executable,
                "args": ["-m", "varia_harness.cli", "serve-tools", "--task-dir", str(task_dir)],
                "transport": "stdio",
            }
        }
    )
    tools = await client.get_tools()
    agent = build_agent(config, tools)
    episode_id = uuid.uuid4().hex
    started = datetime.now(UTC)
    result = await agent.ainvoke(
        {"messages": [("user", question)]},
        config={"recursion_limit": 2 * config.tool_budget + 4, "metadata": {"episode": episode_id}},
    )
    turns: list[Turn] = []
    for message in result["messages"]:
        if message.type != "ai":
            continue
        calls = [
            ToolCall(name=ToolName(c["name"]), arguments=c["args"])
            for c in getattr(message, "tool_calls", [])
            if c["name"] in ToolName._value2member_map_
        ]
        turns.append(Turn(index=len(turns), assistant_text=str(message.content), tool_calls=calls))
    # TODO: attach tool outputs, consulted evidence (returned by the MCP server) and exact tokens
    # (read back from the proxy log by episode id), then score with varia_common.compute_reward.
    return Episode(
        episode_id=episode_id,
        task_id=task_id,
        model=config.model,
        harness=HARNESS_NAME,
        started_at=started,
        turns=turns,
    )
