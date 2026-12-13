"""Run one tool call against a TaskContext: budget, safety, error capture and logging.

Shared by the in-process LangChain tools and the MCP server, so both behave identically.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError
from varia_common.episode import ToolCall, ToolName

from varia_harness.safety import BlockedToolCallError
from varia_harness.tools.context import TaskContext


def run_tool(
    ctx: TaskContext, name: ToolName, fn: Callable[..., str], arguments: dict[str, Any]
) -> str:
    with ctx.lock:
        return _run_tool(ctx, name, fn, arguments)


def _run_tool(
    ctx: TaskContext, name: ToolName, fn: Callable[..., str], arguments: dict[str, Any]
) -> str:
    ctx.n_calls += 1
    before = set(ctx.consulted)
    started = time.perf_counter()
    blocked = False
    error: str | None = None
    if ctx.answer is not None:
        output = "The answer was already submitted. Stop."
    elif ctx.n_calls > ctx.config.tool_budget and name is not ToolName.SUBMIT:
        output = "Tool budget exhausted: call submit now with your best answer."
    else:
        try:
            output = fn(ctx, **arguments)
        except BlockedToolCallError as exc:
            blocked, error = True, str(exc)
            output = f"BLOCKED: {exc}"
        except ValidationError as exc:
            error = str(exc)
            if name is ToolName.SUBMIT:
                ctx.format_error = error
            output = f"INVALID: {exc.errors()[0]['msg']} at {exc.errors()[0]['loc']}"
        except Exception as exc:  # the agent sees errors and can recover
            error = f"{type(exc).__name__}: {exc}"
            output = f"ERROR: {error}"
    ctx.calls.append(
        ToolCall(
            name=name,
            arguments=arguments,
            output=output,
            error=error,
            blocked=blocked,
            duration_ms=(time.perf_counter() - started) * 1000,
            consulted=tuple(sorted(ctx.consulted - before, key=str)),
        )
    )
    return output
