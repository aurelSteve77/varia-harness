"""MCP server exposing the Varia tools for one task directory.

Run it with ``varia-harness serve-tools --task-dir <dir>``. Because the tools live behind MCP,
any MCP-capable harness (LangGraph here, smolagents or a coding agent elsewhere) can use them,
which is how cross-harness transfer is tested.
"""

from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer

from varia_harness.safety import BlockedToolCallError
from varia_harness.tools import core
from varia_harness.tools.context import TaskContext


def build_server(task_dir: Path) -> MCPServer:
    ctx = TaskContext.from_task_dir(task_dir)
    server = MCPServer("varia-tools")

    def guarded(fn_name: str, *args: object) -> str:
        ctx.n_calls += 1
        if ctx.n_calls > ctx.config.tool_budget:
            return "Tool budget exhausted: call submit now."
        try:
            return str(getattr(core, fn_name)(ctx, *args))
        except BlockedToolCallError as exc:
            return f"BLOCKED: {exc}"
        except Exception as exc:  # the agent sees errors and can recover
            return f"ERROR: {type(exc).__name__}: {exc}"

    @server.tool()
    def list_tables() -> str:
        """List the warehouse tables with their row counts."""
        return guarded("list_tables")

    @server.tool()
    def describe_table(table: str) -> str:
        """Show the columns, types and example values of a table."""
        return guarded("describe_table", table)

    @server.tool()
    def sql(query: str) -> str:
        """Run one read-only DuckDB SELECT query (max 50 rows returned)."""
        return guarded("sql", query)

    @server.tool()
    def driver_tree(node: str) -> str:
        """Show the children of a node of the KPI driver graph. Start with 'revenue'."""
        return guarded("driver_tree", node)

    @server.tool()
    def lineage(node: str) -> str:
        """Show the upstream tables and transformations of a table or KPI."""
        return guarded("lineage", node)

    @server.tool()
    def submit(answer: dict[str, object]) -> str:
        """Submit the final JSON answer: verdict, cause, impact_eur, evidence, explanation."""
        return guarded("submit", answer)

    return server
