"""MCP server exposing the Varia tools for one task directory.

Run it with ``varia-harness serve-tools --task-dir <dir>``. The tools behave exactly like the
in-process LangChain tools (same ``run_tool`` wrapper), so any MCP-capable harness (smolagents,
a coding agent...) can be used to test cross-harness transfer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from varia_common.episode import ToolName

from varia_harness.tools import core
from varia_harness.tools.context import TaskContext
from varia_harness.tools.runner import run_tool


def build_server(task_dir: Path) -> MCPServer:
    ctx = TaskContext.from_task_dir(task_dir)
    server = MCPServer("varia-tools")

    def submit_fn(ctx_: TaskContext, **answer: Any) -> str:
        return core.submit(ctx_, answer)

    @server.tool()
    def list_tables() -> str:
        """List the warehouse tables with their row counts."""
        return run_tool(ctx, ToolName.LIST_TABLES, core.list_tables, {})

    @server.tool()
    def describe_table(table: str) -> str:
        """Show the columns, types and example values of a table."""
        return run_tool(ctx, ToolName.DESCRIBE_TABLE, core.describe_table, {"table": table})

    @server.tool()
    def sql(query: str) -> str:
        """Run one read-only DuckDB SELECT query (max 50 rows returned)."""
        return run_tool(ctx, ToolName.SQL, core.sql, {"query": query})

    @server.tool()
    def driver_tree(node: str) -> str:
        """Show the children of a node of the KPI driver graph. Start with 'revenue'."""
        return run_tool(ctx, ToolName.DRIVER_TREE, core.driver_tree, {"node": node})

    @server.tool()
    def lineage(node: str) -> str:
        """Show the upstream tables and transformations of a table or KPI."""
        return run_tool(ctx, ToolName.LINEAGE, core.lineage, {"node": node})

    @server.tool()
    def submit(
        verdict: str,
        cause: dict[str, Any] | None = None,
        impact_eur: float | None = None,
        evidence: list[str] | None = None,
        explanation: str = "",
    ) -> str:
        """Submit the final answer: verdict (business | data | none), cause {node, segment},
        signed impact, evidence and a short explanation."""
        answer = {
            "verdict": verdict,
            "cause": cause,
            "impact_eur": impact_eur,
            "evidence": evidence or [],
            "explanation": explanation,
        }
        return run_tool(ctx, ToolName.SUBMIT, submit_fn, answer)

    return server
