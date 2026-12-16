"""In-process LangChain tools bound to one TaskContext (default for training and evaluation).

Same implementations as the MCP server, without a subprocess per episode, so the episode can
read back tool outputs and consulted evidence directly.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, ValidationError
from varia_common.answer import CauseClaim
from varia_common.episode import ToolName
from varia_common.taxonomy import Verdict

from varia_harness.tools import core
from varia_harness.tools.context import TaskContext
from varia_harness.tools.runner import record_invalid_call, run_tool


class TracedTool(StructuredTool):
    """StructuredTool that reports arguments failing its schema (LangChain rejects them before
    the tool function runs, so ``run_tool`` would never see them)."""

    on_invalid: Callable[[dict[str, Any], ValidationError], str] | None = None

    def _parse_input(
        self, tool_input: str | dict[str, Any], tool_call_id: str | None
    ) -> str | dict[str, Any]:
        try:
            return super()._parse_input(tool_input, tool_call_id)
        except ValidationError as exc:
            if self.on_invalid is not None and isinstance(tool_input, dict):
                self.on_invalid(tool_input, exc)
            raise


class NoArgs(BaseModel):
    """Tool without arguments."""


class TableArgs(BaseModel):
    table: str = Field(description="Table name, as listed by list_tables.")


class SqlArgs(BaseModel):
    query: str = Field(description="One read-only DuckDB SELECT or WITH query.")


class NodeArgs(BaseModel):
    node: str = Field(description="Node id.")


class SubmitArgs(BaseModel):
    verdict: Verdict = Field(
        description="'business' (real variance), 'data' (pipeline problem) or 'none' (noise)."
    )
    cause: CauseClaim | None = Field(
        None,
        description=(
            "Driver node (e.g. 'price', 'volume') for business causes, or lineage node "
            "(e.g. 'raw_sales', 'fct_sales') for data causes, plus the affected segment as a "
            "dict of dimension -> value. Null when verdict is 'none'."
        ),
    )
    impact_eur: float | None = Field(
        None, description="Signed impact of the cause on revenue, in the task currency."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Objects that support the answer: 'table.column', 'dag:<node>', "
        "'lineage:<node>'.",
    )
    explanation: str = Field("", description="One or two sentences, under 300 characters.")


def build_tools(ctx: TaskContext) -> list[BaseTool]:
    def make(name: ToolName, description: str, args: type[BaseModel] | None, fn: Any) -> BaseTool:
        def call(**kwargs: Any) -> str:
            return run_tool(ctx, name, fn, kwargs)

        def invalid(arguments: dict[str, Any], error: ValidationError) -> str:
            return record_invalid_call(ctx, name, arguments, error)

        tool: BaseTool = TracedTool.from_function(
            func=call,
            name=name.value,
            description=description,
            args_schema=args or NoArgs,
            # submit ends the episode: the agent loop stops right after it.
            return_direct=name is ToolName.SUBMIT,
            # The agent sees the validation error and can retry.
            handle_validation_error=lambda error: (
                f"INVALID arguments: {error.errors()[0]['msg']} at "
                f"{'.'.join(map(str, error.errors()[0]['loc']))}"
                if isinstance(error, ValidationError)
                else f"INVALID arguments: {error}"
            ),
            on_invalid=invalid,
        )
        return tool

    def submit(ctx_: TaskContext, **answer: Any) -> str:
        return core.submit(ctx_, answer)

    tools = [
        make(
            ToolName.LIST_TABLES,
            "List the warehouse tables with row counts.",
            None,
            core.list_tables,
        ),
        make(
            ToolName.DESCRIBE_TABLE,
            "Show columns, types and example rows of a table.",
            TableArgs,
            core.describe_table,
        ),
        make(
            ToolName.SQL,
            "Run one read-only DuckDB SELECT query (max 50 rows returned).",
            SqlArgs,
            core.sql,
        ),
        make(
            ToolName.DRIVER_TREE,
            "Show the children of a node of the KPI driver graph. Start with 'revenue'.",
            NodeArgs,
            core.driver_tree,
        ),
        make(
            ToolName.LINEAGE,
            "Show the upstream tables of a table or KPI and how it is built.",
            NodeArgs,
            core.lineage,
        ),
        make(
            ToolName.SUBMIT,
            "Submit the final answer. Call it exactly once, at the end.",
            SubmitArgs,
            submit,
        ),
    ]
    return tools
