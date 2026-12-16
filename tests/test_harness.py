from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from varia_common.graphs import (
    Column,
    DriverGraph,
    DriverNode,
    DriverOp,
    LineageGraph,
    LineageNode,
    SchemaGraph,
    Table,
    TableKind,
    TaskGraphs,
)
from varia_common.task import EvidenceKind, EvidenceRef
from varia_common.taxonomy import Verdict

from varia_harness.safety import BlockedToolCallError, check_sql
from varia_harness.tools import core
from varia_harness.tools.context import TaskContext


@pytest.mark.parametrize(
    "query",
    [
        "DROP TABLE fct_sales",
        "SELECT 1; SELECT 2",
        "SELECT * FROM read_csv('/etc/passwd')",
        "ATTACH 'x.db'",
        "INSTALL httpfs",
    ],
)
def test_dangerous_sql_is_blocked(query: str) -> None:
    with pytest.raises(BlockedToolCallError):
        check_sql(query)


def test_select_is_allowed() -> None:
    check_sql("WITH t AS (SELECT 1 AS x) SELECT x FROM t;")


@pytest.fixture
def ctx(tmp_path: Path) -> TaskContext:
    db = tmp_path / "warehouse.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE fct_sales AS SELECT 'South' AS region, 100.0 AS net_amount")
    graphs = TaskGraphs(
        drivers=DriverGraph(
            kpi="revenue",
            root="revenue",
            nodes=(
                DriverNode(id="revenue", label="Revenue", op=DriverOp.SUM, children=("price",)),
                DriverNode(id="price", label="Price", op=DriverOp.LEAF),
            ),
        ),
        schema_=SchemaGraph(
            tables=(
                Table(
                    name="fct_sales",
                    kind=TableKind.FACT,
                    columns=(
                        Column(name="region", dtype="VARCHAR"),
                        Column(name="net_amount", dtype="DOUBLE"),
                    ),
                ),
            )
        ),
        lineage=LineageGraph(nodes=(LineageNode(id="raw_sales"),)),
    )
    return TaskContext(db, graphs)


def test_tools_record_consulted_evidence(ctx: TaskContext) -> None:
    out = core.sql(ctx, "SELECT region, SUM(net_amount) FROM fct_sales GROUP BY region")
    assert "South" in out
    assert EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.net_amount") in ctx.consulted
    core.driver_tree(ctx, "revenue")
    assert EvidenceRef(kind=EvidenceKind.DRIVER, ref="revenue") in ctx.consulted


def test_submit_validates_answer(ctx: TaskContext) -> None:
    core.submit(ctx, {"verdict": "none"})
    assert ctx.answer is not None and ctx.answer.verdict is Verdict.NONE
    with pytest.raises(ValueError):
        core.submit(ctx, {"verdict": "business"})


def test_identical_repeated_call_is_flagged(ctx: TaskContext) -> None:
    from varia_common.episode import ToolName

    from varia_harness.tools import core
    from varia_harness.tools.runner import run_tool

    first = run_tool(ctx, ToolName.LIST_TABLES, core.list_tables, {})
    second = run_tool(ctx, ToolName.LIST_TABLES, core.list_tables, {})
    assert not first.startswith("NOTE")
    assert second.startswith("NOTE: this is the same call as step 1")
