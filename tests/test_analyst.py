from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from varia_common.graphs import (
    Column,
    ColumnRole,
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
from varia_common.taxonomy import Verdict

from varia_harness.analyst import parse_table, run_analyst
from varia_harness.config import HarnessConfig

REGIONS = ("North", "South")
CATEGORIES = ("toys", "books")


def _warehouse(tmp_path: Path, *, price_cut: float = 0.0, duplicate: bool = False) -> Path:
    """2 x 2 segments, 20 orders each at 10.0; optional price cut or duplicated rows on
    North/toys."""
    raw, fact, budget = [], [], []
    for r_i, region in enumerate(REGIONS):
        for c_i, category in enumerate(CATEGORIES):
            target = (region, category) == ("North", "toys")
            price = 10.0 * (1 - price_cut) if target else 10.0
            for k in range(20):
                order = f"{region}-{category}-{k}"
                raw.append((order, region, category, 1.0, price, "EUR"))
                fact.append((order, f"REG{r_i}", f"CAT{c_i}", 1.0, price))
                if duplicate and target and k < 8:
                    fact.append((order, f"REG{r_i}", f"CAT{c_i}", 1.0, price))
            budget.append((f"REG{r_i}", f"CAT{c_i}", 20.0, 200.0))
    with duckdb.connect(str(tmp_path / "warehouse.duckdb")) as con:
        con.execute(
            "CREATE TABLE raw_sales (order_id VARCHAR, region_name VARCHAR, category_name VARCHAR,"
            " quantity DOUBLE, amount DOUBLE, unit VARCHAR)"
        )
        con.executemany("INSERT INTO raw_sales VALUES (?, ?, ?, ?, ?, ?)", raw)
        con.execute(
            "CREATE TABLE fct_sales (order_id VARCHAR, region_id VARCHAR, category_id VARCHAR,"
            " quantity DOUBLE, net_amount DOUBLE)"
        )
        con.executemany("INSERT INTO fct_sales VALUES (?, ?, ?, ?, ?)", fact)
        con.execute(
            "CREATE TABLE fct_budget (region_id VARCHAR, category_id VARCHAR,"
            " budget_quantity DOUBLE, budget_amount DOUBLE)"
        )
        con.executemany("INSERT INTO fct_budget VALUES (?, ?, ?, ?)", budget)
        for dim, members in (("region", REGIONS), ("category", CATEGORIES)):
            con.execute(f"CREATE TABLE dim_{dim} ({dim}_id VARCHAR, {dim}_name VARCHAR)")
            prefix = "REG" if dim == "region" else "CAT"
            con.executemany(
                f"INSERT INTO dim_{dim} VALUES (?, ?)",
                [(f"{prefix}{i}", m) for i, m in enumerate(members)],
            )
    segments = [f"{r}/{c}" for r in REGIONS for c in CATEGORIES]
    nodes = [
        DriverNode(
            id="revenue",
            label="Revenue",
            op=DriverOp.SUM,
            children=tuple(f"revenue/{s}" for s in segments),
        )
    ]
    for s in segments:
        nodes.append(
            DriverNode(
                id=f"revenue/{s}",
                label=s,
                op=DriverOp.PRODUCT,
                children=(f"volume/{s}", f"price/{s}"),
            )
        )
        nodes += [
            DriverNode(id=f"{leaf}/{s}", label=s, op=DriverOp.LEAF) for leaf in ("volume", "price")
        ]
    dim_tables = tuple(
        Table(
            name=f"dim_{dim}",
            kind=TableKind.DIMENSION,
            columns=(
                Column(name=f"{dim}_id", dtype="VARCHAR", role=ColumnRole.KEY),
                Column(name=f"{dim}_name", dtype="VARCHAR", role=ColumnRole.DIMENSION),
            ),
        )
        for dim in ("region", "category")
    )
    fact_columns = tuple(
        Column(name=n, dtype="VARCHAR")
        for n in ("order_id", "region_id", "category_id", "quantity", "net_amount")
    )
    budget_columns = tuple(
        Column(name=n, dtype="VARCHAR")
        for n in ("region_id", "category_id", "budget_quantity", "budget_amount")
    )
    raw_columns = tuple(
        Column(name=n, dtype="VARCHAR")
        for n in ("order_id", "region_name", "category_name", "quantity", "amount", "unit")
    )
    graphs = TaskGraphs(
        drivers=DriverGraph(kpi="revenue", root="revenue", nodes=tuple(nodes)),
        schema_=SchemaGraph(
            tables=(
                Table(name="fct_sales", kind=TableKind.FACT, columns=fact_columns),
                Table(name="fct_budget", kind=TableKind.FACT, columns=budget_columns),
                Table(name="raw_sales", kind=TableKind.STAGING, columns=raw_columns),
                *dim_tables,
            )
        ),
        lineage=LineageGraph(
            nodes=(
                LineageNode(id="raw_sales", description="Source extract."),
                LineageNode(id="fct_sales", upstream=("raw_sales",), description="Fact."),
                LineageNode(id="kpi_revenue_monthly", upstream=("fct_sales",)),
            )
        ),
    )
    (tmp_path / "graphs.json").write_text(graphs.model_dump_json(by_alias=True))
    return tmp_path


def test_parse_table_reads_sql_tool_output() -> None:
    assert parse_table("a | b\n1 | x\n2 | y") == [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}]
    assert parse_table("ERROR: boom") == []


def test_analyst_drills_down_to_a_price_cause(tmp_path: Path) -> None:
    episode = run_analyst(_warehouse(tmp_path, price_cut=0.3), "t", "q", HarnessConfig())
    answer = episode.answer
    assert answer is not None and answer.verdict is Verdict.BUSINESS
    assert answer.cause is not None and answer.cause.node == "price"
    assert answer.cause.segment == {"region": "North", "category": "toys"}
    assert answer.impact_eur == pytest.approx(-60.0)
    names = [c.name.value for t in episode.turns for c in t.tool_calls]
    assert names[:2] == ["driver_tree", "lineage"] and names[-1] == "submit"
    assert all(t.assistant_text for t in episode.turns), "every step explains itself"


def test_analyst_finds_duplicated_rows(tmp_path: Path) -> None:
    episode = run_analyst(_warehouse(tmp_path, duplicate=True), "t", "q", HarnessConfig())
    answer = episode.answer
    assert answer is not None and answer.verdict is Verdict.DATA
    assert answer.cause is not None and answer.cause.node == "fct_sales"
    assert answer.cause.segment == {"region": "North", "category": "toys"}
    assert answer.impact_eur == pytest.approx(80.0)


def test_analyst_says_none_without_variance(tmp_path: Path) -> None:
    episode = run_analyst(_warehouse(tmp_path), "t", "q", HarnessConfig())
    assert episode.answer is not None and episode.answer.verdict is Verdict.NONE
