"""Tool implementations. Each returns a short string and records what it inspected."""

from __future__ import annotations

import json

from varia_common.answer import AgentAnswer
from varia_common.task import EvidenceKind, EvidenceRef

from varia_harness.safety import check_sql
from varia_harness.tools.context import TaskContext


def _truncate(text: str, ctx: TaskContext) -> str:
    limit = ctx.config.max_output_chars
    return text if len(text) <= limit else text[:limit] + "\n... (truncated)"


def list_tables(ctx: TaskContext) -> str:
    """List the warehouse tables with their row counts."""
    rows = ctx.con.execute(
        "SELECT table_name, estimated_size FROM duckdb_tables() ORDER BY table_name"
    ).fetchall()
    return "\n".join(f"{name} ({size} rows)" for name, size in rows)


def describe_table(ctx: TaskContext, table: str) -> str:
    """Columns, types and three example values of ``table``."""
    columns = ctx.con.execute(
        "SELECT column_name, data_type FROM duckdb_columns() WHERE table_name = ?", [table]
    ).fetchall()
    if not columns:
        return f"Unknown table {table!r}."
    ctx.consulted.add(EvidenceRef(kind=EvidenceKind.TABLE, ref=table))
    sample = ctx.con.execute(f'SELECT * FROM "{table}" LIMIT 3').fetchall()
    lines = [f"{name}: {dtype}" for name, dtype in columns]
    return _truncate("\n".join(lines) + f"\nexamples: {sample}", ctx)


def sql(ctx: TaskContext, query: str) -> str:
    """Run a read-only query; at most ``max_rows`` rows are returned."""
    check_sql(query)
    lowered = query.lower()
    for table in ctx.graphs.schema_.tables:
        if table.name.lower() not in lowered:
            continue
        ctx.consulted.add(EvidenceRef(kind=EvidenceKind.TABLE, ref=table.name))
        for column in table.columns:
            if column.name.lower() in lowered:
                ctx.consulted.add(
                    EvidenceRef(kind=EvidenceKind.COLUMN, ref=f"{table.name}.{column.name}")
                )
    cursor = ctx.con.execute(query)
    header = [d[0] for d in cursor.description or []]
    rows = cursor.fetchmany(ctx.config.max_rows)
    body = "\n".join(" | ".join(map(str, r)) for r in rows)
    return _truncate(" | ".join(header) + "\n" + body, ctx)


def driver_tree(ctx: TaskContext, node: str) -> str:
    """Children of a driver graph node and how they combine."""
    graph = ctx.graphs.drivers
    try:
        current = graph.node(node)
    except KeyError:
        return f"Unknown node {node!r}. Root is {graph.root!r}."
    ctx.consulted.add(EvidenceRef(kind=EvidenceKind.DRIVER, ref=node))
    return json.dumps(
        {"node": current.id, "op": current.op, "children": list(current.children)},
        ensure_ascii=False,
    )


def lineage(ctx: TaskContext, node: str) -> str:
    """Upstream objects of a table or KPI, with their descriptions."""
    index = {n.id: n for n in ctx.graphs.lineage.nodes}
    if node not in index:
        return f"Unknown lineage node {node!r}. Known: {sorted(index)}"
    ctx.consulted.add(EvidenceRef(kind=EvidenceKind.LINEAGE, ref=node))
    upstream = ctx.graphs.lineage.upstream_of(node)
    return "\n".join(f"{u}: {index[u].description or ''}" for u in upstream) or "(source table)"


def submit(ctx: TaskContext, answer: dict[str, object]) -> str:
    """Validate and store the final answer. Ends the episode."""
    ctx.answer = AgentAnswer.model_validate(answer)
    return "Answer recorded. The episode is over."


# TODO: search_schema (calls varia-linker), python (sandboxed pandas on the last result),
# decompose (price/volume/mix split, disabled in hard mode).
