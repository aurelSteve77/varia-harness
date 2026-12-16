"""A scripted drill-down analyst: a deterministic strategy run through the real tools.

It sees only what any agent sees (tool outputs), never the gold or the generator, and follows
the method of an FP&A analyst:

1. check the pipeline: source extract vs fact table (row counts, duplicated orders, units);
2. if the pipeline is broken, locate the segment and measure the artefact;
3. otherwise roll the variance up per dimension (per region, per category): moves between
   segments that offset each other vanish there, a real cause does not;
4. drill into the cell where the leading roll-ups cross, split its variance into price and
   volume effects, and keep it only if it clears the noise floor and its totals follow it.

Every step goes through ``run_tool``, so the trace holds genuine outputs, consulted evidence and
budget use, and is scored like any agent's. It serves as a reference trajectory in the viewer
and, unlike the scripted expert that replays the gold evidence path, as an SFT demonstration of
a real investigation.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from varia_common.episode import Episode, ToolName, TrajectorySource, Turn
from varia_common.graphs import ColumnRole, TableKind
from varia_common.scoring import compute_reward
from varia_common.task import GoldAnswer

from varia_harness import HARNESS_NAME
from varia_harness.config import HarnessConfig
from varia_harness.tools import core
from varia_harness.tools.context import TaskContext
from varia_harness.tools.runner import run_tool

ANALYST_MODEL = "scripted-analyst"
NOISE_SHARE = 0.01
"""A cell whose price and volume effects both stay below this share of the total budget is
noise (the generator's own identifiability floor). Roll-ups only locate the cell: a whole
region can drift by more than 1% of the budget through budget noise alone."""
ROLLUP_SHARE = 0.5
"""A real cause shows in its totals: each leading roll-up must carry at least this share of the
cell's variance, with the same sign. Offsetting distractors light up a cell, not its totals."""


@dataclass(frozen=True)
class Dimension:
    name: str
    table: str
    key: str


class _Session:
    """Runs tool calls and records one turn per call, with the analyst's reasoning."""

    def __init__(self, ctx: TaskContext) -> None:
        self.ctx = ctx
        self.turns: list[Turn] = []

    def call(self, name: ToolName, fn: Callable[..., str], why: str, **arguments: Any) -> str:
        output = run_tool(self.ctx, name, fn, arguments)
        self.turns.append(
            Turn(index=len(self.turns), assistant_text=why, tool_calls=[self.ctx.calls[-1]])
        )
        return output

    def sql(self, why: str, query: str) -> list[dict[str, str]]:
        return parse_table(self.call(ToolName.SQL, core.sql, why, query=" ".join(query.split())))


def parse_table(output: str) -> list[dict[str, str]]:
    """Rows of a ``sql`` tool output (``a | b`` header, then one line per row)."""
    lines = [line for line in output.splitlines() if line and not line.startswith("...")]
    if not lines or lines[0].startswith(("ERROR", "BLOCKED", "INVALID")):
        return []
    header = [h.strip() for h in lines[0].split(" | ")]
    return [
        dict(zip(header, (v.strip() for v in line.split(" | ")), strict=False))
        for line in lines[1:]
    ]


def _num(value: str | None) -> float:
    try:
        return float(value) if value not in (None, "", "None") else 0.0
    except ValueError:
        return 0.0


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def dimensions(ctx: TaskContext) -> list[Dimension]:
    """Dimension tables of the schema graph, in their order (the driver node id order)."""
    dims = []
    for table in ctx.graphs.schema_.tables:
        if table.kind is not TableKind.DIMENSION:
            continue
        key = next(c.name for c in table.columns if c.role is ColumnRole.KEY)
        dims.append(Dimension(key.removesuffix("_id"), table.name, key))
    return dims


def run_analyst(
    task_dir: Path,
    task_id: str,
    question: str,
    config: HarnessConfig | None = None,
    *,
    gold: GoldAnswer | None = None,
) -> Episode:
    """Investigate one task with the drill-down strategy and return the (scored) episode."""
    config = config or HarnessConfig()
    ctx = TaskContext.from_task_dir(task_dir, config)
    session = _Session(ctx)
    started = datetime.now(UTC)
    try:
        answer, why = investigate(session, dimensions(ctx))
        session.call(ToolName.SUBMIT, lambda c, **a: core.submit(c, a), why, **answer)
    finally:
        ctx.close()
    episode = Episode(
        episode_id=uuid.uuid4().hex,
        task_id=task_id,
        model=ANALYST_MODEL,
        harness=HARNESS_NAME,
        source=TrajectorySource.SCRIPTED_EXPERT,
        started_at=started,
        turns=session.turns,
        answer=ctx.answer,
        format_error=ctx.format_error,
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


def investigate(s: _Session, dims: list[Dimension]) -> tuple[dict[str, Any], str]:
    """The strategy. Returns the submit arguments and the reasoning that goes with them."""
    names = [d.name for d in dims]
    joins = " ".join(f"JOIN {d.table} USING ({d.key})" for d in dims)
    s.call(
        ToolName.DRIVER_TREE,
        core.driver_tree,
        f"Revenue splits into segments ({' x '.join(names)}), each volume x price. Before "
        "trusting the numbers, I check how the KPI is built.",
        node="revenue",
    )
    s.call(
        ToolName.LINEAGE,
        core.lineage,
        "The dashboard reads fct_sales; where does fct_sales come from?",
        node="fct_sales",
    )
    pipeline = s.sql(
        "fct_sales is built from the raw_sales extract: compare rows, distinct orders and units.",
        """SELECT (SELECT COUNT(*) FROM raw_sales) AS raw_rows,
                  (SELECT COUNT(*) FROM fct_sales) AS fact_rows,
                  (SELECT COUNT(DISTINCT order_id) FROM fct_sales) AS fact_orders,
                  (SELECT COUNT(DISTINCT unit) FROM raw_sales) AS units""",
    )
    check = pipeline[0] if pipeline else {}
    fact_rows, raw_rows = _num(check.get("fact_rows")), _num(check.get("raw_rows"))
    if fact_rows > raw_rows or fact_rows > _num(check.get("fact_orders")):
        return _duplicated_rows(s, dims, joins)
    if _num(check.get("units")) > 1:
        return _unit_change(s, dims, joins)
    return _drill_down(s, dims, joins)


def _duplicated_rows(s: _Session, dims: list[Dimension], joins: str) -> tuple[dict[str, Any], str]:
    names = ", ".join(f"{d.name}_name" for d in dims)
    rows = s.sql(
        "fct_sales has more rows than the extract: some orders appear twice. Which segment?",
        f"""SELECT {names}, COUNT(*) - COUNT(DISTINCT order_id) AS extra_rows
            FROM fct_sales {joins} GROUP BY ALL ORDER BY extra_rows DESC LIMIT 3""",
    )
    top = rows[0]
    segment = {d.name: top[f"{d.name}_name"] for d in dims}
    where = " AND ".join(f"{d.name}_name = {_quote(segment[d.name])}" for d in dims)
    measured = s.sql(
        "Measure the artefact: fact revenue of that segment minus what the extract holds.",
        f"""SELECT (SELECT SUM(net_amount) FROM fct_sales {joins} WHERE {where}) AS fact_amount,
                   (SELECT SUM(amount) FROM raw_sales WHERE {where}) AS raw_amount""",
    )
    m = measured[0] if measured else {}
    impact = _num(m.get("fact_amount")) - _num(m.get("raw_amount"))
    return (
        {
            "verdict": "data",
            "cause": {"node": "fct_sales", "segment": segment},
            "impact_eur": round(impact, 2),
            "evidence": ["fct_sales.order_id", "lineage:fct_sales", "raw_sales"],
            "explanation": f"The join building fct_sales duplicates {top['extra_rows']} order "
            f"lines in {'/'.join(segment.values())}; revenue is overstated, not a real change.",
        },
        "The variance is a pipeline artefact: the duplicated lines inflate fct_sales.",
    )


def _unit_change(s: _Session, dims: list[Dimension], joins: str) -> tuple[dict[str, Any], str]:
    names = ", ".join(f"{d.name}_name" for d in dims)
    rows = s.sql(
        "The extract mixes units. Which segment is not in the usual one?",
        f"""SELECT {names}, unit, COUNT(*) AS n, SUM(amount) AS amount FROM raw_sales
            WHERE unit <> (SELECT unit FROM raw_sales GROUP BY unit ORDER BY COUNT(*) DESC LIMIT 1)
            GROUP BY ALL ORDER BY n DESC LIMIT 3""",
    )
    top = rows[0]
    segment = {d.name: top[f"{d.name}_name"] for d in dims}
    s.call(
        ToolName.LINEAGE,
        core.lineage,
        f"{top['unit']} amounts: does fct_sales convert them?",
        node="raw_sales",
    )
    in_thousands = _num(top.get("amount"))
    impact = in_thousands - 1000 * in_thousands
    return (
        {
            "verdict": "data",
            "cause": {"node": "raw_sales", "segment": segment},
            "impact_eur": round(impact, 2),
            "evidence": ["raw_sales.unit", "lineage:raw_sales", "fct_sales.net_amount"],
            "explanation": f"raw_sales sends {'/'.join(segment.values())} in {top['unit']} and "
            "fct_sales takes the amounts as is: revenue is understated by a factor 1000.",
        },
        "The source switched units for one segment and the pipeline did not convert.",
    )


def _drill_down(s: _Session, dims: list[Dimension], joins: str) -> tuple[dict[str, Any], str]:
    budget_total = 0.0
    leaders: dict[str, str] = {}
    rollups: dict[str, float] = {}
    for d in dims:
        rows = s.sql(
            f"The pipeline is clean. Roll the variance up per {d.name}: offsetting moves between "
            "segments cancel out here, a real cause does not.",
            f"""WITH a AS (SELECT {d.name}_name, SUM(net_amount) AS actual
                           FROM fct_sales JOIN {d.table} USING ({d.key}) GROUP BY ALL),
                     b AS (SELECT {d.name}_name, SUM(budget_amount) AS budget
                           FROM fct_budget JOIN {d.table} USING ({d.key}) GROUP BY ALL)
                SELECT {d.name}_name, actual, budget, actual - budget AS variance
                FROM a JOIN b USING ({d.name}_name) ORDER BY ABS(actual - budget) DESC""",
        )
        if rows:
            budget_total = sum(_num(r.get("budget")) for r in rows)
            leaders[d.name] = rows[0][f"{d.name}_name"]
            rollups[d.name] = _num(rows[0].get("variance"))
    if len(leaders) < len(dims):
        return _no_anomaly("The roll-ups returned nothing to drill into.")
    segment = {d.name: leaders[d.name] for d in dims}
    label = "/".join(segment.values())
    where = " AND ".join(f"{d.name}_name = {_quote(segment[d.name])}" for d in dims)
    leaf = s.sql(
        f"The leading totals cross at {label}. Split that cell into price and volume effects.",
        f"""WITH a AS (SELECT SUM(quantity) AS q, SUM(net_amount) AS amt
                       FROM fct_sales {joins} WHERE {where}),
                 b AS (SELECT SUM(budget_quantity) AS bq, SUM(budget_amount) AS bamt
                       FROM fct_budget {joins} WHERE {where})
            SELECT q, amt, bq, bamt, (amt / q - bamt / bq) * q AS price_effect,
                   (q - bq) * bamt / bq AS volume_effect, amt - bamt AS variance FROM a, b""",
    )
    cell = leaf[0] if leaf else {}
    price, volume = _num(cell.get("price_effect")), _num(cell.get("volume_effect"))
    variance = _num(cell.get("variance"))
    floor = NOISE_SHARE * budget_total
    if max(abs(price), abs(volume)) < floor:
        return _no_anomaly(
            f"The cell where the leading totals cross, {label}, moves by less than 1% of the "
            f"budget ({price:,.0f} price, {volume:,.0f} volume vs {floor:,.0f}): budget noise."
        )
    hidden = [
        dim
        for dim, total in rollups.items()
        if total * variance <= 0 or abs(total) < ROLLUP_SHARE * abs(variance)
    ]
    if hidden:
        return _no_anomaly(
            f"{label} moves by {variance:,.0f}, but its {' and '.join(hidden)} total"
            f"{'s do' if len(hidden) > 1 else ' does'} not follow: moves that offset each other "
            "inside the roll-ups, not a cause."
        )
    node = "price" if abs(price) >= abs(volume) else "volume"
    driver = f"{node}/{label}"
    s.call(
        ToolName.DRIVER_TREE,
        core.driver_tree,
        f"{label} carries the move and its totals follow; the {node} effect dominates "
        f"({price:,.0f} price vs {volume:,.0f} volume). Confirm the driver node.",
        node=driver,
    )
    columns = (
        ["fct_sales.net_amount", "fct_sales.quantity", "fct_budget.budget_amount"]
        if node == "price"
        else ["fct_sales.quantity", "fct_budget.budget_quantity"]
    )
    return (
        {
            "verdict": "business",
            "cause": {"node": node, "segment": segment},
            "impact_eur": round(variance, 2),
            "evidence": [*columns, f"dag:{driver}"],
            "explanation": f"A {node} change in {label} drives the variance ({variance:,.0f}); "
            "it leads every roll-up and shows in the cell.",
        },
        f"{label}: the move is real (its totals follow) and {node} explains it.",
    )


def _no_anomaly(why: str) -> tuple[dict[str, Any], str]:
    return (
        {
            "verdict": "none",
            "cause": None,
            "evidence": ["fct_sales.net_amount", "fct_budget.budget_amount", "dag:revenue"],
            "explanation": "No segment's price or volume effect reaches 1% of budget: the "
            "variance is budget noise, not a cause to explain.",
        },
        why,
    )
