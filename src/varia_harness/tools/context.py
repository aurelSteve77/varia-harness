"""Per-episode state shared by the tools: warehouse connection, graphs, evidence, call log."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
from varia_common.answer import AgentAnswer
from varia_common.episode import ToolCall
from varia_common.graphs import TaskGraphs
from varia_common.task import EvidenceRef

from varia_harness.config import HarnessConfig


@dataclass
class TaskContext:
    warehouse: Path
    graphs: TaskGraphs
    config: HarnessConfig = field(default_factory=HarnessConfig)
    consulted: set[EvidenceRef] = field(default_factory=set)
    calls: list[ToolCall] = field(default_factory=list)
    n_calls: int = 0
    answer: AgentAnswer | None = None
    format_error: str | None = None

    def __post_init__(self) -> None:
        self.con = duckdb.connect(str(self.warehouse), read_only=True)
        # The agent may issue parallel tool calls; one DuckDB connection serves one at a time.
        self.lock = threading.Lock()

    @classmethod
    def from_task_dir(cls, task_dir: Path, config: HarnessConfig | None = None) -> TaskContext:
        graphs = TaskGraphs.model_validate_json((task_dir / "graphs.json").read_text("utf-8"))
        return cls(task_dir / "warehouse.duckdb", graphs, config or HarnessConfig())

    def close(self) -> None:
        self.con.close()
