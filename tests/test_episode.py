from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field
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
from varia_common.task import EvidenceKind, EvidenceRef, GoldAnswer, GoldCause
from varia_common.taxonomy import CauseType, Verdict

from varia_harness.config import HarnessConfig
from varia_harness.episode import run_episode
from varia_harness.local_server import parse_completion


class ScriptedModel(BaseChatModel):
    """Replays a fixed list of tool calls, one per turn."""

    script: list[list[dict[str, Any]]]
    counter: list[int] = Field(default_factory=lambda: [0])
    """Shared by the copies that bind_tools returns."""
    final: list[dict[str, Any]] | None = None
    """Returned when only the submit tool is bound (forced final answer)."""
    submit_only: bool = False

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedModel:
        names = [getattr(t, "name", None) for t in tools]
        return self.model_copy(update={"submit_only": names == ["submit"]})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.submit_only and self.final is not None:
            calls = self.final
        else:
            calls = self.script[min(self.counter[0], len(self.script) - 1)]
            self.counter[0] += 1
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": c["name"], "args": c["args"], "id": f"c{self.counter[0]}-{i}"}
                for i, c in enumerate(calls)
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def _task_dir(tmp_path: Path) -> Path:
    with duckdb.connect(str(tmp_path / "warehouse.duckdb")) as con:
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
    (tmp_path / "graphs.json").write_text(graphs.model_dump_json(by_alias=True))
    return tmp_path


def test_scripted_episode_is_traced_and_scored(tmp_path: Path) -> None:
    gold = GoldAnswer(
        task_id="t",
        verdict=Verdict.NONE,
        causes=(GoldCause(cause_type=CauseType.NO_ANOMALY, driver_node=None, impact=0.0),),
        evidence_path=(
            EvidenceRef(kind=EvidenceKind.COLUMN, ref="fct_sales.net_amount"),
            EvidenceRef(kind=EvidenceKind.DRIVER, ref="revenue"),
        ),
    )
    model = ScriptedModel(
        counter=[0],
        script=[
            [{"name": "driver_tree", "args": {"node": "revenue"}}],
            [{"name": "sql", "args": {"query": "SELECT SUM(net_amount) FROM fct_sales"}}],
            [{"name": "submit", "args": {"verdict": "none", "explanation": "Within noise."}}],
        ],
    )
    episode = asyncio.run(
        run_episode(
            _task_dir(tmp_path),
            "t",
            "Revenue is 0.3% below budget.",
            HarnessConfig(),
            gold=gold,
            model=model,
        )
    )
    calls = [c for turn in episode.turns for c in turn.tool_calls]
    assert [c.name.value for c in calls] == ["driver_tree", "sql", "submit"]
    assert "100.0" in calls[1].output
    assert episode.answer is not None and episode.answer.verdict is Verdict.NONE
    assert episode.reward is not None
    assert episode.reward.cause == 1.0 and episode.reward.evidence == 1.0


def test_parse_qwen_xml_tool_call() -> None:
    text = (
        "Let me look.\n<tool_call>\n<function=sql>\n<parameter=query>\nSELECT 1\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    content, calls = parse_completion(text)
    assert content == "Let me look."
    assert calls[0]["function"]["name"] == "sql"
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "SELECT 1"}


def test_parse_nested_json_parameter() -> None:
    text = (
        "<tool_call>\n<function=submit>\n<parameter=verdict>\nbusiness\n</parameter>\n"
        '<parameter=cause>\n{"node": "price", "segment": {"region": "South"}}\n</parameter>\n'
        "</function>\n</tool_call>"
    )
    _, calls = parse_completion(text)
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["cause"]["segment"] == {"region": "South"}


def test_tools_convert_to_openai_schemas(tmp_path: Path) -> None:
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from varia_harness.tools.context import TaskContext
    from varia_harness.tools.langchain_tools import build_tools

    ctx = TaskContext.from_task_dir(_task_dir(tmp_path))
    schemas = [convert_to_openai_tool(t) for t in build_tools(ctx)]
    names = [s["function"]["name"] for s in schemas]
    assert names == ["list_tables", "describe_table", "sql", "driver_tree", "lineage", "submit"]
    submit = schemas[-1]["function"]["parameters"]
    assert "verdict" in submit["properties"]
    ctx.close()


def test_parallel_tool_calls_share_the_connection(tmp_path: Path) -> None:
    query = {"name": "sql", "args": {"query": "SELECT SUM(net_amount) FROM fct_sales"}}
    model = ScriptedModel(
        script=[
            [query, query, {"name": "list_tables", "args": {}}],
            [{"name": "submit", "args": {"verdict": "none"}}],
        ]
    )
    episode = asyncio.run(run_episode(_task_dir(tmp_path), "t", "q", HarnessConfig(), model=model))
    calls = [c for turn in episode.turns for c in turn.tool_calls]
    assert all(c.error is None for c in calls), [c.error for c in calls]


def test_budget_exhaustion_forces_a_final_answer(tmp_path: Path) -> None:
    model = ScriptedModel(
        counter=[0],
        script=[[{"name": "list_tables", "args": {}}]],
        final=[{"name": "submit", "args": {"verdict": "none"}}],
    )
    episode = asyncio.run(
        run_episode(_task_dir(tmp_path), "t", "q", HarnessConfig(tool_budget=3), model=model)
    )
    assert episode.answer is not None and episode.answer.verdict is Verdict.NONE


def test_parse_tool_call_with_missing_closing_tags() -> None:
    text = "Check.\n<tool_call>\n<function=sql>\n<parameter=query>\nSELECT 1 FROM t"
    content, calls = parse_completion(text)
    assert content == "Check."
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "SELECT 1 FROM t"}


def test_parse_json_tool_call() -> None:
    text = '<tool_call>\n{"name": "lineage", "arguments": {"node": "fct_sales"}}\n</tool_call>'
    _, calls = parse_completion(text)
    assert calls[0]["function"]["name"] == "lineage"


def test_invalid_arguments_are_logged_and_paired_with_their_turn(tmp_path: Path) -> None:
    """A submit rejected by the schema is traced, counts as a call and the agent can retry."""
    model = ScriptedModel(
        counter=[0],
        script=[
            [{"name": "submit", "args": {"verdict": "business", "cause": {"segment": {}}}}],
            [{"name": "list_tables", "args": {}}],
            [{"name": "submit", "args": {"verdict": "none"}}],
        ],
    )
    episode = asyncio.run(run_episode(_task_dir(tmp_path), "t", "q", HarnessConfig(), model=model))
    per_turn = [[c.name.value for c in t.tool_calls] for t in episode.turns]
    assert per_turn == [["submit"], ["list_tables"], ["submit"]]
    first = episode.turns[0].tool_calls[0]
    assert first.error is not None and first.output.startswith("INVALID arguments")
    assert episode.answer is not None and episode.answer.verdict is Verdict.NONE


def test_agent_is_reminded_to_submit_after_a_prose_reply(tmp_path: Path) -> None:
    model = ScriptedModel(
        counter=[0], script=[[], [{"name": "submit", "args": {"verdict": "none"}}]]
    )
    episode = asyncio.run(run_episode(_task_dir(tmp_path), "t", "q", HarnessConfig(), model=model))
    assert [len(t.tool_calls) for t in episode.turns] == [0, 1]
    assert episode.answer is not None


class ProseModel(ScriptedModel):
    """Never calls a tool, even when only submit is bound, like a server ignoring tool_choice;
    answers through structured output."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        from langchain_core.runnables import RunnableLambda

        return RunnableLambda(lambda _: schema(verdict="none", explanation="Within noise."))


def test_forced_answer_falls_back_to_structured_output(tmp_path: Path) -> None:
    model = ProseModel(counter=[0], script=[[]], final=[])
    config = HarnessConfig(max_nudges=1)
    episode = asyncio.run(run_episode(_task_dir(tmp_path), "t", "q", config, model=model))
    assert episode.answer is not None and episode.answer.verdict is Verdict.NONE
    assert episode.turns[-1].tool_calls[0].name.value == "submit"


def test_reasoning_is_kept_as_think_block() -> None:
    from varia_harness.agent import ReasoningChatOpenAI
    from varia_harness.episode import assistant_text

    chat = ReasoningChatOpenAI(model="m", base_url="http://localhost:1/v1", api_key="x")
    response = {
        "id": "r",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Done.", "reasoning": "Check totals."},
            }
        ],
    }
    message = chat._create_chat_result(response).generations[0].message
    assert message.additional_kwargs["reasoning_content"] == "Check totals."
    assert assistant_text(message) == "<think>\nCheck totals.\n</think>\n\nDone."
    assert assistant_text(AIMessage(content="Plain.")) == "Plain."
