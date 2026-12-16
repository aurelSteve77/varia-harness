"""``varia-harness`` command line."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from varia_common.io import read_jsonl
from varia_common.task import TaskRecord

from varia_harness.config import HarnessConfig

app = typer.Typer(
    help="Run the Varia agent, its MCP tool server, the token proxy and a local model."
)


@app.command("serve-tools")
def serve_tools(task_dir: Path = typer.Option(..., exists=True, file_okay=False)) -> None:
    """Serve the tools of one task over MCP (stdio)."""
    from varia_harness.mcp_server import build_server

    build_server(task_dir).run()


@app.command()
def run(
    bench: Path = typer.Option(..., exists=True, help="varia-bench JSONL split."),
    task_id: str = typer.Option(..., help="Task to run."),
    model: str = typer.Option("Qwen/Qwen3.5-2B"),
    base_url: str = typer.Option("http://localhost:8001/v1"),
    tool_budget: int = typer.Option(30),
    reasoning_effort: str | None = typer.Option(
        None, help="Sent to the server, e.g. 'none' to turn Qwen3 thinking off on Ollama."
    ),
) -> None:
    """Run one episode and print the scored trace as JSON."""
    from varia_harness.episode import run_episode

    record = next(r for r in read_jsonl(bench, TaskRecord) if r.spec.task_id == task_id)
    config = HarnessConfig(
        model=model,
        base_url=base_url,
        tool_budget=tool_budget,
        reasoning_effort=reasoning_effort,
    )
    task_dir = bench.parent / Path(record.warehouse_path).parent
    episode = asyncio.run(
        run_episode(task_dir, task_id, record.spec.question, config, gold=record.gold)
    )
    typer.echo(episode.model_dump_json(indent=2))


@app.command()
def proxy(host: str = "127.0.0.1", port: int = 8001) -> None:
    """Start the token proxy in front of vLLM (set VARIA_UPSTREAM)."""
    import uvicorn

    uvicorn.run("varia_harness.proxy.app:app", host=host, port=port)


@app.command("serve-local")
def serve_local(
    model: str = typer.Option("Qwen/Qwen3.5-2B"),
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Serve a model with transformers behind an OpenAI-compatible API (CPU or small GPU).

    For development without vLLM, e.g. on a laptop GPU. Needs the ``local`` extra.
    """
    import uvicorn

    from varia_harness.local_server import create_app

    uvicorn.run(create_app(model), host=host, port=port)


if __name__ == "__main__":
    app()
