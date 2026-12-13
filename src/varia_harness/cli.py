"""``varia-harness`` command line."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer

from varia_harness.config import HarnessConfig

app = typer.Typer(help="Run the Varia agent, its MCP tool server and the token proxy.")


@app.command("serve-tools")
def serve_tools(task_dir: Path = typer.Option(..., exists=True, file_okay=False)) -> None:
    """Serve the tools of one task over MCP (stdio)."""
    from varia_harness.mcp_server import build_server

    build_server(task_dir).run()


@app.command()
def run(
    task_dir: Path = typer.Option(..., exists=True, file_okay=False),
    question: str = typer.Option(...),
    model: str = typer.Option("Qwen/Qwen3-1.7B"),
    base_url: str = typer.Option("http://localhost:8001/v1"),
) -> None:
    """Run one episode and print the trace as JSON."""
    from varia_harness.episode import run_episode

    config = HarnessConfig(model=model, base_url=base_url)
    episode = asyncio.run(run_episode(task_dir, task_dir.name, question, config))
    typer.echo(episode.model_dump_json(indent=2))


@app.command()
def proxy(host: str = "127.0.0.1", port: int = 8001) -> None:
    """Start the token proxy in front of vLLM (set VARIA_UPSTREAM)."""
    import uvicorn

    uvicorn.run("varia_harness.proxy.app:app", host=host, port=port)


if __name__ == "__main__":
    app()
