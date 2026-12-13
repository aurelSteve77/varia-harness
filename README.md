# varia-harness

LangGraph agent harness, MCP tool server and token-logging proxy.

Part of **Varia**, a project that trains small open models to explain why a KPI deviates from its
budget, with reinforcement learning inside a real agent harness. Full specification:
[varia-common/docs/SPEC.md](https://github.com/aurelSteve77/varia-common/blob/main/docs/SPEC.md).

## What it does

The same harness runs during training, evaluation and the demo: this is the core idea of
*harness adapters* (train the model inside the framework a real team would use).

- **Agent**: a LangChain `create_agent` graph (LangGraph under the hood) using `ChatOpenAI` against any OpenAI-compatible server
  (vLLM serving Qwen, or a frontier API for baselines).
- **Tools**: served by an MCP server (`list_tables`, `describe_table`, `sql`, `driver_tree`,
  `lineage`, `submit`; `search_schema`, `python` and `decompose` to come). Each tool records which
  objects it inspected, for the evidence-coverage reward.
- **Safety**: read-only DuckDB, one SELECT per call, forbidden keywords, tool budget.
- **Token proxy**: sits between `ChatOpenAI` and vLLM and logs exact token ids and logprobs, so the
  RL trainer learns on what the model really generated.

## Layout

```text
src/varia_harness/
├── agent.py         # LangChain create_agent (LangGraph) + system prompt
├── mcp_server.py    # MCP server (mcp 2.x MCPServer) exposing the tools of one task
├── tools/           # tool implementations and per-episode context
├── safety.py        # SQL guard
├── episode.py       # run one episode -> varia_common.Episode
├── proxy/app.py     # OpenAI-compatible token proxy (FastAPI)
└── cli.py           # varia-harness serve-tools | run | proxy
```

## Install

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/). Shared models come from
[varia-common](https://github.com/aurelSteve77/varia-common) through a git source.

```bash
uv sync --all-groups
uv run pytest
```

Working on `varia-common` at the same time? Keep both clones side by side and run
`uv run --with-editable ../varia-common pytest`.

## Usage

Without a GPU server, `serve-local` runs a Qwen model with transformers (CPU, or a small GPU such
as a 4 GB laptop card) behind the same OpenAI API:

```bash
uv sync --extra local
uv run varia-harness serve-local --model Qwen/Qwen3.5-2B --port 8000
uv run varia-harness run --bench ../varia-env/bench/olist/dev.jsonl \
    --task-id olist-201808-000000 --base-url http://127.0.0.1:8000/v1
```

With vLLM (training, HF Jobs):

```bash
# terminal 1: vLLM serving Qwen with tool calling enabled
vllm serve Qwen/Qwen3.5-2B --enable-auto-tool-choice --tool-call-parser qwen3_coder --port 8000
# terminal 2: token proxy
VARIA_UPSTREAM=http://localhost:8000/v1 uv run varia-harness proxy --port 8001
# terminal 3: one episode
uv run varia-harness run --bench bench/olist/dev.jsonl --task-id olist-201808-000000
```

## Status

Scaffold. Phase 0 done: complete scored episodes, in-process tools (default) and MCP server sharing one
`run_tool` wrapper, local server tested with Qwen3.5-2B on CPU. Phase 3: token proxy for RL.

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run mypy src
uv run pytest
```

## License

MIT
