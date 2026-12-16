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
- **Small-model guards**: schema-invalid calls are logged and budgeted, identical repeated calls
  are flagged, a reply in plain text gets a reminder to call `submit` (`max_nudges`), then a forced
  final answer (`tool_choice`, or JSON-schema structured output where the server ignores it).
  Server-side reasoning is kept as a `<think>` block in the trace.
- **Scripted analyst** (`analyst.py`): a deterministic drill-down strategy run through the same
  tools, seeing only their outputs: pipeline check, roll-ups per dimension, then the cell where the
  leading totals cross. A reference trajectory that solves level 2 tasks (offsetting distractors).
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
├── analyst.py       # scripted drill-down analyst (no model, real tools)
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

With [Ollama](https://ollama.com) and a tiny model (fast on a 6 GB GPU, ~15 s per episode).
Qwen3 thinking is on by default in Ollama; `--reasoning-effort none` turns it off. Raise
Ollama's 4096-token default context, which truncates long episodes silently:

```bash
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
ollama pull qwen3:0.6b
uv run varia-harness run --bench ../data/bench/mixed/dev.jsonl --task-id olist-201806-000070 \
    --model qwen3:0.6b --base-url http://127.0.0.1:11434/v1 --reasoning-effort none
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
