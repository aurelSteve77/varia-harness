"""Token proxy between ChatOpenAI and vLLM.

LangGraph believes it talks to a normal OpenAI API. The proxy forwards each chat completion to
vLLM, asks for token ids and logprobs, and appends them to a JSONL log keyed by episode, so the
trainer learns on the exact tokens the model generated (no re-tokenisation drift).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request

UPSTREAM = os.getenv("VARIA_UPSTREAM", "http://localhost:8000/v1")
LOG_PATH = Path(os.getenv("VARIA_TOKEN_LOG", "runs/tokens.jsonl"))

app = FastAPI(title="varia token proxy")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> dict[str, Any]:
    payload = await request.json()
    payload.setdefault("logprobs", True)
    payload.setdefault("return_tokens_as_token_ids", True)  # vLLM extension
    episode = request.headers.get("x-varia-episode", "unknown")
    async with httpx.AsyncClient(timeout=600) as client:
        response = await client.post(f"{UPSTREAM}/chat/completions", json=payload)
    response.raise_for_status()
    body: dict[str, Any] = response.json()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"episode": episode, "request": payload, "response": body}) + "\n")
    return body


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(f"{UPSTREAM}/models")
    result: dict[str, Any] = response.json()
    return result
