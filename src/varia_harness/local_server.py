"""Minimal OpenAI-compatible chat server on transformers, for development without vLLM.

Supports tool calling for Qwen models: the chat template renders the tools, and the
``<tool_call><function=...><parameter=...>`` blocks of the completion are parsed back into OpenAI
``tool_calls``. Thinking is disabled, as in the training rollouts. Not for production or RL: use
vLLM there.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

FUNCTION = re.compile(r"<function=([^>\s]+)>")
PARAMETER = re.compile(
    r"<parameter=([^>\s]+)>\n?(.*?)(?=\n?</parameter>|<parameter=|</function>|</tool_call>|$)",
    re.S,
)


def _coerce(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def parse_completion(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Split a completion into free text and OpenAI-style tool calls.

    Accepts Qwen3.5's XML format, tolerating missing closing tags (small models often drop them),
    and the JSON ``<tool_call>{...}</tool_call>`` format of Qwen3.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    head, *blocks = text.split("<tool_call>")
    calls: list[dict[str, Any]] = []
    for block in blocks:
        block = block.split("</tool_call>")[0]
        function = FUNCTION.search(block)
        if function:
            args = {k: _coerce(v.strip()) for k, v in PARAMETER.findall(block)}
            calls.append({"name": function.group(1), "arguments": args})
            continue
        parsed = _coerce(block.strip())
        if isinstance(parsed, dict) and "name" in parsed:
            calls.append({"name": parsed["name"], "arguments": parsed.get("arguments", {})})
    content = head.strip() if blocks else text
    tool_calls = [
        {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
        }
        for c in calls
    ]
    return content, tool_calls


def to_template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI messages -> chat-template messages (tool-call arguments as dicts)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {
                    "type": "function",
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": _coerce(c["function"]["arguments"])
                        if isinstance(c["function"]["arguments"], str)
                        else c["function"]["arguments"],
                    },
                }
                for c in m["tool_calls"]
            ]
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def create_app(model_name: str) -> Any:
    import torch
    from fastapi import FastAPI
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Qwen3.5 checkpoints are image-text-to-text models; Qwen3 and others are plain causal LMs.
    multimodal = any(
        a.endswith("ForConditionalGeneration")
        for a in AutoConfig.from_pretrained(model_name).architectures or []
    )
    loader = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    model = loader.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    # Stop at the end of the assistant turn, not only at the end-of-text token.
    stop_ids = [
        i
        for i in {tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id}
        if isinstance(i, int) and i >= 0
    ]
    app = FastAPI(title=f"varia local server ({model_name})")

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict[str, Any]) -> dict[str, Any]:
        prompt = tokenizer.apply_chat_template(
            to_template_messages(body["messages"]),
            tools=body.get("tools"),
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        ).to(device)
        temperature = float(body.get("temperature") or 0.0)
        with torch.inference_mode():
            output = model.generate(
                **prompt,
                max_new_tokens=int(
                    body.get("max_tokens") or body.get("max_completion_tokens") or 512
                ),
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=0.95 if temperature > 0 else None,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id or stop_ids[0],
            )
        new_tokens = output[0, prompt["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        content, tool_calls = parse_completion(text)
        message: dict[str, Any] = {"role": "assistant", "content": content or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(prompt["input_ids"].shape[1]),
                "completion_tokens": int(new_tokens.shape[0]),
                "total_tokens": int(prompt["input_ids"].shape[1] + new_tokens.shape[0]),
            },
        }

    return app
