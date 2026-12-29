#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for ExLlamaV3 + lossless DFlash-2 SPEC_TREE_N=16 on ROCm/CUDA.

Features:
- Single dedicated GPU worker thread (zero cross-thread ROCm/HIP allocator hazards)
- Native Muse Glimmer 1.5 channel parsing:
    to=self        -> reasoning_content
    to=user / comm -> content
    to=<tool>      -> OpenAI tool_calls (<atem:function_calls> parser) + finish_reason="tool_calls"
- Mid-session tool-call history normalization (parses JSON string arguments for Jinja template)
- reasoning_effort (low/medium/high/xhigh, minimal->low, max->xhigh) & enable_thinking=False
- Client disconnect cancellation (aborts GPU decode on the very next step)
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import queue as thread_queue
import re
import sys
import threading
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# Ensure sibling modules (exl3_tree.py) are importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exllamav3 import Cache, CacheLayer_quant, Config, Model, Tokenizer
from exllamav3.model.lora import LoRA
from exl3_tree import TreeSpecRunner

app = FastAPI(title="ExLlamaV3 DFlash-2 Tree OpenAI-Compatible Server")

STATE: dict[str, Any] = {}
REQ_QUEUE: thread_queue.Queue = thread_queue.Queue()

_VALID_EFFORTS = {"low", "medium", "high", "xhigh"}
_EFFORT_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}

_ATEM_INVOKE_RE = re.compile(
    r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>',
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>',
    re.DOTALL,
)
_SPECIAL_RE = re.compile(r"<\|(?:start|message|eom|eot)\|>")


class ChatRequest(BaseModel):
    model: str = "muse-glimmer-1.5-30b-exl3"
    messages: list[dict[str, Any]]
    temperature: float | None = 1.0
    top_p: float | None = 0.95
    top_k: int | None = 64
    max_tokens: int | None = 4096
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    chat_template_kwargs: dict[str, Any] | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    seed: int | None = None


def _extract_tool_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, str]]:
    """Map tool_name -> {param_name: json_schema_type} for faithful <atem:parameter> coercion."""
    schemas: dict[str, dict[str, str]] = {}
    if not tools:
        return schemas
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            fn = t if isinstance(t, dict) else None
        if not fn or not fn.get("name"):
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        if isinstance(props, dict):
            schemas[fn["name"]] = {
                k: (v.get("type", "") if isinstance(v, dict) else "")
                for k, v in props.items()
            }
    return schemas


def _coerce_param(raw_val: str, schema_type: str) -> Any:
    s = raw_val
    st = schema_type.lower() if isinstance(schema_type, str) else ""
    if st == "string":
        return s
    trimmed = s.strip()
    if st == "boolean":
        if trimmed.lower() == "true":
            return True
        if trimmed.lower() == "false":
            return False
    if st == "integer":
        try:
            return int(trimmed)
        except ValueError:
            pass
    if st == "number":
        try:
            return float(trimmed)
        except ValueError:
            pass
    if st in ("array", "object") or (not st and trimmed.startswith(("{", "["))):
        try:
            return json.loads(trimmed)
        except Exception:
            pass
    if not st:
        if trimmed == "true":
            return True
        if trimmed == "false":
            return False
        if trimmed == "null":
            return None
    return s


def _parse_atem_tool_calls(
    body: str,
    tool_schemas: dict[str, dict[str, str]],
    start_index: int = 0,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for inv in _ATEM_INVOKE_RE.finditer(body):
        name = inv.group(1)
        inner = inv.group(2)
        pschema = tool_schemas.get(name, {})
        args: dict[str, Any] = {}
        for pm in _ATEM_PARAM_RE.finditer(inner):
            pname = pm.group(1)
            pval = pm.group(2)
            args[pname] = _coerce_param(pval, pschema.get(pname, ""))
        calls.append({
            "index": start_index + len(calls),
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        })
    return calls


class GlimmerStreamParser:
    """Incremental parser for Muse Glimmer 1.5 recipient channels:
        <|start|>assistant to=self<|message|>...<|eom|>
        <|start|>assistant to=commentary<|message|>...<|eom|>
        <|start|>assistant to=<tool><|message|><atem:function_calls>...</atem:function_calls><|eom|>/<|eot|>
        <|start|>assistant to=user<|message|>...<|eot|>
    """

    def __init__(self, initial_channel: str | None, tool_schemas: dict[str, dict[str, str]]):
        self.tool_schemas = tool_schemas
        self.channel: str | None = initial_channel
        self.in_header: bool = initial_channel is None
        self.header_buf: str = ""
        self.tool_buf: str = ""
        self.pending: str = ""
        self.tool_calls: list[dict[str, Any]] = []
        self.full_content: str = ""
        self.full_reasoning: str = ""

    def _safe_split_pending(self, flush: bool = False) -> str:
        if flush:
            out = self.pending
            self.pending = ""
            return out
        # Hold back trailing partial "<|..." special token prefix (max len 12)
        idx = self.pending.rfind("<|")
        if idx >= 0 and len(self.pending) - idx < 12 and "|>" not in self.pending[idx:]:
            out = self.pending[:idx]
            self.pending = self.pending[idx:]
            return out
        if self.pending.endswith("<"):
            out = self.pending[:-1]
            self.pending = "<"
            return out
        out = self.pending
        self.pending = ""
        return out

    def _parse_header(self, hdr: str) -> str:
        # Examples: " to=self", "assistant to=user", "assistant to=read_file"
        m = re.search(r"to=([^\s<]+)", hdr)
        return m.group(1) if m else "user"

    def _flush_tool_buf(self) -> list[dict[str, Any]]:
        if not self.tool_buf:
            return []
        parsed = _parse_atem_tool_calls(self.tool_buf, self.tool_schemas, start_index=len(self.tool_calls))
        self.tool_buf = ""
        if parsed:
            self.tool_calls.extend(parsed)
        return parsed

    def feed(self, chunk: str, flush: bool = False) -> list[tuple[str, Any]]:
        """Feed raw decoded text (with special tokens intact). Returns list of events:
        ('content', str), ('reasoning', str), ('tool_calls', list[dict]).
        """
        events: list[tuple[str, Any]] = []
        self.pending += chunk
        text = self._safe_split_pending(flush=flush)
        if not text and not flush:
            return events

        pos = 0
        for m in _SPECIAL_RE.finditer(text):
            seg = text[pos : m.start()]
            tok = m.group(0)
            pos = m.end()
            if seg:
                self._handle_segment(seg, events)

            if tok == "<|start|>":
                if self.channel not in (None, "self", "user", "commentary"):
                    tcs = self._flush_tool_buf()
                    if tcs:
                        events.append(("tool_calls", tcs))
                self.in_header = True
                self.header_buf = ""
            elif tok == "<|message|>":
                self.channel = self._parse_header(self.header_buf)
                self.in_header = False
                self.header_buf = ""
            elif tok in ("<|eom|>", "<|eot|>"):
                if self.channel not in (None, "self", "user", "commentary"):
                    tcs = self._flush_tool_buf()
                    if tcs:
                        events.append(("tool_calls", tcs))
                self.in_header = True
                self.header_buf = ""

        tail = text[pos:]
        if tail:
            self._handle_segment(tail, events)

        if flush:
            if self.channel not in (None, "self", "user", "commentary") and self.tool_buf:
                tcs = self._flush_tool_buf()
                if tcs:
                    events.append(("tool_calls", tcs))
            # Also rescue any <atem:function_calls> accidentally emitted in content
            if "<atem:function_calls>" in self.full_content and not self.tool_calls:
                tcs = _parse_atem_tool_calls(self.full_content, self.tool_schemas, start_index=0)
                if tcs:
                    self.tool_calls.extend(tcs)
                    events.append(("tool_calls", tcs))
        return events

    def _handle_segment(self, seg: str, events: list[tuple[str, Any]]) -> None:
        if self.in_header:
            self.header_buf += seg
            return
        if self.channel == "self":
            self.full_reasoning += seg
            events.append(("reasoning", seg))
        elif self.channel in ("user", "commentary", None):
            self.full_content += seg
            events.append(("content", seg))
        else:
            # Tool recipient channel: buffer until <|eom|> / <|eot|>
            self.tool_buf += seg


def _normalize_messages_for_template(messages: list[dict[str, Any]], disable_thinking: bool) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for m in messages:
        msg = copy.deepcopy(m)
        # Flatten OpenAI list-of-parts content into plain string if text-only
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif isinstance(p, str):
                    parts.append(p)
            msg["content"] = "\n".join(parts)
        elif content is None:
            msg["content"] = ""

        # Glimmer's Jinja template expects tool_calls[].function.arguments to be a dict, not a JSON string
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    raw_args = fn["arguments"].strip()
                    if not raw_args:
                        fn["arguments"] = {}
                    else:
                        try:
                            parsed = json.loads(raw_args)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            fn["arguments"] = {"raw": raw_args}
        norm.append(msg)

    if disable_thinking:
        if norm and norm[0].get("role") in ("system", "developer"):
            if "reasoning strength:" not in (norm[0].get("content") or "").lower():
                norm[0]["content"] = "Reasoning strength: 0.\n\n" + (norm[0].get("content") or "")
        else:
            norm.insert(0, {"role": "system", "content": "Reasoning strength: 0."})
    return norm


def _prepare_request(req: ChatRequest, tokenizer: Tokenizer):
    kwargs = req.chat_template_kwargs or {}
    enable_thinking = req.enable_thinking
    if enable_thinking is None and "enable_thinking" in kwargs:
        enable_thinking = kwargs.get("enable_thinking")

    raw_effort = req.reasoning_effort or kwargs.get("reasoning_effort")
    if isinstance(raw_effort, str):
        raw_effort_l = raw_effort.strip().lower()
        if raw_effort_l in ("off", "none", "disabled"):
            enable_thinking = False
            effort = "low"
        else:
            effort = _EFFORT_MAP.get(raw_effort_l, "high")
    else:
        effort = "high"

    if enable_thinking is None:
        enable_thinking = True
    disable_thinking = not bool(enable_thinking)

    messages = _normalize_messages_for_template(req.messages, disable_thinking=disable_thinking)

    prompt_ids = tokenizer.hf_chat_template(
        messages=messages,
        add_generation_prompt=True,
        tools=req.tools,
        reasoning_effort=effort if effort in _VALID_EFFORTS else "high",
    )

    initial_channel: str | None = None
    # Starting the reply as " to=user" skips thinking, but would also stop the model from addressing a tool
    if disable_thinking and (not req.tools or req.tool_choice == "none"):
        tail = tokenizer.decode(prompt_ids[0, -3:], decode_special_tokens=True)
        if tail.endswith("<|start|>assistant"):
            prefix = tokenizer.encode(" to=user<|message|>", encode_special_tokens=True)
            prompt_ids = torch.cat([prompt_ids, prefix], dim=-1)
            initial_channel = "user"

    max_new = int(req.max_completion_tokens or req.max_tokens or 4096)
    temp = 1.0 if req.temperature is None else float(req.temperature)
    top_p = 0.95 if req.top_p is None else float(req.top_p)
    top_k = 64 if req.top_k is None else int(req.top_k)
    stop_strings = None
    if req.stop:
        stop_strings = [req.stop] if isinstance(req.stop, str) else list(req.stop)

    tool_schemas = _extract_tool_schemas(req.tools)
    return prompt_ids, max_new, temp, top_p, top_k, stop_strings, initial_channel, tool_schemas


def _gpu_worker(args, ready_event: threading.Event, init_error: list):
    """Single dedicated OS thread owning all ROCm/HIP model loading and inference."""
    try:
        t0 = time.perf_counter()
        with torch.inference_mode():
            cfg = Config.from_directory(args.model)
            tokenizer = Tokenizer.from_config(cfg)
            model = Model.from_config(cfg)
            cache = Cache(
                model,
                max_num_tokens=args.cache_size,
                layer_type=CacheLayer_quant,
                k_bits=args.cache_quant,
                v_bits=args.cache_quant,
                max_batch_size=1,
                max_history=args.tree_n,
            )

            dcfg = Config.from_directory(args.draft_model)
            draft_model = Model.from_config(dcfg)
            draft_cache = Cache(
                draft_model,
                max_num_tokens=4096,
                max_batch_size=1,
                max_history=args.tree_n,
            )

            model.load(progressbar=False, max_chunk_size=args.chunk_size)
            draft_model.load(progressbar=False, max_chunk_size=args.chunk_size)

            lora_obj = None
            if args.lora:
                lora_obj = LoRA.from_directory(model, args.lora, lora_scaling=args.lora_scale)
                print(
                    f"[exl3-server] Loaded PEFT LoRA: {args.lora} "
                    f"(r={lora_obj.lora_r}, alpha={lora_obj.lora_alpha}, scale={args.lora_scale})",
                    flush=True,
                )

            runner = TreeSpecRunner(
                model=model,
                cache=cache,
                tokenizer=tokenizer,
                draft_model=draft_model,
                draft_cache=draft_cache,
                tree_n=args.tree_n,
                chunk_size=args.chunk_size,
                sparse_head_cap=args.sparse_head,
            )

            # Warmup both linear (bc_swa_step) and tree (tree_mask) Triton kernels
            warm_ids = tokenizer.hf_chat_template(
                messages=[
                    {"role": "system", "content": "Reasoning strength: 0."},
                    {"role": "user", "content": "Say hello in one sentence."},
                ],
                add_generation_prompt=True,
                reasoning_effort="low",
            )
            prefix = tokenizer.encode(" to=user<|message|>", encode_special_tokens=True)
            warm_ids = torch.cat([warm_ids, prefix], dim=-1)
            for _ in runner.generate_stream(warm_ids, max_new_tokens=24, temperature=1.0, top_p=0.95, top_k=64, seed=1):
                pass
            torch.cuda.synchronize()

        free_b, total_b = torch.cuda.mem_get_info()
        used_gb = (total_b - free_b) / (1024**3)
        print(
            f"[exl3-server] Ready in {time.perf_counter()-t0:.1f}s | "
            f"model={args.model_name} | drafter={os.path.basename(args.draft_model)} | "
            f"ctx={args.cache_size} | tree_n={args.tree_n} | sdh={args.sparse_head} | "
            f"GPU used={used_gb:.2f}/{total_b/(1024**3):.2f} GiB (free={free_b/(1024**3):.2f} GiB)",
            flush=True,
        )

        STATE["model_name"] = args.model_name
        STATE["tree_n"] = args.tree_n
        STATE["ctx"] = args.cache_size
        STATE["lora"] = lora_obj
        STATE["created"] = int(time.time())
        ready_event.set()
    except Exception as exc:
        init_error.append(exc)
        ready_event.set()
        return

    # Main inference loop on the dedicated GPU thread
    while True:
        item = REQ_QUEUE.get()
        if item is None:
            break
        req, loop, out_q, cancel_event = item
        if cancel_event.is_set():
            loop.call_soon_threadsafe(out_q.put_nowait, ("cancelled", None))
            continue
        try:
            (
                prompt_ids,
                max_new,
                temp,
                top_p,
                top_k,
                stop_strings,
                initial_channel,
                tool_schemas,
            ) = _prepare_request(req, tokenizer)
            parser = GlimmerStreamParser(initial_channel=initial_channel, tool_schemas=tool_schemas)
            for ev in runner.generate_stream(
                prompt_ids=prompt_ids,
                max_new_tokens=max_new,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
                seed=req.seed,
                cancel_event=cancel_event,
                decode_special_tokens=True,
            ):
                if ev["stage"] == "streaming":
                    txt = ev.get("text", "")
                    if txt:
                        for ekind, epayload in parser.feed(txt, flush=False):
                            loop.call_soon_threadsafe(out_q.put_nowait, (ekind, epayload))
                elif ev["stage"] == "done":
                    for ekind, epayload in parser.feed("", flush=True):
                        loop.call_soon_threadsafe(out_q.put_nowait, (ekind, epayload))
                    ev["parsed_content"] = parser.full_content
                    ev["parsed_reasoning"] = parser.full_reasoning
                    ev["parsed_tool_calls"] = parser.tool_calls
                    if parser.tool_calls:
                        ev["finish_reason"] = "tool_calls"
                    loop.call_soon_threadsafe(out_q.put_nowait, ("done", ev))
        except Exception as exc:
            loop.call_soon_threadsafe(out_q.put_nowait, ("error", str(exc)))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": STATE.get("model_name"),
        "tree_n": STATE.get("tree_n"),
        "ctx": STATE.get("ctx"),
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": STATE["model_name"],
                "object": "model",
                "created": STATE["created"],
                "owned_by": "local-exl3",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, http_req: Request):
    cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    model_name = STATE["model_name"]
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()
    cancel_event = threading.Event()
    REQ_QUEUE.put((req, loop, out_q, cancel_event))

    if req.stream:
        async def event_stream():
            first = True
            try:
                while True:
                    if await http_req.is_disconnected():
                        cancel_event.set()
                        break
                    try:
                        kind, payload = await asyncio.wait_for(out_q.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    if kind == "cancelled":
                        break
                    if kind == "error":
                        err = {"error": {"message": payload, "type": "server_error"}}
                        yield f"data: {json.dumps(err)}\n\n"
                        break
                    if kind in ("content", "reasoning", "tool_calls"):
                        delta: dict[str, Any] = {}
                        if first:
                            delta["role"] = "assistant"
                            first = False
                        if kind == "content":
                            delta["content"] = payload
                        elif kind == "reasoning":
                            delta["reasoning_content"] = payload
                        elif kind == "tool_calls":
                            delta["tool_calls"] = payload
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    elif kind == "done":
                        ev = payload
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": ev.get("finish_reason", "stop")}],
                            "usage": {
                                "prompt_tokens": ev["prompt_tokens"],
                                "completion_tokens": ev["new_tokens"],
                                "total_tokens": ev["prompt_tokens"] + ev["new_tokens"],
                            },
                            "timings": {
                                "predicted_per_second": round(ev["tokens_per_second"], 2),
                                "prompt_per_second": round(ev["prefill_per_second"], 2),
                                "cached_prompt_tokens": ev.get("cached_prompt_tokens", 0),
                                "mean_accepted_per_step": round(ev["mean_acc_len"], 2),
                                "ms_per_step": round(ev["ms_per_step"], 2),
                            },
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
            finally:
                cancel_event.set()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    final = None
    try:
        while True:
            if await http_req.is_disconnected():
                cancel_event.set()
                return JSONResponse({"error": {"message": "Client disconnected", "type": "cancelled"}}, status_code=499)
            try:
                kind, payload = await asyncio.wait_for(out_q.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if kind == "cancelled":
                return JSONResponse({"error": {"message": "Cancelled", "type": "cancelled"}}, status_code=499)
            if kind == "error":
                return JSONResponse({"error": {"message": payload, "type": "server_error"}}, status_code=500)
            if kind == "done":
                final = payload
                break
    finally:
        cancel_event.set()

    ev = final or {}
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": ev.get("parsed_content", "") or None,
    }
    if ev.get("parsed_reasoning"):
        msg["reasoning_content"] = ev["parsed_reasoning"]
    if ev.get("parsed_tool_calls"):
        msg["tool_calls"] = [
            {k: v for k, v in tc.items() if k != "index"}
            for tc in ev["parsed_tool_calls"]
        ]
    elif msg["content"] is None:
        msg["content"] = ""

    return JSONResponse({
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": ev.get("finish_reason", "stop"),
        }],
        "usage": {
            "prompt_tokens": ev.get("prompt_tokens", 0),
            "completion_tokens": ev.get("new_tokens", 0),
            "total_tokens": ev.get("prompt_tokens", 0) + ev.get("new_tokens", 0),
        },
        "timings": {
            "predicted_per_second": round(ev.get("tokens_per_second", 0.0), 2),
            "prompt_per_second": round(ev.get("prefill_per_second", 0.0), 2),
            "cached_prompt_tokens": ev.get("cached_prompt_tokens", 0),
            "mean_accepted_per_step": round(ev.get("mean_acc_len", 0.0), 2),
            "ms_per_step": round(ev.get("ms_per_step", 0.0), 2),
        },
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True, help="Target EXL3 model directory")
    parser.add_argument("-dm", "--draft_model", required=True, help="DFlash-2 EXL3 drafter directory")
    parser.add_argument("-cs", "--cache_size", type=int, default=131072, help="Max context tokens")
    parser.add_argument("-cq", "--cache_quant", type=int, default=4, help="KV cache quantization bits (4, 6, 8)")
    parser.add_argument("-chunk_size", "--chunk_size", type=int, default=512, help="Prefill chunk size")
    parser.add_argument("--tree_n", type=int, default=16, help="SPEC_TREE_N tree nodes (default 16)")
    parser.add_argument("--sparse_head", type=int, default=0, help="Dynamic SparseHead capacity for DFlash-2 (0=off, e.g. 8192)")
    parser.add_argument("--lora", default=None, help="Optional PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors)")
    parser.add_argument("--lora_scale", type=float, default=1.0, help="LoRA scaling multiplier (default 1.0)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model_name", default="muse-glimmer-1.5-30b-exl3-sc-3.5bpw")
    args = parser.parse_args()

    ready_event = threading.Event()
    init_error: list = []
    worker = threading.Thread(target=_gpu_worker, args=(args, ready_event, init_error), daemon=True)
    worker.start()
    ready_event.wait()
    if init_error:
        raise init_error[0]

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
