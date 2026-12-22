#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for ExLlamaV3 + lossless DFlash-2 SPEC_TREE_N=16 on ROCm/CUDA.

All GPU/ROCm work executes on a single dedicated worker thread so the HIP runtime,
caching allocator, and KV/SWA states are never touched across OS threads.
"""
import argparse
import asyncio
import json
import os
import queue as thread_queue
import sys
import threading
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# Ensure sibling runtime/ modules (exl3_tree.py) are importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exllamav3 import Cache, CacheLayer_quant, Config, Model, Tokenizer
from exllamav3.model.lora import LoRA
from exl3_tree import TreeSpecRunner

app = FastAPI(title="ExLlamaV3 DFlash-2 Tree OpenAI-Compatible Server")

STATE: dict[str, Any] = {}
REQ_QUEUE: thread_queue.Queue = thread_queue.Queue()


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
    chat_template_kwargs: dict[str, Any] | None = None
    enable_thinking: bool | None = None
    seed: int | None = None


def _prepare_request(req: ChatRequest, tokenizer: Tokenizer):
    enable_thinking = req.enable_thinking
    if enable_thinking is None and req.chat_template_kwargs:
        enable_thinking = req.chat_template_kwargs.get("enable_thinking")
    if enable_thinking is None:
        enable_thinking = True

    prompt_ids = tokenizer.hf_chat_template(
        messages=req.messages,
        add_generation_prompt=True,
        tools=req.tools,
        enable_thinking=bool(enable_thinking),
    )
    if not enable_thinking:
        tail = tokenizer.decode(prompt_ids[0, -3:], decode_special_tokens=True)
        if tail.endswith("<|start|>assistant"):
            prefix = tokenizer.encode(" to=user<|message|>", encode_special_tokens=True)
            prompt_ids = torch.cat([prompt_ids, prefix], dim=-1)
    max_new = int(req.max_completion_tokens or req.max_tokens or 4096)
    temp = 1.0 if req.temperature is None else float(req.temperature)
    top_p = 0.95 if req.top_p is None else float(req.top_p)
    top_k = 64 if req.top_k is None else int(req.top_k)
    stop_strings = None
    if req.stop:
        stop_strings = [req.stop] if isinstance(req.stop, str) else list(req.stop)

    return prompt_ids, max_new, temp, top_p, top_k, stop_strings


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
                messages=[{"role": "user", "content": "Say hello in one sentence."}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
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
        req, loop, out_q = item
        try:
            prompt_ids, max_new, temp, top_p, top_k, stop_strings = _prepare_request(req, tokenizer)
            for ev in runner.generate_stream(
                prompt_ids=prompt_ids,
                max_new_tokens=max_new,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                stop_strings=stop_strings,
                seed=req.seed,
            ):
                if ev["stage"] == "streaming":
                    txt = ev.get("text", "")
                    if txt:
                        loop.call_soon_threadsafe(out_q.put_nowait, ("delta", txt))
                elif ev["stage"] == "done":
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
async def chat_completions(req: ChatRequest):
    cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    model_name = STATE["model_name"]
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()
    REQ_QUEUE.put((req, loop, out_q))

    if req.stream:
        async def event_stream():
            first = True
            while True:
                kind, payload = await out_q.get()
                if kind == "error":
                    err = {"error": {"message": payload, "type": "server_error"}}
                    yield f"data: {json.dumps(err)}\n\n"
                    break
                if kind == "delta":
                    delta = {"content": payload}
                    if first:
                        delta["role"] = "assistant"
                        first = False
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

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    final = None
    while True:
        kind, payload = await out_q.get()
        if kind == "error":
            return JSONResponse({"error": {"message": payload, "type": "server_error"}}, status_code=500)
        if kind == "done":
            final = payload
            break

    ev = final or {}
    return JSONResponse({
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": ev.get("text", "")},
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
