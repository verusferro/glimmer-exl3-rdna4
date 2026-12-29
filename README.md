# glimmer-exl3-rdna4

ROCm (`gfx1201`) kernels, lossless DFlash-2 tree speculation (`N=16`), and an OpenAI-compatible server for running **Muse Glimmer 1.5 30B** in EXL3 on a 16 GB AMD RX 9070 XT.

Built on [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (`4a6d9e2`) with the fitted draft tree from [`NevermindNilas/glimmer-turbo`](https://github.com/NevermindNilas/glimmer-turbo).

## Benchmarks

RX 9070 XT 16 GB (`gfx1201`), CachyOS Linux, ROCm 10.2 / PyTorch `2.13.0+rocm10.0.0`, desktop active (~1.4 GB VRAM). Sampling: `temperature=1.0`, `top_p=0.95`, `top_k=64`.

| Model | Context | Drafter | KL | Code | Prose | Rewrite | Prefill (4.6K) | VRAM (total) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| EXL3 `SC-3.5bpw` | 128K (4-bit KV) | `6.0bpw` | 0.0098 | 105 tok/s (116 greedy) | 93 tok/s (98 greedy) | 366–398 tok/s | ~1,950 tok/s | 15.1 / 15.9 GiB |
| EXL3 `SC-3.0bpw` | 256K (4-bit KV) | `6.0bpw` + `sdh=8192` | 0.0194 | 105–118 tok/s | 100–102 tok/s | 409–437 tok/s | 2,013 tok/s | 14.6 / 15.9 GiB |
| GGUF `IQ3_XS` (`glimmer-turbo`) | 256K (`q4_0` KV) | `Q4_K_M` | ~0.07+ | ~90 tok/s | ~72 tok/s | ~148–197 tok/s | ~1,100 tok/s | ~15.5 / 15.9 GiB |

The Rewrite column overstates real rewriting: that prompt ran without the system message that turns thinking off, so the model mostly echoed its prompt. For real edits, see below.

### Copied text

When the output repeats earlier text, such as returning a whole file with a small edit, the server checks up to 32 tokens per step against that text and skips the drafter. Every token is still verified by the model. Full-file edit through the server (1,520 tokens, `SC-3.5bpw`, 128K): **~240 -> ~390 tok/s**. Ordinary code and prose run at the same speed as before.

## Setup

Requires a Python environment with ROCm PyTorch, `ninja`, and `g++`.

```bash
git clone https://github.com/verusferro/glimmer-exl3-rdna4.git
cd glimmer-exl3-rdna4
PYTHON=/path/to/venv/bin/python ./install.sh
```

Updating from an earlier version: move the old `exllamav3/` folder aside and rerun `install.sh`. The server needs the matching kernels, and is slower without them.

Download the EXL3 weights ([Honkware](https://huggingface.co/Honkware)):

```bash
mkdir -p models
hf download Honkware/Muse-Glimmer-1.5-30B-exl3-SC-3.5bpw --local-dir models/Muse-Glimmer-1.5-30B-exl3-SC-3.5bpw
hf download Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw --local-dir models/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw
# Optional: SC-3.0bpw for 256K context + more VRAM headroom
# hf download Honkware/Muse-Glimmer-1.5-30B-exl3-SC-3.0bpw --local-dir models/Muse-Glimmer-1.5-30B-exl3-SC-3.0bpw
```

Run the server (`http://127.0.0.1:8080/v1/chat/completions`):

```bash
EXL3_PYTHON=/path/to/venv/bin/python ./run-glimmer-exl3.sh

# 256K / 3.0bpw preset:
EXL3_QUANT=3.0bpw EXL3_PYTHON=/path/to/venv/bin/python ./run-glimmer-exl3.sh

# Optional runtime PEFT LoRA:
EXL3_LORA=/path/to/peft-adapter EXL3_LORA_SCALE=1.0 ./run-glimmer-exl3.sh
```

See [run-glimmer-exl3.sh](run-glimmer-exl3.sh) for all env overrides (`EXL3_CTX`, `EXL3_DRAFT_QUANT`, `EXL3_SPARSE_HEAD`, `EXL3_KV_BITS`, `LLAMA_PORT`).

### Server features

- **Tool calls:** returned as OpenAI `tool_calls`, streamed or not. `tool_choice` supports `auto` and `none`; forcing a tool is not supported.
- **Thinking:** returned separately as `reasoning_content`. Set `reasoning_effort` (`low`, `medium`, `high`, `xhigh`), or `enable_thinking: false` to turn it off. With tools available, the model may still think briefly.
- **Cancelling:** generation stops when the client disconnects.

## What's Changed

- `exl3_gemv_multirow_rdna.cu` — RDNA4 WMMA streaming EXL3 kernel (`WARPS=8`) that verifies 16 or 32 tokens per weight decode.
- `dflash2.cu` — fused HIP `dflash2_build_lattice` kernel (0.83 ms -> 0.05 ms).
- `attention.cpp` / `triton_paged.py` — native `tree_mask` support for `BC_Attention` (regime 3) and Triton paged attention.
- `server/exl3_tree.py` — lossless DFlash-2 tree runner with copy windows, multi-turn KV+SWA prefix caching and dynamic `SparseHead` shortlist.
- `server/exl3-server.py` — single-GPU-worker FastAPI server (avoids cross-thread HIP faults) with SSE streaming, tool calls, separate reasoning, cancellation, and runtime PEFT LoRA loading.

## Credits

[exllamav3](https://github.com/turboderp-org/exllamav3) · [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) · [Honkware](https://huggingface.co/Honkware) · [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
