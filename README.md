# glimmer-exl3-rdna4

Custom RDNA4 (`gfx1201` / RX 9070 XT 16 GB) ROCm/HIP kernels + lossless DFlash-2 tree speculation (`SPEC_TREE_N=16`) + OpenAI-compatible server for running **Muse Glimmer 1.5 30B (dense)** in **EXL3** (`SC-3.5bpw` / `SC-3.0bpw`) on a single 16 GB AMD GPU — with desktop VRAM headroom intact.

## Highlights

- **Custom RDNA4 WMMA `M=16` streaming EXL3 kernel** (`exl3_gemv_multirow_rdna.cu`, `WARPS=8`): accelerates 16-token parallel tree verification directly on `gfx1201` WMMA units.
- **Lossless DFlash-2 `SPEC_TREE_N=16` tree speculation** (ported from [`NevermindNilas/glimmer-turbo`](https://github.com/NevermindNilas/glimmer-turbo)): exact rejection sampling over a 16-node speculative draft tree.
- **Fused HIP `dflash2_build_lattice` kernel** (`dflash2.cu`): cuts draft lattice construction from `0.829 ms → 0.048 ms` (**17.3× faster**).
- **C++ `BC_Attention` regime-3 `tree_mask` + Triton paged bitwise `tree_mask`** (`attention.cpp`, `triton_paged.py`): native arbitrary-DAG tree attention for both SWA and full-attention layers.
- **Multi-turn KV + SWA prefix caching**: reuses matching KV & sliding-window state across turns (`0.0 ms` on 100% cache hit).
- **Dynamic `SparseHead` shortlist** (`--sparse_head`): calibrates `M=15` `lm_head` timing (`2.016 ms → 0.051 ms`), pre-injects prompt tokens, and auto-gates on breakeven miss rate.
- **Single-worker OpenAI-compatible FastAPI server** (`server/exl3-server.py`): dedicated GPU worker thread (avoids cross-thread ROCm/HIP faults), SSE streaming, `/v1/chat/completions`, `/v1/models`, `/health`.

## Benchmarks (AMD RX 9070 XT 16 GB, Linux, Desktop Active)

Measured on CachyOS Linux, RX 9070 XT (`gfx1201`, 16 GB VRAM with DP-2 desktop holding ~1.3–1.6 GB), Ryzen 5 7600X, ROCm 10.2 / PyTorch `2.13.0+rocm10.0.0`.

| Setup | Context | Drafter | KL Div | Code (`t=1.0` / greedy) | Prose (`t=1.0` / greedy) | Rewrite | 4.6K Prefill | Total VRAM (w/ Desktop) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXL3 `SC-3.5bpw`** *(default)* | **128K** (4-bit KV) | `6.0bpw` | **0.0098** | **104.7** / **116.4** tok/s | **92.7** / **98.3** tok/s | **366–398** tok/s | ~1,950 tok/s | 15.06 / 15.92 GiB (0.86 GiB free) |
| **EXL3 `SC-3.0bpw`** *(max speed + 256K)* | **256K** (4-bit KV) | `6.0bpw` + `SparseHead 8192` | **0.0194** | **104.7–118** tok/s | **100.1–102** tok/s | **409–437** tok/s | **2,013** tok/s | 14.58 / 15.92 GiB (1.34 GiB free) |
| GGUF `glimmer-turbo` `IQ3_XS` *(reference)* | 256K (`q4_0` KV) | `Q4_K_M` | ~0.07+ | ~90 tok/s | ~72 tok/s | ~148–197 tok/s | ~1,100 tok/s | ~15.5 GiB |

> **Recommended sampling** (official Muse Glimmer 1.5 defaults): `temperature=1.0`, `top_p=0.95`, `top_k=64`.

## Tested Environment

- **GPU:** AMD Radeon RX 9070 XT 16 GB (`gfx1201`, RDNA4)
- **OS:** Linux (CachyOS)
- **ROCm / PyTorch:** ROCm 10.2, Python 3.13, PyTorch `2.13.0+rocm10.0.0`, Triton `3.8.0`
- **Upstream ExLlamaV3 base commit:** `turboderp-org/exllamav3` @ `4a6d9e2`

## Quickstart

### 1. Clone & Build

Make sure you have a Python venv with ROCm PyTorch + `fastapi` + `uvicorn` + `ninja` + `g++` installed, then run:

```bash
git clone https://github.com/verusferro/glimmer-exl3-rdna4.git
cd glimmer-exl3-rdna4

# Point PYTHON to your ROCm PyTorch venv python (default: python3)
PYTHON=/path/to/your/.venv-exl3/bin/python ./install.sh
```

`install.sh` will:
1. Clone `turboderp-org/exllamav3` at commit `4a6d9e2` into `./exllamav3`
2. Apply `patches/exllamav3-rdna4-dflash2-tree.patch`
3. Copy `exllamav3_extras/spec_tree.py` and compile `libspec_tree.so`
4. Build and install `exllamav3` (`exllamav3_ext`) for `gfx1201` into your Python environment

### 2. Download EXL3 Models (Honkware)

Using `huggingface-cli` / `hf`:

```bash
mkdir -p models

# Target model — pick SC-3.5bpw (max quality, 128K) and/or SC-3.0bpw (max speed, 256K)
hf download Honkware/Muse-Glimmer-1.5-30B-exl3-SC-3.5bpw \
  --local-dir models/Muse-Glimmer-1.5-30B-exl3-SC-3.5bpw

hf download Honkware/Muse-Glimmer-1.5-30B-exl3-SC-3.0bpw \
  --local-dir models/Muse-Glimmer-1.5-30B-exl3-SC-3.0bpw

# DFlash-2 drafter (6.0bpw recommended; 4.0bpw if you want 256K with SC-3.5bpw)
hf download Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw \
  --local-dir models/Muse-Glimmer-1.5-30B-assistant-exl3-6.0bpw
```

### 3. Run the OpenAI-Compatible Server

```bash
# Default: SC-3.5bpw, 128K ctx, 6.0bpw drafter
EXL3_PYTHON=/path/to/your/.venv-exl3/bin/python \
EXL3_MODELS_DIR=./models \
./run-glimmer-exl3.sh

# Max speed + 256K ctx + 1.34 GiB free desktop VRAM:
EXL3_QUANT=3.0bpw \
EXL3_PYTHON=/path/to/your/.venv-exl3/bin/python \
EXL3_MODELS_DIR=./models \
./run-glimmer-exl3.sh
```

The server listens on `http://127.0.0.1:8080/v1/chat/completions`.

### Useful Environment Overrides

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `EXL3_QUANT` | `3.5bpw` | `3.5bpw` (128K, KL 0.0098) or `3.0bpw` (256K, KL 0.0194, max speed) |
| `EXL3_CTX` | `131072` / `262144` | Context length (`3.5bpw` with `>131072` auto-selects `4.0bpw` drafter) |
| `EXL3_DRAFT_QUANT` | `6.0bpw` | Drafter quant (`6.0bpw` or `4.0bpw`) |
| `EXL3_SPARSE_HEAD` | `0` (`3.5bpw`) / `8192` (`3.0bpw`) | Dynamic `SparseHead` shortlist size for DFlash-2 `lm_head` |
| `EXL3_KV_BITS` | `4` | EXL3 KV cache quantization bits |
| `EXL3_TREE_N` | `16` | Speculative tree size (`16` matches RDNA4 `M=16` WMMA tile) |
| `EXL3_MODELS_DIR` | `./models` | Directory containing the downloaded EXL3 folders |
| `EXL3_PYTHON` | `python3` | Path to Python interpreter with ROCm PyTorch + patched `exllamav3` |
| `LLAMA_PORT` | `8080` | Server port |

## Repo Layout

```text
├── patches/
│   └── exllamav3-rdna4-dflash2-tree.patch   # Diff against turboderp-org/exllamav3@4a6d9e2
├── exllamav3_extras/
│   ├── spec_tree.py                         # ctypes wrapper for libspec_tree.so
│   ├── spec_tree_c.cpp                      # C API bridge for draft tree builder
│   ├── spec_tree_shim/llama.h               # Minimal typedef shim (no llama.cpp needed)
│   └── glimmer_turbo_spec_tree/             # MIT-licensed spec-tree.{h,cpp} + model from glimmer-turbo
├── server/
│   ├── exl3_tree.py                         # TreeSpecRunner (prefix cache, SparseHead, DFlash-2 tree)
│   └── exl3-server.py                       # Single-GPU-worker OpenAI-compatible FastAPI server
├── install.sh                               # Clone, patch, compile libspec_tree.so + exllamav3_ext
└── run-glimmer-exl3.sh                      # Portable server launcher
```

## Credits & Licenses

- [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) — EXL3 quantization format and inference engine
- [`NevermindNilas/glimmer-turbo`](https://github.com/NevermindNilas/glimmer-turbo) — Fitted DFlash-2 draft tree builder (`spec-tree.h`, `spec-tree.cpp`, `spec-tree-model.inc`, MIT License)
- [`Honkware`](https://huggingface.co/Honkware) — `SC-3.5bpw` / `SC-3.0bpw` EXL3 quants & DFlash-2 assistant quants
- [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) — Base model
