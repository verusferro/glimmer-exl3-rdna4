#!/usr/bin/env bash
# Muse Glimmer 1.5 (dense 30B) via ExLlamaV3 (ROCm gfx1201):
#   - Custom RDNA4 WMMA M=16 streaming EXL3 kernel (WARPS=8)
#   - Lossless DFlash-2 SPEC_TREE_N=16 tree speculation + fused HIP build_lattice + C++ BC_Attention regime 3
#   - Multi-turn KV + SWA prefix caching (reuses matching prefix across turns)
#   - Optional dynamic SparseHead shortlist for DFlash-2 lm_head
#
# Presets via EXL3_QUANT:
#   - EXL3_QUANT=3.5bpw (default, max intelligence: KL 0.0098):
#       128K ctx, 6.0bpw drafter, ~15.06/15.92 GiB VRAM (0.86 GiB free)
#       (Set EXL3_CTX=262144 to auto-switch to 4.0bpw drafter at ~14.4 GiB VRAM)
#   - EXL3_QUANT=3.0bpw (max speed + 256K ctx + max desktop headroom: KL 0.0194):
#       256K ctx, 6.0bpw drafter, SparseHead 8192, ~14.58/15.92 GiB VRAM (1.34 GiB free)
#
# Env overrides:
#   EXL3_PYTHON       (default python3)
#   EXL3_MODELS_DIR   (default ./models)
#   EXL3_QUANT        (default 3.5bpw; set 3.0bpw for 256K + 6.0bpw drafter + max speed)
#   EXL3_CTX          (default 131072 for 3.5bpw, 262144 for 3.0bpw)
#   EXL3_DRAFT_QUANT  (default 6.0bpw; auto 4.0bpw if 3.5bpw with CTX > 131072)
#   EXL3_SPARSE_HEAD  (default 0 for 3.5bpw, 8192 for 3.0bpw)
#   EXL3_KV_BITS      (default 4)
#   EXL3_TREE_N       (default 16)
#   EXL3_CHUNK        (default 512)
#   EXL3_LORA         (optional PEFT LoRA adapter directory)
#   EXL3_LORA_SCALE   (default 1.0)
#   LLAMA_HOST        (default 127.0.0.1)
#   LLAMA_PORT        (default 8080)
#   EXL3_MODEL, EXL3_DRAFTER
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${EXL3_PYTHON:-python3}"
M="${EXL3_MODELS_DIR:-$ROOT/models}"

QUANT="${EXL3_QUANT:-3.5bpw}"
if [[ "$QUANT" == "3.0bpw" ]]; then
  CTX="${EXL3_CTX:-262144}"
  DRAFT_Q="${EXL3_DRAFT_QUANT:-6.0bpw}"
  SDH="${EXL3_SPARSE_HEAD:-8192}"
else
  CTX="${EXL3_CTX:-131072}"
  if [[ -z "${EXL3_DRAFT_QUANT:-}" ]]; then
    if (( CTX > 131072 )); then
      DRAFT_Q="4.0bpw"
    else
      DRAFT_Q="6.0bpw"
    fi
  else
    DRAFT_Q="$EXL3_DRAFT_QUANT"
  fi
  SDH="${EXL3_SPARSE_HEAD:-0}"
fi

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export EXL3_GEMV_SPLITK_WARPS="${EXL3_GEMV_SPLITK_WARPS:-8}"
export EXL3_GRAPHS="${EXL3_GRAPHS:-0}"
export EXL3_DFLASH2_HOST_CB="${EXL3_DFLASH2_HOST_CB:-1}"

LORA_ARGS=()
if [[ -n "${EXL3_LORA:-}" ]]; then
  LORA_ARGS+=(--lora "$EXL3_LORA" --lora_scale "${EXL3_LORA_SCALE:-1.0}")
fi

exec "$PYTHON" "$ROOT/server/exl3-server.py" \
  -m "${EXL3_MODEL:-$M/Muse-Glimmer-1.5-30B-exl3-SC-$QUANT}" \
  -dm "${EXL3_DRAFTER:-$M/Muse-Glimmer-1.5-30B-assistant-exl3-$DRAFT_Q}" \
  --model_name "muse-glimmer-1.5-30b-exl3-sc-$QUANT" \
  -cs "$CTX" \
  -cq "${EXL3_KV_BITS:-4}" \
  -chunk_size "${EXL3_CHUNK:-512}" \
  --tree_n "${EXL3_TREE_N:-16}" \
  --sparse_head "$SDH" \
  "${LORA_ARGS[@]}" \
  --host "${LLAMA_HOST:-127.0.0.1}" \
  --port "${LLAMA_PORT:-8080}" \
  "$@"
