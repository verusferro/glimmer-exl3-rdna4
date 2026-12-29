#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
EXL3_DIR="${EXL3_DIR:-$ROOT/exllamav3}"
EXL3_COMMIT="4a6d9e2"
ARCH="${PYTORCH_ROCM_ARCH:-gfx1201}"

echo "==> Using Python: $PYTHON"
"$PYTHON" -c "import torch; print('PyTorch:', torch.__version__, 'HIP:', torch.version.hip)"

if [[ ! -d "$EXL3_DIR/.git" ]]; then
  echo "==> Cloning turboderp-org/exllamav3 @ $EXL3_COMMIT into $EXL3_DIR"
  git clone --no-checkout https://github.com/turboderp-org/exllamav3.git "$EXL3_DIR"
  git -C "$EXL3_DIR" checkout "$EXL3_COMMIT"
else
  echo "==> Existing repo found at $EXL3_DIR (skipping clone)"
fi

echo "==> Applying RDNA4 WMMA + DFlash-2 tree patch"
if git -C "$EXL3_DIR" apply --check "$ROOT/patches/exllamav3-rdna4-dflash2-tree.patch" 2>/dev/null; then
  git -C "$EXL3_DIR" apply "$ROOT/patches/exllamav3-rdna4-dflash2-tree.patch"
elif git -C "$EXL3_DIR" apply --reverse --check "$ROOT/patches/exllamav3-rdna4-dflash2-tree.patch" 2>/dev/null; then
  echo "    (Patch already applied)"
else
  echo "ERROR: $EXL3_DIR has an older version of this patch or other edits." >&2
  echo "       Move it aside and rerun install.sh to get a clean, patched copy." >&2
  exit 1
fi

echo "==> Installing spec_tree wrapper & compiling libspec_tree.so"
cp "$ROOT/exllamav3_extras/spec_tree.py" "$EXL3_DIR/exllamav3/util/"
cp "$ROOT/exllamav3_extras/spec_tree_c.cpp" "$EXL3_DIR/exllamav3/util/"
mkdir -p "$EXL3_DIR/exllamav3/util/spec_tree_shim"
cp "$ROOT/exllamav3_extras/spec_tree_shim/llama.h" "$EXL3_DIR/exllamav3/util/spec_tree_shim/"

g++ -O3 -shared -fPIC -std=c++17 \
  -I"$ROOT/exllamav3_extras/spec_tree_shim" \
  -I"$ROOT/exllamav3_extras/glimmer_turbo_spec_tree" \
  "$ROOT/exllamav3_extras/glimmer_turbo_spec_tree/spec-tree.cpp" \
  "$ROOT/exllamav3_extras/spec_tree_c.cpp" \
  -o "$EXL3_DIR/exllamav3/util/libspec_tree.so"

echo "==> Building & installing exllamav3 (PYTORCH_ROCM_ARCH=$ARCH)"
export PYTORCH_ROCM_ARCH="$ARCH"
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"
(cd "$EXL3_DIR" && "$PYTHON" setup.py build_ext --inplace && "$PYTHON" -m pip install --no-build-isolation --no-deps -e .)

echo "==> Installing server dependencies (fastapi, uvicorn)"
"$PYTHON" -m pip install -q fastapi uvicorn

echo "==> Done! Launch the server with:"
echo "    EXL3_PYTHON=\"$PYTHON\" EXL3_MODELS_DIR=./models ./run-glimmer-exl3.sh"
