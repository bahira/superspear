#!/usr/bin/env bash
set -euo pipefail

# DGX Spark (NVIDIA GB10, sm_121) one-shot CUDA benchmark runner for bahira/superspear.
# Mirrors the xeno-serve-bench / xeno-arch VRAM guard and PTX fallback conventions.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MAX_VRAM_MIB="${MAX_VRAM_MIB:-256}"
HEADROOM_MIB="${HEADROOM_MIB:-128}"
REPS="${REPS:-10}"
ALLOC="${ALLOC:-both}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_JSON="${1:-results/gb10_spear_receipt_${STAMP}.json}"
mkdir -p "$(dirname "$OUT_JSON")"

echo "=== SPEAR DGX Spark (GB10 sm_121) CUDA Bench ==="
echo "Host: $(uname -m) | $(uname -sr)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.used,memory.free,memory.total,driver_version --format=csv,noheader
    CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ')"
else
    echo "ERROR: nvidia-smi not found (run on DGX Spark GB10 or a CUDA host)" >&2
    exit 1
fi

NVCC="${NVCC:-}"
if [ -z "$NVCC" ]; then
    if command -v nvcc >/dev/null 2>&1; then
        NVCC="$(command -v nvcc)"
    else
        for cand in /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
            if [ -x "$cand" ]; then NVCC="$cand"; break; fi
        done
    fi
fi
if [ -z "$NVCC" ]; then
    echo "ERROR: nvcc not found in PATH or /usr/local/cuda*/bin (set NVCC=/path/to/nvcc)" >&2
    exit 1
fi
echo "Using NVCC: $NVCC"
"$NVCC" --version | head -n4

BIN="/tmp/spear_gb10_bench"
if [ -n "$CC" ] && "$NVCC" -O3 -std=c++17 -arch="sm_${CC}" -Xcompiler -Wall,-Wextra cuda/spear_gb10_bench.cu -o "$BIN" 2>/dev/null; then
    echo "Compiled with -arch=sm_${CC}"
elif "$NVCC" -O3 -std=c++17 -arch=native -Xcompiler -Wall,-Wextra cuda/spear_gb10_bench.cu -o "$BIN" 2>/dev/null; then
    echo "Compiled with -arch=native"
else
    echo "Fallback: PTX compute_90 forward-compatible build"
    "$NVCC" -O3 -std=c++17 -gencode arch=compute_90,code=compute_90 -Xcompiler -Wall,-Wextra cuda/spear_gb10_bench.cu -o "$BIN"
fi

"$BIN" --json \
    --max-vram-mib "$MAX_VRAM_MIB" \
    --headroom-mib "$HEADROOM_MIB" \
    --reps "$REPS" \
    --alloc "$ALLOC" > "$OUT_JSON"

echo "Saved JSON receipt: $OUT_JSON"
python3 scripts/eval-gb10-receipt.py "$OUT_JSON"
