#!/bin/bash
# Convert Qwen3.5-0.8B (hybrid GatedDeltaNet + full-attention, with MTP head) to MNN format.
# prompt.md task 2. MTP export is automatic: the qwen3_5 mapper loads the MTP head and
# llmexport.py emits mtp.mnn + mtp_final_layernorm.mnn + mtp_embedding_layernorm.mnn when present.
#
# Quant config matches the verified model_fixnorm export: 4-bit weight/HQQ, 64-wide blocks,
# symmetric, separate embedding, transformer fused (fuse_* / transformer_c4 default on).
#
# Usage:
#   ./export_qwen3_5_mtp.sh [SRC_MODEL] [DST_DIR]
#
# Env overrides:
#   MNN_ROOT   default: repo root (parent of scripts/)
#   PY         default python3
set -euo pipefail

MNN_ROOT="${MNN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SRC="${1:-/workspace/models/Qwen3.5-0.8B}"
DST="${2:-$MNN_ROOT/../models/Qwen3.5-0.8B-mnn-mtp}"
# Needs torch + onnx + transformers; env_MNN conda env has all three on this workstation.
PY="${PY:-python3}"
[ -x /workspace/software/miniconda3/envs/env_MNN/bin/python ] && PY=/workspace/software/miniconda3/envs/env_MNN/bin/python
MNNCONVERT="${MNNCONVERT:-$MNN_ROOT/build/MNNConvert}"

if [ ! -d "$SRC" ]; then
  echo "[export] source model not found: $SRC" >&2
  exit 1
fi
if [ ! -x "$MNNCONVERT" ]; then
  echo "[export] MNNConvert not found at $MNNCONVERT; build it first (cmake -DMNN_BUILD_CONVERTER=ON)." >&2
  exit 1
fi

mkdir -p "$DST"
cd "$MNN_ROOT/transformers/llm/export"

PYTHONNOUSERSITE=1 "$PY" llmexport.py \
  --path "$SRC" \
  --export mnn \
  --dst_path "$DST" \
  --quant_bit 4 --quant_block 64 \
  --lm_quant_bit 4 --lm_quant_block 64 \
  --hqq \
  --sym \
  --seperate_embed \
  --mnnconvert "$MNNCONVERT"

echo "[export] done. MTP-aware model written to $DST (look for mtp.mnn)"