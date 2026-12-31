#!/usr/bin/env bash
# Download the pinned MiniMax H3 checkpoint (FL2VA + Ref2VA partitions, ~200 GB) and both Veda predictors.
# Usage: H3_MODEL_ROOT=/srv/h3/models scripts/download-models.sh
# In mainland China: export HF_ENDPOINT=https://hf-mirror.com first. Re-running resumes partial downloads.
set -euo pipefail

models="${H3_MODEL_ROOT:?Set H3_MODEL_ROOT, for example /srv/h3/models}"
tools="$models/.hf-cli"
mkdir -p "$models"
if [[ ! -x "$tools/bin/python" ]]; then
  python3 -m venv "$tools"
fi
"$tools/bin/python" -m pip install 'huggingface_hub==2.9.0'
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30

# Base model: HF cache layout under $models (snapshot path is referenced by config/demo.json).
"$tools/bin/hf" download MiniMaxAI/MiniMax-H3 --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include "FL2VA/*" --include "Ref2VA/*" --include "model_index.json" --cache-dir "$models"

# Veda predictors (general T2VA bundle and R2VA preview bundle), verified by SHA-256.
fetch_predictor() {
  local repository=$1 revision=$2 sha=$3 file=$4
  shift 3
  local target="$models/veda/$revision"
  mkdir -p "$target"
  "$tools/bin/hf" download "$repository" "$@" --revision "$revision" --local-dir "$target"
  echo "$sha  $target/$file" | sha256sum --check
}
fetch_predictor Veda-Sparse/Minimax-H3-T2VA-Veda-8NFE-600Step-Preview 76f202874608115408d73280be9531c4ab888242 \
  2a8d8845c5342756a2781e8e69563940e4bb573c9a40ebb534915ff8fd76573a \
  minimax_h3_t2va_veda_8nfe_600step_preview_fp8.safetensors
fetch_predictor Veda-Sparse/Minimax-H3-R2VA-Veda-Preview 1598b407905b7c0af85aa0c13acdfa6f01ff2982 \
  23edace948693772be33d5cc945d302d2b037a29bd44bd57071bfbdd8b02517d \
  minimax_h3_r2va_veda_preview_fp8.safetensors config.json
echo "Models ready under $models"
