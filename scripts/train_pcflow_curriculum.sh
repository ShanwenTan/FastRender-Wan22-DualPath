#!/usr/bin/env bash
# Activate your Python environment first. All defaults are project-relative.
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
python_bin="${PYTHON:-.venv/bin/python}"
if [[ "$python_bin" == .venv/bin/python && ! -x "$python_bin" ]]; then python_bin=python; fi
config="${CONFIG:-configs/train_stage1_p5_rgb.json}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TMPDIR="${TMPDIR:-$project_root/.cache/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$project_root/.cache}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/huggingface}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT="${MASTER_PORT:-29633}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=True
mode="${1:-train}"
case "$mode" in
  train) extra=("${@:2}") ;;
  preflight)
    if [[ "${2:-short}" != short ]]; then
      echo 'This project only preflights the short stage' >&2
      exit 2
    fi
    extra=(--steps "${3:-2}") ;;
  *) echo 'Expected train or preflight [short] [steps]' >&2; exit 2 ;;
esac
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$HF_HOME"
exec "$python_bin" -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node="${NPROC_PER_NODE:-8}" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" --max_restarts=0 \
  train_large.py --config "$config" "$mode" --stage short "${extra[@]}"
