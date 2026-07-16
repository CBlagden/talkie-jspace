#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-/runpod-volume/venv}"
export HF_HOME="${TALKIE_HF_HOME:-/runpod-volume/.cache/huggingface}"
export TALKIE_LENS_ROOT="${TALKIE_LENS_ROOT:-/runpod-volume/lenses}"

args=(
  --model all
  --checkpoint-every "${CHECKPOINT_EVERY:-8}"
)
if [[ -n "${DIM_BATCH:-}" ]]; then
  args+=(--dim-batch "$DIM_BATCH")
fi

exec "${VENV_DIR}/bin/talkie-fit-lenses" "${args[@]}" "$@"
