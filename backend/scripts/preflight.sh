#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/runpod-volume/talkie-jspace-backend}"
VENV_DIR="${VENV_DIR:-/runpod-volume/venv}"

cd "$APP_DIR"
source "$VENV_DIR/bin/activate"
export HF_HOME="${TALKIE_HF_HOME:-/runpod-volume/.cache/huggingface}"
export TALKIE_LENS_ROOT="${TALKIE_LENS_ROOT:-/runpod-volume/lenses}"

args=()
if [[ -n "${DIM_BATCH:-}" ]]; then
  args+=(--dim-batch "$DIM_BATCH")
fi

exec python -m talkie_jspace.preflight "${args[@]}" "$@"
