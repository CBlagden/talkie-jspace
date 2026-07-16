#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-/runpod-volume/venv}"
export TALKIE_LENS_ROOT="${TALKIE_LENS_ROOT:-/runpod-volume/lenses}"

exec "${VENV_DIR}/bin/talkie-publish-hf" \
  --namespace "${HF_NAMESPACE:-agamemnon}" \
  --model all \
  "$@"

