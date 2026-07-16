#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-/runpod-volume/venv}"
APP_DIR="${APP_DIR:-/runpod-volume/talkie-jspace-backend}"
export HF_HOME="${TALKIE_HF_HOME:-/runpod-volume/.cache/huggingface}"
export TALKIE_LENS_ROOT="${TALKIE_LENS_ROOT:-/runpod-volume/lenses}"
export MAX_ANALYSIS_TOKENS="${MAX_ANALYSIS_TOKENS:-128}"

# Prefer the release source mounted on the network volume over any older copy
# installed in the persistent venv. This makes an atomic APP_DIR swap take
# effect when RunPod starts a fresh worker.
export PYTHONPATH="${APP_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# Invoke the relocatable venv interpreter directly. Console-script shebangs
# record the path used when the venv was created (the Pod mounts this volume at
# /workspace, while Serverless mounts it at /runpod-volume).
exec "${VENV_DIR}/bin/python" -m talkie_jspace.worker
