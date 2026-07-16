#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/runpod-volume/talkie-jspace-backend}"
VENV_DIR="${VENV_DIR:-/runpod-volume/venv}"

if [[ ! -f "${APP_DIR}/pyproject.toml" ]]; then
  echo "Talkie J-Space backend is missing at ${APP_DIR}" >&2
  exit 1
fi

python3 -m venv --system-site-packages "${VENV_DIR}"
"${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
"${VENV_DIR}/bin/python" -m pip install -r "${APP_DIR}/requirements.txt"
"${VENV_DIR}/bin/python" -m pip install --no-deps "${APP_DIR}"

"${VENV_DIR}/bin/python" - <<'PY'
import torch
import transformers

print(f"torch={torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
print(f"transformers={transformers.__version__}")
PY

