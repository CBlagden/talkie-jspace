# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/runpod-volume/.cache/huggingface \
    TALKIE_LENS_ROOT=/runpod-volume/lenses

RUN apt-get update \
    && apt-get install -y --no-install-recommends git python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# PyTorch publishes CUDA 12.8 wheels at this index.  The remaining packages,
# including the commit-pinned Jacobian Lens, come from requirements.txt.
RUN python3 -m pip install --break-system-packages \
      --extra-index-url https://download.pytorch.org/whl/cu128 \
      -r requirements.txt \
    && python3 -m pip install --break-system-packages --no-deps .

CMD ["python3", "-m", "talkie_jspace.worker"]
