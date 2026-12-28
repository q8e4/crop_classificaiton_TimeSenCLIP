# TimeSenCLIP inference image.
#
# GPU build (RTX 3090 / sm_86 and anything newer):
#   docker build -t timesenclip .
#   docker run --rm --gpus all -v "$PWD:/work" -w /work timesenclip \
#       python inference/predict.py --help
#
# CPU-only build (the model is 8M params -- this is genuinely fast enough):
#   docker build -t timesenclip --build-arg BASE=python:3.11-slim \
#                               --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
#
# A GPU helps the ENCODER and does nothing at all for the sklearn head, whose
# constraint is RAM, not compute.

ARG BASE=pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
FROM ${BASE}

ARG TORCH_INDEX=""

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /work

COPY requirements.txt ./

# torch comes with the CUDA base image; TORCH_INDEX only matters for CPU builds.
#
# This pin must stay EQUAL to requirements.txt's torch pin, and torchvision
# has to stay out. If this line resolves to any other version, the next pip
# "fixes" the mismatch by fetching the pinned torch from PyPI -- the default
# CUDA wheel, ~2.5 GB, on a build whose whole point was to avoid it. That is
# why it is a bare `==` and not a range: a range here resolves to the newest
# matching wheel, which drifts away from the pin as soon as one is released.
# No code here imports torchvision (only the upstream clone under repo/ does).
RUN if [ -n "$TORCH_INDEX" ]; then \
        pip install --no-cache-dir "torch==2.8.0" --index-url "$TORCH_INDEX"; \
    fi \
 && pip install --no-cache-dir -r requirements.txt

# No CLIP here any more. It was needed only to build the text classifiers for
# zero-shot, which this repository no longer contains -- zero-shot scored at or
# below the majority baseline, so the path was dropped. Removing it also drops
# the 354 MB ViT-B/32 backbone the image used to pre-stage.

COPY timesenclip/ ./timesenclip/
# Baking these in only matters when the image runs WITHOUT -v "$PWD:/work";
# with the mount the working tree shadows them anyway.
COPY inference/ ./inference/
COPY experiments/ ./experiments/

ENV PYTHONPATH=/work

CMD ["python", "inference/predict.py", "--help"]
