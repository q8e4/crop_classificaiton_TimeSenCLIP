# The one image. Everything in this repository runs inside it: the encoder, the
# heads, the metrics, the Earth Engine export and the analysis notebook.
#
# There used to be three (timesenclip, tsclip-cpu, tsclip-gee, 5.2 GB between
# them) and each had to be remembered separately. One image with pinned
# dependencies is the whole point: a number produced here can be reproduced
# here, and `pip list` is not a variable.
#
# Build, laptop (CPU). The model is 8M parameters; this is genuinely fast
# enough, and a GPU does nothing at all for the sklearn head:
#
#   docker build -t timesenclip \
#       --build-arg BASE=python:3.11-slim \
#       --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
#
# Build, server (RTX 3090 / sm_86 and newer) -- same file, same pins, CUDA base:
#
#   docker build -t timesenclip .
#
# Then use ./run.sh rather than typing docker run by hand. It fixes the mount,
# the working directory, HEAD_JOBS, --gpus, the Earth Engine credential mount,
# and the MSYS_NO_PATHCONV trap that otherwise turns -w /work into
# "C:/Program Files/Git/work" under Git Bash:
#
#   ./run.sh python experiments/kazakhstan/final_metrics.py --seeds 10
#   ./run.sh stack          # what versions is this image actually running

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

# What this image actually resolved to, baked in at build time. Every result
# file records the same fields, so a number can always be matched back to the
# stack that produced it -- the thing that cost a day of archaeology when the
# December figures turned out to be 7.5 points pessimistic for no reason
# visible in the code.
COPY stack.py ./
RUN mkdir -p /opt && python stack.py > /opt/stack.txt && cat /opt/stack.txt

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
