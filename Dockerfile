# TimeSenCLIP inference image.
#
# GPU build (RTX 3090 / sm_86 and anything newer):
#   docker build -t timesenclip .
#   docker run --rm --gpus all -v "$PWD:/work" -w /work timesenclip \
#       python experiments/europe/infer.py --input data/prepared/test_1x1.h5 --taxonomy lc
#
# CPU-only build (the model is 8M params -- this is genuinely fast enough):
#   docker build -t timesenclip --build-arg BASE=python:3.11-slim \
#                               --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .

ARG BASE=pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
FROM ${BASE}

ARG TORCH_INDEX=""
ARG WITH_CLIP=1

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CLIP_CACHE=/opt/clip_cache

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /work

COPY requirements.txt requirements-clip.txt ./

# torch comes with the CUDA base image; TORCH_INDEX only matters for CPU builds.
RUN if [ -n "$TORCH_INDEX" ]; then \
        pip install --no-cache-dir torch torchvision --index-url "$TORCH_INDEX"; \
    fi \
 && pip install --no-cache-dir -r requirements.txt

RUN if [ "$WITH_CLIP" = "1" ]; then \
        pip install --no-cache-dir torchvision ftfy regex \
            git+https://github.com/openai/CLIP.git ; \
    fi

# Pre-stage the CLIP backbone so the image runs offline.
RUN if [ "$WITH_CLIP" = "1" ]; then \
        mkdir -p "$CLIP_CACHE" && \
        curl -fsSL -o "$CLIP_CACHE/ViT-B-32.pt" \
        "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt" ; \
    fi

COPY timesenclip/ ./timesenclip/
# scripts/ was split into inference/ and experiments/ in commit 001c3e0
# ("restructure"); this COPY still named the old path and broke the build.
# Baking them in only matters when the image runs WITHOUT -v "$PWD:/work";
# with the mount the working tree shadows these anyway.
COPY inference/ ./inference/
COPY experiments/ ./experiments/

ENV PYTHONPATH=/work

CMD ["python", "experiments/setup/smoke_test.py"]
