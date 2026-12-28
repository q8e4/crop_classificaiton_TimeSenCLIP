#!/bin/sh
# Run anything inside the pinned image, from the repository root.
#
#   ./run.sh python experiments/kazakhstan/final_metrics.py --seeds 10
#   HEAD_JOBS=4 ./run.sh python experiments/kazakhstan/train_heads.py
#   GPUS=1      ./run.sh python inference/predict.py --help
#   GEE=1       ./run.sh python inference/prepare/gee_export_timeseries.py
#   ./run.sh stack          # library versions baked into the image
#   ./run.sh shell          # interactive shell in /work
#
# Why this exists instead of a docker run line in your shell history. Each of
# these cost a debugging session at least once:
#
#   MSYS_NO_PATHCONV=1  Git Bash rewrites Unix-looking paths in a Windows
#                       program's arguments, so `-w /work` arrives as
#                       "C:/Program Files/Git/work" and the run dies before
#                       python starts.
#   HEAD_JOBS=2         four loky workers plus the parent exceeded the 3.785 GB
#                       the Docker VM gets on this laptop and were SIGKILLed
#                       mid-fold. Two peak at 1.75 GB. Raise it on the server,
#                       not here.
#   no -it when piped   a tty flag kills the container immediately when there
#                       is no terminal, which is every background run.
#   GEE off by default  the Earth Engine token is mounted only when something
#                       needs it, so a training container never holds your
#                       credentials.
#
# Nothing here changes what the code computes. If a result differs between two
# machines, the image is the same by construction and the difference is real.
set -eu

IMAGE=${IMAGE:-timesenclip}
HEAD_JOBS=${HEAD_JOBS:-2}
EE_DIR=${EE_DIR:-$HOME/.config/earthengine}

if [ "$#" -eq 0 ]; then
    sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

case "$1" in
    stack) set -- python stack.py ;;
    shell) set -- /bin/sh ;;
esac

# Positional parameters are rebuilt from the inside out, so every path stays
# quoted even if it contains a space.
set -- "$IMAGE" "$@"

if [ -n "${GEE:-}" ]; then
    if [ ! -d "$EE_DIR" ]; then
        echo "run.sh: GEE=1 but $EE_DIR does not exist." >&2
        echo "        Authenticate on the HOST first: earthengine authenticate" >&2
        exit 1
    fi
    set -- -v "$EE_DIR:/root/.config/earthengine:ro" "$@"
fi

if [ -n "${GPUS:-}" ]; then
    set -- --gpus all "$@"
fi

if [ -t 0 ] && [ -t 1 ]; then
    set -- -it "$@"
fi

set -- --rm \
    --name "${NAME:-tsc-$$}" \
    -v "$PWD:/work" \
    -w /work \
    -e HEAD_JOBS="$HEAD_JOBS" \
    -e PYTHONPATH=/work \
    "$@"

exec env MSYS_NO_PATHCONV=1 docker run "$@"
