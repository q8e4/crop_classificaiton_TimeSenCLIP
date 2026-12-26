#!/usr/bin/env bash
# Build .venv, install dependencies, register a Jupyter kernel.
#
# Run from the REPOSITORY ROOT, not from server/:
#     bash server/setup.sh
#
# Idempotent: re-running upgrades in place and does not rebuild the venv.
set -euo pipefail

VENV="${VENV:-.venv}"
KERNEL_NAME="${KERNEL_NAME:-timesenclip}"
KERNEL_LABEL="${KERNEL_LABEL:-TimeSenCLIP (venv)}"

if [[ ! -d timesenclip || ! -d inference ]]; then
    echo "error: run this from the repository root (timesenclip/ and inference/ must be here)" >&2
    exit 1
fi

# ── 1. interpreter ──────────────────────────────────────────────────────────
PY=""
for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
        ver=$("$cand" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
        major=${ver%%.*}; minor=${ver##*.}
        if [[ "$major" -eq 3 && "$minor" -ge 10 ]]; then PY="$cand"; break; fi
    fi
done
[[ -n "$PY" ]] || { echo "error: need Python >= 3.10, found none" >&2; exit 1; }
echo "==> interpreter: $PY ($("$PY" --version 2>&1))"

# ── 2. venv ─────────────────────────────────────────────────────────────────
if [[ -d "$VENV" ]]; then
    echo "==> $VENV already exists, reusing it"
else
    echo "==> creating $VENV"
    "$PY" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel >/dev/null
echo "==> pip $(pip --version | cut -d' ' -f2)"

# ── 3. torch ────────────────────────────────────────────────────────────────
# The CUDA wheel is large. On Linux x86_64 the default PyPI wheel already
# bundles CUDA, so no extra index is needed for an RTX 3090 (sm_86). Override
# with TORCH_INDEX=https://download.pytorch.org/whl/cu124 if the driver is old.
if python -c 'import torch' 2>/dev/null; then
    echo "==> torch $(python -c 'import torch; print(torch.__version__)') already installed"
else
    echo "==> installing torch -- this downloads roughly 2.5 GB"
    if [[ -n "${TORCH_INDEX:-}" ]]; then
        pip install "torch>=2.2,<2.9" --index-url "$TORCH_INDEX"
    else
        pip install "torch>=2.2,<2.9"
    fi
fi

# ── 4. everything else ──────────────────────────────────────────────────────
echo "==> installing the rest (small)"
pip install -r server/requirements-server.txt

# ── 5. Jupyter kernel ───────────────────────────────────────────────────────
# --user, so no root and no system-wide kernelspec. Removing the venv later
# leaves a dead kernel entry; `jupyter kernelspec remove timesenclip` clears it.
echo "==> registering Jupyter kernel '$KERNEL_NAME'"
python -m ipykernel install --user --name "$KERNEL_NAME" --display-name "$KERNEL_LABEL"

echo
echo "==> done. Verify with:"
echo "      source $VENV/bin/activate && python server/check_env.py"
