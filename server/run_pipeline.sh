#!/usr/bin/env bash
# The whole census run, in the order the plan has it.
#
#   stage 2   every pixel -> a 512-d vector          GPU, minutes
#   stage 3+4 five heads, out-of-fold, honest metrics CPU, RAM-bound
#   stage 5a  per-field PNGs the page will draw       CPU
#
# Stage numbering matches the plan. Stage 1 (the GEE export) happened on
# the laptop; its output is data/prepared/kz2025_allpx_s3.h5.
#
#     bash server/run_pipeline.sh                 # auto-size --fit-sample
#     FIT_SAMPLE=0 bash server/run_pipeline.sh    # every pixel -- SLOW, see below
#     bash server/run_pipeline.sh --stage 34      # skip the encoder
#
# Safe to re-run: stage 2 is skipped when the cache is already complete.
set -euo pipefail

cd "$(dirname "$(dirname "$(readlink -f "$0")")")"
[[ -d timesenclip ]] || { echo "error: not at the repository root" >&2; exit 1; }
[[ -n "${VIRTUAL_ENV:-}" ]] || { echo "error: activate the venv first: source .venv/bin/activate" >&2; exit 1; }

PIXELS="data/prepared/kz2025_allpx_s3.h5"
CACHE="artifacts/emb_allpx_s3.npy"
OUTDIR="outputs/viz_raster"
STAGE="all"
[[ "${1:-}" == "--stage" ]] && STAGE="${2:?--stage needs a value: 2, 34, or all}"

mkdir -p artifacts outputs

# ── how many rows should the head train on? ─────────────────────────────────
# RAM is the easy constraint: ~16 bytes per row per feature at 512 features
# (float32 matrix + scaler copy + lbfgs float64 copy, all live at once), so a
# 78 GiB machine can hold every pixel.
#
# TIME is the binding one, and this ladder used to ignore it. lbfgs is memory
# BANDWIDTH bound at this size, not FLOP bound: each iteration streams the
# float64 matrix twice, which at 1.2 M rows is ~10 GB per iteration, about a
# second. With max_iter=5000 that is up to 90 min per fold and 7 h for five.
# A 78 GiB server picked --fit-sample 0 and ran for 9 hours. Hence the cap.
#
# Accuracy does not pay for the extra rows anyway: F(k) = 74.39 - 16.97/sqrt(k)
# plateaus near k = 100 pixels per field, and 400,000 rows is already ~2,000
# per field. Raise it only to reproduce an earlier run.
if [[ -z "${FIT_SAMPLE:-}" ]]; then
    gib=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
    if   [[ "$gib" -ge 32 ]]; then FIT_SAMPLE=400000
    elif [[ "$gib" -ge 16 ]]; then FIT_SAMPLE=300000
    elif [[ "$gib" -ge  8 ]]; then FIT_SAMPLE=150000
    else                           FIT_SAMPLE=40000
    fi
    echo "==> ${gib} GiB RAM -> --fit-sample ${FIT_SAMPLE}"
    echo "    (capped by TIME, not memory; FIT_SAMPLE=0 forces every pixel)"
fi

# ── stage 2: the encoder ────────────────────────────────────────────────────
# predict.py fit both builds the cache and fits a head on ALL data. That head
# is a smoke test, not a result -- its metrics are 1.000 by construction and
# the page never loads it. --fit-sample 50000 keeps that part cheap.
if [[ "$STAGE" == "all" || "$STAGE" == "2" ]]; then
    REUSE=""
    if [[ -f "$CACHE" ]]; then
        echo "==> $CACHE exists ($(du -h "$CACHE" | cut -f1)); reusing it"
        echo "    (predict.py checks the row count and the zero tail itself)"
        REUSE="--reuse-embed-cache"
    fi
    echo "==> stage 2: encoding pixels"
    time python -u inference/predict.py fit \
        --pixels     "$PIXELS" \
        --labels     data/kz_labels.csv \
        --embed-cache "$CACHE" $REUSE \
        --model      artifacts/kz_head_allpx.joblib \
        --fit-sample 50000
fi

# ── stages 3+4+5a: folds, metrics, rasters ──────────────────────────────────
if [[ "$STAGE" == "all" || "$STAGE" == "34" ]]; then
    echo "==> stages 3+4: five heads, out-of-fold; then the PNGs"
    time python -u experiments/kazakhstan/export_viz_raster.py \
        --pixels      "$PIXELS" \
        --cache       "$CACHE" \
        --outdir      "$OUTDIR" \
        --fit-sample  "$FIT_SAMPLE" \
        --colour-cache outputs/viz_colour.npz
fi

echo
echo "==> finished. Results:"
echo "    $OUTDIR/fields.json        metrics + geo bounds"
echo "    $OUTDIR/*_atlas.png        median RGB | prediction | truth"
echo "    $OUTDIR/*_months.png       twelve monthly panels"
[[ -d "$OUTDIR" ]] && echo "    $(find "$OUTDIR" -name '*.png' | wc -l) PNGs, $(du -sh "$OUTDIR" | cut -f1) total"
echo
echo "Copy $OUTDIR back to the laptop and the page can be built from it."
