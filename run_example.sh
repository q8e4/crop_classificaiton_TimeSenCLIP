#!/usr/bin/env bash
# End-to-end worked example: download -> prepare -> infer -> sweep.
#
# Uses Malta (354 MB, the smallest Sen4Map country file) so it finishes in a few
# minutes on any machine. Swap in another country, or train_val_test/test.h5,
# once you have seen it work.
set -euo pipefail

cd "$(dirname "$0")"

echo "== 1/5  model weights (32 MB) =============================="
python inference/download_weights.py

echo
echo "== 2/5  self-check, no data needed ========================="
python experiments/setup/smoke_test.py

echo
echo "== 3/5  sample data (354 MB) ==============================="
mkdir -p data/raw
if [ ! -f data/raw/Malta.h5 ]; then
    wget -q --show-progress \
        https://datapub.fz-juelich.de/sen4map/country-wise/Malta.h5 \
        -O data/raw/Malta.h5
else
    echo "   data/raw/Malta.h5 already present"
fi

echo
echo "== 4/5  prepare: 354 MB raw -> ~0.1 MB of pixel series ====="
python experiments/europe/prepare_sen4map.py \
    --input  data/raw/Malta.h5 \
    --output data/prepared/malta_1x1.h5 \
    --workers 4 --overwrite

echo
echo "== 5/5  zero-shot inference ================================"
for tax in lc lu crop; do
    python experiments/europe/infer.py \
        --input data/prepared/malta_1x1.h5 \
        --taxonomy "$tax" \
        --tag "malta_$tax"
    echo
done

echo "== prompt-bank sweep (land cover) =========================="
python experiments/europe/sweep.py \
    --input data/prepared/malta_1x1.h5 \
    --taxonomy lc --time-frames 12 4 1 \
    --out outputs/sweep_malta_lc.json

echo
echo "Done. Predictions and metrics are in outputs/."
echo "Raw data is no longer needed:  rm data/raw/Malta.h5"
