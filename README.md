# TimeSenCLIP — crop classification on Kazakh fields

Classifies the crop growing in a field from one year of Sentinel-2, using
[TimeSenCLIP](https://github.com/pallavijain-pj/TimeSenCLIP)
(Jain et al., *ISPRS J. P&RS* 236:99–119, 2026 · [arXiv:2508.11919](https://arxiv.org/abs/2508.11919))
as a **frozen** feature extractor with a small linear head on top.

This repository has been cut down to that one pipeline. The zero-shot path, the
Sen4Map/Europe benchmark work, and the bit-exactness proofs against upstream
were removed; they are in git history on the `census-pipeline` branch.

---

## What the model actually is

TimeSenCLIP takes **one Sentinel-2 pixel** — no spatial patch — observed as
**12 monthly composites across 10 spectral bands**, and maps it into the CLIP
ViT-B/32 embedding space.

| | |
|---|---|
| Input | `(B, 12, 10, 1, 1)` — batch, months, bands, height, width |
| Bands, in this exact order | `B2 B3 B4 B5 B6 B7 B8 B8A B11 B12` |
| Output | `(B, 512)` |
| Parameters | **8.17 M**, frozen (32 MB checkpoint) |
| Architecture | 6-layer transformer encoder, d=512, 8 heads, FFN 256, CLS "time token" |
| Year | 2018 (the positional encoding is calendar-month indexed) |

**The trained part of this project is 2,052 numbers**: `(512 + 1) × 4`. A
`StandardScaler` followed by `LogisticRegression(C=1, class_weight="balanced")`.
Nothing else is learned.

**You do not need a GPU.** A GPU speeds up the encoder and does *nothing* for the
head, whose constraint is RAM, not compute.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python inference/download_weights.py          # → checkpoints/TimeSenCLIP_1x1.ckpt, 32 MB
```

### Docker

```bash
docker build -t timesenclip .                                   # CUDA (3090 / sm_86)

docker build -t timesenclip-cpu \                               # CPU, what produced the numbers
    --build-arg BASE=python:3.11-slim \
    --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
```

`Dockerfile.gee` builds a separate, 2.6 GB-lighter image with only the Earth
Engine client — the export runs server-side at Google and needs no torch.

### Version notes

- **torch ≥ 2.6** flips `torch.load(weights_only=True)`. `load_encoder` handles
  both; a hand-written loader needs `weights_only=False`.
- **numpy 2.x** is fine.
- `torch.cuda.amp.autocast()` **errors on CPU**. This package uses
  `torch.autocast` with an explicit device.

---

## Running it

```bash
# fit the head on labelled fields
python inference/predict.py fit \
    --pixels data/prepared/kz2025_pixels500.h5 \
    --labels data/kz_labels.csv \
    --model  artifacts/kz_head.joblib

# predict
python inference/predict.py predict \
    --pixels data/prepared/kz2025_pixels500.h5 \
    --model  artifacts/kz_head.joblib \
    --out    outputs/predictions.csv \
    --per-pixel outputs/predictions_pixels.csv
```

`fit` prints an in-sample report. It is near-perfect and **meaningless** — it is
printed only to confirm the fit converged. For honest numbers use
`experiments/kazakhstan/final_metrics.py`.

Details of the call chain, stage by stage, are in
[`inference/README.md`](inference/README.md).

---

## Preparing a dataset

Field boundaries and the crop survey are real data from working farms, so they
are not published. [`data/README.md`](data/README.md) gives the layout every
script expects. Two chains, both starting from polygons:

**500 pixels per field** — the reference run:

```
shapefiles → inference/prepare/shapefiles_to_points.py
           → Earth Engine: inference/prepare/gee_export_timeseries.js
           → inference/prepare/make_pixel_dataset.py
```

**Every interior pixel** — the census, 1,615,363 pixels over 215 fields:

```
the same GeoJSON → Earth Engine: inference/prepare/gee_export_allpixels.js
                   queued by     inference/prepare/gee_export_allpixels.py
                 → inference/prepare/make_pixel_dataset_wide.py
```

Labels for either come from `inference/prepare/parse_field_labels.py`, which
joins the survey `.docx` to polygons **spatially**, not by row order.

> Two traps in the census export, both documented in the scripts. The stride
> lattice is computed in **EPSG:3857**, so `STRIDE = 3` at 51°N gives
> 3 × 10 × cos(51°) = **18.9 m** on the ground, not 30 m. And
> `sample(dropNulls: false)` returns an all-null row for every pixel the lattice
> removed — **12,922,904 of 14,538,267 rows, 88.9 %**. Those must be dropped
> before the HDF5, or each becomes a pixel of 120 ones that outvotes the real
> pixels in every field mean.

---

## Does it work?

198 labelled fields of 215: wheat 161, flax 17, fallow land 14, barley 6.
Classes with fewer than 5 fields are dropped.

2 km spatially-grouped 5-fold protocol, 10 seeds, **pooled** out-of-fold:

| | 2 km CV | **N↔S 61 km** | accuracy |
|---|---:|---:|---:|
| always majority class | 22.4 | 22.4 | 81.3 % |
| zero-shot, the paper's method | **17.1** | — | 12.4 % |
| probe on field-mean embeddings | 54.7 ±0.7 | **53.7** | 66.2 % |
| **probe on pixels + `StandardScaler`, C=1** | **69.8 ±2.4** | **58.1** | 89.9 % |
| same, C=10 — **withdrawn** | 72.8 ±2.5 | 55.9 | 92.9 % |
| wheat-vs-other binary | **81.7 ±1.0** | — | 88.4 % |

> **Two numbers, not one.** The CV column estimates performance on new fields
> *interleaved* with the surveyed ones. The N↔S column is the same models across
> a real ~61 km gap, and it is **11.7 pp lower**. The gain from pixel-training is
> +15.2 pp under CV but only **+4.4 pp across the gap**. `C=10` looked best under
> CV and is worst across the gap, so it is withdrawn. Barley recall across the
> gap: 100 % for the field-mean probe, **0 %** for both scaled ones.

> **The protocol is the whole ballgame.** Evaluated with plain `StratifiedKFold`
> over pixels — so a field's pixels sit in both train and test — an MLP scores a
> **perfect 100.0 %** macro-F1. Its honest score is 65.7 %.

Two things to keep in mind before reading anything else:

- **`mean(model(x)) ≠ model(mean(x))`.** Averaging pixels before the encoder
  instead of averaging probabilities after costs about 7 points.
- **Seed-to-seed sd is 3.6 points**, and the pixel draw adds 1.7 — about 4.0
  combined. A difference smaller than that is not a result.

Full evidence and every open caveat:
[`docs/RESULTS.md`](docs/RESULTS.md),
[`docs/HONEST_ASSESSMENT.md`](docs/HONEST_ASSESSMENT.md),
[`docs/HEADS_REPORT.md`](docs/HEADS_REPORT.md).

### The pixel census

Classifying every pixel instead of 500 random ones scored **field macro-F1 77.4,
accuracy 92.9 %, pixel macro-F1 63.7** — against 72.1 at the same seed for the
500-pixel run. That is **+5.3 against a difference-of-two-single-runs sd of
about 5.1**, so it is roughly one standard deviation and currently
indistinguishable from noise. Error bars first; see
[`docs/CENSUS_STATUS_RU.md`](docs/CENSUS_STATUS_RU.md).

What the census *did* establish, in
[`server/embedding_analysis.ipynb`](server/embedding_analysis.ipynb): embedding
variance is **59.7 % field identity against 10.3 % crop**, and leave-one-field-out
nearest class centroid scores **65.2 %** — *below* the 81.3 % majority baseline —
while the linear head reaches 89.9 %. The crop signal is real but it does not
live in the directions of greatest variance, which is why distance-to-centroid
loses to a fitted head by 25 points.

---

## Layout

Run every script **from the repository root** — they resolve the package
relative to themselves, but data paths are relative to the working directory.

```
timesenclip/     the frozen model: encoder + preprocessing
inference/       predict.py + prepare/ (getting pixels into HDF5)
experiments/     kazakhstan/ — the protocol, metrics, robustness, viz
server/          embedding_analysis.ipynb, the geometry work
docs/            4 documents
viz/             akmola.html + serve.py, the result page
data/            inputs — gitignored, not published
outputs/         results — gitignored
checkpoints/     the 32 MB checkpoint — fetched, not committed
artifacts/       fitted heads and the 3.1 GB embedding cache — gitignored
```

---

## Citation

```bibtex
@article{jain2026timesenclip,
  title   = {TimeSenCLIP: A time series vision--language model for remote sensing},
  author  = {Jain, Pallavi and Marcos, Diego and Ienco, Dino and
             Interdonato, Roberto and Berchoux, Tristan},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  volume  = {236}, pages = {99--119}, year = {2026}, publisher = {Elsevier}
}
```

Model weights: CC-BY-4.0. Sen4Map: MIT.
