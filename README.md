# TimeSenCLIP — crop classification on Kazakh fields

Classifies the crop growing in a field from one year of Sentinel-2, using
[TimeSenCLIP](https://github.com/pallavijain-pj/TimeSenCLIP)
(Jain et al., *ISPRS J. P&RS* 236:99–119, 2026 · [arXiv:2508.11919](https://arxiv.org/abs/2508.11919))
as a **frozen** feature extractor with a small linear head on top.

The repository holds that one pipeline. The zero-shot path, the Sen4Map/Europe
benchmark and the bit-exactness proofs are in git history on the
`census-pipeline` branch. Files cut later sit in `_attic/` at their original
relative paths — demoted, not deleted; `git checkout pre-cleanup-2 -- <path>`
restores any of them.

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
`StandardScaler` followed by `LogisticRegression(class_weight="balanced")`.
Nothing else is learned.

**You do not need a GPU.** A GPU speeds up the encoder and does *nothing* for the
head, whose constraint is RAM, not compute.

---

## Install

One image runs everything here — encoder, heads, metrics, the Earth Engine
export and the notebook. There used to be three, 5.2 GB between them, and
remembering which one a number came from is exactly how a 7.5-point library
artefact went unnoticed for a month (see
[`docs/RESULTS.md` §9](docs/RESULTS.md)).

```bash
docker build -t timesenclip \
    --build-arg BASE=python:3.11-slim \
    --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .   # laptop

docker build -t timesenclip .                                        # server, CUDA
```

Same file, same pins, two bases. Then use `./run.sh` instead of typing
`docker run` by hand:

```bash
./run.sh python experiments/kazakhstan/final_metrics.py --seeds 10
HEAD_JOBS=4 ./run.sh python experiments/kazakhstan/train_heads.py
GPUS=1      ./run.sh python inference/predict.py --help
GEE=1       ./run.sh python inference/prepare/gee_export_timeseries.py
./run.sh stack          # the library versions baked into the image
```

`run.sh` fixes the mount, the working directory, `HEAD_JOBS`, `--gpus`, the
Earth Engine credential mount (off unless `GEE=1`, so a training container
never holds your token) and `MSYS_NO_PATHCONV=1`, without which Git Bash
rewrites `-w /work` into `C:/Program Files/Git/work` and the run dies before
python starts.

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python inference/download_weights.py          # → checkpoints/TimeSenCLIP_1x1.ckpt, 32 MB
```

### Version notes

Dependencies are **pinned, and the pins are load-bearing** — `requirements.txt`
explains which ones and why. Beyond that:

- **torch ≥ 2.6** flips `torch.load(weights_only=True)`. `load_encoder` handles
  both; a hand-written loader needs `weights_only=False`.
- `torch.cuda.amp.autocast()` **errors on CPU**. This package uses
  `torch.autocast` with an explicit device.

---

## Running it

```bash
# fit the head on labelled fields
./run.sh python inference/predict.py fit \
    --pixels data/prepared/kz2025_pixels500.h5 \
    --labels data/kz_labels.csv \
    --model  artifacts/kz_head.joblib

# predict
./run.sh python inference/predict.py predict \
    --pixels data/prepared/kz2025_pixels500.h5 \
    --model  artifacts/kz_head.joblib \
    --out    outputs/predictions.csv \
    --per-pixel outputs/predictions_pixels.csv
```

`fit` prints an in-sample report. It is near-perfect and **meaningless** — it is
printed only to confirm the fit converged. For honest numbers use
`experiments/kazakhstan/final_metrics.py`.

The stages, in order: HDF5 of raw reflectance → `timesenclip.preprocess`
(monthly median composite, clamp, normalise) → frozen encoder → L2-normalised
512-d vectors → `StandardScaler` → `LogisticRegression` per pixel → mean of a
field's probability vectors → `argmax`. The last step is the one that matters:
aggregating **after** the encoder rather than before is worth about 7 points.

> `inference/predict.py` carries its own `PixelHead` class rather than importing
> `train_heads.build()`. At `C=1` the two are configuration-identical
> (`StandardScaler`, `max_iter=5000`, `class_weight="balanced"`, the same
> absent-class padding), so the deployed head is the measured head today — but
> nothing enforces that, and no test would notice if one side drifted.

---

## Preparing a dataset

Field boundaries and the crop survey are real data from working farms, so they
are not published. [`data/README.md`](data/README.md) gives the layout every
script expects.

**500 pixels per field** — the reference run:

```
shapefiles → inference/prepare/shapefiles_to_points.py
           → Earth Engine: inference/prepare/gee_export_timeseries.js
           → inference/prepare/make_pixel_dataset.py
```

Labels come from `inference/prepare/parse_field_labels.py`, which joins the
survey `.docx` to polygons **spatially**, not by row order.

**Every interior pixel** — the census, 1,615,363 pixels over 215 fields. Its
three scripts are in `_attic/inference/prepare/`, since the census is finished
and its products are already on disk:

```
the same GeoJSON → _attic/.../gee_export_allpixels.js
                   queued by _attic/.../gee_export_allpixels.py
                 → _attic/.../make_pixel_dataset_wide.py
```

> Two traps in that export, both documented in the scripts. The stride lattice
> is computed in **EPSG:3857**, so `STRIDE = 3` at 51°N gives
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

| | 2 km CV | N↔S 61 km | accuracy |
|---|---:|---:|---:|
| always majority class | 22.4 | 22.4 | 81.3 % |
| zero-shot, the paper's method | **17.1** | — | 12.4 % |
| probe on field-mean embeddings | 54.6 ±0.9 | 53.7 | 66.7 % |
| probe on pixels, no scaler | 65.4 ±1.7 | — | 80.8 % |
| **probe on pixels + `StandardScaler`, C=1** | **76.7 ±1.3** | **58.1** | 92.9 % |
| same, C=10 — best under CV, **withdrawn** | 77.9 ±1.4 | 55.9 | 93.4 % |
| wheat-vs-other binary | 81.1 | — | 88.4 % |

CV figures: `outputs/probe25_10seed.json`, 10 seeds, 25 px/field, the pinned
stack. N↔S and binary figures are **older and have not been re-measured** on
this stack; treat them as indicative, and expect them to move up when they are.

> **Two numbers, not one.** The CV column estimates performance on new fields
> *interleaved* with the surveyed ones. The N↔S column is the same models across
> a real ~61 km gap, and it is far lower. `C=10` looks best under CV and is
> worst across the gap, where barley recall falls to **0 %** for both scaled
> heads against 100 % for the field-mean probe. That is why C=10 is withdrawn
> despite topping the CV table, and why the headline number here is C=1.

> **The protocol is the whole ballgame.** Evaluated with plain `StratifiedKFold`
> over pixels — so a field's pixels sit in both train and test — an MLP scores a
> **perfect 100.0 %** macro-F1. Its honest score is 65.7 %.

Three things to keep in mind:

- **`mean(model(x)) ≠ model(mean(x))`.** Averaging pixels before the encoder
  instead of averaging probabilities after costs about 7 points: 54.6 against
  65.4 for the same unscaled head.
- **More pixels buy nothing.** 25 px/field and 500 px/field score 76.7 ±1.3 and
  76.3 ±1.3 — the 500-px side is *lower*, by under half a sigma. `F(k)` plateaus
  near k = 100 and both runs are past it.
- **The ceiling is labels, not pixels or capacity.** 198 fields in 67 spatial
  clusters, and six of them are barley.

Every head, every number and its provenance: [`docs/RESULTS.md` §9](docs/RESULTS.md).

### The pixel census

Classifying every pixel instead of 500 scored **field macro-F1 77.4** in a
single run on a stack that was never recorded, against 72.1 at the same seed
for the 500-pixel run — roughly one standard deviation of a
difference-of-two-single-runs, so indistinguishable from noise. It has not been
re-measured and should not be quoted as an improvement.

What the census *did* establish, in
[`server/embedding_analysis.ipynb`](server/embedding_analysis.ipynb): embedding
variance is **59.7 % field identity against 10.3 % crop**, and leave-one-field-out
nearest class centroid scores **65.2 %** — *below* the 81.3 % majority baseline —
while the linear head reaches 89.9 % accuracy. The crop signal is real but it
does not live in the directions of greatest variance, which is why
distance-to-centroid loses to a fitted head by 25 points, and why a
`StandardScaler` is worth 10.

---

## Layout

Run every script **from the repository root** — they resolve the package
relative to themselves, but data paths are relative to the working directory.

```
timesenclip/     the frozen model: encoder + preprocessing + taxonomy
inference/       predict.py, download_weights.py, prepare/ (pixels → HDF5)
experiments/     kazakhstan/ — train_heads.py, final_metrics.py, export_viz.py
server/          embedding_analysis.ipynb, the geometry work
docs/            RESULTS.md — validation, and every head's number
viz/             akmola.html + serve.py, the result page
run.sh           run anything inside the pinned image
data/            inputs — gitignored, not published
outputs/         results — gitignored
checkpoints/     the 32 MB checkpoint — fetched, not committed
artifacts/       fitted heads and the 3.1 GB embedding cache — gitignored
_attic/          demoted files, gitignored, original paths kept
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
