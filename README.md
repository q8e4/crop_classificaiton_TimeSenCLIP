# TimeSenCLIP — inference toolkit

Everything needed to run [TimeSenCLIP](https://github.com/pallavijain-pj/TimeSenCLIP)
(Jain et al., *ISPRS J. P&RS* 236:99–119, 2026 · [arXiv:2508.11919](https://arxiv.org/abs/2508.11919))
for zero-shot land-cover / land-use / crop / habitat / bioregion classification,
plus the dataset preparation the upstream repo leaves out.

> The upstream `zeroshot.py` **does not parse** (a stray quote on line 29) and two of
> its five evaluation modes silently score the wrong labels. This package
> reimplements the inference path correctly and proves it bit-exact against
> upstream's own preprocessing. See [`docs/UPSTREAM_BUGS.md`](docs/UPSTREAM_BUGS.md).

---

## What the model actually is

TimeSenCLIP takes **one Sentinel-2 pixel** — no spatial patch — observed as
**12 monthly composites across 10 spectral bands**, and maps it into the CLIP
ViT-B/32 embedding space. Classification is then ordinary CLIP zero-shot:
encode the class names as text, take the cosine similarity.

It gets there without any text supervision. Training aligns each satellite pixel
series against frozen CLIP embeddings of the **ground-level LUCAS photos** taken
at that point — cross-view supervision. The paper's claim is that temporal and
spectral depth substitute for spatial context, and single pixels suffice.

| | |
|---|---|
| Input | `(B, 12, 10, 1, 1)` — batch, months, bands, height, width |
| Bands, in this exact order | `B2 B3 B4 B5 B6 B7 B8 B8A B11 B12` |
| Output | `(B, 512)` — CLIP ViT-B/32 image-space embedding |
| Parameters | **8.17 M** (32 MB checkpoint) |
| Architecture | 6-layer transformer encoder, d=512, 8 heads, FFN 256, CLS "time token" |
| Year | 2018 (the positional encoding is calendar-month indexed) |
| Tasks | land cover (8), land use (16), crop type (40), EUNIS habitat (44), bioregion (12) |

**You do not need a GPU.** 8.17 M parameters encode ~335 points/s on one CPU
core. Your 3090 is idle here — the only expensive part is preparing data.

---

## Quick start (5 minutes, no dataset)

```bash
pip install -r requirements.txt
python inference/download_weights.py          # 32 MB
python experiments/setup/smoke_test.py                # verifies checkpoint + full path
```

Three lines of actual use:

```python
import torch
from timesenclip import load_encoder

model = load_encoder("checkpoints/TimeSenCLIP_1x1.ckpt", device="cuda:0")
x = torch.randn(4, 12, 10, 1, 1)            # 4 points, 12 months, 10 bands
emb = model.inference(x.cuda())             # (4, 512)
```

---

## Install on the server

```bash
git clone <this directory>  &&  cd TimeSenCLIP_inference
python -m venv .venv && source .venv/bin/activate

pip install -r requirements.txt             # torch, numpy, einops, h5py, pandas, sklearn
python inference/download_weights.py
```

That is enough to run inference **if you copy `artifacts/text_classifiers.pt`
across** (it is 1.8 MB and already in this directory). That file holds the CLIP
text embeddings for every taxonomy × prompt bank, so the server never needs
CLIP, never downloads 354 MB, and works fully offline.

<details>
<summary>Only if you want to rebuild the text classifiers yourself</summary>

```bash
pip install -r requirements-clip.txt        # adds torchvision, ftfy, regex, OpenAI CLIP
python inference/download_weights.py --with-clip
export CLIP_CACHE=$PWD/.clip_cache
python experiments/setup/build_text_classifier.py --out artifacts/text_classifiers.pt
```

`import clip` is **OpenAI CLIP from GitHub**, not the unrelated PyPI package
named `clip`. Installing the wrong one is the single most common setup failure.
</details>

### Docker

```bash
docker build -t timesenclip .                              # CUDA (3090 / sm_86)
docker run --rm --gpus all -v "$PWD:/work" -w /work timesenclip \
    python experiments/europe/infer.py --input data/prepared/test_1x1.h5 --taxonomy lc
```

CPU-only image (what all the numbers in `docs/RESULTS.md` were produced with):

```bash
docker build -t timesenclip-cpu \
    --build-arg BASE=python:3.11-slim \
    --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
```

### Version notes

- **torch ≥ 2.6** flips `torch.load(weights_only=True)`. `load_encoder` handles
  both; if you write your own loader, pass `weights_only=False` or expect a
  crash on the `.ckpt`.
- **numpy 2.x** is fine here. Upstream's training code is not tested against it.
- `torch.cuda.amp.autocast()` (used throughout upstream) is deprecated and
  **errors on CPU**. This package uses `torch.autocast` with an explicit device.

---

## Getting the model

```bash
python inference/download_weights.py
# → checkpoints/TimeSenCLIP_1x1.ckpt   (32,708,583 bytes)
```

Or directly: <https://huggingface.co/pallavijainpj/TimeSenCLIP>

There is **one** published checkpoint. Upstream's `test.sh` refers to
`TimeSenCLIP_TSMixAug_encoder.pt`, which does not exist on the Hub — it is the
same weights. The checkpoint's internal zip prefix is `TimeSenCLIP_TSMixAug_new`,
confirming it is the TSMixAug-augmented 1×1 multispectral model, i.e. the
`T=12 / MS / TimeSenCLIP-P1` row of the paper's Table 3.

The 64×64 patch variant (`TimeSenCLIP-P64`) and the RGB variants in the paper are
**not released**.

---

## Making inferences

```bash
python experiments/europe/infer.py --input data/prepared/test_1x1.h5 --taxonomy lc
```

```
Taxonomy      : lc  (8 classes)
Prompt bank   : class_names -> ['{}']
Samples       : 419
Encoded 419 points in 1.3s (335/s)

=== LC | class_names | 419 labelled points ===
Top-1 (raw)         :  68.02%
Top-5 (raw)         :  93.32%
Mean class accuracy :  53.88%
```

Outputs land in `outputs/`: `predictions_<tag>.csv` (one row per point with
`pred_class`, `score`, `top5_classes`, and `true_class`/`correct` when labels
exist) and `metrics_<tag>.json`.

### The options that change your answer

| flag | default | why you would change it |
|---|---|---|
| `--taxonomy` | `lc` | `lc` `lu` `crop` `eunis` `bioregion` `nuts` |
| `--template` | `class_names` | prompt bank — **see below, this moves results by 15 pp** |
| `--time-frames` | `12` | `4` = quarterly, `1` = annual median. 12 is best. |
| `--normalize-logits` | off | transductive per-class calibration; needs the whole set |
| `--no-clamp` | off | reproduce upstream's (inconsistent) evaluation normalisation |
| `--raw` | off | read a raw Sen4Map file directly, skipping preparation |
| `--save-embeddings` | off | dump the `(N, 512)` array for retrieval / your own head |
| `--device` | auto | `cpu` is genuinely fine |

### Prompt banks matter more than anything else

The paper reports three prompt types: **C** class names, **G** generic templates,
**D** GPT-4-generated class descriptions. Measured on 419 real points:

| task | `class_names` (C) | best generic (G) | Δ |
|---|---:|---:|---:|
| land cover | **68.0 %** | 67.5 % | −0.5 |
| land use | 45.8 % | **61.8 %** | **+16.0** |
| crop | **39.6 %** | 39.6 % | 0.0 |

All six values are clamp=true, T=12, from `outputs/sweep_*.json`. (An earlier
version of this table mixed clamp settings, which made the land-cover Δ read
+0.3; at a consistent clamp it is negative either way — −0.5 with the clamp on,
−0.4 with it off.)

Land use needs templated prompts; land cover and crop do not. **All three
directions match the paper**, which has land cover C 62.40 > G 61.35, crop
C 29.33 > G 28.42, and land use G 60.67 > C 54.45. Sweep them yourself — it
costs nothing, since embeddings are reused:

```bash
python experiments/europe/sweep.py --input data/prepared/test_1x1.h5 --taxonomy lu
```

> **The paper's best column (D) is not reproducible from the public repo.** The
> five GPT-4 descriptive prompts per class were never released. That is where
> the paper's 66.49 % land cover and 40.36 % crop numbers come from — the
> released prompt banks only cover C and G.

---

## Preparing a dataset

The model needs, per point, a `(12, 10)` array: **Sentinel-2 L2A surface
reflectance digital numbers** (reflectance × 10000, range ~0–10000), one median
composite per calendar month of 2018, in band order `B2 B3 B4 B5 B6 B7 B8 B8A
B11 B12`. Do **not** divide by 10000 — the normalisation constants expect DN.

### Option A — official Sen4Map benchmark

Source: <https://datapub.fz-juelich.de/sen4map/>

| file | size | contents |
|---|---:|---|
| `train_val_test/test.h5` | **174 GB** | the official test split, 50,205 points |
| `train_val_test/val.h5` | 174 GB | |
| `train_val_test/train.h5` | 811 GB | |
| `country-wise/Malta.h5` | **0.35 GB** | 79 points — smallest, good for a trial |
| `country-wise/Luxembourg.h5` | 1.1 GB | 340 points |
| `country-wise/<26 others>.h5` | 5–26 GB | Slovenia 5.1, Estonia 8.9, Ireland 11.2 … |

Those sizes are real: each point stores **every** cloud-screened acquisition of
2018 over a 64×64 patch. **Preparation throws away 99.97 % of it** — the model
reads one pixel of 12 monthly composites, 480 bytes per point.

```bash
# start small
wget https://datapub.fz-juelich.de/sen4map/country-wise/Malta.h5 -P data/raw/

python experiments/europe/prepare_sen4map.py \
    --input  data/raw/Malta.h5 \
    --output data/prepared/malta_1x1.h5 \
    --workers 8

python experiments/europe/infer.py --input data/prepared/malta_1x1.h5 --taxonomy lc
```

Measured: **1,568 MB → 0.4 MB** for 419 points. The full 174 GB test split
reduces to roughly **50 MB**. Delete the raw file afterwards.

If disk is tight, stream one country at a time and merge the prepared outputs —
`--input` accepts several files. To prepare only the official test points from a
country file, pass `--keys-from repo/src/Data/labels_csv/Sen4Map_Test_all_labels.csv`.

**What preparation does** (verbatim upstream semantics, verified bit-exact):

1. mask pixels with `SCL ≥ 9` (cloud high-probability, thin cirrus, snow) to 0
2. per calendar month of 2018, take the **median** over that month's acquisitions
   — with `torch`'s lower-middle tie-break, *not* `np.median`'s average
   ([`docs/RESULTS.md` §2](docs/RESULTS.md))
3. add `+1`
4. centre-crop to 1×1 (pixel `[32, 32]` of the 64×64 patch)
5. store raw; normalise and clamp at load time

Raw Sen4Map layout, for reference — each point is an HDF5 **dataset** with a
compound dtype, not a group:

```
/Lucas_Point_47021452            shape (T_acq, 64, 64)
    fields: B2..B12 (uint16), SCL (uint8)
    attrs:  Image_ID (T_acq ids, e.g. "20180103T095401_..._T33SVV")
            Coordinates [lon, lat], lc1, lu1, nuts0, + full LUCAS record
```

To skip preparation entirely for a one-off run:

```bash
python experiments/europe/infer.py --input data/raw/Malta.h5 --raw --taxonomy lc
```

### Option B — your own points

Produce a long-format CSV, one row per (point, month):

```csv
im_id,lon,lat,month,B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12
site_001,5.76,49.82,1,412,655,540,912,1877,2260,2410,2555,1980,1180
site_001,5.76,49.82,2,430,670,559,940,1901,2301,2455,2600,2010,1205
...                                    12 rows per point
```

```bash
python inference/prepare/make_dataset_from_csv.py --input my_points.csv \
                                        --output data/prepared/mine.h5
python experiments/europe/infer.py --input data/prepared/mine.h5 --taxonomy lc
```

Missing months are filled with that point's median across observed months.
Use `--scale 10000` if your values are 0–1 reflectance instead of DN.

<details>
<summary>Google Earth Engine snippet to produce that CSV</summary>

```javascript
var points = ee.FeatureCollection([
  ee.Feature(ee.Geometry.Point([5.76, 49.82]), {im_id: 'site_001'}),
]);
var BANDS = ['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12'];

var rows = ee.FeatureCollection(ee.List.sequence(1, 12).map(function (m) {
  m = ee.Number(m);
  var monthly = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate('2018-01-01', '2019-01-01')
    .filter(ee.Filter.calendarRange(m, m, 'month'))
    .map(function (img) {                         // SCL < 9, matching Sen4Map
      return img.updateMask(img.select('SCL').lt(9));
    })
    .select(BANDS)
    .median()                                     // per-month median composite
    .toFloat();
  return monthly.reduceRegions({
    collection: points,
    reducer: ee.Reducer.first(),                  // 1x1: the single pixel
    scale: 10,                                    // 20 m bands resampled to 10 m
  }).map(function (f) { return f.set('month', m); });
}).flatten());

Export.table.toDrive({
  collection: rows, description: 'timesenclip_input', fileFormat: 'CSV',
  selectors: ['im_id','month'].concat(BANDS),
});
```

Notes: `S2_SR_HARMONIZED` is L2A surface reflectance in DN — the right scale.
`reduceRegions` with `scale: 10` resamples the 20 m bands (B5–B7, B8A, B11, B12)
to 10 m, which is what Sen4Map does. Keep 2018 if you want to match the model's
calendar-month positional encoding; other years work but are slightly
out-of-distribution.
</details>

### Option C — you already have arrays

```bash
python experiments/europe/infer.py --input mydata.npy --taxonomy lc   # (N, 12, 10) raw DN
```

or in Python, if you want to control normalisation yourself:

```python
from timesenclip.datasets import ArrayDataset
ds = ArrayDataset(arr, channels=BAND_NAMES, clamp=True)   # arr: (N, 12, 10)
```

### Labels, if you want to score

`repo/src/Data/labels_csv/Sen4Map_Test_all_labels.csv` ships with upstream:
50,205 rows, columns `im_id, lat, lon, lc_label, lu_label, crop_label,
nuts_label, bioregion_class, eunis_class`.

```bash
python experiments/europe/infer.py --input data/prepared/test_1x1.h5 --taxonomy eunis \
    --labels-csv repo/src/Data/labels_csv/Sen4Map_Test_all_labels.csv
```

Two gotchas:

- `crop_label` is `NA` for 39,588 of the 50,205 rows. Upstream compares those
  against label `-1` and counts every one as wrong, capping a *perfect* crop
  classifier at **21.15 %**. This package treats `-1` as *ignore*, so both the
  full CSV and the shipped `filtered_test_label.csv` give the same answer.
- The `lat` and `lon` columns are **swapped** relative to their names (`lat`
  holds longitude). This package reads coordinates from the HDF5 attributes.

Without a CSV, LC / LU / crop labels are derived automatically from the LUCAS
`lc1` / `lu1` codes carried into the prepared file. EUNIS and bioregion are not
in the LUCAS record and need the CSV.

---

## Does it work?

Yes — see [`docs/RESULTS.md`](docs/RESULTS.md) for the full evidence. Headlines:

- preprocessing is **bit-exact** (`max |diff| = 0.000e+00`) against upstream's
  own reference implementation, across all 79 Malta points;
- 419 real LUCAS points score **68.0 %** land cover / **61.8 %** land use /
  **39.6 %** crop top-1 zero-shot, against paper values of 62.40 / 60.67 / 29.33
  for the same prompt types — **the paper column was verified against Table 3 of
  the PDF on 2026-11-04** — same range, and the prompt-type ordering matches;
- the paper's central claim reproduces: T=12 (68.3 %) > T=4 (63.7 %), and mean
  class accuracy collapses from 56.6 % to 47.1 % at T=1. **Caveat: only the
  T=12 row has a surviving output file; the T=4 and T=1 rows do not**
  (`HONEST_ASSESSMENT.md` §6.2);
- a `np.median`-vs-`torch.median` tie-break difference was found and fixed —
  it silently shifted inputs by up to 0.55.

This is **not** a reproduction of the published numbers — that needs the full
50,205-point split. And **only 63 of our 419 points are in that split**; the
paper's split is random, so the other 356 are most likely training points.
Measured effect: none detectable — the 63 official points score **73.0 %**,
the other 356 score 67.1 %. See `docs/RESULTS.md` §3.

Note the geographic spread: the same model scores **76.5 %** on Luxembourg and
**31.6 %** on Malta. Single-country benchmarks are not informative.

### On your own data (Kazakhstan, 198 labelled fields)

Zero-shot does **not** transfer. As a frozen feature extractor it does, under a
2 km spatially-grouped 5-fold protocol, 10 seeds, pooled out-of-fold:

| | 2 km CV | **N↔S 61 km** | accuracy |
|---|---:|---:|---:|
| always majority class | 22.4 | 22.4 | 81.3 % |
| **zero-shot, paper's method** | **17.1** | — | **12.4 %** |
| raw 12×10 spectra + logreg | 41.2 ‡ | — | — |
| probe on field-mean embeddings — deployed | 54.7 ±0.7 | **53.7** | 66.2 % |
| probe on pixels + `StandardScaler`, C=1 | **69.8 ±2.4** | **58.1** | 89.9 % |
| same, C=10 — **withdrawn** | 72.8 ±2.5 | 55.9 | 92.9 % |
| wheat-vs-other binary | **81.7 ±1.0** | — | 88.4 % |

> **Two numbers, not one.** The 2 km grouped-CV column estimates performance on
> *new fields interleaved with the surveyed ones*. The N↔S column is the same
> models scored across a real ~61 km gap, and it is **11.7 pp lower**. The gain
> from pixel-training + scaling is **+15.2 pp under CV but only +4.4 pp across
> the gap** — largely a property of the CV protocol. `C=10` looked best under CV
> and is worst across the gap, so it is withdrawn. Barley recall across the gap:
> 100 % for the deployed probe, **0 %** for both scaled ones. Measured
> 2026-11-04, `experiments/kazakhstan/robustness.py`, log in `outputs/robustness.log`.
>
> ‡ this row is **unverified** — see below.

The 512-d embedding was measured as beating the raw spectra it was computed
from by **+13.7 pp** — but that figure is **unverified**: no surviving script or
output file reproduces the raw-spectra baseline, and the comparison was never
re-run at the final configuration (see
[`docs/HONEST_ASSESSMENT.md`](docs/HONEST_ASSESSMENT.md) §6.1),
so whether the encoder adds information rather than reshuffling it is currently
an open question. A 2,052-parameter
linear head beats a 132 K-parameter MLP by ~6 pp — capacity is not the
constraint. Full detail and the open caveats:
[`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md),
[`docs/HEADS_REPORT.md`](docs/HEADS_REPORT.md).

> **The protocol is the whole ballgame.** Evaluated with plain
> `StratifiedKFold` over pixels — so a field's pixels sit in both train and
> test — an MLP scores a **perfect 100.0 %** macro-F1. Its honest score is
> 65.7 %. Group by field *and* by 2 km neighbourhood, or the number is fiction.

To actually reproduce the paper on your server:

```bash
wget https://datapub.fz-juelich.de/sen4map/train_val_test/test.h5 -P data/raw/   # 174 GB
python experiments/europe/prepare_sen4map.py --input data/raw/test.h5 \
    --output data/prepared/test_1x1.h5 --workers 16                              # → ~50 MB
rm data/raw/test.h5
for t in lc lu crop eunis bioregion; do
  python experiments/europe/sweep.py --input data/prepared/test_1x1.h5 --taxonomy $t \
      --labels-csv repo/src/Data/labels_csv/Sen4Map_Test_all_labels.csv \
      --out outputs/sweep_$t.json
done
```

---

## Layout

Run every script **from the repository root** — they resolve the package
relative to themselves, but data paths are relative to the working directory.

```
timesenclip/                 the package: encoder, preprocess, datasets,
                             zeroshot, taxonomy

inference/                   path B: predict.py + prepare/; see inference/README.md
experiments/                 everything else; see experiments/README.md
  setup/                     download_weights, smoke_test, build_text_classifier
  data/                      shapefiles -> GEE -> HDF5, plus qc_timeseries
  zeroshot/                  infer.py (main entry point), sweep.py
  kazakhstan/                the crop study; crop_predictor.py is the deliverable
  internal/                  _gen_taxonomy.py, regenerates taxonomy from repo/

verify/                      proofs against upstream; see verify/README.md
  preprocessing_bit_exact.py   the input equals upstream's      0.000e+00
  encoder_bit_exact.py         the encoder equals upstream's    0.000e+00
  pipeline_equivalence.py      everything else, 37 checks       0 failed
  prompt_geometry.py           CLIP anchor cosines, no labels
  upstream_bugs.py             the defects that forced a rewrite

viz/                         source of the classification viewer page

docs/
  HONEST_ASSESSMENT.md       claims ledger: verified, not verified, withdrawn
  TECHNICAL_WRITEUP.md       the whole project: results, reasoning, decisions
  RESULTS.md                 Europe validation evidence
  UPSTREAM_BUGS.md           9 reproducible defects + the reimplementation trap
  FINAL_REPORT.md            Kazakhstan: zero-shot verdict + probe
  HEADS_REPORT.md            Kazakhstan: trainable heads, leakage, binary
  WALKTHROUGH_RU.md          полный разбор по-русски: что, в каком порядке, зачем
  FILES_RU.md                справочник по всем файлам проекта
  docs/TRY_IT.md                  running it on a machine with no local Python
  archive/                   run 1 WITHDRAWN, run 2 superseded — kept as record

data/ checkpoints/ artifacts/ outputs/ reference/
                             gitignored; each has a README saying what belongs
                             there and how to regenerate it
repo/                        gitignored upstream clone, only so verify/ can
                             diff against it
```

**Nothing heavy or private is committed.** The field boundaries and the crop
survey are real data from working farms, so `data/` and `reference/` are
ignored outright; weights, CLIP caches, fitted models and all outputs are
regenerable and ignored too. `.gitignore` says which command rebuilds each one.

> **2026-11-04:** `experiments/kazakhstan/robustness.py` found that the headline gain is
> **+4.4 pp across the 61 km gap, not +15.2 pp**, and withdrew `C=10`. See
> `docs/HONEST_ASSESSMENT.md` — the amendment at the top.

**Reading order:** `HONEST_ASSESSMENT.md` first — it says which numbers below
are substantiated. Then `TECHNICAL_WRITEUP.md` for the whole project in one pass, then
`FINAL_REPORT.md` → `HEADS_REPORT.md` for the Kazakhstan detail.
The two `KAZAKHSTAN_REPORT*` files are kept only as the record of what went
wrong; every number in run 1 §5 is withdrawn.

**Minimum to use the classifier:** `timesenclip/` + `experiments/kazakhstan/crop_predictor.py`
+ `checkpoints/` + `artifacts/kz_probe.joblib` ≈ 32 MB.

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

Model weights: CC-BY-4.0. Sen4Map: MIT. Upstream code: see `repo/LICENSE`.
