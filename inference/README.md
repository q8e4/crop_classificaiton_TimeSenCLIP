# inference/ — path B, and nothing else

Everything needed to classify Kazakh fields. Experiments and validation live in
`experiments/`.

Run from the repository root.

---

## The two paths, and why this folder is path B

```
                  pixel embeddings (N, 512)
                            │
        ┌───────────────────┴───────────────────┐
   path A                                  path B  ← this folder
   mean of 512-d EMBEDDINGS                classify EVERY pixel
   → one classification per field          → mean of 4-d PROBABILITIES
                                           → argmax
   removed from this repository            inference/predict.py
   54.2 macro-F1 (2 km CV)                 69.8 macro-F1 (2 km CV)
   no per-pixel prediction exists          per-pixel prediction is the point
```

Path A lost by 15.6 points and its implementation (`crop_predictor.py`) is no
longer here; it is in git history on the `census-pipeline` branch. The reason it
loses is worth keeping in mind: `mean(model(x)) ≠ model(mean(x))`, and averaging
before the encoder throws away the information the encoder would have used.

The field's class is the argmax of the **mean probability vector**, not a
majority vote, so a class can win on under half the pixels.

---

## Exactly which files are involved

### The model — `timesenclip/` (not in this folder)

| file | role in inference |
|---|---|
| `timesenclip/encoder.py` | the architecture and `load_encoder()` |
| `timesenclip/preprocess.py` | `normalize()` — the only preprocessing step that runs on GEE-sourced pixels |
| `timesenclip/__init__.py` | re-exports `load_encoder` |
| `timesenclip/taxonomy.py` | pulled in transitively by `__init__.py`; **nothing in it is used here**, but deleting it breaks every import |

`timesenclip/datasets.py` (Sen4Map readers, Europe only) and
`timesenclip/zeroshot.py` (the CLIP text head) were removed with the rest of the
zero-shot path.

### Weights and the fitted head

| file | size |
|---|---:|
| `checkpoints/TimeSenCLIP_1x1.ckpt` | 32 MB |
| `artifacts/kz_head.joblib` | 29 KB |

The fitted head replaced the whole CLIP text path, so the text classifiers that
used to live in `artifacts/` are gone too. No CLIP, no prompts, no network.

### This folder

| file | role |
|---|---|
| `predict.py` | **the entry point.** `fit` and `predict` |
| `download_weights.py` | fetch the checkpoint, once per machine |
| `prepare/shapefiles_to_points.py` | field shapefiles → WGS84 GeoJSON + CSV for Earth Engine |
| `prepare/gee_export_timeseries.js` | **runs in the Earth Engine code editor.** Samples interior pixels, 30 m inside the boundary, same pixels across all 12 months |
| `prepare/make_pixel_dataset.py` | the Earth Engine CSV → HDF5, one sample per pixel |
| `prepare/parse_field_labels.py` | survey `.docx` → labels, joined to polygons spatially. Only needed to `fit` |

And the full pixel census, which samples **every** interior pixel instead of 500
random ones:

| file | role |
|---|---|
| `prepare/gee_export_allpixels.js` | **runs in the Earth Engine code editor.** Splits the census across `N_BATCHES` Drive tasks. Note the stride lattice is computed in EPSG:3857, so `STRIDE = 3` at 51°N gives 3 × 10 × cos(51°) = 18.9 m on the ground, not 30 m |
| `prepare/gee_export_allpixels.py` | queues those tasks and polls them. Needs `earthengine-api`, not torch — see `Dockerfile.gee` |
| `prepare/make_pixel_dataset_wide.py` | the wide census CSV → HDF5, streamed. Drops the all-null rows the stride lattice leaves behind — 12,922,904 of 14,538,267, 88.9 % — which would otherwise each become a pixel of 120 ones and outvote the real pixels in every field mean |

**Minimum to predict on an existing HDF5: ~32 MB**, of which 99.9 % is the
checkpoint.

---

## The call chain, stage by stage

```
data/prepared/*.h5
      │   images (N, 12, 10, 1, 1) raw DN  +  meta/field_id (N,)
      ▼
embed_pixels()                                    predict.py
      │   normalize(..., clamp=True)               timesenclip.preprocess
      │   load_encoder(...)                        timesenclip.encoder
      │   model.inference(batch)      per pixel, independently
      │   E / ||E||                   L2
      ▼   (N, 512)
field_index()                                     predict.py
      │   field id -> row indices of its pixels
      ▼
PixelHead.scores(E)                               predict.py
      │   StandardScaler.transform
      │   LogisticRegression.predict_proba
      │   pad to canonical class order
      ▼   (N, 4)   ← PER-PIXEL INFERENCE
aggregate(S, pix_rows)                            predict.py
      │   S[rows].mean(0) for each field
      ▼   (n_fields, 4)
.argmax(1)
      ▼   (n_fields,)  the field's crop
```

Four stages are shared with path A — `normalize`, `load_encoder`,
`model.inference`, L2. The fork is everything after.

---

## Running it

```bash
# once per machine
python inference/download_weights.py

# fit the head on labelled fields
python inference/predict.py fit \
    --pixels data/prepared/kz2025_pixels.h5 \
    --labels data/kz_labels.csv \
    --model  artifacts/kz_head.joblib

# predict
python inference/predict.py predict \
    --pixels data/prepared/kz2025_pixels.h5 \
    --model  artifacts/kz_head.joblib \
    --out    outputs/predictions.csv \
    --per-pixel outputs/predictions_pixels.csv
```

In Docker, prefix with
`docker run --rm -v "$PWD:/work" -w /work tsclip-cpu`.

### Output

`predictions.csv`, one row per field:

```
field_id, pred_class, confidence, n_pixels, pixels_for_answer,
p_wheat, p_flax, p_fallow_land, p_barley
```

`pixels_for_answer` is how many of the field's pixels individually chose the
class the field ended up with. It can be well under half — that is the mean
winning, not a vote.

`predictions_pixels.csv`, one row per pixel, is the per-pixel layer the
visualisation draws as the class mask.

---

## What the numbers mean

| | 2 km grouped CV | across the 61 km gap |
|---|---:|---:|
| path A, mean of embeddings | 54.2 ±0.9 | 53.7 |
| **path B, mean of probabilities** | **69.8 ±2.4** | **58.1** |
| always "wheat" | 22.4 | 22.4 |

The +15.6 pp under CV becomes +4.4 pp across a real spatial gap. Barley recall
across the gap is 0 of 6 for path B and 6 of 6 for path A.

`fit` prints an in-sample report, which is near-perfect and meaningless — it is
printed only to confirm the fit converged. Held-out numbers and every caveat are
in `docs/HONEST_ASSESSMENT.md`; the largest open gap is that the
label-permutation control for this configuration has never been run.

`C = 10` scored highest under CV (72.8) and worst across the gap (55.9), so it
is withdrawn. `--C` exists but leave it at 1.0.
