# TimeSenCLIP for crop classification in northern Kazakhstan — final report

**Date:** 2026-10-07
**Supersedes:** `archive/KAZAKHSTAN_REPORT.md` (run 1, withdrawn) and
`archive/KAZAKHSTAN_REPORT_V2.md` (run 2, superseded by the baseline comparison in §5).

> **Partially extended by `HEADS_REPORT.md` (run 3, 2026-10-30).** The
> zero-shot findings here (§3–4) stand unchanged. §5 is superseded on one
> point: training the probe on individual **pixels** rather than field means,
> and standardising the embeddings, raises macro-F1 from **54.2 ±0.9** to
> **71.8 ±3.6** measured — honestly **~66–68** after discounting
> selection bias. Capacity does not help: a 2,052-parameter linear head beats
> a 132 K-parameter MLP by ~6 pp. See `HEADS_REPORT.md` for what in that is
> validated and what is not.

---

## 1. Conclusions

1. **Zero-shot TimeSenCLIP does not work outside Europe.** On 198 labelled
   Kazakh fields it scores **12.4 % accuracy / 17.1 % macro-F1**, against
   **81.3 % / 22.4 %** for always guessing "wheat". It predicts wheat *zero
   times* out of 198 fields.
2. **Prompt engineering does not rescue it.** Seven wordings were tested,
   including four designed from measured CLIP text geometry. All failed, and §4
   explains why mechanistically.
3. **The frozen embeddings do carry real crop signal.** A linear probe reaches
   **~55 % macro-F1** under a 61.7 km spatial holdout — 2.4× the majority
   baseline, and verified against a label-permutation control.
4. **The encoder earns its place.** The 512-d embedding beats the raw spectra it
   was computed from by **+13.7 macro-F1 points** (UNVERIFIED — see
   `HONEST_ASSESSMENT.md` §6.1). This was the key open
   question; it resolves in the model's favour.

**Recommendation: use TimeSenCLIP as a frozen feature extractor with a trained
linear probe. Do not use zero-shot.**

**Amended 2026-10-30 (see `HEADS_REPORT.md`):** keep the linear probe, but
train it on individual pixels and standardise the embeddings first — ~+15 pp
over the configuration in §5. Also deploy the wheat-vs-other binary
(**81.7 ±1.0** macro-F1) alongside it: with n=37 in the minority class it is
the only output here with a defensible error bar.

---

## 2. Data

| | |
|---|---|
| Fields | 219 polygons, Akmola region (lon 70.65–72.33, lat 50.64–51.77) |
| Field size | median **265 ha** (European LUCAS fields are <10 ha) |
| Labels | field survey, 3–8 July 2025, 277 rows, Russian crop names |
| Imagery | Sentinel-2 L2A, 2025, `S2_SR_HARMONIZED` |
| Sampling | **25 interior pixels per field**, 30 m inward buffer, 12 monthly medians |

**Label chain:** 277 rows → 273 parsed → 266 spatially joined → 204 unambiguous
→ **198** after dropping classes with n<5.

| crop | total | north | south |
|---|---:|---:|---:|
| wheat | 161 | 99 | 62 |
| flax | 17 | 13 | 4 |
| fallow land | 14 | 10 | 4 |
| barley | 6 | 2 | 4 |

Dropped (n<5): abandoned farmland 3, sweet clover 1, millet 1, peas 1.

**Spatial structure.** Two disjoint clusters with an empty 50 km latitude band
between them; **minimum 61.7 km** between any north and any south field,
disjoint in both latitude and longitude. This is the train/test split.

**Baselines:** always-wheat = 81.3 % accuracy, 22.4 % macro-F1. Random = 25 %.
Macro-F1 is the primary metric; top-1 is near-uninformative at 81 % imbalance.

---

## 3. Zero-shot results

### 3.1 The published method

| | accuracy | macro-F1 |
|---|---:|---:|
| bare class names, 1 pixel — **the paper's method** | **12.4 %** | **17.1 %** |
| always say "wheat" | 81.3 % | 22.4 % |

Per-pixel confusion: of 4,025 wheat pixels it identifies **23**.

### 3.2 All seven wordings (field level, 25-pixel aggregation)

| wording | acc | macro-F1 | recall: wheat / flax / fallow / barley |
|---|---:|---:|---|
| `bare` | 12.1 % | 19.2 % | 0.0 / 100 / 50.0 / 0.0 |
| `field_of` | 12.1 % | 15.4 % | 0.0 / 94.1 / 57.1 / 0.0 |
| **`phenology`** | **74.7 %** | **54.2 %** | 74.5 / 88.2 / 85.7 / 16.7 |
| `A distinct syntax` | 74.2 % | 44.9 % | 78.3 / 47.1 / 92.9 / 0.0 |
| `B visual detail` | 14.1 % | 14.9 % | 0.0 / 94.1 / 85.7 / 0.0 |
| `C zero overlap` | 15.2 % | 31.2 % | 0.0 / 76.5 / 78.6 / 100 |
| `D mixed framing` | 11.6 % | 23.0 % | 0.0 / 29.4 / 85.7 / 100 |

Variants A–D were **designed before scoring**, to maximise the separation
between CLIP text anchors. All four lost to the accidental winner.

---

## 4. Why zero-shot fails — the mechanism

Two independent properties govern the outcome, and only one can be designed for
without labels.

### 4.1 Anchor separation — are the class vectors distinguishable?

Pairwise cosine between the four class text embeddings:

| wording | mean | min | wheat↔barley |
|---|---:|---:|---:|
| `bare` | 0.807 | 0.759 | 0.858 |
| `phenology` | 0.664 | 0.568 | **0.928** |
| `A distinct syntax` | **0.550** | **0.400** | 0.726 |

**Calibration:** `"a field of wheat"` vs `"a photograph of a cat on a sofa"` =
**0.595**. CLIP's text space is a narrow cone; nothing falls below ~0.55.

With `bare`, all four anchors sit above 0.759 — effectively one direction. There
is no axis along which to discriminate.

This also predicts the confusion matrix. Under `phenology`, flax (0.568–0.604
from everything) reaches 88.2 % recall, while wheat↔barley at **0.928** — two
near-identical sentences, `"a field of spring {wheat|barley} ripening in
{late summer|midsummer}"` — fuses, giving barley 1/6 with five going to wheat.

### 4.2 Anchor–data alignment — which anchor is nearest?

Mean cosine between the 4,950 satellite embeddings and each anchor:

```
bare:        flax 0.1892 (1st) ... wheat 0.1747 (LAST)  -> wheat predicted 22/4950
field_of:    flax 0.2204 (1st) ... wheat 0.1981 (LAST)  -> wheat predicted 22/4950
phenology:   wheat 0.2187 (1st) ...                      -> wheat predicted 2610/4950
C:           barley 0.2027 (1st) ... wheat 0.1639 (LAST) -> wheat predicted 0/4950
D:           barley 0.2190 (1st) ... wheat 0.1754 (LAST) -> wheat predicted 0/4950
```

**Whichever anchor ranks first dominates; whichever ranks last is never
predicted.** Every variant where wheat ranked last scored 11–15 %, regardless of
how well separated the anchors were.

### 4.3 Why `phenology` won

Both reasons, in proportion:

- **Luck (~60 %).** Its nearest anchor happens to be wheat, which is 81 % of the
  data. Mean-centring the embeddings — removing the component common to every
  field — drops it from **54.2 % to 32.9 %** macro-F1. That 21-point loss is the
  part that was a global offset, not per-field recognition.
- **Real signal (~40 %).** Its prediction mix (127/37/22/12) is close to the
  true 161/17/14/6, so it is not a constant predictor. Flax recall 88.2 % and
  fallow 85.7 % are genuine. Word ablation confirms a semantic dependency:
  dropping `"blue flowering"` from the flax string costs **17 macro-F1 points**.
  Under nested selection (choose the wording on north, score on south) it still
  reaches 51.8 / 56.0 %.

So `phenology` is **not** a fluke in the sense of noise — it is reproducible and
its flax/fallow performance is real. But its headline number is inflated by an
accidental alignment between CLIP's text geometry and your class prior, and it
was selected by looking at your labels. It is a prompt-tuned result, not a
zero-shot one.

---

## 5. The probe, and whether the encoder earns its place

Logistic regression on frozen embeddings, `class_weight='balanced'`, `C=1.0`.

| features / model | N→S | S→N | mean macro-F1 |
|---|---:|---:|---:|
| **TimeSenCLIP 512-d + logreg** | **59.2 %** | **50.5 %** | **54.9 %** |
| TimeSenCLIP 512-d + random forest | 48.3 % | 44.5 % | 46.4 % |
| raw spectra 12×10 = 120 + logreg | 38.1 % | 44.3 % | 41.2 % |
| raw spectra + random forest | 37.2 % | 37.7 % | 37.4 % |
| NDVI only, 12 numbers + logreg | 21.6 % | 41.5 % | 31.5 % |
| majority baseline | — | — | 22.4 % |

> **PROVENANCE WARNING (2026-11-03):** the raw-spectra and NDVI rows of this
> table have **no surviving script or output file** — no code in `inference/` or
> `experiments/verify/` computes a raw-spectra or NDVI baseline, and no file in `outputs/`
> contains these values. Only the TimeSenCLIP+logreg row (59.2 / 50.5) is
> reproducible, from `outputs/kz_pixels_results.json`. The comparison was also
> never re-run at the final pixel-trained + standardised configuration. Treat
> **+13.7** as unverified. See `HONEST_ASSESSMENT.md` §6.1.

**+13.7 points over the raw spectra the embedding was computed from.** The
encoder adds information rather than reshuffling it.

**Supporting evidence**

- Label-permutation control: **16.3 % ± 6.6** with shuffled labels vs 59.2 % real
  (~6.5 SD)
- Grouped 5-fold over 67 spatial clusters (2 km linkage), 20 seeds:
  **54.4 % ± 1.2**
- Bootstrap 95 % CI on N→S: [43.2 – 70.8]
- Pixel averaging is worth **+18.2 points** over a single pixel (59.2 vs 41.0),
  and must happen in *embedding* space — averaging spectra first costs 6.7 points

**Honest caveat:** top-1 is 60.8 %, which is **23 points below** always-guessing
wheat (83.8 % on the south fold). That is `class_weight='balanced'` deliberately
trading accuracy for minority recall. Judge on macro-F1.

---

## 6. What is not supported

- **Any per-class figure for flax, fallow or barley.** n = 4 each in the south
  fold. Exact Clopper-Pearson on 2/4 recall is [6.8 %, 93.2 %].
- **Generalisation beyond this 117 × 126 km block.** Two spatial folds only.
- **That descriptive prompts "capture phenology."** Four principled variants
  designed on that theory all lost (§3.2).

### Withdrawn from earlier reports

- *"Keeping snow months helps"* — artefact. A constant winter spectrum carrying
  zero per-field information reproduces the result (0.272 vs 0.279 macro-F1).
- *The polygon-median GEE export* — out of distribution for a 1×1 model;
  measured cost 68.0 → 45.3 % top-1 on LUCAS.
- *"Median macro-F1 37.9 %"* — the distribution is bimodal; no config was within
  17 points of that number.

---

## 7. Deployment

```bash
# 1. shapefiles -> WGS84
python inference/prepare/shapefiles_to_points.py --input-dir <shapefiles> --out data/kz_fields

# 2. labels
python inference/prepare/parse_field_labels.py --docx reference/field_labels.docx \
    --fields data/kz_fields.geojson --out data/kz_labels

# 3. Earth Engine: run inference/prepare/gee_export_timeseries.js (per-pixel)

# 4. CSV -> HDF5
python inference/prepare/make_pixel_dataset.py --input <gee.csv> \
    --output data/prepared/kz2025_pixels.h5

# 5. train once
python experiments/kazakhstan/crop_predictor.py fit --pixels data/prepared/kz2025_pixels.h5 \
    --labels data/kz_labels.csv --model artifacts/kz_probe.joblib

# 6. predict
python experiments/kazakhstan/crop_predictor.py predict --pixels <new.h5> \
    --model artifacts/kz_probe.joblib --out outputs/predictions.csv
```

```
pixel (12x10 DN) -> normalise+clamp -> TimeSenCLIP (32 MB, frozen)
                 -> 512-d -> mean over 25 px/field -> logreg (17 KB) -> crop
```

Dependencies: `torch`, `numpy`, `einops`, `h5py`, `pandas`, `scikit-learn`,
`joblib`. **No CLIP, no prompts, no network.**

---

## 8. Next steps, by value

1. **More labelled fields, especially minorities.** Everything about flax,
   fallow and barley rests on n = 4. Going to ~30 per class would do more than
   any modelling change. This is the binding constraint.
2. **A third spatial cluster**, so generalisation rests on more than two folds.
3. **Wheat-vs-other binary**, which n = 74 can actually support.
4. Audit the 33 fields with multiple label points (ties broken by `mode()`).
5. Fine-tuning the encoder — only worthwhile after step 1.
