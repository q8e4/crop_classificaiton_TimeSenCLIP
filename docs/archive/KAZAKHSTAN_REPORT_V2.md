# TimeSenCLIP on Kazakh crop fields — run 2, pixel-level

**Date:** 2026-09-30
**Supersedes:** `KAZAKHSTAN_REPORT.md` (run 1). Every number in run 1 §5 is
withdrawn — the input was out of distribution and the headline finding was an
artefact. Run 1 remains on disk as the record of what went wrong and why.
**Status:** results are usable. The linear probe is supported by a permutation
control; zero-shot is measurable but largely offset-driven.

---

## 1. What changed from run 1

| | run 1 | run 2 |
|---|---|---|
| Earth Engine sampling | `Reducer.median()` over the whole polygon (~26 000 px) | `Reducer.first()` at **25 interior pixels** per field |
| field edges | included | 30 m inward buffer |
| model input | one averaged spectrum per field | **one real pixel per sample**, as the 1×1 encoder was trained |
| field prediction | direct | mean of 25 unit pixel-embeddings, renormalised |
| prompt selection | best of 24 on the scored data | **nested**: chosen on one zone, reported on the other |
| cross-validation | random 5-fold (leaked) | `StratifiedGroupKFold` over 67 × 2 km spatial clusters, 20 seeds, pooled out-of-fold |
| uncertainty | none | bootstrap CIs + label-permutation control |
| offset diagnostic | none | mean-centred macro-F1 reported alongside raw |

Data and labels are unchanged: 198 labelled fields, 4 classes, two spatial
clusters 61.7 km apart. See `KAZAKHSTAN_REPORT.md` §2 for provenance.

---

## 2. Input data

Export `data/timesenclip_kz_pixels_2025.csv`:

- **64 500 rows** = 5 375 pixels × 12 months
- **215 fields**; exactly 25 pixels each, exactly 12 months each
- 4 fields skipped as under 2 ha (inward buffer would empty them)
- **All 204 labelled fields present**, none missing
- value range **8 – 12 556 DN**, 0.22 % NaN cells
- monthly NDVI/NDSI profile matches the run-1 polygon export — independent
  confirmation that both exports read the same imagery

Prepared to `data/prepared/kz2025_pixels.h5` (1.83 MB): 0.2 % of month-slots
missing, filled with the masked value 1.0.

**Baselines** (198 fields: wheat 161, flax 17, fallow 14, barley 6):

| baseline | top-1 | macro-F1 |
|---|---:|---:|
| always "wheat" | 81.3 % | **22.4 %** |
| uniform random | 25.0 % | — |

Macro-F1 is the primary metric throughout. Top-1 is reported but is close to
uninformative at this imbalance.

---

## 3. Zero-shot results

Field embedding = mean of its 25 unit pixel-embeddings, renormalised.
24 configs = 4 class wordings × 6 prompt banks. **Reported per wording** — the
distribution is bimodal, so a pooled median would describe nothing.

| wording | top-1 | macro-F1 | **mean-centred** macro-F1 |
|---|---|---|---|
| `bare` | 12.1 – 18.7 % | 17.1 – 27.8 % | 23.3 – 28.4 % |
| `field_of` | 12.1 – 25.8 % | 15.4 – 25.2 % | 20.8 – 25.1 % |
| `phenology` | 53.5 – 75.8 % | **38.9 – 54.2 %** | 31.9 – 32.9 % |
| `lucas` | **79.3 – 82.3 %** | 42.9 – 48.3 % | 20.3 – 30.1 % |

`phenology` = `"a field of spring wheat ripening in late summer"`, `"a field of
blue flowering flax"`, `"bare fallow farmland left unplanted"`, `"a field of
spring barley ripening in midsummer"`.
`lucas` = verbatim LUCAS/Sen4Map label strings.

### 3.1 Nested selection — the honest zero-shot number

Selecting the best of 24 configs on the data you then report is worth roughly
+8 to +11 pp of pure selection bias. So the prompt is chosen on one zone and
scored on the other:

| select on | report on | winner | macro-F1 | majority |
|---|---|---|---:|---:|
| north | south | `phenology` / `class_names` | **51.8 %** | 22.4 % |
| south | north | `phenology` / `class_names` | **56.0 %** | 22.4 % |

The same config wins in both directions, which is a good sign of stability.
**51.8–56.0 % macro-F1 against a 22.4 % baseline, with no selection bias.**

### 3.2 But most of it is a constant offset

Mean-centring the field embeddings before the cosine removes whatever component
is shared by every field. For `phenology` this drops macro-F1 from **54.2 % to
32.9 %**.

So roughly **60 % of the apparent zero-shot skill is a global offset** —
the whole embedding cloud sitting nearer one text anchor — rather than
per-field discrimination. `lucas` is worse: 82.3 % top-1 collapses to 20.3–30.1 %
centred, confirming it is essentially a wheat prior (wheat is 81.3 % of labels).

`phenology` retains the most after centring (31.9 – 32.9 %, the tightest band of
any wording), which is consistent with it carrying some genuine signal — but the
raw 52–56 % should not be read as discriminative ability.

---

## 4. Linear probe results

Logistic regression on the same frozen embeddings, `class_weight='balanced'`,
`C=1.0` fixed (no tuning, so no tuning leakage).

| split | top-1 | always-wheat top-1 | macro-F1 | 95 % CI | majority macro-F1 |
|---|---:|---:|---:|---|---:|
| train north → test south | 60.8 % | 83.8 % | **59.2 %** | [43.2 – 70.8] | 22.8 % |
| train south → test north | 64.5 % | 79.8 % | **50.5 %** | [39.1 – 60.2] | 22.2 % |
| grouped 5-fold, 20 seeds | 64.3 % | — | **54.4 % ± 1.2** | — | 22.4 % |

The spatial holdout is strict: the two clusters are **61.7 km apart at their
closest**, disjoint in both latitude and longitude.

### 4.1 The permutation control — the key evidence

Shuffle crop labels within each zone, refit, re-test:

```
permuted labels : macro-F1 16.3 % +/- 6.6
real labels     : macro-F1 59.2 %
```

That is **~6.5 standard deviations**. The probe result is not an artefact of the
protocol, the class weighting, or the small test fold.

### 4.2 Pixel averaging is worth 18 points

| field representation | macro-F1 | 95 % CI |
|---|---:|---|
| mean of 25 pixel embeddings | **59.2 %** | [43.2 – 70.8] |
| single pixel | 41.0 % | [26.5 – 53.1] |

Averaging 25 independently-encoded pixels gains **+18.2 pp**. This is the
clearest argument for the per-pixel export over the polygon median — and note
it is averaging in *embedding* space, not spectral space. Averaging the spectra
first (run 1) was what broke the model.

For comparison, the run-1 polygon-median probe reached 56.4 % on the same split.

### 4.3 Where it fails

Confusion, train north → test south:

```
              wheat   flax  fallow  barley    n
wheat            33      8       1      20   62
flax              0      4       0       0    4
fallow land       0      0       4       0    4
barley            0      0       0       4    4
```

- **Wheat → barley is the dominant error**: 20 of 62 wheat fields called barley.
  Both are spring cereals with similar phenology, and `class_weight='balanced'`
  upweights barley 27:1, pushing the boundary toward it.
- Minority classes are perfect (4/4 each) — but **n = 4**, so a single flip
  moves that class's recall by 25 pp. Exact Clopper-Pearson on 4/4 is
  [39.8 %, 100 %]. These are not meaningful per-class results.
- Top-1 (60.8 %) is **23 pp below always-guessing-wheat** (83.8 %). That is the
  deliberate cost of balancing: 23 pp of accuracy traded for 36 pp of macro-F1
  (22.8 → 59.2).

---

## 5. What is and is not supported

### Supported

- **The embeddings carry real, spatially transferable crop signal.** Permutation
  control 16.3 ± 6.6 vs 59.2 real; grouped CV 54.4 ± 1.2 over 20 seeds; strict
  61.7 km holdout; bootstrap CIs excluding the baseline.
- **Per-pixel input matters.** +18.2 pp macro-F1 over single-pixel, and the
  run-1 polygon-median approach is measurably out of distribution
  (see `KAZAKHSTAN_REPORT.md` §6.2).
- **Prompt wording dominates zero-shot.** `phenology` vs `bare` is a 26-point
  macro-F1 gap on identical embeddings.
- **The input data is sound** — completeness, radiometric scale, harmonisation,
  and per-crop NDVI separation all verified.

### Not supported

- Any per-class accuracy for flax, fallow or barley. n = 4 in the test fold.
- That zero-shot TimeSenCLIP *discriminates* Kazakh crops. It scores 52–56 %
  macro-F1 under nested selection, but ~60 % of that is a global embedding
  offset (§3.2). It is not a demonstration of per-field crop recognition.
- Any claim that the model beats a trivial classifier on **accuracy**. It does
  not: 60.8 % vs 83.8 % for always-wheat.

### Open / untested

- **Wheat-vs-other binary.** At n = 74 in the south fold this is the one framing
  that could support a per-class conclusion. Not yet run.
- Only **two** spatial folds exist, so "generalises across space" rests on n = 2.
  Any confound differing between the two blocks (operator, planting calendar,
  S2 tile/orbit, labelling campaign) is an alternative explanation.
- Label quality: 33 of 198 fields have multiple label points; ties are broken by
  `mode()`, which on a tie picks alphabetically. Not audited field by field.
- No comparison against a conventional baseline (e.g. random forest on raw NDVI
  time series), so we cannot say the *embeddings* add anything over the raw
  spectra they came from. **This is the most important missing experiment.**

---

## 6. Reproducing this run

```bash
# 1. shapefiles -> WGS84
docker run --rm -v "$PWD/..:/p" -w /p/TimeSenCLIP_inference geotool2 \
  python inference/prepare/shapefiles_to_points.py \
    --input-dir /p/crop_classification/pole_Id_0_218 \
    --out data/kz_fields --expect-bbox 46 40 88 56

# 2. labels
docker run --rm -v "$PWD:/work" -w /work geotool2 \
  python inference/prepare/parse_field_labels.py --docx field_labels.docx \
    --fields data/kz_fields.geojson --out data/kz_labels

# 3. Earth Engine: run inference/prepare/gee_export_timeseries.js  (per-pixel)
#    -> data/timesenclip_kz_pixels_2025.csv

# 4. QC
docker run --rm -v "$PWD:/work" -w /work tsclip-cpu \
  python inference/prepare/qc_timeseries.py --input data/timesenclip_kz_pixels_2025.csv \
    --labels data/kz_labels.csv

# 5. build + evaluate
docker run --rm -v "$PWD:/work" -w /work tsclip-cpu \
  python inference/prepare/make_pixel_dataset.py \
    --input data/timesenclip_kz_pixels_2025.csv \
    --output data/prepared/kz2025_pixels.h5 --overwrite

docker run --rm -v "$PWD:/work" -w /work -e CLIP_CACHE=/work/.clip_cache tsclip-cpu \
  python experiments/kazakhstan/evaluate_kz_pixels.py --out outputs/kz_pixels_results.json
```

Full per-config numbers: `outputs/kz_pixels_results.json`.

---

## 7. Recommended next steps, in order

1. **Random forest / gradient boosting on the raw 12×10 spectra**, same splits,
   same metric. Without this there is no evidence the TimeSenCLIP embedding
   beats the input it was computed from. Cheapest and most important.
2. **Wheat-vs-other binary**, to get one conclusion with real statistical power.
3. **More labelled fields for the minority classes.** Everything about flax,
   fallow and barley is currently n = 4 in test.
4. **A third spatial cluster**, so the holdout is not n = 2 folds.
5. Exclude the five snow months and re-test, now that inputs are per-pixel —
   the run-1 snow comparison was confounded and should be redone properly.
6. Audit the 33 multi-label fields and either drop or confirm them.
