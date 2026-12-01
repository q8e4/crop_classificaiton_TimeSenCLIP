# TimeSenCLIP on Kazakh crop fields — what was done, what was found

**Date:** 2026-09-30
**Task:** crop-type classification on 219 field polygons in Akmola region, northern
Kazakhstan, using the published TimeSenCLIP model.
**Status:** pipeline built and validated; **first results are not usable** — a
preprocessing choice I recommended turned out to be wrong, and the headline
zero-shot finding turned out to be an artefact. Both are documented below. A
corrected Earth Engine export is needed before any number here should be quoted.

---

## 1. Summary for someone in a hurry

| question | answer |
|---|---|
| Does the pipeline run end to end? | Yes. Shapefiles → GEE → HDF5 → embeddings → predictions. |
| Are the results trustworthy? | **No.** See §6. Two of four conclusions were refuted by an audit. |
| Does zero-shot work on Kazakh crops? | **Not demonstrated.** The one good-looking result was a constant-offset artefact. |
| Does the model carry crop signal at all? | **Probably yes**, from the linear probe — but with wide error bars. |
| What must happen next? | Re-run the GEE export sampling **individual pixels**, not polygon medians (§7). |

---

## 2. Data

### 2.1 Field geometry

- **219 shapefiles**, `crop_classification/pole_Id_0_218/Id_*.shp`, one polygon each.
- The `.prj` declares UTM zone 41S; the data is actually **zone 42** (EPSG:32642).
  GeoPandas resolved it correctly — reprojected coordinates land in Kazakhstan.
- Extent after reprojection to EPSG:4326: **lon 70.651–72.327, lat 50.642–51.773**.
- Field area: min 0.02 ha, **median 265 ha**, max 1122 ha.
  For scale: a European LUCAS field is typically under 10 ha.
- **Three degenerate polygons**: `Id_64` (0.017 ha), `Id_65` (0.13 ha),
  `Id_22` (0.38 ha). At 10 m resolution `Id_64` is under 2 pixels.

### 2.2 Spatial structure — two disjoint clusters

The fields form two blocks with Astana (51.1694 °N) in the empty space between:

| | fields | labelled | latitude | longitude |
|---|---:|---:|---|---|
| **north** | 134 | 126 | 51.468 – 51.773 | 70.651 – 71.445 |
| **south** | 85 | 78 | 50.642 – 51.025 | 71.841 – 72.327 |

- Empty latitude band 51.012 – 51.468 (≈50 km, **zero fields**).
- **Minimum point-to-point distance between any north and any south field: 61.7 km.**
- The bounding boxes are disjoint in **both** latitude and longitude.

This is a genuinely strict spatial holdout and the strongest part of the protocol.
Caveat to disclose: because the clusters differ in longitude too, a north→south
test confounds spatial generalisation with any regional difference (operator,
planting calendar, Sentinel-2 tile/orbit, labelling campaign).

### 2.3 Labels

Source: `field_labels.docx` — "Акмолинская область, 3–8 июля 2025 г", a table of
277 rows with polygon number, crop name (Russian), and X/Y coordinates.

Row numbering does **not** align with the shapefile stems (277 labels vs 219
polygons; labels start at 1, files at `Id_0`), so labels were matched
**spatially**: each label point joined to the polygon containing it.

- 266 of 273 parseable label points fell inside a polygon
- 209 of 219 polygons received at least one label
- 39 polygons contain more than one label point; **5 had conflicting crops and were dropped**
- Free-text notes were normalised by Russian stem: `пшеница всходы` → wheat,
  `пар гербицидный` → fallow land, `лен цветение` → flax
- **204 fields** with an unambiguous label

Known weakness: 33 of the evaluated fields have more than one label point, and
ties are broken by `mode()`, which on a tie returns the alphabetically first
crop. Not audited field by field.

### 2.4 Class distribution — severely imbalanced

After dropping classes with fewer than 5 labelled fields
(abandoned farmland 3, sweet clover 1, peas 1, millet 1):

| crop | total | north | south |
|---|---:|---:|---:|
| wheat | 161 | 99 | 62 |
| flax | 17 | 13 | 4 |
| fallow land | 14 | 10 | 4 |
| barley | 6 | 2 | 4 |
| **total** | **198** | **124** | **74** |

**Baselines that matter:**

| baseline | top-1 | macro-F1 |
|---|---:|---:|
| always predict "wheat" | **81.3 %** | **22.4 %** |
| uniform random | 25.0 % | — |

Top-1 accuracy is close to uninformative at this imbalance. **Macro-F1 is the
primary metric.** In the south test fold three of four classes have n=4.

---

## 3. What was built

| file | purpose |
|---|---|
| `inference/prepare/shapefiles_to_points.py` | merges 219 shapefiles → WGS84 GeoJSON + CSV, with a bbox sanity check |
| `inference/prepare/parse_field_labels.py` | parses the Russian .docx, stem-normalises crop names, spatially joins to polygons |
| `inference/prepare/gee_export_timeseries.js` | Earth Engine export of monthly Sentinel-2 composites |
| `inference/prepare/qc_timeseries.py` | pre-inference QC: completeness, value range, NDVI/NDSI seasonal profile, per-crop curves |
| `inference/prepare/make_dataset_from_csv.py` | reflectance CSV → model-ready HDF5 (`--missing`, `--drop-snow`) |
| `experiments/kazakhstan/evaluate_kz.py` | zero-shot sweep + linear probe with north/south spatial CV |

All run inside Docker (`tsclip-cpu`); there is no local Python on this machine.

---

## 4. Data QC (this part is solid)

From `qc_timeseries.py` on the 2025 export:

- **219/219 fields have all 12 months.** No missing observations.
- Value range **310 – 10 799 DN** — correct Sentinel-2 L2A scale.
- `S2_SR_HARMONIZED` verified correct: 2025 summer Kazakh DN sit within
  **−540 to +153** of 2018 LUCAS cropland DN, so the two years are on one
  radiometric scale and the 2018-trained normalisation constants apply.
- Band order in the CSV matches `BAND_NAMES` in the checkpoint exactly.

### Seasonal profile — the growing season is where it should be

| month | B2 | B4 | B8 | B11 | NDVI | NDSI | |
|---|---:|---:|---:|---:|---:|---:|---|
| Jan | 8522 | 8069 | 7782 | 1971 | −0.018 | 0.608 | **snow** |
| Feb | 9329 | 9237 | 9017 | 1540 | −0.012 | 0.713 | **snow** |
| Mar | 9134 | 9110 | 8837 | 1788 | −0.015 | 0.669 | **snow** |
| Apr | 865 | 1392 | 1891 | 2595 | 0.152 | −0.411 | |
| May | 853 | 1451 | 2103 | 2919 | 0.183 | −0.444 | |
| Jun | 764 | 1171 | 2600 | 2718 | 0.379 | −0.441 | |
| Jul | 567 | 811 | 2903 | 2311 | **0.563** | −0.468 | peak |
| Aug | 641 | 1124 | 2234 | 2364 | 0.331 | −0.448 | |
| Sep | 775 | 1409 | 2129 | 2692 | 0.203 | −0.440 | |
| Oct | 747 | 1396 | 2011 | 2884 | 0.181 | −0.481 | |
| Nov | 6672 | 6190 | 5927 | 2077 | −0.022 | 0.509 | **snow** |
| Dec | 8021 | 7782 | 7878 | 2295 | 0.006 | 0.537 | **snow** |

**Five of twelve months are snow**, and they passed the `SCL < 9` cloud filter —
Sentinel-2's scene classifier routinely fails to flag snow over farmland.

### Per-crop NDVI — the crops are genuinely distinguishable

| crop | n | Apr | May | Jun | Jul | Aug | Sep |
|---|---:|---:|---:|---:|---:|---:|---:|
| flax | 17 | 0.13 | 0.16 | 0.34 | **0.66** | 0.46 | 0.25 |
| wheat | 161 | 0.14 | 0.17 | 0.38 | 0.56 | 0.31 | 0.19 |
| barley | 6 | 0.16 | 0.15 | 0.38 | 0.46 | 0.22 | 0.18 |
| fallow land | 14 | 0.16 | 0.22 | 0.21 | 0.23 | 0.18 | 0.16 |

The curves separate as agronomy predicts: flax peaks highest and latest, barley
senesces earliest, fallow is flat. **The signal exists in the data.** Whether
TimeSenCLIP's embeddings capture it is the separate question below.

---

## 5. Results as measured

Two dataset variants: snow months kept as-is, and snow months treated as
unobserved (`--drop-snow`, filled with the masked value 1.0).

### 5.1 Zero-shot, by class-name wording (24 configs = 4 wordings × 6 prompt banks)

**Snow kept:**

| wording | top-1 range | macro-F1 range |
|---|---|---|
| `bare` | 11.6 – 19.2 % | 14.0 – 25.9 % |
| `field_of` | 11.1 – 18.2 % | 8.2 – 23.8 % |
| `phenology` | 56.6 – 73.2 % | 44.6 – **55.4 %** |
| `lucas` | 78.8 – **83.3 %** | 29.9 – 46.1 % |

**Snow masked:**

| wording | top-1 range | macro-F1 range |
|---|---|---|
| `bare` | 7.1 – 13.6 % | 3.5 – 12.6 % |
| `field_of` | 12.1 – 16.2 % | 11.0 – 16.6 % |
| `phenology` | 8.1 – 16.2 % | 8.6 – 15.4 % |
| `lucas` | 12.6 – 25.3 % | 8.9 – 19.6 % |

Reported **per wording, not pooled** — the distribution is bimodal, so a pooled
median describes nothing real. (My earlier "median 37.9 %" fell in an empty gap
with no config within 17 pp of it. That figure was meaningless.)

### 5.2 Linear probe on the same embeddings

Logistic regression, `class_weight='balanced'`, `C=1.0` fixed.

| split | snow kept | snow masked |
|---|---|---|
| train north → test south | 58.1 % / **56.4** | 56.8 % / **55.9** |
| train south → test north | 58.1 % / **46.9** | 69.4 % / **49.5** |
| random 5-fold *(leaky, see §6)* | 62.6 % / **52.7** | 73.3 % / **59.1** |

*(top-1 / macro-F1)*

---

## 6. Why these results are not usable

An independent adversarial audit checked the evaluation. It confirmed the code
is correct and found the interpretation is not. Verbatim from what it verified:

### 6.1 CRITICAL — the "keep the snow" finding is an artefact

I concluded that keeping snow months improved zero-shot substantially. **It does
not carry crop information.**

Winter DN (~8500 in January) exceed `mean + std` for 8 of the 10 Sen4Map
normalisation constants, so after `(x − mean)/std` and clamping to [0,1] those
months become **exactly 1.0 in 8 channels for essentially every field**
(across-field standard deviation 0.011 – 0.024).

The control: replace all five winter months with a **single dataset-median
winter spectrum, identical for every field** — carrying zero per-field
information — then re-run the same 24-config sweep.

| | median macro-F1 | max macro-F1 |
|---|---:|---:|
| real snow-kept data | 0.279 | 0.554 |
| constant substitute | 0.272 | 0.566 |

Statistically identical. Mean-centering the embeddings before the cosine makes
the raw-vs-masked gap **vanish entirely**.

The effect is a constant offset in embedding space that shifts which text anchor
wins for all fields simultaneously. With snow, the near-constant prediction lands
on "wheat" — correct 81.3 % of the time by base rate. **Conclusion withdrawn.**

### 6.2 CRITICAL — polygon medians are out of distribution

The GEE export I specified used `ee.Reducer.median()` over whole polygons.
TimeSenCLIP is a **1×1-pixel model** trained on the centre pixel of a LUCAS point.

Measured directly on real LUCAS data by median-reducing the 64×64 Sen4Map patch
instead of taking the centre pixel:

| aggregation | zero-shot land cover top-1 | macro-F1 |
|---|---:|---:|
| centre 1×1 (as trained) | 68.0 % | 0.450 |
| 16×16 (~2.5 ha) | 56.3 % | 0.334 |
| 64×64 (~41 ha) | 45.3 % | 0.249 |

Only **54.7 %** of the 64×64-aggregated predictions agree with the centre-pixel
ones. Kazakh fields are 265 ha median — roughly 6× past the worst case tested.

**This invalidates the input to every number in §5.** My error.

### 6.3 MAJOR — I contradicted my own numbers

I claimed snow handling mattered for zero-shot but not the probe. It does affect
the probe, in the **opposite** direction: masking snow *improves* it by +11.3 pp
top-1 (south→north) and +10.7 pp top-1 / +6.4 pp macro-F1 (5-fold). Only
north→south is flat, which is the split I happened to look at.

### 6.4 MAJOR — selection bias on best-of-24

Reporting the best of 24 configs scored on the same 198 fields is optimistic by
**+8 to +11 pp**. Monte-Carlo on this class support gives a macro-F1 sampling SD
of 4.4 – 5.5 pp, and E[max of 24 equally-skilled configs] sits +10.8 pp above the
common mean. That is the same magnitude as the entire effect being claimed.

### 6.5 MAJOR — the random 5-fold leaks spatially

- Median nearest-neighbour distance **1.37 km**; 83.3 % of fields have a
  neighbour within 2 km.
- Single-linkage at 2 km yields **67 connected components for 198 fields** —
  effective n ≈ 67, a 2.96× variance inflation.
- Nearest neighbours share a crop **75.8 %** of the time vs 67.3 % for random
  pairs, decaying monotonically with distance.

Under random 5-fold, ~80 % of a test field's close neighbours are in training.

### 6.6 MAJOR — confidence intervals swamp the effects

South fold: flax 4, fallow 4, barley 4. Exact Clopper-Pearson 95 % CI on a 2/4
recall is **[6.8 %, 93.2 %]** — 86.5 pp wide. South-fold macro-F1 sampling SD is
7.5 – 9.6 pp, i.e. **±15 to ±19 pp**. No difference under ~20 pp on that fold is
real. North barley has n=2, which is worse.

### 6.7 MAJOR — the 83.3 % config is a wheat prior, not skill

`lucas` uses verbatim LUCAS/Sen4Map training labels, so "Common wheat" sits near
the centroid of generic crop-field embeddings. All six of its templates land in
78.8 – 83.3 %. 83.3 % is 165/198 vs 161/198 for always-wheat: **+4 fields**,
one-sided exact binomial p = 0.0625 before any multiple-comparison correction.

### 6.8 MAJOR — the probe loses to a trivial classifier on accuracy

On north→south the probe gets 56.8 % top-1, but the south subset is 62/74 =
**83.8 % wheat**. "Always say wheat" scores 83.8 % there. The probe is 27 pp
worse. That is a defensible consequence of `class_weight='balanced'` — it trades
27 pp of accuracy for 33 pp of macro-F1 (0.224 → 0.559) — but it must be stated,
not hidden behind macro-F1 alone.

### 6.9 Bug found and fixed

`keep`, `cls_idx`, `n_cls` and both printed baselines were computed **before**
dropping fields absent from the HDF5, so the printed baseline could describe a
different set than the one evaluated, and a class wiped out by the drop would
still contribute a guaranteed 0.0 F1 to every macro-F1. Fixed; a NaN-latitude
guard and a class-completeness assertion were added.

### 6.10 What the audit confirmed as correct

- Embedding-to-label matching — no leakage, no misalignment
- No preprocessing fitted on all data; `C=1.0` fixed, so no tuning leakage
- North/south holdout genuinely disjoint (61.7 km minimum separation)
- Band order matches the checkpoint exactly
- `S2_SR_HARMONIZED` correctly aligns 2025 with 2018

---

## 7. What to do next

1. **Re-run the GEE export.** `inference/prepare/gee_export_timeseries.js` has been
   rewritten to sample **25 individual interior pixels per field**
   (`ee.Reducer.first()`, inward 30 m buffer to avoid field edges, fixed seed).
   Output ≈ 219 × 25 × 12 = 65 700 rows.
2. **Encode each pixel separately**, then aggregate embeddings (or vote
   predictions) per field. Not yet written.
3. **Exclude the five winter months from any zero-shot comparison** — they are
   saturated and carry no per-field variance.
4. **Report zero-shot per class-wording**, never a pooled median, and never a
   single selected winner. If a winner must be named, select on one zone and
   report on the other.
5. **Replace random 5-fold with `StratifiedGroupKFold`**, groups = 2 km
   connected components (67 groups), repeated over 20+ seeds, pooling
   out-of-fold predictions rather than averaging per-fold macro-F1.
6. **Report bootstrap CIs and per-class support inline** — e.g.
   `flax F1 0.50 (n=4, recall CI [6.8 %, 93.2 %])`.
7. **Consider making wheat-vs-other the primary result.** With n=74 in the south
   fold, a binary task can support a real conclusion; the 4-class task cannot.
8. Drop or flag the three sub-1-ha polygons.

---

## 8. What can honestly be said today

**Supported:**
- The end-to-end pipeline works and the input data is sound (§4).
- Crop types are distinguishable in the raw NDVI time series (§4).
- The spatial holdout is strict and well constructed (§2.2).

**Not supported:**
- That zero-shot TimeSenCLIP transfers to Kazakh crops. The only good-looking
  result was an artefact (§6.1), computed on out-of-distribution inputs (§6.2).
- Any specific accuracy figure from §5.

**Plausible but unproven:**
- That the embeddings carry real crop signal. The probe reaches ~2.45× the
  majority macro-F1 baseline under a strict spatial holdout, which is suggestive
  — but it rests on n=2 folds, ±15–19 pp CIs, and inputs that need regenerating.

The honest position: **the infrastructure is validated, the science is not yet
done.** Nothing in §5 should appear in a report or paper as it stands.
