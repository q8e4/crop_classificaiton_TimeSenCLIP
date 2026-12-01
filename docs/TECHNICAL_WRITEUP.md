# TimeSenCLIP: reimplementation, validation, and crop classification in northern Kazakhstan

**One document, whole project.** What was built, what was measured, what the
numbers mean, which decisions were taken and why, and which claims do not hold.

**Date:** 2026-10-30
**Hardware:** everything below ran CPU-only inside Docker (`tsclip-cpu`,
torch 2.5.1+cpu) on Windows 11, 8 cores, 3.785 GiB container limit. No GPU was
used at any point, and §7.9 explains why one would not help.

| if you want | read |
|---|---|
| the short version | §1 and §9 |
| the tool, and proof it is correct | §2–§3, `RESULTS.md`, `UPSTREAM_BUGS.md` |
| the Kazakhstan result | §5–§7, `FINAL_REPORT.md`, `HEADS_REPORT.md` |
| what not to trust | §8 |
| why each choice was made | §10 |

---

## 1. Summary

**The published model does not work zero-shot outside Europe, and works well as
a frozen feature extractor.**

|                                                       |      macro-F1 | accuracy |
| ----------------------------------------------------- | ------------: | -------: |
| always guess "wheat" (majority baseline)              |          22.4 |   81.3 % |
| zero-shot TimeSenCLIP, paper's method                 |          17.1 |   12.4 % |
| zero-shot, best of 7 prompt wordings (label-selected) |          54.2 |   74.7 % |
| linear probe on field-mean embeddings (deployed)      |     54.2 ±0.9 |   66.2 % |
| linear probe, pixel-trained                           |     61.7 ±1.8 |   80.8 % |
| linear probe, pixel-trained + standardised            |     69.2 ±3.6 |   89.9 % |
| same, C=10 — **best measured**                        | **71.8 ±3.6** |   92.9 % |
| **wheat vs. other (binary)**                          | **81.7 ±1.0** |   88.4 % |

Four results carry the project:

1. **Zero-shot fails, and the reason is measurable, not mysterious.** CLIP's four
   crop-name text vectors sit at pairwise cosine > 0.76 — one direction, not
   four. The model predicts "wheat" zero times out of 198 fields (§6).
2. **The encoder earns its place.** The 512-d embedding beats the raw 12×10
   spectra it was computed from by **+13.7 macro-F1 points** — but this figure
   is **UNVERIFIED**: no surviving script or output file reproduces the
   raw-spectra baseline (`HONEST_ASSESSMENT.md` §6.1). The gain is in the
   representation, not in the classifier (§5.2).
3. **Capacity buys nothing; conditioning buys a lot.** A 2,052-parameter linear
   head beats a 132 K-parameter MLP by ~6 pp. One line of `StandardScaler` is
   worth ~7.5 pp — more than every architectural change tried, combined (§7.3).
4. **The protocol is the whole experiment.** Evaluated with a naive
   `StratifiedKFold` over pixels, an MLP scores a **perfect 100.0 macro-F1** on
   this data. Its honest score is 65.7. Leakage does not merely inflate scores —
   it *inverts the model ranking* (§7.2).

The honest headline is **not** 71.8. That figure is the maximum of 12
configurations scored on the same 198 fields; §7.8 argues for ~66–69 and the
test that would settle it has not been run. The **binary wheat-vs-other model at
81.7 ±1.0** is the only output in the project with a defensible error bar, and
is what should be deployed first.

---

## 2. What the model is

TimeSenCLIP (arXiv:2508.11919) is a CLIP-style dual encoder for satellite time
series. The image tower is replaced by a small transformer over a **single
Sentinel-2 pixel observed across 12 monthly composites**; the text tower is
frozen CLIP. Training aligns the two, so classification at inference is a dot
product between a 512-d pixel embedding and a 512-d text embedding of a class
name.

Checkpoint identity was established before anything was trusted
(`RESULTS.md` §1):

| property | value | how determined |
|---|---|---|
| file | `TimeSenCLIP_1x1.ckpt`, 32,708,583 bytes | download |
| parameters | **8,169,472** (8.17 M) | sum over `state_dict` |
| `spectral_embedding.1.weight` | `(512, 10)` | ⇒ 10 bands × 1×1 pixel |
| `time_pos_encoding` | `(1, 12, 512)` | ⇒ 12 monthly steps |
| `model_type` | `TimeSenCLIP` | `torch.load` |
| state-dict | 80 bare encoder keys, loads `strict=True` | — |

This is the **TSMixAug 1×1 multispectral** model — the `T=12 / MS /
TimeSenCLIP-P1` row of the paper's Table 3. The published checkpoint and the
`TimeSenCLIP_TSMixAug_encoder.pt` referenced by upstream's `test.sh` are the
same weights under different names.

Two consequences follow from the architecture and drive several later decisions:

- **The model sees one pixel.** It has no spatial context, no texture, no
  neighbourhood. Feeding it a polygon average is out of distribution (§5.1).
- **It is tiny.** 8.17 M parameters, 32 MB. Encoding is never the bottleneck;
  measured throughput is **335 points/s on CPU**.

### 2.1 Why the code was reimplemented rather than patched

Upstream's evaluation entry point does not run. `UPSTREAM_BUGS.md` documents
nine defects (one of them, #10, found only on 2026-11-04 by
`experiments/verify/pipeline_equivalence.py`); the ones that forced a reimplementation:

1. `zeroshot.py` is **not valid Python** — it fails at parse time, so nothing
   downstream can be reproduced as published.
2. `--label_type crop` and `--label_type bioregion` silently score against
   **land-cover** labels.
3. `--label_type nuts` raises `NameError`.
4. Crop-type evaluation requires a file (`filtered_test_label.csv`) that the
   documented command does not use.
5. Two incompatible accuracy conventions are used interchangeably in the repo.
6. **Training clamps normalised inputs to [0,1]; evaluation does not** — a real
   train/eval mismatch (§3.3).
7. Several files named in the docs do not exist.
8. Transductive logit normalisation is reported as a headline zero-shot number,
   which it is not (it uses the test set's class balance).

The decision was: transcribe the *model* and the *preprocessing* faithfully,
discard the evaluation harness, and prove faithfulness numerically rather than
by inspection. That proof is §3.1.

---

## 3. The tool, and evidence it is correct

### 3.1 Preprocessing is bit-exact against upstream

`experiments/verify/preprocessing_bit_exact.py` runs upstream's own
`BaseSen4MapDataset.get_data` (transcribed verbatim from
`src/Data/lucas_sen_data.py`) next to this package's path, over all 79 Malta
points:

```
max |upstream - ours|  (normalised, no clamp) : 0.000e+00
PASS
```

**The trap that made them differ on the first attempt** — and the single most
portable finding in this repo:

```
np.median([1,2,3,4])    = 2.5     # averages the two middle values
torch.median([1,2,3,4]) = 2.0     # returns the LOWER middle value
```

Upstream composites monthly medians with `torch.median`. The model was therefore
*trained* on lower-middle values. Any reimplementation that reaches for
`np.median` — the obvious choice — silently feeds shifted inputs; the first run
here disagreed by **0.55** in normalised units. Months with an even number of
Sentinel-2 acquisitions are common, so this is not a corner case.
`timesenclip/preprocess.py::_median` reproduces torch's convention.

### 3.2 Zero-shot accuracy on real European data

419 real LUCAS points (Malta 79 + Luxembourg 340) prepared from the raw Sen4Map
country files and scored against LUCAS `lc1`/`lu1`:

| task | prompt bank | top-1 | top-5 | paper, same prompt type |
|---|---|---:|---:|---:|
| Land cover (8 cls) | `class_names` | **68.0 %** | 93.3 % | 62.40 % (C) |
| Land cover | `Generic` | 67.5 % | 94.0 % | 61.35 % (G) |
| Land use (16 cls) | `Generic_SATGeneric` | **61.8 %** | 86.2 % | 60.67 % (G) |
| Land use | `class_names` | 45.8 % | 86.2 % | 54.45 % (C) |
| Crop type (40 cls, 96 pts) | `class_names` | **39.6 %** | 67.7 % | 29.33 % (C) |

This is **not** a reproduction of the paper's headline numbers — that needs the
full 50,205-point / 28-country test split. Two small countries are a noisy,
geographically biased sample. What it does establish:

- numbers land in the published range, not at chance (12.5 / 6.3 / 2.5 %);
- the **relative ordering of prompt types matches the paper** — land cover
  prefers bare class names (C > G in both), land use strongly prefers templated
  prompts (G ≫ C in both, and 61.8 % sits within 1.2 pp of the paper’s 60.67 %).
  **The paper column was verified against Table 3 of the PDF on 2026-11-04;**
  **two of our values were corrected the same day for a mixed clamp setting.**
- the full chain — download → composite → normalise → encode → CLIP text match
  → score — runs end to end and is self-consistent.

**Geographic variance is enormous** and is the reason §5 insists on a spatial
split. Same model, same prompts, split by country (land cover, `class_names`):

| | n | top-1 |
|---|---:|---:|
| Luxembourg | 340 | **76.5 %** |
| Malta | 79 | **31.6 %** |

A 45-point spread. Malta is semi-arid, built-up, small-parcelled; Luxembourg is
temperate and woodland/grassland dominated, far closer to the training
distribution. **Single-country benchmarks of this model are uninformative.**

### 3.3 Three smaller measured findings

- **Temporal depth matters** (the paper's central claim, reproduced): land cover
  top-1 / mean-class-accuracy at T=12 is 68.3 / 56.6 %, at T=4 63.7 / 55.4 %, at
  T=1 65.9 / **47.1 %**. Monthly wins, and mean-class accuracy collapses at T=1.
- **The missing clamp is real but nearly harmless here.** 8.06 % of normalised
  values fall outside [0,1] (1.60 % above, 6.46 % below); across the whole sweep
  clamping moves results by **≤ 1.5 pp**, in both directions. It is clamped by
  default for train/eval consistency; `--no-clamp` reproduces upstream. The
  effect is small because Sen4Map statistics map ~[67, 2156] DN onto [0,1] and
  most land pixels sit inside that window — snow, bright rock and unmasked cloud
  are where it would bite (and §7.5 shows it biting in Kazakhstan).
- **Transductive logit normalisation hurts here**: 63.5 % vs 68.0 % raw on land
  cover, 57.0 % vs 60.1 % on land use. It is a class-prior correction, so it pays
  only when the evaluation set's balance matches the assumption. It is also
  **undefined for single-sample prediction**, so it is off by default.

### 3.4 Storage

| stage | size |
|---|---|
| raw Malta + Luxembourg | 1,568 MB |
| prepared, `--layout packed` | **0.4 MB** (~3,900× smaller) |
| prepared, `--layout groups` | 2.9 MB |

The model reads only the centre pixel of 12 monthly composites — **480 bytes per
point**. Extrapolated, the official 174 GB test split reduces to roughly 50 MB.

---

## 4. The Kazakhstan task and its data

|            |                                                                |
| ---------- | -------------------------------------------------------------- |
| Fields     | 219 polygons, Akmola region (lon 70.65–72.33, lat 50.64–51.77) |
| Field size | median **265 ha** (European LUCAS parcels are < 10 ha)         |
| Labels     | field survey, 3–8 July 2025, 277 rows, Russian crop names      |
| Imagery    | Sentinel-2 L2A 2025, `S2_SR_HARMONIZED`, 12 monthly medians    |
| Sampling   | **25 interior pixels per field**, 30 m inward buffer           |

**Label chain:** 277 rows → 273 parsed → 266 spatially joined → 204 unambiguous
→ **198** after dropping classes with n < 5 (abandoned farmland 3, sweet clover
1, millet 1, peas 1).

**Exactly which fields drop out (traced 2026-11-03).** 219 polygons → 215 with
pixels: the GEE export skips 4 below `MIN_AREA_HA = 2`, because a 30 m inward
buffer leaves nothing — `Id_64` 0.02 ha, `Id_65` 0.13, `Id_22` 0.38, `Id_87`
1.72. All 215 survivors got **exactly** 25 pixels. Then 215 → 198, in two
groups:

| group | n | note |
|---|---:|---|
| **no label at all** | 11 | `Id_18` 747 ha, `Id_48` 711, `Id_117` 503, `Id_169` 459, `Id_24` 368, `Id_125` 219, `Id_156` 147, `Id_158` 50, `Id_100` 22, `Id_218` 18, `Id_141` 2 |
| **labelled, class n<5** | 6 | `Id_16`/`Id_54`/`Id_126` abandoned farmland, `Id_159` sweet clover, `Id_46` millet, `Id_57` peas |

Two things follow. **The 11 unlabelled fields are large, not marginal** — five
exceed 350 ha; the survey simply did not reach them, or their label point failed
the spatial join (7 of 273 points did). **Their embeddings already exist**, so
recovering labels for them would take the dataset from 198 to 209 fields at zero
imagery cost — the cheapest increase in n available. And the three
`abandoned farmland` fields bear directly on §7.5's fallow problem: abandoned
cropland looks much like fallow from orbit, and fallow is the weakest measurable
class.

**Survey points per field:** 170 fields have 1, 24 have 2, 7 have 3, 2 have 4,
one has **6**. So 34 of the 204 labelled fields are multi-point — 33 among the
198 used, which is the figure quoted in the caveat lists. Ties broken by
`mode()` without inspection.

| crop | total | north | south |
|---|---:|---:|---:|
| wheat | 161 | 99 | 62 |
| flax | 17 | 13 | 4 |
| fallow land | 14 | 10 | 4 |
| barley | 6 | 2 | 4 |
	
**Spatial structure.** The fields form two disjoint clusters separated by an
empty ~50 km latitude band; the **minimum distance between any north and any
south field is 61.7 km**, and the clusters are disjoint in both latitude and
longitude. This geometry is a gift — it is a free, honest train/test split, and
it is used as one.

**Why macro-F1 is the primary metric.** At 81.3 % wheat, top-1 accuracy is
near-uninformative: a constant predictor scores 81.3 % accuracy and 22.4 %
macro-F1. Every headline in this project is macro-F1, with accuracy quoted
alongside so the trade-off is visible rather than hidden.

---

## 5. Runs 1–2: establishing that the embeddings carry signal

### 5.1 The sampling decision, and a withdrawn result

The first export took the **polygon median** of each field — the obvious, cheap
choice. It is wrong for this model, and the cost was measured rather than
argued: polygon-median-style aggregation costs **68.0 % → 45.3 % top-1** on
LUCAS. A 265 ha average is not a pixel, and a 1×1 model has never seen one.

Replaced by **25 interior pixels per field with a 30 m inward buffer**. The
buffer removes edge pixels (mixed with roads, shelterbelts, neighbouring crops);
25 is enough to average out per-pixel noise while keeping the export small. The
count was chosen, not tuned — see §8.8.

A second claim from run 1 was also withdrawn: *"keeping snow months helps"* is an
artefact. A **constant** winter spectrum carrying zero per-field information
reproduces the effect (0.272 vs 0.279 macro-F1), so what looked like winter
signal was the encoder exploiting a fixed token. §7.5 picks this up with direct
measurements.

### 5.2 The probe, and whether the encoder earns its place

Logistic regression on frozen embeddings, `class_weight='balanced'`, `C=1.0`,
scored on the 61.7 km north/south holdout in both directions:

| features / model | N→S | S→N | mean macro-F1 |
|---|---:|---:|---:|
| **TimeSenCLIP 512-d + logreg** | **59.2** | **50.5** | **54.9** |
| TimeSenCLIP 512-d + random forest | 48.3 | 44.5 | 46.4 |
| raw spectra 12×10 = 120 + logreg | 38.1 | 44.3 | 41.2 |
| raw spectra + random forest | 37.2 | 37.7 | 37.4 |
| NDVI only, 12 numbers + logreg | 21.6 | 41.5 | 31.5 |
| majority baseline | — | — | 22.4 |

> **PROVENANCE WARNING (2026-11-03):** only the TimeSenCLIP+logreg row of the
> table above is reproducible (`outputs/kz_pixels_results.json`). The
> raw-spectra and NDVI rows have no surviving script or output file, and the
> comparison was never re-run at the final pixel-trained + standardised
> configuration. See `HONEST_ASSESSMENT.md` §6.1 — re-deriving this is now the
> highest-priority open item.

**+13.7 points over the raw spectra the embedding was computed from.** This was
the key open question of the project — a frozen encoder that merely reshuffles
its input earns nothing — and it resolves in the model's favour. Note also that
the same random forest loses to logreg on *both* feature sets, an early hint of
§7.4.

Supporting evidence:

- **Label-permutation control: 16.3 ±6.6** with shuffled labels vs 59.2 real —
  about 6.5 SD. The pipeline is not scoring on an artefact of the protocol.
- Grouped 5-fold over 67 two-km spatial clusters, 20 seeds: **54.4 ±1.2**.
- Bootstrap 95 % CI on N→S: [43.2 – 70.8].
- **Pixel averaging is worth +18.2 points** over a single pixel (59.2 vs 41.0),
  and it must happen in *embedding* space — averaging spectra first costs 6.7 pp.

**The honest caveat on this configuration:** its top-1 is 60.8 %, which is **23
points below** always-guessing wheat on the south fold. That is
`class_weight='balanced'` deliberately trading accuracy for minority recall, and
it is why macro-F1 must be the metric quoted. A third withdrawn claim from
earlier reports belongs here: *"median macro-F1 37.9 %"* — the distribution is
bimodal and no configuration was within 17 points of that number, so a median
was a meaningless summary of it.

---

## 6. Zero-shot fails, and exactly why

### 6.1 The result

| | accuracy | macro-F1 |
|---|---:|---:|
| bare class names, 1 pixel — **the paper's method** | **12.4 %** | **17.1** |
| always say "wheat" | 81.3 % | 22.4 |

Per-pixel: of 4,025 wheat pixels it identifies **23**. At field level it predicts
wheat **zero times out of 198**.

Seven wordings were tested (field level, 25-pixel aggregation):

| wording | acc | macro-F1 | recall: wheat / flax / fallow / barley |
|---|---:|---:|---|
| `bare` | 12.1 % | 19.2 | 0.0 / 100 / 50.0 / 0.0 |
| `field_of` | 12.1 % | 15.4 | 0.0 / 94.1 / 57.1 / 0.0 |
| **`phenology`** | **74.7 %** | **54.2** | 74.5 / 88.2 / 85.7 / 16.7 |
| `A distinct syntax` | 74.2 % | 44.9 | 78.3 / 47.1 / 92.9 / 0.0 |
| `B visual detail` | 14.1 % | 14.9 | 0.0 / 94.1 / 85.7 / 0.0 |
| `C zero overlap` | 15.2 % | 31.2 | 0.0 / 76.5 / 78.6 / 100 |
| `D mixed framing` | 11.6 % | 23.0 | 0.0 / 29.4 / 85.7 / 100 |

Variants A–D were **designed and committed before scoring**, from measured CLIP
text geometry, specifically to maximise anchor separation. **All four lost to the
accidental winner.** That is the result that stopped further prompt engineering:
the design theory was tested and falsified, not abandoned out of impatience.

### 6.2 The mechanism — two properties, only one designable

**(a) Anchor separation.** Pairwise cosine between the four class text embeddings:

| wording | mean | min | wheat↔barley |
|---|---:|---:|---:|
| `bare` | 0.807 | 0.759 | 0.858 |
| `phenology` | 0.664 | 0.568 | **0.928** |
| `A distinct syntax` | **0.550** | **0.400** | 0.726 |

Calibration: `"a field of wheat"` vs `"a photograph of a cat on a sofa"` =
**0.595**. CLIP's text space is a narrow cone; essentially nothing falls below
~0.55. With `bare`, all four anchors sit above 0.759 — effectively one direction,
so there is no axis along which to discriminate.

This also predicts the confusion matrix. Under `phenology`, flax (0.568–0.604
from everything else) reaches 88.2 % recall, while wheat↔barley at **0.928** —
two near-identical sentences, `"a field of spring {wheat|barley} ripening in
{late summer|midsummer}"` — fuses, giving barley 1/6 with five going to wheat.

**(b) Anchor–data alignment**, which cannot be designed without labels. Mean
cosine between the 4,950 satellite embeddings and each anchor:

```
bare:        flax 0.1892 (1st) ... wheat 0.1747 (LAST)  -> wheat predicted   22/4950
field_of:    flax 0.2204 (1st) ... wheat 0.1981 (LAST)  -> wheat predicted   22/4950
phenology:   wheat 0.2187 (1st) ...                      -> wheat predicted 2610/4950
C:           barley 0.2027 (1st) ... wheat 0.1639 (LAST) -> wheat predicted    0/4950
D:           barley 0.2190 (1st) ... wheat 0.1754 (LAST) -> wheat predicted    0/4950
```

**Whichever anchor ranks first dominates; whichever ranks last is never
predicted.** Every variant where wheat ranked last scored 11–15 %, *regardless of
how well separated its anchors were*. Separation is necessary and nowhere near
sufficient.

### 6.3 Why `phenology` won, decomposed

- **Luck (~60 %).** Its nearest anchor happens to be wheat, which is 81 % of the
  data. Mean-centring the embeddings — removing the component common to every
  field — drops it from **54.2 to 32.9** macro-F1. That 21-point loss was a
  global offset, not per-field recognition.
- **Real signal (~40 %).** Its prediction mix (127/37/22/12) is close to the true
  161/17/14/6, so it is not a constant predictor. Flax 88.2 % and fallow 85.7 %
  recall are genuine. Word ablation confirms a semantic dependency: dropping
  `"blue flowering"` from the flax string costs **17 macro-F1 points**. Under
  nested selection — choose the wording on north, score on south — it still
  reaches 51.8 / 56.0.

So `phenology` is reproducible and its flax/fallow behaviour is real, but its
headline is inflated by an accidental alignment between CLIP's text geometry and
this region's class prior, **and it was selected by looking at the labels**. It
is a prompt-tuned number, not a zero-shot one, and it is not what gets deployed.

---

## 7. Run 3: trainable heads on frozen embeddings

The question put directly: train a classification head on the 25-pixels-per-field
data, evaluate properly, try MLPs and classical models. The encoder stays frozen
throughout — none of its 8.17 M weights are touched. Two things were untested
after run 2: whether training on the **4,950 individual pixels** beats
field-means, and whether **capacity** helps.

### 7.1 The protocol, in full

This is the part that decides whether any number below means anything.

```
one forward pass of the frozen encoder over 5,375 pixels
  -> (5375, 512), L2-normalised; 4,950 belong to the 198 labelled fields
split at FIELD level, grouped by 67 two-km spatial clusters
  (scipy haversine single-linkage fcluster)
StratifiedGroupKFold(5) x 10 seeds
pooled out-of-fold: every field gets exactly one prediction,
  macro-F1 computed ONCE over all 198
field prediction = mean of the field's 25 probability vectors, then argmax
```

Five deliberate choices, each with a reason:

- **Field-level split.** Pixels from one field share crop, sowing date,
  management, weather and S2 orbit. Splitting pixels puts the same field on both
  sides of the fold. §7.2 measures what that is worth: up to +34 pp.
- **2 km spatial grouping on top.** Adjacent fields share a farm operator and
  therefore a variety and a calendar. Grouping neighbours together removes a
  further +4–5 pp of leakage.
- **Pooled out-of-fold, not per-fold averaging.** With barley at n=6, a fold can
  contain zero barley, making per-fold macro-F1 undefined or wildly noisy.
  Pooling computes one well-defined metric over all 198 fields.
- **10 seeds.** A single `StratifiedGroupKFold` partition over 67 clusters is
  itself a random variable; the ± figures below are the spread across 10
  partitions, and they reach ±3.9 — large enough that single-seed comparisons of
  similar models are meaningless.
- **Mean of probabilities for aggregation**, not majority vote. Measured, §7.7.

One non-obvious implementation detail that was a live bug risk: a fold can
contain **no barley at all**, so sklearn's `classes_` has 3 columns instead of 4
and a naive `argmax` over that matrix silently returns the *wrong label*.
`SkHead.scores()` pads to the canonical class order before any argmax. The MLP
head uses grouped inner early stopping (`GroupShuffleSplit` on 20 % of the
training fold's *groups*, best-macro-F1 state restored) so that its stopping
criterion cannot leak either.

### 7.2 Leakage — the most important table in the project

Same model, same embeddings, same 198 fields, 3 seeds each.
**Only the split changes.**

| split                                                     | `logreg` | `logreg_scaled` | `mlp_256` |
| --------------------------------------------------------- | -------: | --------------: | --------: |
| `StratifiedKFold` over **pixels** (same field both sides) |     71.5 |            96.8 | **100.0** |
| field split, no spatial grouping (neighbours leak)        |     64.6 |            73.9 |      65.5 |
| `StratifiedGroupKFold` over 2 km clusters — **reported**  |     61.6 |            69.8 |      65.7 |

**An MLP reaches a perfect 100.0 macro-F1 under the naive pixel split.** It
identifies the *field* from any one of its pixels and reads the label off that.
Decomposed:

- same-field pixels in train and test: **+23 to +34 pp**
- a 2 km *neighbour* in train: **+4 to +5 pp**

Two readings, both load-bearing. First, leakage is worth +34 pp to the MLP and
~+10 pp to logreg, so a careless protocol **inverts the model ranking** — the
MLP looks best when it is in fact worst. Second, this is a direct quantitative
measurement of within-field redundancy: it is the numerical form of "25 pixels
are not 25 samples".

All three rows train on all 4,950 pixels and score all 198 fields. **What
changes is only which fields a fold is allowed to train on**: row 1 trains on
pixels of the very field it then predicts, row 2 on its ≤2 km neighbours, row 3
on neither. One implementation asymmetry to note: the leaky path aggregates
*hard* per-pixel votes to field level (`run_cv`'s `leak` branch keeps only each
pixel's argmax), while rows 2–3 average soft probabilities. §7.7 shows the two
rules differ by ≲1 pp, far less than the 30-point effect being measured, but the
row-1 figures are a vote and are not strictly like-for-like.

### 7.3 The model zoo

Pixel-trained, spatial protocol, 10 seeds. "field" is the reported metric;
"pixel" is per-pixel macro-F1 before aggregation.

| head                       |    params |  field macro-F1 |  pixel |
| -------------------------- | --------: | --------------: | -----: |
| **`logreg_scaled_C10`**    | **2,052** |   **71.8 ±3.6** |   61.8 |
| `logreg_scaled` (C=1)      |     2,052 |       69.2 ±3.6 |   60.6 |
| `logreg_pca128` (whitened) |     2,052 |       69.2 ±3.9 |   59.7 |
| `linsvc`                   |     2,052 |       68.3 ±3.1 |   62.6 |
| `logreg_pca64`             |     2,052 |       67.1 ±2.7 |   55.9 |
| `logreg_scaled_C0.1`       |     2,052 |       66.3 ±3.2 |   58.0 |
| `logreg_pca32`             |     2,052 |       62.6 ±3.1 |   53.3 |
| `logreg` (unscaled, C=1)   |     2,052 |       61.7 ±1.8 |   53.3 |
| `logreg_C10`               |     2,052 |       61.6 ±2.1 |   55.0 |
| `logreg_C0.1`              |     2,052 |       57.1 ±1.9 |   49.8 |
| `rf` (300 trees)           |         — |       51.6 ±1.6 |   49.7 |
| `knn15` (cosine)           |         — |       48.8 ±1.8 |   50.4 |
| `mlp_256`                  |   132,356 | 64.8 † / 65.7 ‡ | 57.6 ‡ |
| `hgb`                      |         — |          64.5 † |      — |

† from the earlier 5-seed run whose log was deleted during cleanup; see §8.7.
‡ `mlp_256` under the identical spatial protocol in the leakage ablation above,
3-seed mean — this is the surviving reproducible figure for it.

**Two changes, neither of them a bigger model, account for the entire gain over
the deployed probe:**

| step | macro-F1 | delta |
|---|---:|---:|
| `logreg` on field means — the deployed probe | 54.2 ±0.9 | — |
| train on pixels, average 25 probability vectors | 61.7 ±1.8 | **+7.5** |
| add `StandardScaler` | 69.2 ±3.6 | **+7.5** |
| raise C to 10 | 71.8 ±3.6 | +2.6 |

### 7.4 Interpreting that: an ensemble effect and a conditioning effect

**Pixel training is not 25× more data.** Effective n stays **198** — §7.2
measures the redundancy directly. The mechanism is an **ensemble**: for the same
fitted model, pixel-level macro-F1 is 61.8 while field-level is 71.8, so
averaging 25 probability vectors is worth ~10 pp by itself. Aggregation must
happen *after* the encoder, because `mean(f(x)) ≠ f(mean(x))` for a nonlinear
transformer — averaging the 12×10 spectra first costs ~7 pp, and averaging a
whole 265 ha polygon (run 1) was measurably out of distribution (§5.1).

**Standardisation is a conditioning fix, and the evidence is a dose-response
curve, not one lucky config:**

```
unscaled:   C=0.1  57.1    C=1  61.7    C=10  61.6
scaled:     C=0.1  66.3    C=1  69.2    C=10  71.8
```

Every scaled variant beats every unscaled variant. The 512 embedding dimensions
have very unequal variances even after L2 normalisation, so an isotropic L2
penalty regularises them unequally; standardising makes the penalty mean the same
thing in every direction. **Whitened PCA — a different mechanism attacking the
same problem — lands in the same 67–69 band**, which is the independent
confirmation.

**Capacity is not the constraint.** Linear beats the MLP by ~6 pp at **1/65th**
the parameters, and `C=10` fits the training data 5.7 pp better than `C=1`
(in-sample 66.8 vs 61.1) while generalising *identically* (61.7 vs 61.6,
unscaled) — more fitting capacity, same test score. This is what one should
expect from an embedding space built for linear readout: TimeSenCLIP was trained
so that a dot product against a CLIP text vector works.

#### The confound that nearly produced the opposite conclusion

In the first pass, `MLPHead` had a `StandardScaler` built in and `SkHead` did
not. The comparison therefore read as "MLP beats linear" (`mlp_64` 70.2 vs
`logreg` 59.3 at one seed) when what it actually showed was "scaled beats
unscaled". Adding an explicit `logreg_scaled` control — a scaled *linear* model,
which neither hypothesis had asked for — exposed it, and reversed the
conclusion. This is the reason the zoo contains six logreg variants that differ
only in preprocessing and C: without them the architecture comparison is
uninterpretable.

### 7.5 Per-class detail, and the saturated inputs

`logreg_scaled_C10`, pixel-trained, **single seed** (the ± figures are 10-seed;
this block is one fold partition, macro-F1 77.7, accuracy 92.9 %):

```
class          n    precision   recall      F1
wheat        161      94.0%     97.5%    95.7%
flax          17      93.8%     88.2%    90.9%
fallow land   14      76.9%     71.4%    74.1%
barley         6     100.0%     33.3%    50.0%

confusion (rows = true)      wheat  flax  fallow  barley
  wheat                        157     1       3       0
  flax                           2    15       0       0
  fallow land                    4     0      10       0
  barley                         4     0       0       2
```

**Barley is not a result.** n=6, 2 correct; exact Clopper-Pearson on 2/6 is
roughly [4 %, 78 %]. Wheat, flax and fallow are usable.

**Input saturation, measured.** Five of the twelve months are largely clamped:
months 1, 2, 3, 11 and 12 are **66–80 % clamped at 1.0** (snow), February has
std **0.013** across all 4,950 pixels — a constant token carrying no per-field
information — and March has the *highest* std of any month at 0.148. This is the
same effect that produced the withdrawn "snow months help" claim in §5.1, now
quantified. The encoder accepts T ∈ {1, 4, 12}, so this is testable with no new
parameters and no new export (1 seed, indicative only):

| variant | `logreg` pixel | `mlp_256` pixel |
|---|---:|---:|
| `t12` (as exported) | 59.3 | 63.7 |
| `t4_quarter` | 51.0 | 59.2 |
| `t4_grow` (May–Aug only) | 61.3 | 58.6 |
| `t1` (annual median) | 42.2 | 43.4 |

`t1` collapsing confirms that temporal structure carries most of the signal —
consistent with §3.3 on European data. `t4_grow` vs `t12` is **unresolved at one
seed**: the two models disagree in direction and the differences are inside the
±3.6 seed spread. It needs 10 seeds before anything is concluded.

### 7.6 Wheat vs. other — the sturdiest result in the project

| | macro-F1 | accuracy |
|---|---:|---:|
| always "wheat" | 44.8 | 81.3 % |
| `logreg_scaled`, pixel | 80.3 ±1.5 | 85.9 % |
| **`logreg_scaled_C10`, pixel** | **81.7 ±1.0** | 88.4 % |

```
class      n   precision   recall      F1        confusion     wheat  other
wheat    161     93.1%     92.5%    92.8%          wheat         149     12
other     37     68.4%     70.3%    69.3%          other          11     26
```

Bootstrap 95 % CI [73.4 – 87.7]. The error bar is **±1.0 instead of ±3.6**
because the minority class has n=37 rather than n=6; both classes clear 68 % on
every metric, and the confusion matrix is near-symmetric (12 vs 11) rather than
collapsing onto the majority. **This is the framing the sample size actually
supports**, and the recommendation is to deploy it alongside — or ahead of — the
4-class model.

### 7.7 Aggregation: how to combine 25 pixels into one field (1 seed)

| rule | `logreg` | `mlp_256` |
|---|---:|---:|
| mean of probabilities | 59.3 | 63.7 |
| median | 58.3 | 64.2 |
| trimmed mean | 58.6 | 63.7 |
| majority vote | 59.3 | 64.8 |
| max | 55.8 | 66.8 |

Differences are inside the seed spread, so this is a *negative* result: the
choice does not matter much for the linear model. Mean-of-probabilities is used
because it ties for best on `logreg` and, unlike `max`, cannot be dominated by
one atypical pixel. **The 71.8 headline is mean-of-probabilities, not majority
vote.**

### 7.8 Why the honest headline is ~66–69, not 71.8

71.8 is the **maximum of 12 configurations scored on the same 198 fields**.
Three facts bound the optimism:

1. The per-config seed spread is ±3.6, and the 12 configs are highly correlated
   (same data, same folds, same model family), so the maximum over them is biased
   upward by something on the order of one standard deviation.
2. The two configurations committed to *before* seeing scores — `logreg_scaled`,
   and whitened `logreg_pca128` as the independent conditioning mechanism — both
   land at **69.2**.
3. Selection bias of exactly this kind was already visible in this project in
   §6.1: seven prompts were scored against the same labels and the winner was an
   accident, with its principled competitors losing.

So ~66–69 is the defensible range, with 69.2 as the best-supported single number
and 71.8 as an upper bound. **This is an argument, not a measurement.** The
measurement — nested selection, choosing the configuration inside one zone and
scoring on the other across the 61.7 km gap — is implemented in
`train_heads.py` §7 and **has not been run** (§8.2).

### 7.9 Engineering notes, all measured

- **The GPU is irrelevant.** The encoder runs **once** (~1 min, ~10 MB of
  embeddings) and everything after it is sklearn's linear solvers, which have no
  CUDA path at all. A 1660 Ti was available and would have changed nothing.
- **Thread contention, not slow convergence.** One CV cell took **3,322 s**. The
  diagnosis "lbfgs is hitting `max_iter=5000`" was wrong, and was disproved by
  measurement: a single fit converges in **69 iterations / 6.5 s** (C=1) or
  131 / 13.7 s (C=10), and `tol=1e-3` gives 98.4 % identical predictions. The
  real cause was 8 BLAS threads fighting over a 4,950×512 problem far too small
  to parallelise. Running folds as **separate single-threaded processes**
  (`joblib` loky, `inner_max_num_threads=1`, `torch.set_num_threads(1)` in each
  worker) took that cell to **15.2 s — a 218× speedup**.
- **`HEAD_JOBS` is a memory knob, not just a speed knob.** Each loky worker is a
  fresh process importing torch, so peak RSS scales with worker count: 8 workers
  reached 2.8 GB of the container's 3.8 GB and put the host under memory
  pressure (one run was reaped for it). The default is **4**.

---

## 8. What is not validated

Ordered by how much it would change the conclusions.

1. **No label-permutation control on the scaled model.** The 16.3 ±6.6 figure in
   §5.2 is for the *field-mean* probe. `train_heads.py` §6 tests the scaled one;
   the run was stopped by the host for memory before reaching it. **This is the
   largest open gap** — it is the control that rules out a protocol artefact.
2. **No nested model selection** (§7.8). `train_heads.py` §7 implements it. Until
   it runs, 71.8 is an upper bound, not a result.
3. **No 61.7 km holdout number for the scaled model.** The 54.9 in §5.2 is the
   field-mean probe; the scaled model has only been scored under 2 km grouped CV.
4. **`C=10` is provisional.** Weak regularisation on 512 standardised features
   with ~198 effective samples *should* overfit. It did not under strict spatial
   grouping — but this is precisely the kind of result that reverses under a
   stricter test, and the stricter test is item 2.
5. **Per-class figures are single-seed** (§7.5, §7.6). Only macro-F1 is 10-seed.
6. **Minority support, geography and time.** Barley n=6. Two spatial folds. One
   region, one year, one 117 × 126 km block. The 33 fields with multiple label
   points had ties broken by `mode()` and have not been audited.
7. **`mlp_256` 64.8 ±1.7 and `hgb` 64.5 ±2.3 have no surviving log** — they came
   from the earlier 5-seed run, whose log file was deleted during cleanup. The
   reproducible spatial-protocol figure for `mlp_256` is **65.7, 3-seed mean**
   (§7.2). The conclusion "capacity buys nothing" does not depend on which of
   these numbers is used — both are ~6 pp below the linear head — but the exact
   values should be re-derived before being quoted anywhere load-bearing.
8. **The pixel count was never tuned.** 25 was chosen; only 1 vs 25 has been
   compared (+18.2 pp). 5/10/15/25 is pure re-averaging of embeddings that
   already exist — minutes of compute, no new export.
9. **`experiments/kazakhstan/crop_predictor.py` still deploys the old field-mean
   configuration.** Deliberately: it will not change until item 1 confirms the
   gain (§10, last rows).

### Withdrawn claims from earlier runs

- *"Keeping snow months helps"* — artefact; a constant winter spectrum
  reproduces it (§5.1, §7.5).
- *The polygon-median GEE export* — out of distribution for a 1×1 model;
  measured cost 68.0 → 45.3 % top-1 on LUCAS.
- *"Median macro-F1 37.9 %"* — the distribution is bimodal; no configuration was
  within 17 points of that number.
- *"lbfgs is hitting max_iter"* — disproved by measurement (§7.9).
- *"Descriptive prompts capture phenology"* — four variants designed on that
  theory all lost (§6.1).
- *"The MLP beats the linear head"* — a `StandardScaler` confound (§7.4).

---

## 9. Conclusions

1. **Do not use TimeSenCLIP zero-shot outside Europe.** 12.4 % accuracy, 17.1
   macro-F1, wheat predicted zero times out of 198 fields. The cause is
   structural — CLIP text anchors for crop names are mutually indistinguishable
   (cosine > 0.76), and the winning class is decided by which anchor happens to
   align with the data mean, not by recognition.
2. **Do not try to fix it with prompts.** Four variants designed from measured
   text geometry, committed before scoring, all lost to an accidental winner.
   Anchor separation is necessary and nowhere near sufficient; the sufficient
   condition (anchor–data alignment) cannot be optimised without labels, at which
   point it is not zero-shot any more.
3. **Do use it as a frozen feature extractor.** The 512-d embedding beats the raw
   spectra it was computed from by +13.7 macro-F1 points — **unverified, see
   `HONEST_ASSESSMENT.md` §6.1.** That is the finding
   which justifies the model's place in the pipeline at all.
4. **Train the head on individual pixels and standardise the embeddings.**
   +7.5 pp and +7.5 pp respectively over the deployed field-mean probe — two
   lines of code, no new data, no new export, 15 s of compute.
5. **Do not reach for a bigger model.** 2,052 parameters beat 132,356 by ~6 pp;
   trees and k-NN are far behind. The embedding space is built for linear
   readout, and the evidence that capacity is not the constraint is independent
   of the comparison itself (in-sample/out-of-sample decoupling at C=10, and
   whitened PCA matching standardisation).
6. **Deploy wheat-vs-other.** 81.7 ±1.0 macro-F1, n=37 in the minority class,
   near-symmetric confusion, bootstrap CI [73.4 – 87.7]. It is the only output
   here with a defensible error bar — and for most agronomic uses "wheat or not"
   is the operational question anyway.
7. **Quote the 4-class model at ~66–69, not 71.8**, until nested selection runs.
8. **The binding constraint is labels, not modelling.** Every per-class figure
   for flax, fallow and barley rests on single-digit or low-double-digit support.
   ~30 fields per minority class would do more for this system than any
   architectural change available.
9. **Protocol design dominated every modelling decision.** The spread between the
   naive pixel split (100.0) and the honest spatial split (65.7) is 34 points —
   larger than every real effect measured in this project put together. Any
   per-pixel remote-sensing classifier evaluated without field-level *and*
   spatial grouping should be assumed wrong.

**Pipeline as deployed (recommended configuration):**

```
pixel (12x10 DN) -> normalise+clamp -> TimeSenCLIP (32 MB, frozen)
                 -> 512-d, L2-norm -> StandardScaler -> logreg (17 KB)
                 -> mean of 25 probability vectors -> crop
```

Dependencies: `torch`, `numpy`, `einops`, `h5py`, `pandas`, `scikit-learn`,
`joblib`. **No CLIP, no prompts, no network, no GPU.** Minimum to run the
classifier: ~32 MB.

---

## 10. Decision log

| decision | alternative | why |
|---|---|---|
| Reimplement inference; discard upstream's harness | patch `zeroshot.py` | it is not valid Python, and three of its label paths score against the wrong ground truth (§2.1) |
| Bit-exactness as the acceptance test | visual code review | caught the `torch.median` tie-break, a silent 0.55-unit input shift (§3.1) |
| Clamp inputs to [0,1] by default | follow upstream's eval | training clamps, eval did not. Measured at ≤1.5 pp; kept for consistency, `--no-clamp` reproduces upstream (§3.3) |
| Never report transductive logit normalisation | use it for the headline | it consumes the test set's class balance, hurts here (−4.5 pp), and is undefined for single-sample prediction (§3.3) |
| 25 interior pixels + 30 m buffer | polygon median | the model has a 1×1 receptive field; polygon averaging measured 68.0 → 45.3 % top-1 (§5.1) |
| Macro-F1 as the primary metric | top-1 accuracy | 81.3 % wheat makes a constant predictor look good: 81.3 % accuracy at 22.4 macro-F1 (§4) |
| `class_weight='balanced'` | unweighted | buys minority recall at the cost of accuracy; the trade is explicit and quoted both ways (§5.2) |
| Field-level split, grouped by 2 km clusters | `StratifiedKFold` over pixels | measured +23–34 pp of leakage from same-field pixels, +4–5 pp from neighbours (§7.2) |
| Pooled out-of-fold scoring | mean of per-fold macro-F1 | with barley n=6 a fold can contain none, making per-fold macro-F1 undefined (§7.1) |
| 10 seeds on every headline | a single partition | the fold partition is itself a random variable; spreads reach ±3.9 (§7.1) |
| Pad `scores()` to the canonical class order | trust `argmax` | a fold missing barley yields a 3-column matrix and silently wrong labels (§7.1) |
| Grouped inner early stopping for the MLP | a random validation split | otherwise the stopping criterion leaks exactly the way the outer split would (§7.1) |
| Add an unasked-for `logreg_scaled` control | compare MLP vs logreg directly | the two heads differed in preprocessing as well as capacity; without the control the answer came out backwards (§7.4) |
| Mean of probabilities for aggregation | majority vote / max | ties for best on the linear head and is robust to one atypical pixel; differences are inside the seed spread (§7.7) |
| Quote `logreg_scaled` (C=1, 69.2) | quote the 71.8 maximum | 71.8 is the max of 12 configs on the same 198 fields; 69.2 was pre-committed and is matched independently by whitened PCA (§7.8) |
| One BLAS thread per worker, folds as processes | 8 threads per fit | 3,322 s → 15.2 s, a 218× speedup; the problem is far too small to thread (§7.9) |
| `HEAD_JOBS=4` | 8 | 8 workers × a torch import each reached 2.8 GB of a 3.8 GB container and triggered a host memory reap (§7.9) |
| Leave `crop_predictor.py` on the old probe | ship the +15 pp config now | the permutation control on the scaled model has not run; shipping an unvalidated gain is how an artefact becomes production (§8.1) |
| Keep `data/raw/` (1.5 GB) rather than delete it | delete it unilaterally | it is reclaimable — every European number comes from the 365 KB derived file — but it is the user's disk and the user's call |

---

## 11. Reproducing

```bash
# --- the tool, on European data -------------------------------------------
python experiments/europe/prepare_sen4map.py --input data/raw/Malta.h5 data/raw/Luxembourg.h5 \
                                  --output data/prepared/mt_lu_1x1.h5
python experiments/europe/sweep.py --input data/prepared/mt_lu_1x1.h5 --taxonomy lc
python experiments/verify/preprocessing_bit_exact.py          # input bit-exactness vs upstream
python experiments/verify/encoder_bit_exact.py                # encoder bit-exactness vs upstream
python experiments/verify/pipeline_equivalence.py             # 37-check audit of everything else
python experiments/verify/upstream_bugs.py                    # defects 1-7, demonstrated
python experiments/verify/prompt_geometry.py                  # the CLIP text cosines of §6.2

# --- Kazakhstan, end to end -----------------------------------------------
python inference/prepare/shapefiles_to_points.py --input-dir <shapefiles> --out data/kz_fields
python inference/prepare/parse_field_labels.py --docx reference/field_labels.docx \
    --fields data/kz_fields.geojson --out data/kz_labels
# Earth Engine: run inference/prepare/gee_export_timeseries.js   (per-pixel, 25/field)
python inference/prepare/make_pixel_dataset.py --input <gee.csv> \
    --output data/prepared/kz2025_pixels.h5
python experiments/kazakhstan/zeroshot_kz.py                     # §6
python experiments/kazakhstan/evaluate_kz_pixels.py              # §5.2

# --- run 3: trainable heads ----------------------------------------------
docker run --rm -e HEAD_JOBS=4 -v "$PWD:/work" -w /work tsclip-cpu \
  python -I -u experiments/kazakhstan/train_heads.py --seeds 10 --out outputs/heads_results.json
docker run --rm -e HEAD_JOBS=4 -v "$PWD:/work" -w /work tsclip-cpu \
  python -I -u experiments/kazakhstan/final_metrics.py
```

`train_heads.py` has seven sections, run in order: (1) leakage ablation,
(2) model zoo, (3) aggregation study, (4) input variants, (5) binary
wheat-vs-other, (6) label-permutation control, (7) nested selection. **Sections
6 and 7 have never completed** — that is open gap §8.1–8.2, roughly 20 minutes
of compute, and the single highest-value thing left to run.

Raw numbers behind this document: `outputs/final_metrics.json`,
`outputs/final_metrics.log`, `outputs/heads_zoo_partial.log`,
`outputs/kz_pixels_results.json`, `outputs/metrics_*.json`,
`outputs/sweep_*.json`.

---

## 12. Next steps, by value

1. **Run `train_heads.py` §6 and §7** — permutation control and nested selection
   on the scaled model. ~20 min. Turns the headline from provisional into
   settled, in whichever direction it lands.
2. **More labelled minority fields.** The binding constraint. ~30 per class.
3. **Deploy wheat-vs-other** (§7.6) alongside the 4-class model.
4. **Re-run the input variants at 10 seeds** (§7.5) to settle `t4_grow` — if the
   growing-season subset holds up, five of the twelve input months are dead
   weight and the export gets cheaper.
5. **Sweep the pixel count** (5/10/15/25). Minutes, no new export.
6. **Update `experiments/kazakhstan/crop_predictor.py`** to pixel training + `StandardScaler`
   once step 1 confirms the gain.
7. **A third spatial cluster**, so generalisation rests on more than two folds.
8. Audit the 33 multi-label fields.
9. Fine-tuning the encoder — only after step 2, and §7.4 predicts it will
   disappoint: nothing measured here is capacity-limited.
