# Honest assessment — TimeSenCLIP for crop classification in northern Kazakhstan

> **Note on paths.** This is a record of what was run at the time. Some scripts
> it names — the zero-shot and Sen4Map/Europe paths, and the `verify/` proofs —
> were removed when the repository was cut down to the pixel pipeline. They are
> in git history on the `census-pipeline` branch. The numbers stand; the paths
> describe the layout as it was.

**Date:** 2026-11-03
**Purpose:** what was done and why, what the results are, which claims I will
stand behind, and which ones I am obliged to tell you are weaker than they have
been presented.

> ## AMENDMENT 2026-11-04 — read this before any number below
>
> `experiments/kazakhstan/robustness.py` (new, log in `outputs/robustness.log`) swept three
> choices that no error bar in this project covered. Two headline claims do not
> survive it.
>
> **1. The gain from pixel-training + `StandardScaler` is +4.4 pp, not +15.2 pp.**
> Measured across the ~61 km north/south gap instead of 2 km grouped CV:
>
> | configuration | 2 km CV | N↔S 61 km | drop | barley recall |
> |---|---:|---:|---:|---:|
> | field-mean, unscaled — **deployed** | 54.7 ±0.7 | **53.7** | −1.0 | **100 %** |
> | pixel-trained, unscaled | 61.6 ±1.7 | 56.1 | −5.4 | 33 % |
> | pixel + scaler, C=1 | 69.8 ±2.4 | **58.1** | −11.7 | **0 %** |
> | pixel + scaler, C=10 | 72.8 ±2.5 | 55.9 | −16.9 | **0 %** |
>
> The drop grows monotonically with how good the CV number looks. A
> size-matched control (random zones, same 124/74 fold sizes, 10 assignments)
> splits it: **~6 pp is genuine spatial extrapolation, the rest is the 2-fold
> split itself.**
>
> **2. `C = 10` is withdrawn.** Best under CV (72.8), worst of the three pixel
> configurations across the gap (55.9), and worse than C=1 under the size-matched
> random-zone control too (61.8 vs 64.1). Earlier text called it "the kind of
> result that most often reverses under a stricter test" — it reversed.
> The quotable figure is `logreg_scaled` at C=1.
>
> **3. The pixel draw is a minor uncertainty — now MEASURED, and my two earlier
> estimates were both too high.** A dedicated 500-pixel-per-field export
> (2026-11-04) allows **20 pairwise-disjoint draws of 25**, no pixel shared
> between any two. Across those 20:
>
> ```
> mean 71.0   sigma 1.67 pp   range 68.2 .. 75.6
> ```
>
> **σ = 1.67 pp**, less than half the ±3.6 fold-partition spread. The honest
> combined figure is √(1.67² + 3.6²) = **±4.0 pp**, so the reported ±3.6
> understates total uncertainty only slightly. I had claimed first "larger than
> the fold partition", then "comparable, σ ≈ 3.3" from a 1/√k extrapolation off
> 3 disjoint-half comparisons at k=12 using the C=10 head. Both were wrong in
> the same direction; the direct measurement stands. The pixel-count curve had
> also not saturated at 25 — being swept properly on the new export.
>
> **4. The 2 km grouping threshold was a good choice** — the one thing that held
> up. Field-only 73.9 → 0.5 km 72.6 → 1 km 71.1 → 2 km 69.8 → 3 km 69.8:
> monotone and flat by 2 km.
>
> Full detail in §4.8. Gaps §8.3 and §8.4 are now **closed** — both against the
> project's prior claims.

This is **not** a summary of `TECHNICAL_WRITEUP.md`. That document reports the
work. This one audits it. Before writing it I went through `outputs/`,
`inference/`, `experiments/` and `timesenclip/` and checked which numbers still have a file on disk
behind them. **One major claim does not**, and it is one I have repeatedly
called load-bearing. §6.1 is that disclosure; read it before anything else.

## How to read the status labels

| label | meaning |
|---|---|
| **VERIFIED** | a file or script on disk produces it; I re-checked it on 2026-11-03 |
| **LOGGED** | a surviving output file contains it, but it is a single run or thin |
| **PROVISIONAL** | measured, but by a procedure known to be optimistically biased |
| **NO PROVENANCE** | I have asserted it, and nothing on disk reproduces it |
| **WITHDRAWN** | asserted earlier, since disproved |
| **UNKNOWN** | never measured; no claim either way |

---

## 1. What we set out to do

Three questions, in the order they arose:

1. Can the published TimeSenCLIP model be run at all, faithfully? (Its
   evaluation entry point does not execute — `zeroshot.py` is not valid Python.)
2. Does it classify crops **zero-shot** on 219 surveyed field polygons in
   Akmola, northern Kazakhstan, 2025?
3. If not, does it work as a **frozen feature extractor** with a small trained
   head — and what head?

The encoder was never fine-tuned. All 8,169,472 of its weights are frozen
throughout, in every experiment in this repo.

---

## 2. What we actually did, and why each choice was made

### 2.1 Reimplemented inference rather than patching upstream

`docs/UPSTREAM_BUGS.md` documents nine defects (`experiments/verify/upstream_bugs.py`
reproduces seven of them directly). The decisive ones: the
zero-shot script does not parse; `--label_type crop` and `--label_type
bioregion` score against *land-cover* labels; `--label_type nuts` raises
`NameError`; training clamps normalised inputs to [0,1] and evaluation does not.

So the model and the preprocessing were transcribed, the evaluation harness was
discarded, and faithfulness was then **proved numerically instead of by
inspection** — because a visual review would not have caught the next item.

### 2.2 Bit-exactness as the acceptance test

`experiments/verify/preprocessing_bit_exact.py` runs upstream's own `get_data` beside ours
over all 79 Malta points and reports `max |difference| = 0.000e+00`.

The first attempt disagreed by 0.55 in normalised units. Cause:

```
np.median([1,2,3,4])    = 2.5     # averages the two middle values
torch.median([1,2,3,4]) = 2.0     # returns the LOWER middle value
```

Upstream composites monthly medians with `torch.median`, so the model was
*trained* on lower-middle values. Any reimplementation reaching for `np.median`
feeds it silently shifted inputs. This is the most portable finding in the repo.

### 2.3 Validated on Europe before touching Kazakhstan

419 real LUCAS points (Malta 79 + Luxembourg 340) scored against LUCAS ground
truth, so that a later failure in Kazakhstan could be attributed to the data
rather than to our code.

### 2.4 Sampled 25 interior pixels per field, not the polygon median

The model's receptive field is **one pixel** across 12 monthly steps. Feeding it
the average of a 265 ha polygon is out of distribution. A 30 m inward buffer
removes edge pixels mixed with roads and shelterbelts.

### 2.5 Made macro-F1 the primary metric

The data is 81.3 % wheat. A constant "wheat" predictor scores **81.3 %
accuracy** and **22.4 macro-F1**. Accuracy here is close to uninformative.
`class_weight='balanced'` is used throughout, which deliberately trades accuracy
for minority recall.

### 2.6 Designed the evaluation protocol before trusting any number

```
one forward pass of the frozen encoder -> (5375, 512), L2-normalised
  (4,950 of those pixels belong to the 198 labelled fields)
split at FIELD level, grouped into 67 two-km spatial clusters
  (scipy haversine single-linkage)
StratifiedGroupKFold(5) x 10 seeds
pooled out-of-fold: every field predicted exactly once,
  macro-F1 computed ONCE over all 198
field prediction = mean of that field's 25 probability vectors, then argmax
```

Reasons, individually:

- **Field-level split**: 25 pixels of one field share crop, sowing date,
  management, weather and orbit. They are near-duplicates. Effective n is 198,
  not 4,950.
- **2 km cluster grouping**: adjacent fields share an operator, hence variety
  and calendar.
- **Pooled out-of-fold**: barley has n=6, so a fold can contain none, making
  per-fold macro-F1 undefined. Pooling gives one well-defined metric with every
  class at full support. The effective test set is therefore **all 198 fields**,
  while each model trains on ~158.
- **10 seeds**: the fold partition is itself a random variable. Observed spreads
  reach ±3.9.
- **Canonical class-order padding**: a fold missing barley gives sklearn a
  3-column `predict_proba`, and a naive `argmax` then returns the *wrong label*
  silently. `SkHead.scores()` pads first.
- **Grouped inner early stopping** for the MLP (`GroupShuffleSplit` on 20 % of
  the training fold's groups), so its stopping rule cannot leak either.

### 2.7 Measured what the protocol was worth before using it

Rather than asserting that a careless split inflates results, we ran the
careless splits. §4.3.

---

## 3. The data

**VERIFIED on 2026-11-03** unless marked.

| | |
|---|---|
| polygons | 219, Akmola (lon 70.65–72.33, lat 50.64–51.77) |
| field area | median **265.2 ha**, max 1,122 ha — computed from `data/kz_fields.csv` |
| labels | field survey 3–8 July 2025, Russian crop names |
| imagery | Sentinel-2 L2A 2025, `S2_SR_HARMONIZED`, 12 monthly medians |
| sampling | 25 interior pixels/field, 30 m inward buffer |
| pixel tensor | `(5375, 12, 10, 1, 1)` over 215 fields (`heads_zoo_partial.log`) |

Label chain: 277 rows → 273 parsed → 266 spatially joined → **204 unambiguous**
(`data/kz_labels.csv` holds exactly 204 unique field ids — verified) → **198**
after dropping classes with n<5 (abandoned farmland 3, sweet clover 1, millet 1,
peas 1).

| crop | total | north | south |
|---|---:|---:|---:|
| wheat | 161 | 99 | 62 |
| flax | 17 | 13 | 4 |
| fallow land | 14 | 10 | 4 |
| barley | **6** | 2 | 4 |

Verified against `final_metrics.log` and `heads_zoo_partial.log`.

**Spatial structure.** Two clusters with an empty latitude band between them. I
recomputed the minimum north–south haversine distance today: **60.8 km** across
all 219 fields (134 north / 85 south, split at lat 51.1694). The other documents
quote **61.7 km**, which is the same measurement over the 198 *labelled* fields
(124 / 74). Both describe the same ~61 km gap; the small difference is the
subset, not a contradiction.

**One data-quality nit:** the minimum `area_ha` in `kz_fields.csv` is **0.0**.
At least one polygon is degenerate. It has not been investigated.

---

## 4. Results

### 4.1 Zero-shot does not work — **LOGGED, and the strongest result here**

Source: `outputs/kz_pixels_results.json`, re-read today.

| | accuracy | macro-F1 |
|---|---:|---:|
| bare class names — **the paper's method** | **12.4 %** | **17.1** |
| always say "wheat" | 81.3 % | 22.4 |

It predicts wheat **zero times out of 198 fields**. Seven wordings were tested;
four of them (`A`–`D`) were designed from measured CLIP text geometry and
committed before scoring, specifically to maximise anchor separation. **All four
lost to an accidental winner** (`phenology`, 74.7 % / 54.2 — verified in the
JSON today).

Why `phenology` won, with both parts measured:

- **Mean-centring the embeddings drops it from 54.2 to 32.9**
  (`macro_f1_centred: 32.90`, verified today). That 21-point loss was a global
  offset common to every field, not per-field recognition.
- It is not a constant predictor: its prediction mix (127/37/22/12) tracks the
  true 161/17/14/6, and its flax (88.2 %) and fallow (85.7 %) recalls are real.
- Choosing the wording on one zone and scoring on the other gives 51.8 / 56.0
  (`"nested"` block, verified). **Caveat I should state precisely:** those two
  numbers are identical to the per-zone scores, because `phenology` won in both
  zones. So nested selection shows the winner is *stable across zones* — it does
  not independently quantify the selection bias.

**Mechanism.** `experiments/verify/prompt_geometry.py` computes this without labels at all:
the four crop-name text anchors sit at pairwise cosine **> 0.76** (`bare`: mean
0.807, min 0.759), against a calibration of 0.595 for `"a field of wheat"` vs
`"a photograph of a cat on a sofa"`. CLIP's text space is a narrow cone. And
whichever anchor ranks first by mean cosine to the imagery dominates, whichever
ranks last is never predicted — every variant where wheat ranked last scored
11–15 %, regardless of how well separated its anchors were.

I would defend this section in review. It is a negative result, nothing was
tuned to produce it, and the mechanism is a property of CLIP rather than of our
data or our split.

### 4.2 Europe validation — **VERIFIED 2026-11-04 on both sides**

Source: `outputs/metrics_*.json`, `outputs/sweep_*.json`; paper column checked
against `reference/TimeSenCLIP_paper.pdf` via `pdftotext -layout`.

| task | prompt bank | top-1 | paper, same prompt type |
|---|---|---:|---:|
| Land cover (8 cls) | `class_names` | 68.0 % | 62.40 % (C) |
| Land cover | `Generic` | 67.5 % | 61.35 % (G) |
| Land use (16 cls) | `Generic_SATGeneric` | 61.8 % | 60.67 % (G) |
| Crop type (40 cls, 96 pts) | `class_names` | 39.6 % | 29.33 % (C) |

**Our column:** all four confirmed in the JSON at clamp=true, T=12. Two values
were **corrected** on 2026-11-04 — `Generic` 68.3 → **67.5** and
`Generic_SATGeneric` 62.1 → **61.8**; those two had been quoting the
clamp=false run while the surrounding note claimed clamp=true throughout. The
prompt-ordering conclusion is unaffected (it holds in both clamp settings).

**Paper column: verified correct.** All five figures are one row of Table 3,
and the row is the right one — identified by cross-reference, since
`pdftotext` dislocates the row labels: its Overall triple (42.02 / 44.22 /
47.35) appears for the same model in both Table 3 and Table 6, is the best
Overall in each, and Table 6 labels it `Transformer (ours)`. That is
TimeSenCLIP-P1 at T=12, multispectral, single pixel — our checkpoint.
C / G / D = class-name / generic / description prompts, as our labels say.

**But the comparison has a flaw found the same day.** Only **63 of our 419
points are in the paper's test split** (`Sen4Map_Test_all_labels.csv`, 50,205
points, on disk in `repo/`). The other 356 are not, and the paper's split is
**random** ("140k training, 30k validation, 50k test"), so those are most
likely train/val points. Malta and Luxembourg were picked as the smallest
downloads, not as a designated subset.

Measured impact: **none detectable.** Official-test points score **73.0 %**
(n=63), the rest **67.1 %** (n=356) — higher on the held-out side, so no sign
of memorisation; the gap is inside noise at n=63 (binomial SE ≈ 5.8 pp). The
cleanest Europe figure available is therefore **73.0 % top-1 on 63 official
test points, 95 % CI ≈ [61 %, 83 %]**.

**And one check passed cleanly:** on those 63 points our `true_class` matches
the official `lc_label` **63/63 (100 %)** — direct validation of our label
parsing and routing, which is exactly where upstream has bugs #2–#4.

**This is still not a reproduction of the paper** — that needs the full
50,205-point split, and we have imagery for two countries. What it establishes
is that the pipeline is self-consistent, far above chance, and reproduces the
paper's *ordering* of prompt types.

**Two reference points the PDF supplied that were missing here:** the paper's
own **supervised upper bound** on the same features (Table 6 — Land Cover
78.65, Land Use 79.30, Habitat 60.52, **Crops 64.60**, Bioregion 85.39, Overall
73.70), and the fact that **description-level prompts beat class names on crops
by +11 pp** in the paper (40.36 vs 29.33) — the opposite of what we measured in
Kazakhstan (§4.1).

It also produced the most useful warning in the project: the same model scores
**76.5 % on Luxembourg and 31.7 % on Malta** — a 45-point spread by agro-climatic
zone.

### 4.2b Robustness sweep — **MEASURED 2026-11-04**, `outputs/robustness.log`

Three choices that no reported error bar covered. `experiments/kazakhstan/robustness.py`.

**(a) The pixel draw.** The 25 pixels were drawn once in GEE with `SEED = 42`
and frozen into the HDF5. A truly independent draw needs a new export, but
splitting each field's 25 into two **disjoint** halves of 12 gives two genuinely
independent pixel samples of the same 198 fields:

| split | half A | half B | \|A−B\| |
|---|---:|---:|---:|
| 0 | 64.1 ±1.2 | 71.6 ±2.4 | **7.6** |
| 1 | 67.0 ±4.3 | 71.6 ±0.3 | 4.6 |
| 2 | 70.9 ±2.6 | 67.2 ±1.1 | 3.7 |

Mean 5.3 pp, max 7.6 pp — **larger than the ±3.6 seed spread that is reported
as the uncertainty.** The pixel draw is the bigger of the two, and it appears
in no error bar in this project. 12 pixels are noisier than 25, so this bounds
the 25-pixel case conservatively rather than exactly.

Pixel count (subsampled without replacement, two draws each):

| k | draw 0 | draw 1 | spread |
|---:|---:|---:|---:|
| 1 | 52.5 ±5.1 | 55.7 ±5.6 | 3.2 |
| 5 | 63.1 ±2.5 | 61.0 ±1.8 | 2.2 |
| 12 | 68.1 ±2.5 | 66.5 ±2.4 | 1.6 |
| 20 | 71.6 ±1.1 | 72.1 ±3.0 | 0.4 |
| 25 | 72.8 ±2.5 | — | — |

Still rising at 25. **25 is the export limit, not an optimum.**

> **Do not read that "spread" column as a variance.** Both draws at each k come
> from the *same* 25 pixels, so they overlap by k²/25 — 20 % at k=5, **48 % at
> k=12, 80 % at k=20**. The apparent collapse to 0.4 pp at k=20 is two nearly
> identical sets, not a stable estimator. The column is valid for "does more
> pixels help the score" (monotone 52.5 → 72.8) and invalid for uncertainty.
> Only §4.2b(a)'s disjoint halves measure the latter, and only at k=12.

**(b) The grouping threshold — this one held up.**

| grouping | clusters | `logreg_scaled` | `logreg_scaled_C10` |
|---|---:|---:|---:|
| field only, no spatial | 198 | 73.9 ±1.2 | 76.4 ±1.6 |
| 0.5 km | 188 | 72.6 ±1.5 | 74.8 ±2.2 |
| 1 km | 163 | 71.1 ±2.3 | 72.6 ±3.5 |
| **2 km — reported** | **67** | **69.8 ±2.4** | 72.8 ±2.5 |
| 3 km | 19 | 69.8 ±2.3 | 70.3 ±2.3 |

Monotone and flat by 2 km, so 2 km captures essentially all the neighbour
leakage that CV can capture. Finer thresholds inflate by 1.3–4.1 pp. The sweep
cannot continue: at 5 km the 198 fields collapse into **4** clusters, at 10 km
into **2** — which is the north/south split itself.

**(c) North ↔ south, the 61 km endpoint.** 2-fold, pooled: every field
predicted by a model trained on the *other zone only*.

| configuration | 2 km CV | N↔S | drop | barley recall |
|---|---:|---:|---:|---:|
| field-mean, unscaled — deployed | 54.7 ±0.7 | 53.7 | −1.0 | **100 %** |
| pixel-trained, unscaled | 61.6 ±1.7 | 56.1 | −5.4 | 33 % |
| pixel + scaler, C=1 | 69.8 ±2.4 | **58.1** | −11.7 | 0 % |
| pixel + scaler, C=10 | 72.8 ±2.5 | 55.9 | −16.9 | 0 % |
| always-wheat | 22.4 | 22.4 | — | 0 % |

Three things to take from this table:

1. **The gain is +4.4 pp across the gap, not +15.2 pp.** 53.7 → 58.1 versus
   54.7 → 69.8. The reported gain is largely a property of the CV protocol.
2. **The drop grows with how good the CV number looks** (−1.0, −5.4, −11.7,
   −16.9). That ordering is the signature of the better-scoring configurations
   fitting something local to the surveyed neighbourhoods.
3. **Barley inverts completely.** The deployed field-mean probe finds all 6
   barley fields across the gap; both scaled models find none. The "worse"
   model is the only one with any barley recall at all — `class_weight`
   over-predicting minorities, which costs it accuracy but buys robustness.

**Size-matched control**, separating geography from training-set size — randomly
relabel 124 fields "north" and 74 "south", same fold sizes, same protocol, 10
assignments:

| | real zones | random zones, same sizes | geography costs |
|---|---:|---:|---:|
| `logreg_scaled` | 58.1 | 64.1 ±3.9 | **6.1 pp** |
| `logreg_scaled_C10` | 55.9 | 61.8 ±4.0 | **5.9 pp** |

So of the 11.7 pp drop for C=1: ~5.7 pp is the 2-fold split itself (a training
set of 74–124 fields instead of ~158), and **~6.1 pp is genuine spatial
extrapolation.** Both are real; neither alone explains it.

**What the honest headline now is.** It depends on what you extrapolate to:

- **new fields interleaved with the surveyed ones, same block** → 2 km grouped
  CV is the right estimate: **~70**
- **fields 60 km away** → **~58**
- **either way, `C = 10` is withdrawn and barley is 0/6 for the scaled model**

### 4.3 Leakage — **LOGGED, 3 seeds, and the most important table here**

Source: `heads_zoo_partial.log`. Same model, same embeddings, same 198 fields;
**only the split changes.**

| split | `logreg` | `logreg_scaled` | `mlp_256` |
|---|---:|---:|---:|
| `StratifiedKFold` over **pixels** (same field both sides) | 71.5 | 96.8 | **100.0** |
| field split, no spatial grouping | 64.6 | 73.9 | 65.5 |
| `StratifiedGroupKFold` over 2 km clusters — **reported** | 61.6 | 69.8 | 65.7 |

An MLP reaches a **perfect 100.0** under the naive pixel split: it identifies the
*field* from any one of its pixels and recalls the label. Same-field pixels are
worth +23 to +34 pp; a 2 km neighbour a further +4 to +5 pp.

The consequence matters more than the numbers: leakage is worth +34 pp to the
MLP and ~+10 pp to logreg, so a careless protocol **inverts the model ranking**.
It is also a direct measurement of within-field redundancy.

**One asymmetry I must disclose:** the leaky row aggregates *hard* per-pixel
votes to field level (`run_cv`'s `leak` branch keeps only each pixel's argmax),
while the other two rows average soft probabilities. The effect of that choice
is small relative to the 30-point gap being measured, but row 1 is not strictly
like-for-like.

### 4.4 The model zoo — **LOGGED, 10 seeds** (two exceptions)

Source: `heads_zoo_partial.log`. Pixel-trained, spatial protocol.

| head | params | field macro-F1 | pixel |
|---|---:|---:|---:|
| `logreg_scaled_C10` | 2,052 | **71.8 ±3.6** | 61.8 |
| `logreg_scaled` (C=1) | 2,052 | 69.2 ±3.6 | 60.6 |
| `logreg_pca128` (whitened) | 2,052 | 69.2 ±3.9 | 59.7 |
| `linsvc` | 2,052 | 68.3 ±3.1 | 62.6 |
| `logreg_pca64` | 2,052 | 67.1 ±2.7 | 55.9 |
| `logreg_scaled_C0.1` | 2,052 | 66.3 ±3.2 | 58.0 |
| `logreg_pca32` | 2,052 | 62.6 ±3.1 | 53.3 |
| `logreg` (unscaled) | 2,052 | 61.7 ±1.8 | 53.3 |
| `logreg_C10` | 2,052 | 61.6 ±2.1 | 55.0 |
| `logreg_C0.1` | 2,052 | 57.1 ±1.9 | 49.8 |
| `rf` (300 trees) | — | 51.6 ±1.6 | 49.7 |
| `knn15` (cosine) | — | 48.8 ±1.8 | 50.4 |
| `mlp_256` | 132,356 | **65.7** (3 seeds, §4.3) | 57.6 |
| `hgb` | — | *see §6.2* | — |

Two readings I will defend:

1. **Capacity is not the constraint.** 2,052 parameters beat 132,356 by ~4–6 pp.
   Trees and k-NN are 15–20 points behind.
2. **Preprocessing dominates architecture.** The first ten rows have *identical*
   capacity and span **57.1 → 71.8** — a 14.7-point range from scaling and
   regularisation alone. Standardised beats unstandardised at every C:

   ```
   unscaled:   C=0.1  57.1    C=1  61.7    C=10  61.6
   scaled:     C=0.1  66.3    C=1  69.2    C=10  71.8
   ```

   And whitened PCA — a different mechanism for the same conditioning problem —
   lands in the same 67–69 band. Two unrelated fixes agreeing is the real
   evidence, not any single cell.

Also: the ±3.6 spread means the **top four rows are one tie band**, not a
ranking. Reading an ordering off them would be false precision.

### 4.5 Final metrics — **LOGGED**, `outputs/final_metrics.json`

10-seed means, pooled out-of-fold:

| config | macro-F1 | accuracy |
|---|---:|---:|
| always "wheat" | 22.4 | 81.3 % |
| `logreg`, field-mean — **what is actually deployed** | 54.2 ±0.9 | 66.2 % |
| `logreg`, pixel-trained | 61.7 ±1.8 | 80.8 % |
| `logreg_scaled`, pixel | 69.2 ±3.6 | 89.9 % |
| `logreg_scaled_C10`, pixel | **71.8 ±3.6** | 92.9 % |

Per-class, `logreg_scaled_C10`, **single seed** (macro-F1 77.7 that seed):

```
class          n    precision   recall      F1
wheat        161      94.0%     97.5%    95.7%
flax          17      93.8%     88.2%    90.9%
fallow land   14      76.9%     71.4%    74.1%
barley         6     100.0%     33.3%    50.0%
```

Two things this table tells you that the headline hides:

- **Barley contributes nothing but noise.** 2 correct out of 6. Exact
  Clopper-Pearson on 2/6 is roughly [4 %, 78 %]. Because macro-F1 weights it at
  25 %, that one unmeasurable class drags the headline down ~15 points — drop it
  and the three measurable classes average ~87. So "69" is substantially a
  statement about class support, not about model quality.
- **Fallow at 74 is suspiciously low.** Fallow should be the *easiest* class —
  no green-up at all against a crop's rise and senescence. That a model which
  gets flax to 91 only manages 74 on fallow suggests the *label* is
  heterogeneous (chemical / weedy / stubble-retained fallow, plus the 3 dropped
  "abandoned farmland" fields). This points at the labels, not the model, and it
  is the most actionable diagnostic in the project.

### 4.6 Wheat vs other — **LOGGED, the sturdiest result**

| | macro-F1 | accuracy |
|---|---:|---:|
| always "wheat" | 44.8 | 81.3 % |
| `logreg_scaled`, pixel | 80.3 ±1.5 | 85.9 % |
| `logreg_scaled_C10`, pixel | **81.7 ±1.0** | 88.4 % |

```
class      n   precision   recall      F1        confusion     wheat  other
wheat    161     93.1%     92.5%    92.8%          wheat         149     12
other     37     68.4%     70.3%    69.3%          other          11     26
```

Bootstrap 95 % CI [73.4 – 87.7]. The error bar is ±1.0 rather than ±3.6 because
the minority class has n=37 instead of n=6; both classes clear 68 % on every
metric and the confusion matrix is near-symmetric (12 vs 11).

This is the framing the sample size actually supports, and it is the one output
I would put in front of a user.

### 4.7 The field-mean probe's supporting evidence — **LOGGED**

Source: `outputs/kz_pixels_results.json`, verified today. These belong to the
**field-mean, unscaled** probe (the deployed one at 54.2), not to the scaled
model:

- north→south 59.2 macro-F1 (60.8 % top-1), CI [43.2 – 70.8], n_test=74
- south→north 50.5, CI [39.1 – 60.2], n_test=124
- grouped 5-fold, 20 seeds: **54.4 ±1.2**
- single pixel, north→south: **41.0** — so 25-pixel averaging is worth
  **+18.2 pp**
- **label-permutation control: 16.3 ±6.6** against 59.2 real — about 6.5 SD

That permutation control is the reason I believe the field-mean result is not a
protocol artefact. **It has never been run on the scaled model.**

---

## 5. What I can tell you

Claims I will stand behind, with the evidence named:

1. **Zero-shot TimeSenCLIP does not work on this data, and the reason is
   structural.** 12.4 % accuracy, wheat predicted zero times out of 198. CLIP's
   four crop-name anchors sit at cosine > 0.76 — label-free, reproducible by
   `experiments/verify/prompt_geometry.py`, a property of CLIP rather than of our setup.
2. **Prompt engineering does not rescue it.** Four variants designed from that
   geometry, committed before scoring, all lost. The theory was tested and
   falsified.
3. **A careless split is catastrophic and would have fooled us.** An MLP scores
   a perfect 100.0 under `StratifiedKFold` over pixels. Measured, not argued.
4. **Capacity is not the constraint.** 2,052 parameters beat 132,356. Fine-tuning
   the encoder is very unlikely to be where remaining gains are.
5. **Conditioning matters more than architecture.** +7.5 pp from one
   `StandardScaler`, confirmed by a monotone dose-response across six configs
   and independently by whitened PCA.
6. **Pixel-level training plus post-hoc averaging beats field-mean training by
   ~+7.5 pp**, and the mechanism is an ensemble effect, not more data — the same
   fitted model scores 61.8 per-pixel and 71.8 per-field.
7. **Wheat-vs-other at 81.7 ±1.0 is a real, usable result** for this block in
   2025, with 37 minority fields and a symmetric confusion matrix.
8. **The four-class model is well above baseline.** 69 vs 22.4 is not in doubt.
   Its exact value is (§6.3).
9. **The binding constraint is labels, not modelling.** Every minority per-class
   figure rests on 6–17 fields.
10. **The preprocessing is bit-exact against upstream**, and the `torch.median`
    tie-break is a real trap for any reimplementation.
11. **The model is the published one, loaded and run correctly — measured, not
    argued (2026-11-04).** `experiments/verify/encoder_bit_exact.py` loads the checkpoint
    into upstream's own encoder class (imported straight from
    `repo/src/models/encoder.py`) and into ours, and compares outputs:
    **`max|diff| = 0.000e+00` on all 1,571 inputs tested** — synthetic, real
    Kazakh pixels at T=12/4/1, and all 419 LUCAS points — with all 80 weight
    tensors identical under `strict=True`. Combined with item 10, the chain
    "same weights → same input → same output" is closed numerically. **No
    result in this project can be attributed to a mis-implemented model.**
12. **The whole pipeline matches upstream, component by component
    (2026-11-04).** `experiments/verify/pipeline_equivalence.py` imports upstream's own
    modules out of `repo/` and compares everything between the raw file and the
    final score: **37 checks passed, 0 failed, 2 deliberate deviations.**
    Normalisation constants and band order identical; all six prompt banks
    **byte-identical** including upstream's double-space quirks; all six
    taxonomy class lists identical **and in the same order** (index *i* = label
    id *i*); 105 + 40 + 40 label→index entries identical; the CLIP text
    classifier bit-identical (`0.000e+00`) on three banks; the logit formula
    `(features @ prompts)/2 + 1` confirmed in source and numerically; CLIP
    ViT-B/32 in both; `torch.median` tie-break reproduced; `centre_crop(1)`
    verified against upstream's index formula. See `RESULTS.md` §2c.

---

## 6. What I have to tell you

### 6.1 The "+13.7 points over raw spectra" claim has no provenance

This is the disclosure that prompted this document.

`FINAL_REPORT.md` §5 contains this table, and I have repeatedly described it as
one of the four load-bearing results of the project — the evidence that the
encoder "earns its place" rather than merely reshuffling its input:

| features / model | N→S | S→N | mean |
|---|---:|---:|---:|
| TimeSenCLIP 512-d + logreg | 59.2 | 50.5 | 54.9 |
| TimeSenCLIP 512-d + random forest | 48.3 | 44.5 | 46.4 |
| raw spectra 12×10 = 120 + logreg | 38.1 | 44.3 | 41.2 |
| raw spectra + random forest | 37.2 | 37.7 | 37.4 |
| NDVI only, 12 numbers + logreg | 21.6 | 41.5 | 31.5 |

I checked today. **Only the first row is reproducible.** 59.2 / 50.5 are in
`outputs/kz_pixels_results.json`. For the other four rows:

- **No script** in `inference/`, `experiments/` or `experiments/verify/` computes a raw-spectra or NDVI
  feature baseline. The only file mentioning NDVI at all is
  `inference/prepare/qc_timeseries.py`, a quality-control script.
- **No file** in `outputs/` contains those values.
- `outputs/kz_raw.json` is *not* the source. Its `"input"` is
  `kz2025_raw.h5` — a different *input variant* fed through the encoder, not raw
  spectra used as features. Its probe rows read 56.4 / 46.9, which do not match
  the table.

So the **+13.7 pp** figure, and "the encoder adds information rather than
reshuffling it", are **NO PROVENANCE**. They may well be true — they were
presumably computed in an earlier session in an ad-hoc script that was never
saved — but as of today nothing in this repository substantiates them, and I
should not have carried the claim forward as load-bearing without checking.

**It also has a second, independent problem.** Even if the numbers are correct,
they were computed at the *old* configuration (field-mean, unscaled, N↔S
holdout). The two changes that took the embedding from 54.9 to 69 — pixel
training and standardisation — are generic improvements that would very likely
help the raw spectra too. So the comparison was never run at the final
configuration, and the margin could be wider, narrower, or gone.

**Why this matters more than it looks.** If standardised, pixel-trained logistic
regression on raw Sentinel-2 monthly medians reaches ~67, then the honest
conclusion of this project is *"a linear model on monthly reflectance does this
job and the 32 MB transformer is close to redundant"* — which inverts the
recommendation. The fix is roughly 30 lines of code and minutes of compute, and
it is now the **highest-priority** item on the list.

### 6.2 Other numbers I have quoted that have no surviving log

The first full heads run was killed for slowness and the second was reaped by
the host for memory. The surviving `heads_zoo_partial.log` stops after the `rf`
row. During repository cleanup **I deleted `outputs/heads_run.log`**, which held
the earlier run's output. Consequently these have **NO PROVENANCE**:

| claim | status |
|---|---|
| **Europe temporal ablation at T=4 (63.7 % / 55.4 %) and T=1 (65.9 % / 47.1 %)** — `RESULTS.md` §4 | **no output file.** Every `sweep_*.json` on disk holds `"time_frames": 12` only; the T=12 row checks out against `sweep_lc.json` (clamp=false) but the two reduced settings do not exist anywhere. The claim "the paper's central claim reproduces" rests on them. Cheap to re-run — `temporal_reduce()` only re-medians existing arrays |
| `mlp_256` 64.8 ±1.7 and `hgb` 64.5 ±2.3 | no log. Surviving `mlp_256` figure is 65.7 (3 seeds, §4.3); `hgb` has none at all |
| aggregation study (mean / median / trimmed / vote / max) | no log |
| input variants `t12` / `t4_quarter` / `t4_grow` / `t1` | no log |
| input saturation (months 1,2,3,11,12 at 66–80 % clamped; Feb std 0.013; Mar 0.148) | no log |
| in-sample 66.8 vs 61.1 for C=10 vs C=1 | no log |
| `mlp_64` 70.2 vs `logreg` 59.3 — the evidence for the scaler confound | no log |
| timings: 3,322 s → 15.2 s; lbfgs 69 iterations / 6.5 s; tol=1e-3 → 98.4 % identical | interactive, no log |
| polygon-median cost 68.0 → 45.3 % top-1 | no log, **but recorded in the header comment of `inference/prepare/gee_export_timeseries.js`**, together with a detail I had not quoted ("only 54.7 % of predictions still agree") — which indicates a real measurement was made. Still an in-code assertion, not evidence |
| "averaging spectra first costs 6.7 pp" | no log |
| word ablation: dropping `"blue flowering"` costs 17 macro-F1 points | no log |
| snow ablation 0.272 vs 0.279 | `kz_nosnow.json` exists but I did not locate these two specific values in it today |
| "prompt selection was worth +8 to +11 pp" (quoted in `HEADS_REPORT.md` §8.2) | no log, and it sits awkwardly against the 51.8 / 56.0 nested figures, which imply ~±2 |

**Important qualifier:** most of these are *re-derivable*, not lost. The data and
`train_heads.py` §3–§4 are on disk; the aggregation study, variants and
saturation stats come back with one run. The conclusions they support are also
mostly over-determined by things that *are* logged — "capacity buys nothing"
holds on the 65.7 figure as well as the 64.8 one. But you should not quote any
row in that table until it has been re-run, and neither should I.

### 6.2b Every `T = 1` figure is measuring the wrong input

Found 2026-11-04 by `experiments/verify/pipeline_equivalence.py`, and it affects
`RESULTS.md` §4 and `HEADS_REPORT.md` §7.

Upstream reaches a single timestep by medianing the **raw acquisitions** and
**skipping the `+1` offset** (`annual_composite=False`). Our
`temporal_reduce(arr, 1)` medians the **12 monthly composites**, which already
carry `+1`. Median-of-medians ≠ median, and one has the offset. Measured on 40
real Malta points: **`max|diff| = 0.1882`** in normalised units, where the whole
range is [0,1]. That is a large difference, not float noise.

And upstream's own `T = 1` is internally inconsistent: training averages the 12
positional encodings, inference takes `mode='nearest'`, which keeps **January's
and discards the rest** (0.0 vs 5.5 on labelled positions). Now logged as
`UPSTREAM_BUGS.md` #10.

**So `T = 1` numbers are indicative only** — neither upstream's input nor a
configuration the encoder was trained for. This weakens two claims:

- *"the paper's central claim reproduces"* (`RESULTS.md` §4) leans on the T=1
  collapse, and T=1 also has no surviving output file (§6.2).
- *"`t1` collapsing confirms temporal structure carries most of the signal"*
  (`HEADS_REPORT.md` §7) — the conclusion is probably right, but it is argued
  from a mis-specified configuration.

**`T = 12` is unaffected — that is every headline in this project.** `T = 4` is
identical to upstream on both the input side (quarterly medians) and the
positional-encoding side.

### 6.3 71.8 is the maximum of 12 configurations scored on the same 198 fields

> **Superseded in part, 2026-11-04.** Nested selection still has not run, so the
> selection-bias point stands. But the question is now partly moot: `C=10`,
> which produced 71.8/72.8, is **withdrawn** — it is the worst of the three
> pixel configurations across the 61 km gap (§4.2b). The quotable figure is
> `logreg_scaled` (C=1) at **69.8 ±2.4** under 2 km CV and **58.1** across the
> gap.

**PROVISIONAL.** There is no nested model selection. With a ±3.6 per-config
spread and 12 highly correlated configs, the maximum is biased upward by roughly
one standard deviation. The two configurations committed to before seeing scores
— `logreg_scaled` and whitened `logreg_pca128` — both land at **69.2**.

So I quote ~66–69, with 69.2 as the best-supported single number. **That is an
argument, not a measurement.** `train_heads.py` §7 implements the real test
(select inside one zone, score once on the other across the ~61 km gap) and
**it has never been run.**

### 6.4 There is no label-permutation control on the scaled model

> **Still open** — this is now the single largest remaining gap, since §8.3
> (the 61 km holdout) was closed on 2026-11-04 by §4.2b.

**UNKNOWN.** The 16.3 ±6.6 control belongs to the field-mean probe.
`train_heads.py` §6 would test the scaled one; the run was stopped for memory
before reaching it. This is the control that rules out a protocol artefact, and
for the model I am recommending, it does not exist.

### 6.5 Everything rests on 198 fields, one block, one season

- **Barley n=6, fallow n=14, flax n=17.** No per-class figure for a minority
  class is a result. They are reported because hiding them would be worse.
- **Two spatial folds.** Every statement about spatial generalisation rests on
  north→south and south→north.
- **One year.** Zero evidence about 2026, and labels cannot be back-cast,
  because crop rotation means a 2025 label says nothing about 2024.
- **One 117 × 126 km block** in a country whose grain belt spans several oblasts
  and whose south grows winter wheat on a completely different phenological
  schedule.
- **Per-class and confusion tables are single-seed.** Only macro-F1 is 10-seed —
  and that gap is free to close, since accumulating per-class metrics across the
  existing 10 seeds costs nothing.
- **33 fields had multiple survey points**, ties broken by `mode()`, never
  audited. If ~5 % of labels are wrong that is ~10 fields — comparable to the
  entire flax class.
- **One polygon has area 0.0 ha.**

### 6.6 What is deployed is not what is reported

`artifacts/kz_probe.joblib` is still the **field-mean, unscaled probe at 54.2**,
not the ~69 configuration. That was deliberate — I did not want to ship an
unvalidated gain before §6.4 runs — but it means "the model" means two different
things depending on whether you read the report or load the file.
`experiments/kazakhstan/crop_predictor.py` likewise.

`artifacts/text_classifiers.pt` also still carries a stale 8-class `kz_crops`
entry that nothing uses.

### 6.7 The model cannot abstain

No confidence threshold, no out-of-distribution check, four output columns. A
rapeseed, sunflower, oat, pea or maize field — all present in Kazakhstan — gets
a confident wrong label with no signal that anything went wrong. **The failure
mode is silent, which is worse than being obviously wrong.** An accuracy–coverage
curve is computable from out-of-fold probabilities already on disk.

### 6.8 Errors I made during this work

Stated because they are part of the evidence for how much to trust the rest:

1. I predicted pixel-level training would not help. It is worth +7.5 pp.
2. I predicted an MLP would not beat a linear head. The first pass appeared to
   contradict me, then confirmed me — `MLPHead` had a `StandardScaler` built in
   and `SkHead` did not, so the comparison was really "scaled vs unscaled". A
   control I had not been asked for exposed it. **The first reading of my own
   experiment was backwards**, and the lesson is that the surviving conclusion
   rests on the control, not on the original comparison.
3. I diagnosed a 3,322 s cell as lbfgs hitting `max_iter`. Wrong — it was BLAS
   thread contention; one thread per worker fixed it.
4. I suggested validating predicted class proportions against district sown-area
   statistics. That is invalid: the 219 fields are a survey sample, not a random
   sample of district arable land, so the comparison needs polygons for a whole
   district, which do not exist here.
5. I labelled the leakage table single-seed; it is a 3-seed mean.
6. I deleted `outputs/heads_run.log` during cleanup, which is why §6.2 exists.

### 6.9 I am assessing my own work

Every number here was produced by me, and this audit was performed by me. An
independent re-run would be worth more than this document. The strongest
guarantee I can offer is that the scripts are on disk and the headline figures
are reproducible by the commands in §9 — except the ones §6.1 and §6.2 say are
not.

---

## 7. What this is and is not usable for

**Usable now:** wheat vs. not-wheat, on field polygons you supply, in the
northern Akmola block, for the 2025 season, run retrospectively after the
calendar year closes (the input is 12 monthly composites — the earliest possible
run for 2025 is January 2026). ~82 macro-F1 with a ±1.0 error bar.

**Usable with care:** the four-class model across the northern grain belt
(Akmola / Kostanay / North Kazakhstan) in 2025, treating the output as a
hypothesis rather than a measurement, and only where wheat, flax, fallow and
barley are the only crops present.

**Not usable:** anywhere outside the northern spring-wheat system; any other
year; any field growing a crop outside the four; in-season prediction; and
anything requiring field boundaries the model does not get handed.

**Why southern Kazakhstan specifically fails** — and this needs no experiment:
the four output columns cannot emit rapeseed, sunflower, oats, peas, maize,
cotton, rice or sugar beet, and southern wheat is **autumn**-sown, so even the
class the model is best at has a phenological curve it has never seen.

---

## 8. What would change the picture, in order

1. **Re-run the raw-spectra / NDVI baseline at matched configuration**
   (pixel-trained, standardised, identical folds). ~30 lines, minutes of compute.
   This decides whether the encoder is necessary at all, and it is currently
   unanswered. **Highest priority by a wide margin.**
2. **`train_heads.py` §6 and §7** — permutation control and nested selection on
   the scaled model. Pre-commit now: the nested number becomes the headline
   whatever it is, and if the permutation control is not ≥3 SD below the real
   score, the four-class result is withdrawn. Permutation must shuffle labels at
   **field** level, or the control is meaningless.
3. **Re-derive the §6.2 table** so those rows have logs.
4. **Accumulate per-class metrics across the existing 10 seeds.** Free.
5. **Audit the 33 multi-label fields.** Free, no compute, and it bounds every
   number above.
6. **Add an abstention threshold** and publish the accuracy–coverage curve.
7. **A second season of labels.** The single binding constraint on
   generalisation; nothing else substitutes.
8. **A second region, and the missing classes** — rapeseed, sunflower, oats.
9. Fine-tuning the encoder: lowest priority. §4.4 says capacity is not where the
   gains are.

---

## 9. Reproducing what is reproducible

```bash
# verification (re-runnable, no dataset needed beyond prepared files)
python experiments/verify/preprocessing_bit_exact.py     # input:   max diff 0.000e+00
python experiments/verify/encoder_bit_exact.py           # encoder: max diff 0.000e+00
python experiments/verify/pipeline_equivalence.py        # 37 checks, 0 failed, 2 deviations
python experiments/verify/upstream_bugs.py               # defects 1-7, demonstrated
python experiments/verify/prompt_geometry.py             # CLIP anchor cosines, label-free

# Europe
python experiments/europe/prepare_sen4map.py --input data/raw/Malta.h5 data/raw/Luxembourg.h5 \
                                  --output data/prepared/mt_lu_1x1.h5
python experiments/europe/sweep.py --input data/prepared/mt_lu_1x1.h5 --taxonomy lc

# Kazakhstan zero-shot + field-mean probe  -> outputs/kz_pixels_results.json
python experiments/kazakhstan/evaluate_kz_pixels.py

# heads (HEAD_JOBS=4 is a memory limit, not just speed: 8 workers each import
# torch and reached 2.8 GB of a 3.8 GB container, which got a run reaped)
docker run --rm -e HEAD_JOBS=4 -v "$PWD:/work" -w /work tsclip-cpu \
  python -I -u experiments/kazakhstan/train_heads.py --seeds 10 --out outputs/heads_results.json
docker run --rm -e HEAD_JOBS=4 -v "$PWD:/work" -w /work tsclip-cpu \
  python -I -u experiments/kazakhstan/final_metrics.py
```

Surviving evidence files: `outputs/final_metrics.json`, `final_metrics.log`,
`heads_zoo_partial.log`, `kz_pixels_results.json`, `kz_raw.json`,
`kz_nosnow.json`, `kz_predictions.csv`, `metrics_*.json`, `sweep_*.json`,
`predictions_*.csv`.

**`train_heads.py` sections 6 and 7 have never completed.** That is §6.3 and
§6.4 above.

---

## 10. One-paragraph version

Zero-shot TimeSenCLIP fails on Kazakh crops (12.4 % accuracy, wheat predicted
zero times out of 198 fields) for a measurable, structural reason: CLIP's
crop-name text anchors are mutually indistinguishable. As a frozen feature
extractor with a 2,052-parameter linear head it works — ~69 macro-F1 against a
22.4 baseline, with pixel-level training and `StandardScaler` accounting for the
entire gain over the deployed 54.2 probe, and capacity buying nothing. The
sturdiest output is wheat-vs-other at 81.7 ±1.0. But: the headline is the maximum
of 12 configs with no nested selection, the permutation control for that
configuration has never run, barley is 6 fields, it is one block in one season,
the deployed artifact is still the weaker model, and — the thing I most need you
to know — **the claim that the encoder beats the raw spectra it was computed from
has no surviving script or output file, and was never tested at the final
configuration.** Until that one check is re-run, the possibility that a
standardised linear model on monthly reflectance does this job without the
transformer is open.
