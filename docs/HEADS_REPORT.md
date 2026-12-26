# Trainable heads on frozen TimeSenCLIP embeddings — run 3

> **Note on paths.** This is a record of what was run at the time. Some scripts
> it names — the zero-shot and Sen4Map/Europe paths, and the `verify/` proofs —
> were removed when the repository was cut down to the pixel pipeline. They are
> in git history on the `census-pipeline` branch. The numbers stand; the paths
> describe the layout as it was.

**Date:** 2026-10-30
**Scripts:** `experiments/kazakhstan/train_heads.py`, `experiments/kazakhstan/final_metrics.py`
**Raw numbers:** `outputs/final_metrics.json`, `outputs/final_metrics.log`,
`outputs/heads_zoo_partial.log`
**Relation to earlier work:** extends `FINAL_REPORT.md` §5. Nothing here
changes the zero-shot conclusions (§3–4 of that report), which stand.

---

## 1. The question

`FINAL_REPORT.md` deployed a logistic-regression probe on **field-mean**
embeddings: 198 training rows, one per field. Two things were untested:

1. Does training on the **4,950 individual pixels** instead beat that?
2. Does a **higher-capacity head** (MLP, trees) beat logistic regression?

Both were asked for directly. The encoder stays frozen throughout — none of
its 8.17 M weights are touched.

---

## 2. Headline result

10 seeds, `StratifiedGroupKFold(5)` over 67 two-km spatial clusters, pooled
out-of-fold, field-level prediction. Macro-F1 is the primary metric; accuracy
is near-uninformative at 81 % wheat.

| config | macro-F1 | accuracy |
|---|---:|---:|
| always "wheat" | 22.4 | 81.3 % |
| `logreg`, field-mean — **the deployed probe** | 54.2 ±0.9 | 66.2 % |
| `logreg`, pixel-trained | 61.7 ±1.8 | 80.8 % |
| `logreg` + `StandardScaler`, C=1, pixel | 69.2 ±3.6 | 89.9 % |
| `logreg` + `StandardScaler`, C=10, pixel | **71.8 ±3.6** | 92.9 % |

**Two changes, neither of them a bigger model, account for the whole gain:**

- **Train on pixels, average the 25 probability vectors afterwards** — ~+7.5 pp
- **Standardise the embeddings** — ~+8 pp, one line

### 2.1 Why pixel-training helps — and what it is not

It is **not** 25× more data. The 25 pixels of a field share a crop, sowing
date, management, weather and S2 orbit; effective n stays **198**. The gain is
an **ensemble** effect: pixel-level macro-F1 is 61.8 while field-level is 71.8
for the same fitted model, so averaging 25 probability vectors is worth ~10 pp
on its own.

Aggregation must happen *after* the encoder. `mean(model(x)) != model(mean(x))`
because the transformer is nonlinear — averaging the 12×10 spectra first costs
~7 pp, and averaging a whole 265 ha polygon (run 1) was measurably out of
distribution.

---

## 3. Capacity buys nothing

| head | params | macro-F1 |
|---|---:|---:|
| `logreg_scaled_C10` | **2,052** | **71.8 ±3.6** |
| `linsvc` | 2,052 | 68.3 ±3.1 |
| `logreg_pca128` (whitened) | 2,052 | 69.2 ±3.9 |
| `logreg_pca64` | 2,052 | 67.1 ±2.7 |
| `hgb` | — | 64.5 ±2.3 † |
| `mlp_256` | 132,356 | 64.8 ±1.7 † |
| `rf` (300 trees) | — | 51.6 ±1.6 |
| `knn15` (cosine) | — | 48.8 ±1.8 |

† These two come from the earlier 5-seed run, whose log was deleted during
cleanup; the surviving reproducible figure for `mlp_256` under this exact
protocol is **65.7, 3-seed mean** (§4, bottom row). The conclusion below holds
either way — both values are ~6 pp under the linear head — but re-derive them
before quoting the exact numbers.

Linear beats the MLP by ~6 pp at **1/65th** the parameters. Two independent
confirmations that the problem is not capacity-limited:

- `C=10` fits the training data 5.7 pp better than `C=1` (in-sample 66.8 vs
  61.1) and generalises **identically** (61.7 vs 61.6, unscaled).
- Whitened PCA — a different fix for the same conditioning problem — lands in
  the same 67–69 band as plain standardisation.

This is consistent with the embedding space being built for linear readout:
TimeSenCLIP was trained so a dot product against a CLIP text vector works.

### 3.1 A confound that nearly produced the wrong conclusion

In the first pass, `MLPHead` had a `StandardScaler` built in and `SkHead` did
not. That made the comparison read as "MLP beats linear" (`mlp_64` 70.2 vs
`logreg` 59.3) when it was really "scaled beats unscaled". The
`logreg_scaled` control exposed it:

```
unscaled:   C=0.1  57.1    C=1  61.7    C=10  61.6
scaled:     C=0.1  66.3    C=1  69.2    C=10  71.8
```

Every scaled variant beats every unscaled variant. The effect is a displaced
distribution, not one lucky config.

---

## 4. Leakage — the most important table here

Same model, same embeddings, same 198 fields, 3 seeds each.
**Only the split changes.**

| split | `logreg` | `logreg_scaled` | `mlp_256` |
|---|---:|---:|---:|
| `StratifiedKFold` over **pixels** (same field both sides) | 71.5 | 96.8 | **100.0** |
| field split, no spatial grouping (neighbours leak) | 64.6 | 73.9 | 65.5 |
| `StratifiedGroupKFold` over 2 km clusters — **reported** | 61.6 | 69.8 | 65.7 |

**An MLP reaches a perfect 100.0 % macro-F1 under the naive pixel split.** It
identifies the field from any one of its pixels. Decomposed:

- same-field pixels in train and test: **+23 to +34 pp**
- a 2 km *neighbour* in train: **+4 to +5 pp**

Leakage is worth +34 pp to the MLP and +10 pp to logreg, so a careless protocol
does not merely inflate scores — **it inverts the model ranking**. This also
measures within-field redundancy directly, and is the quantitative form of
"25 pixels are not 25 samples".

---

## 5. Per-class detail

`logreg_scaled_C10`, pixel-trained, **single seed** (the ± figures above are
10-seed; this block is one fold partition):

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

**Barley is not a result.** n=6, 2 correct. Exact Clopper-Pearson on 2/6 is
roughly [4 %, 78 %]. Wheat, flax and fallow are usable.

---

## 6. Wheat vs other — the sturdiest result in the project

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

Bootstrap 95 % CI [73.4 – 87.7]. The error bar is **±1.0 instead of ±3.6**
because the minority class has n=37 rather than n=6. Both classes clear 68 %
on every metric and the confusion matrix is near-symmetric (12 vs 11). This is
the framing the sample size actually supports.

---

## 7. Input variants (1 seed — indicative)

Five of the twelve input months are saturated: months 1, 2, 3, 11, 12 are
66–80 % clamped at 1.0, and February has std **0.013** across all 4,950 pixels
— a constant token. The encoder accepts T ∈ {1, 4, 12}, so this is testable
with no new parameters.

| variant | `logreg` pixel | `mlp_256` pixel |
|---|---:|---:|
| `t12` (as exported) | 59.3 | 63.7 |
| `t4_quarter` | 51.0 | 59.2 |
| `t4_grow` (May–Aug only) | 61.3 | 58.6 |
| `t1` (annual median) | 42.2 | 43.4 |

`t1` collapsing confirms temporal structure carries most of the signal —
**but `t1` is a mis-specified configuration.** Our `temporal_reduce(1)` medians
the 12 monthly composites, while upstream medians the raw acquisitions without
the `+1` offset (measured gap 0.1882 in normalised units), and upstream itself
uses a different positional encoding at T=1 in training than in inference
(`UPSTREAM_BUGS.md` #10). The conclusion is probably right; the evidence for it
is not clean. `RESULTS.md` §2c.
`t4_grow` vs `t12` is **unresolved at one seed** — the two models disagree in
direction. Worth re-running with 10 seeds.

---

## 8. What is validated, and what is not

### Validated

- **The protocol**, by the §4 leakage ablation run on these exact models.
- **Stability**: 10 seeds, ±0.9 to ±3.6; bootstrap CIs on every headline.
- **The scaling effect**, by monotone dose-response across six configs and by
  an independent mechanism (whitened PCA) landing in the same band.
- **The encoder earns its place**: 512-d embedding beats the raw 12×10 spectra
  it was computed from by +13.7 pp (`FINAL_REPORT.md` §5) — **withdrawn to
  UNVERIFIED 2026-11-03: no surviving script or output file reproduces the
  raw-spectra baseline. See `HONEST_ASSESSMENT.md` §6.1.**

### Not validated

1. **No label-permutation control on the scaled model.** The 16.3 ±6.6 figure
   in `FINAL_REPORT.md` §5 is for the *field-mean* probe. `train_heads.py`
   §6 would test the scaled one; the run was stopped by the host for memory
   before reaching it. **This is the largest open gap.**
2. **No nested model selection.** 71.8 is the **maximum of 12 configs** scored
   on the same 198 fields — the same bias measured at +8 to +11 pp for prompt
   selection in this project. `train_heads.py` §7 implements the fix (select
   inside one zone, report on the other, ≥61.7 km). Until it runs, treat the
   honest value as **~66–68**, which is where the independently-chosen
   `logreg_scaled` (69.2) and `logreg_pca128` (69.2) already sit.
3. **No 61.7 km holdout number** for the scaled model.
4. **Per-class figures are single-seed** (§5). Only macro-F1 is 10-seed.
5. **`C=10` is provisional.** Weak regularisation on 512 standardised features
   with ~198 effective samples should overfit. It did not under strict spatial
   grouping, but this is the kind of result that most often reverses under a
   stricter test — and the stricter test has not run.
6. **Barley n=6; two spatial folds; one region, one year.** Unchanged from
   `FINAL_REPORT.md` §6.

---

## 9. Reproducing

```bash
# full experiment: leakage, zoo, aggregation, input variants, binary,
# permutation control, nested selection
docker run --rm -e HEAD_JOBS=4 -v "$PWD:/work" -w /work tsclip-cpu \
  python -I -u experiments/kazakhstan/train_heads.py --seeds 10 \
    --out outputs/heads_results.json

# just the final metrics table (macro-F1, accuracy, per-class P/R/F1,
# confusion, bootstrap CIs) for the candidate heads
docker run --rm -e HEAD_JOBS=4 -v "$PWD:/work" -w /work tsclip-cpu \
  python -I -u experiments/kazakhstan/final_metrics.py
```

**`HEAD_JOBS` matters.** Each loky worker is a fresh process importing torch,
so peak RSS scales with worker count: 8 workers reached 2.8 GB of the
container's 3.8 GB and put the host under memory pressure. 4 is the default.

Two performance notes, both measured:

- Folds run as **separate single-threaded processes**. A 4,950×512 lbfgs
  problem is far too small for 8 BLAS threads; one cell went from **3,322 s to
  15 s** (218×) on this change alone. The slowness was thread contention, not
  slow convergence — a single fit needs only 69 lbfgs iterations / 6.5 s.
- The GPU is irrelevant. The encoder runs **once** (~1 min, 10 MB of
  embeddings) and the dominant cost afterwards is sklearn's linear solvers,
  which have no CUDA path at all.

---

## 10. Next steps, by value

1. **Run `train_heads.py` §6 and §7** — permutation control and nested
   selection on the scaled model. ~20 min. Turns the headline from provisional
   into settled, in whichever direction.
2. **More labelled minority fields.** Still the binding constraint: barley
   n=6, and every 4-class per-class number depends on single-digit support.
   ~30 per class would do more than any modelling change.
3. **Deploy wheat-vs-other** (§6) alongside the 4-class model. It is the one
   output with a defensible error bar.
4. **Re-run the input variants at 10 seeds** (§7) to settle `t4_grow`.
5. **Sweep the pixel count.** 25 was chosen, never tuned; only 1 vs 25 was
   compared (+18.2 pp). Testing 5/10/15/25 is pure re-averaging of embeddings
   that already exist — minutes, no new export.
6. **Update `experiments/kazakhstan/crop_predictor.py`** to pixel-training + `StandardScaler`
   once step 1 confirms the gain. Until then the deployed probe stays as is.
