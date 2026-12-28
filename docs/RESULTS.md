# Validation

> **Note on paths.** This is a record of what was run at the time. Some scripts
> it names — the zero-shot and Sen4Map/Europe paths, and the `verify/` proofs —
> were removed when the repository was cut down to the pixel pipeline. They are
> in git history on the `census-pipeline` branch. The numbers stand; the paths
> describe the layout as it was.

Everything here was produced on this machine (CPU only, inside the Docker image)
and can be reproduced with the commands shown.

---

## 1. Checkpoint identity

`TimeSenCLIP_1x1.ckpt` from HuggingFace is the **TSMixAug 1×1 multispectral**
model — the `T=12 / MS / TimeSenCLIP-P1` row of the paper's Table 3.

| property | value | how it was determined |
|---|---|---|
| file size | 32,708,583 bytes | download |
| top-level keys | `state_dict`, `model_type` | `torch.load` |
| `model_type` | `TimeSenCLIP` | `torch.load` |
| internal zip prefix | `TimeSenCLIP_TSMixAug_new` | `unzip -l` |
| parameters | **8,169,472** (8.17 M) | sum over `state_dict` |
| `spectral_embedding.1.weight` | `(512, 10)` | ⇒ 10 bands × 1×1 pixel |
| `time_pos_encoding` | `(1, 12, 512)` | ⇒ 12 monthly steps |
| state-dict entries | 80, all bare encoder keys | loads `strict=True` |

So `test.sh`'s `TimeSenCLIP_TSMixAug_encoder.pt` and the published
`TimeSenCLIP_1x1.ckpt` are the same weights under different names.

---

## 2. Preprocessing is bit-exact against upstream

`experiments/verify/preprocessing_bit_exact.py` runs upstream's own
`BaseSen4MapDataset.get_data` (transcribed verbatim from
`src/Data/lucas_sen_data.py`) next to this package's path, over all 79 Malta
points:

```
max |upstream - ours|  (normalised, no clamp) : 0.000e+00
PASS: preprocessing is numerically identical to upstream's reference implementation.
```

### The one trap that made them differ

The first run disagreed by **0.55**. Cause: **`torch.median` and `np.median`
break ties differently.**

```
np.median([1,2,3,4])    = 2.5     # averages the two middle values
torch.median([1,2,3,4]) = 2.0     # returns the LOWER middle value
```

Upstream composites months with `torch.median`, so the model was trained on
lower-middle values. Any reimplementation that reaches for `np.median` — the
obvious choice — silently feeds the model shifted inputs. Months with an even
number of Sentinel-2 acquisitions are common, so this is not a corner case.
`timesenclip/preprocess.py::_median` reproduces torch's convention.

**If you port this pipeline to another language or library, this is the detail
to get right.**

---

## 2b. The encoder is bit-exact against upstream too (2026-11-04)

§2 proves the model's *input* is identical to upstream's. This closes the other
half. `experiments/verify/encoder_bit_exact.py` imports the encoder class **directly from
`repo/src/models/encoder.py`**, loads the published checkpoint into it and into
ours with identical constructor arguments, and compares the 512-d embeddings.

```
parameters     : upstream 8,169,472   ours 8,169,472   MATCH
loaded weights : max|diff| over all 80 tensors = 0.000e+00

  inference(), T=12  (synthetic, 64)        max|diff| = 0.000e+00   64/64 bit-identical
  forward(),   T=12  (synthetic, 64)        max|diff| = 0.000e+00   64/64 bit-identical
  inference(), T=12  (Kazakh pixels, 512)   max|diff| = 0.000e+00   512/512
  inference(), T=4   (Kazakh pixels, 512)   max|diff| = 0.000e+00   512/512
  inference(), T=1   (Kazakh pixels, 512)   max|diff| = 0.000e+00   512/512
  inference(), T=12  (LUCAS Mt+Lu, 419)     max|diff| = 0.000e+00   419/419

PASS: the encoders are BIT-IDENTICAL on every input tested.
```

**1,571 inputs, zero difference.** Every one of the 80 weight tensors loads
identically under `strict=True`, and every embedding matches to the last bit —
on synthetic data, on real Kazakh pixels at all three temporal settings, and on
the 419 real LUCAS points.

Taken with §1 (checkpoint identity) and §2 (input bit-exactness), the chain
"same weights → same input → same output" is now **measured end to end, not
argued**. Whatever these numbers are, they are not the result of a
mis-implemented model.

A supporting `diff` of `timesenclip/encoder.py` against
`repo/src/models/encoder.py` shows no change in any computation — only
docstrings, line wrapping, `x += time_pos` → `x = x + time_pos`, and the added
`load_encoder()` / `_strip_wrapper()` loading helpers, which are not part of the
forward pass. The `T ∈ {1, 4, 12}` handling in `inference()` is upstream's own
code.

---

## 2c. Full pipeline audit against upstream (2026-11-04)

§1 covers the checkpoint, §2 the input, §2b the encoder. This closes the rest:
every constant, list, mapping, prompt string, convention and formula between
the raw file and the final score. `experiments/verify/pipeline_equivalence.py` checks them
**programmatically**, not by eye, by importing upstream's own modules out of
`repo/` and comparing.

**Result: 37 checks passed, 0 failed, 2 deliberate deviations.**

| # | component | checks | result |
|---|---|---:|---|
| 1 | normalisation constants, band order | 4 | identical |
| 2 | prompt banks (all six) | 7 | **byte-identical**, same order |
| 3 | taxonomy class lists | 6 | identical **and in the same order** |
| 4 | label → class-index maps | 3 | identical |
| 5 | preprocessing conventions | 7 | identical |
| 6 | CLIP text classifier (numeric) | 3 | `max diff 0.000e+00` |
| 7 | zero-shot logit formula (numeric) | 3 | `max diff 0.000e+00` |
| 8 | temporal reduction T=4 | 2 | identical |
| 9 | the clamp | 1 | upstream eval confirmed clamp-free |

Specifics worth stating, because each one is a way a reimplementation can go
silently wrong:

- **Prompt strings are byte-identical**, including upstream's double-space
  quirks (`"a photo of  {}."`, `"a centered satellite photo of  {}."`). Those
  extra spaces change CLIP tokenisation, so they matter.
- **Class lists match in order**, not just as sets. Index *i* must be label id
  *i* or every score is computed against the wrong class: lc 8, lu 16, crop 40,
  bioregion 12, eunis 44, nuts 28.
- **Label maps match**: 105 `lc1` codes, 40 `lu1`, 40 crop.
- **The text classifier is bit-identical** to upstream's
  `zeroshot_classifier()` — L2-normalise each prompt embedding, mean, then
  re-normalise — on three banks, `max|diff| = 0.000e+00`.
- **The logit formula is upstream's**: `(normalised_features @ prompts) / 2 + 1`,
  not the usual `100.0 * cosine`. Confirmed in source and numerically.
- **CLIP is ViT-B/32** in both (`--ARCH` default upstream, `--clip-arch` here).
- **`torch.median` tie-breaking** is reproduced: ours 2.0, torch 2.0, numpy 2.5.
- **`centre_crop(1)` picks pixel [32,32]** by upstream's `x//2 - cropx//2`
  formula — verified against the formula, not assumed.
- Our divisor is `std + 1e-6` where upstream uses `transforms.Normalize`
  (no epsilon). With std ≈ 2089–5141 the difference is below float32
  resolution: `max|diff| = 0.000e+00`.

### The two deviations

**(1) The clamp — deliberate, documented, small.** Upstream's *training*
clamps to [0,1]; its *evaluation* dataset does not (bug #6). We follow training,
because that is the distribution the checkpoint was fitted on. `--no-clamp`
reproduces upstream's eval exactly. Measured cost: ≤ 1.5 pp on 419 LUCAS
points, in both directions.

**(2) `T = 1` is not upstream's `T = 1` — and this one is a real problem.**

Upstream reaches a single timestep via `annual_composite=False`, which medians
the **raw acquisitions** and **skips the `+1` offset**:

```python
torch.median(image, dim=1, keepdim=True).values.permute(1, 0, 2, 3)
```

Our `temporal_reduce(arr, 1)` medians the **12 monthly composites**, which
already carry `+1`. Median-of-medians ≠ median, and one path has the offset and
the other does not. Measured on 40 real Malta points:

```
max|diff| = 0.1882 in normalised units   (the whole range is [0, 1])
```

That is **large** — not float noise. So any `T = 1` figure in this repo is
measuring a different input than upstream's `T = 1`.

It gets worse: upstream's own `T = 1` path is internally inconsistent. Training
averages the 12 positional encodings, inference takes `mode='nearest'`, which
selects **January's** and discards the rest (measured: 0.0 vs 5.5 on labelled
positions). That is **bug #10**, found by this audit.

**Conclusion on `T = 1`:** the number in §4 (65.9 %) is indicative only. It is
neither upstream's input construction nor a configuration the encoder was
trained for. `T = 12` — every headline in this repository — is unaffected, and
`T = 4` is identical to upstream in both the input (quarterly medians) and the
positional-encoding path (`median(dim=2)`).

Reproduce:

```bash
python experiments/verify/pipeline_equivalence.py              # 34 checks
python experiments/verify/pipeline_equivalence.py --with-clip  # + the text classifier
```

---

## 3. Zero-shot accuracy on real data

419 real LUCAS points (Malta 79 + Luxembourg 340), prepared from the raw
Sen4Map country files, scored against LUCAS `lc1`/`lu1` ground truth.

| task | prompt bank | top-1 | top-5 | paper, same prompt type |
|---|---|---:|---:|---:|
| Land cover (8 cls) | `class_names` | **68.0 %** | 93.3 % | 62.40 % (C) |
| Land cover | `Generic` | 67.5 % | 94.0 % | 61.35 % (G) |
| Land use (16 cls) | `Generic_SATGeneric` | **61.8 %** | 86.2 % | 60.67 % (G) |
| Land use | `class_names` | 45.8 % | 86.2 % | 54.45 % (C) |
| Crop type (40 cls, 96 pts) | `class_names` | **39.6 %** | 67.7 % | 29.33 % (C) |

All five of our values are the default `--clamp` (clamp=true), T=12
configuration, read from `outputs/sweep_lc.json`, `sweep_lu.json` and
`metrics_mtlu_crop.json`. Dropping the clamp moves them by ≤ 0.8 pp
(land cover `class_names` 68.7 %, `Generic` 68.3 %; land use
`Generic_SATGeneric` 62.1 %).

> **Corrected 2026-11-04.** Two cells previously quoted the clamp=false value
> (land cover `Generic` 68.3 %, land use `Generic_SATGeneric` 62.1 %) while the
> note claimed the table was clamp=true throughout. The clamp=true values are
> 67.5 % and 61.8 %. The prompt-ordering conclusion below is unaffected — it
> holds in both clamp settings.

### The paper column, verified against the PDF (2026-11-04)

Checked by extracting `reference/TimeSenCLIP_paper.pdf` with `pdftotext -layout`. All five
figures come from the same row of **Table 3** and are transcribed correctly:

| task | C | G | D |
|---|---:|---:|---:|
| Land Cover | **62.40** | **61.35** | 66.49 |
| Land Use | **54.45** | **60.67** | 64.59 |
| Habitat | 24.06 | 25.01 | 30.90 |
| Crops | **29.33** | 28.42 | 40.36 |
| Bioregion | 49.87 | 45.65 | 34.42 |
| Overall | 42.02 ±.15 | 44.22 ±.16 | 47.35 ±.18 |

C = class-name, G = generic, D = description-level prompts (Table 3 caption).

**Row attribution.** `pdftotext` dislocates the row labels, so the row was
identified by cross-reference rather than by position: its Overall triple
(42.02 / 44.22 / 47.35) appears for the same model in both Table 3 and Table 6,
and is the best Overall in each. Table 6 lists it as `Transformer (ours)`;
Table 3 places it in the T=12 / MS / single-pixel group. That is
**TimeSenCLIP-P1 at T=12 with multispectral single-pixel input — our
checkpoint.** Correct model, correct configuration.

**Two things the PDF adds that were not in this document before:**

- **The paper's supervised upper bound** (Table 6, same feature set, no CLIP
  text): Land Cover 78.65, Land Use 79.30, Habitat 60.52, **Crops 64.60**,
  Bioregion 85.39, Overall 73.70. This is the ceiling for temporal-spectral
  features on LUCAS, and the right thing to compare any trained head against.
- **Description-level prompts are by far the best for crops** in the paper:
  40.36 (D) vs 29.33 (C) — **+11 pp**. Worth noting against our Kazakhstan
  result, where four descriptive wordings designed from CLIP text geometry all
  lost (`FINAL_REPORT.md` §3.2). The paper's finding does not transfer there.

**One discrepancy, upstream's not ours.** The paper's prose says "38 specific
crop types" (§3) and "39 crop types" (§5) in different places, while upstream's
`crop_labels` dict — the source `experiments/internal/_gen_taxonomy.py` generates our
taxonomy from — holds **40** unique values. Our "40 cls" is faithful to the
code that is actually executed. Land cover (8) and land use (16) match the paper
exactly.

### What this comparison is, and what it is not

These are **not** a reproduction of the paper's headline numbers — that needs
the full 50,205-point test split. Two small countries give a noisy,
geographically biased sample. Worse, and only discovered on 2026-11-04:

> **Only 63 of our 419 points are in the paper's test split.** The official list
> is on disk at `repo/src/Data/labels_csv/Sen4Map_Test_all_labels.csv`
> (50,205 points — exactly the paper's figure). Intersecting it with
> `outputs/predictions_mt_lu_1x1_lc.csv` gives **63 points in common, 356 not**.
> The paper states the split is a **random** one ("Sen4Map random split,
> comprising 140k training, 30k validation, and 50k test samples"), so those 356
> points are most likely training or validation points. Malta and Luxembourg
> were chosen because they are the two smallest downloads, not because they are
> a designated subset.
>
> **Measured impact: none detectable.** Splitting the same predictions by
> membership:
>
> | group | n | top-1 |
> |---|---:|---:|
> | official test split only | 63 | **73.0 %** |
> | not in the official split | 356 | 67.1 % |
> | all (what the table above reports) | 419 | 68.0 % |
>
> The official-test points score *higher*, not lower, so there is no sign of
> the model recalling training points. The gap is well inside noise at n=63
> (binomial SE ≈ 5.8 pp).
>
> **The cleanest Europe number available here is therefore 73.0 % top-1 on the
> 63 official test points, 95 % CI ≈ [61 %, 83 %].** Above the paper's 62.40 %,
> but on 63 points rather than 50,205.
>
> **A check that passed cleanly:** on those 63 overlapping points our
> `true_class` agrees with the official `lc_label` in **63/63 cases (100 %)**.
> That validates our label parsing and routing — exactly where upstream has
> bugs #2–#4.

What the comparison does establish:

- the numbers are far above chance (12.5 % / 6.3 % / 2.5 % respectively);
- the **relative ordering of prompt types matches the paper**: land cover
  prefers bare class names (ours 68.0 > 67.5, paper 62.40 > 61.35 — and the
  ordering holds with the clamp off too, 68.7 > 68.3), land use strongly
  prefers templated prompts (ours 61.8 ≫ 45.8, paper 60.67 > 54.45);
- the whole pipeline — download → composite → normalise → encode → CLIP text
  match → score — runs end to end and is self-consistent.

Reproduce:

```bash
python experiments/europe/prepare_sen4map.py --input data/raw/Malta.h5 data/raw/Luxembourg.h5 \
                                  --output data/prepared/mt_lu_1x1.h5
python experiments/europe/sweep.py --input data/prepared/mt_lu_1x1.h5 --taxonomy lc
```

### Geographic variance is large — do not evaluate on one country

Same model, same prompts, split by country (land cover, `class_names`):

| | n | top-1 | dominant true classes |
|---|---:|---:|---|
| Luxembourg | 340 | **76.5 %** | Woodland 113, Grassland 108, Cropland 82 |
| Malta | 79 | **31.7 %** | Cropland 23, Artificial 20, Grassland 15, Shrubland 11 |
| combined | 419 | 68.0 % | |

A 45-point spread. Malta is semi-arid, heavily built-up, with small parcels and
a class mix unlike continental Europe; Luxembourg is temperate and
woodland/grassland dominated, much closer to the training distribution. If you
benchmark on a single country you can land anywhere in that range. Use the full
test split, or at least a geographically spread subset, before drawing
conclusions.

---

## 4. Temporal depth matters — the paper's central claim, reproduced

Land cover, `Generic` prompts, same 419 points, varying how many temporal steps
the encoder sees:

| time steps | top-1 | mean class acc | provenance |
|---|---:|---:|---|
| **T = 12** (monthly) | **68.3 %** | 56.6 % | `sweep_lc.json`, clamp=false ✅ |
| T = 4 (quarterly) | 63.7 % | 55.4 % | **no surviving file** |
| T = 1 (annual median) | 65.9 % | 47.1 % | **no file, and not upstream's T=1** (§2c) |

Monthly beats both reduced settings, and mean-class accuracy degrades sharply at
T=1 — consistent with the paper's finding that temporal modelling is the
dominant factor.

> **Provenance check, 2026-11-04.** The T=12 row is confirmed: it matches the
> `clamp=false` entry in `outputs/sweep_lc.json` exactly (0.68258 / 0.56631), so
> this table is the clamp-off configuration. **The T=4 and T=1 rows have no
> output file.** Every `sweep_*.json` on disk contains `"time_frames": 12` only
> — the ablation was run in an earlier session and its output was never saved.
> The two reduced settings are therefore unverified, and the claim "the paper's
> central claim reproduces" rests on them. Re-running costs one `sweep.py`
> invocation per setting and no new data, since `temporal_reduce()` only
> re-medians arrays that already exist. Listed in
> `_attic/docs/HONEST_ASSESSMENT.md` §6.2.

---

## 5. The missing clamp is real but nearly harmless here

Upstream's training pipeline clamps normalised inputs to [0, 1]; its *evaluation*
dataset does not (see `UPSTREAM_BUGS.md` #6). Measured impact:

```
value range without clamp        : [-0.047, 1.019]
fraction of values outside [0,1] : 8.06%   (1.60% above 1, 6.46% below 0)
```

Across the full sweep the two settings differ by **≤ 1.5 pp**, in both
directions depending on prompt bank. So: a genuine train/eval inconsistency,
worth fixing for correctness, but not the source of a large accuracy gap on this
data. This package clamps by default; `--no-clamp` reproduces upstream.

The reason the effect is small: the Sen4Map statistics map a typical reflectance
range of ~[67, 2156] DN onto [0, 1], and most Sentinel-2 land pixels sit inside
that window. Scenes with snow, bright bare rock or unmasked cloud would push
further out and the clamp would matter more.

---

## 6. Transductive normalisation does not always help

`--normalize-logits` divides each class column by its mean over the evaluation
set. On this sample it **hurts** land cover (63.5 % vs 68.0 % raw) and land use
(57.0 % vs 60.1 % raw). It is a prior
correction, so it pays off when the evaluation set's class balance resembles what
the correction assumes, and costs you when it does not — as here, where two
small countries give a skewed class mix.

Quote raw numbers unless you specifically mean the transductive setting, and
never use it for single-sample prediction — it is undefined there.

---

## 7. Storage

| stage | size | note |
|---|---|---|
| raw Malta + Luxembourg | 1,568 MB | as downloaded |
| prepared, `--layout packed` | **0.4 MB** | ~3,900× smaller |
| prepared, `--layout groups` | 2.9 MB | per-point HDF5 metadata dominates |

Extrapolating to the official 50,205-point test split: the 174 GB download
reduces to roughly **50 MB** packed. The model only ever reads the centre pixel
of 12 monthly composites — 480 bytes per point.

---

## 8. Throughput

CPU-only, inside Docker on Windows, 8.17 M-parameter model:

```
Encoded 419 points in 1.3s  (335/s)
```

The bottleneck is entirely data preparation (~7 points/s here, limited by the
Docker bind mount), not the model. On the server, run
`prepare_sen4map.py --workers N` once; inference afterwards is seconds.
A GPU is not required.

---

## 9. The Kazakhstan heads — what was trained, and what it scored

### Where models come from

All **21** scored heads are defined in one place, `train_heads.build()`, and
`ZOO` lists exactly those 21. Everything else calls into it:

| caller | what it trains |
|---|---|
| `train_heads.py` | the zoo, all 21, plus the permutation and nested sections |
| `final_metrics.py` | 7 of them (`CAND`), through `run_cv` → `build` |
| `export_viz.py` | one, through `build` — per fold for the page, then on all fields |
| `embedding_analysis.ipynb` | PCA and LDA for geometry plots, not scored classifiers |

The exception is **`inference/predict.py`**, which carries its own `PixelHead`
class instead of importing `build()`. At `C=1` the two are
configuration-identical — `StandardScaler`, `max_iter=5000`,
`class_weight="balanced"`, the same absent-class padding — so the deployed head
is the measured head today. Nothing enforces that, and no test would catch a
drift.

### Protocol behind every figure below

Fields are grouped by single-linkage haversine clustering at 2 km, giving **67
clusters** over 198 labelled fields (wheat 161, flax 17, fallow land 14, barley
6; classes under 5 fields dropped). `StratifiedGroupKFold(5, shuffle=True)` over
those clusters, **pooled** out-of-fold, one model per fold. A field's prediction
is the mean of its pixels' probability vectors, then `argmax`. Repeated over
seeds; the spread quoted is the seed-to-seed sd.

### Every head, and where its number comes from

| head | macro-F1 | seeds | px/field | source |
|---|---:|---:|---:|---|
| `logreg_scaled_C10` | **77.94 ±1.44** | 10 | 25 | `outputs/probe25_10seed.json` |
| `logreg_scaled_C10` | 77.11 ±1.62 | 10 | 500 | `outputs/heads500_10seed.json` |
| `logreg_scaled` | 76.69 ±1.34 | 10 | 25 | `outputs/probe25_10seed.json` |
| `logreg_scaled` | 76.27 ±1.32 | 10 | 500 | `outputs/heads500_10seed.json` |
| `logreg_wfwhiten` | 75.58 ±1.44 | 10 | 500 | `outputs/heads500_10seed.json` |
| `lda_shrinkage` | 70.26 ±0.64 | 10 | 500 | `outputs/heads500_10seed.json` |
| `logreg` / pixel | 65.45 ±1.73 | 10 | 25 | `outputs/probe25_10seed.json` |
| `logreg` / field | 54.57 ±0.90 | 10 | 25 | `outputs/probe25_10seed.json` |
| `linsvc` | 68.3 ±3.1 | ? | ? | **old stack**, `_attic/docs/` only |
| `logreg_pca128` | 69.2 ±3.9 | ? | ? | **old stack**, `_attic/docs/` only |
| `mlp_256` | 64.8 ±1.7 | ? | ? | **old stack**, `_attic/docs/` only |
| `hgb` | 64.5 ±2.3 | ? | ? | **old stack**, `_attic/docs/` only |
| `rf` | 51.6 ±1.6 | ? | ? | **old stack**, `_attic/docs/` only |
| `knn15` | 48.8 ±1.8 | ? | ? | **old stack**, `_attic/docs/` only |
| `logreg_C0.1`, `logreg_C10`, `logreg_scaled_C0.1`, `logreg_pca32`, `logreg_pca64`, `logreg_wfwhiten_C10` | named in old docs, no figure traceable to a file | | | |
| `mlp_256_64`, `mlp_256_wd`, `mlp_256_unscaled` | **never reported anywhere** | | | |

Six heads have numbers only from the old stack, which is measured below to be
6–7.5 points pessimistic. Three have never been reported at all despite sitting
in `ZOO`. Both facts are listed rather than papered over: a table of 21 heads
where 9 rows are unverifiable is the honest state of this comparison.

### The library stack is worth 7.5 points

Identical code, identical data, identical seeds, 25 px/field, 10 seeds. Only
the installed versions differ:

| head | old stack | pinned stack | Δ |
|---|---:|---:|---:|
| `logreg` / field | 54.15 ±0.92 | 54.57 ±0.90 | +0.4 |
| `logreg` / pixel | 61.68 ±1.84 | 65.45 ±1.73 | +3.8 |
| `logreg_scaled` | 69.18 ±3.57 | 76.69 ±1.34 | **+7.5** |
| `logreg_scaled_C10` | 71.82 ±3.60 | 77.94 ±1.44 | +6.1 |

Old = numpy 1.26.4 / scikit-learn 1.5.2 / torch 2.5.1
(`outputs/probe25_10seed_oldimg.json`). Pinned = the versions in
`requirements.txt` (`outputs/probe25_10seed.json`).

Attribution was checked, not assumed: the CV inputs were hashed in both stacks
— field order, `y`, `groups`, `pix_rows` — and come out identical
(`3d91f3ead3c01d97`, `f3a3836da76ffaa2`, `fae5c9ca17e78001`,
`227033c20f838d11`), 67 clusters and 99,000 pixels both. The only thing that
differs is what `StratifiedGroupKFold` returns. At 1.5.2, seed 0 put barley in
three of five test folds — `[1, 0, 3, 0, 2]` over six fields — with fold sizes
28 to 53 and one fold holding no fallow at all. At 1.9.1 the same call gives
`[1, 1, 2, 1, 1]` and sizes 39 to 41. Both effects follow: the sd was inflated
because the result depended on where barley landed, and the level was depressed
because folds holding most of the barley starve the others' training sets.

What was *not* verified: that this is an upstream bug fix. The splitter's
behaviour was measured; the changelog was not read. Every figure marked "old
stack" above should be assumed low by several points, not corrected by this
table.

### Things more pixels, more capacity and a better metric do not buy

- **Pixels.** 25 px/field scores 76.69 ±1.34, 500 px/field 76.27 ±1.32 — the
  500-px side *lower*, by under half a sigma. `F(k) = 74.39 − 16.97/√k`
  plateaus near k = 100; both runs are past it. The census at ~7,500 px/field
  predicted 74.2 against 73.6, which is why its single-run 77.4 is not treated
  as an improvement.
- **Capacity.** The linear head beats `mlp_256` by 6 points at 1/65 the
  parameters, and both tree heads land below `knn15`. Old stack, so the margin
  is understated, not overstated.
- **The metric.** Whitening by within-field covariance — suppressing directions
  along which one polygon's pixels disagree, where the crop is constant by
  construction — costs 0.7, inside noise. `lda_shrinkage`, the closed form of
  the same Fisher ratio a supervised contrastive loss descends toward, costs
  **6.0 at sd 0.64**, about four sigma. Since LDA upper-bounds any *linear*
  contrastive projection, a linear SupCon stage is not worth building. The
  mechanism shows in barley: its recall halves, 2 of 6 to 1 of 6, because LDA
  spends one of three available directions separating classes by variance and
  barley does not separate from wheat that way — centroid cosine 0.985.

### Label-permutation control

Crop labels are shuffled among fields *within* a zone (north 124 fields, south
74) and the whole pipeline is refit unchanged. This answers a different question
from any head comparison: a leak anywhere in the shared code path — a test
field's label reaching a training fold, a scaler fitted over all rows, an
aggregation that peeks — would lift every number together and stay invisible in
any head-to-head. The within-zone shuffle is the conservative choice: it keeps
whatever a classifier could earn from geography and removes only the crop
identity of the individual field.

`logreg_scaled_C10`, 500 px/field, 10 draws, each with a fresh shuffle and its
own fold split. Written down in the code **before** the run: a field's label is
now independent of its pixels, so the best available strategy is the majority
class, and the permuted score should land at the always-wheat baseline of 22.4.

```
draw   0  1  2  3  4  5  6  7  8  9
      32 22 23 22 26 29 21 27 29 21      permuted macro-F1

permuted   25.3 +-3.8   (min 21.0, max 32.1)
baseline   22.4         (always answer "wheat")
real       77.2
```

**Passed.** The real score is 51.9 points above the permuted mean and 45.1
above the *highest* of ten draws, so it falls outside the null distribution
entirely — with ten draws that is p <= 1/11 ~ 0.09, and a 45-point margin is
not a borderline case. The pipeline earns nothing without a real label, which
is the only thing this test was built to establish.

Read the maximum, not the mean. A leak would show up as occasional high draws —
whichever shuffle happened to line up with whatever the leak exposes — and
averaging would hide exactly that. The highest draw is 32.1, which is 9.7 above
the majority baseline and 45 below the real score.

The permuted scores sitting a little *above* the always-wheat baseline is
expected, not suspicious: with four imbalanced classes, predictions uncorrelated
with the truth still earn the rare classes a nonzero F1 by luck, and macro-F1
averages that in. 21-32 is the plausible null band here; 22.4 is its floor, not
its centre.

One honest note about the automated verdict in the code. Its threshold is
`permuted mean <= baseline + 2 sd`, which on this data is 22.4 + 7.6 = 30.0
against a mean of 25.3 — it passes, but it would have printed FAIL had the
draws clustered tightly near 30, for the reason in the paragraph above rather
than for any leak. The threshold was written before the run and deliberately
left alone afterwards; the distribution and the gap are what the test actually
rests on.

Produced by `outputs/perm500_10draw.{json,log}`:

```bash
HEAD_JOBS=2 ./run.sh python experiments/kazakhstan/final_metrics.py \
    --input data/prepared/kz2025_pixels500.h5 --seeds 1 --skip-binary \
    --heads logreg_scaled_C10 --permute 10 \
    --out outputs/perm500_10draw.json
```

An internal check that the shuffler does what it claims: it moves 30–35 % of
labels per draw, against `1 − Σp² = 32.6 %` predicted from the class
proportions — most fields are wheat and most wheat stays wheat.

### Open, and known to be open

- **Barley carries a quarter of the metric on six fields.** At the best head its
  precision is 100 % and recall 33 % — 2 of 6, with all four misses going to
  wheat. Macro-F1 over the other three classes is 88.0 against 78.5 with barley
  included. Both numbers should be reported, and six fields do not support a
  class.
- **`boot_ci` resamples fields, not clusters.** Every confidence interval in
  this file and in `_attic/docs/` is therefore too narrow, by roughly 1.5–1.7×.
- **Nested head selection has not been run on these heads.** `logreg_scaled_C10`
  was chosen by looking at the same out-of-fold folds its figure is reported on.
  The only nested run on record is the September zero-shot north/south split
  (51.8 / 56.0), which does not apply. The selection bias is unquantified.
- **`C=10` tops the CV table and is withdrawn anyway**, because across the 61 km
  north–south gap it is the worst of the scaled heads and barley recall goes to
  0 of 6. The gap figures are old-stack and have not been re-measured.
- **Only marginal means and sds were saved until 2026-12-28.** Heads share folds
  and seeds, so comparisons are paired and a paired test is sharper, but the
  draws were thrown away. `run_cv` now records `field_mean_per_seed`; figures
  above predate that, so "whitening changes nothing" rests on a marginal
  comparison and is the weaker of the two claims here.
