# Bugs in the published TimeSenCLIP repository

**Nine defects (#1–#8 and #10), plus one reimplementation trap (#9).**
`experiments/verify/upstream_bugs.py` reproduces #1–#7; #8 is shown by `experiments/europe/sweep.py`
`--normalize-logits`; the clamp (#6) by `experiments/verify/preprocessing_bit_exact.py`; and
#10 — found 2026-11-04 — by `experiments/verify/pipeline_equivalence.py`.

Every item was reproduced against commit-time `main` of
<https://github.com/pallavijain-pj/TimeSenCLIP>.
This is not a criticism of the research — the model and checkpoint are fine —
but you cannot run `zeroshot.py` as shipped, and two of the five evaluation
modes silently score the wrong labels.

Reproduce with:

```bash
docker run --rm -v "$PWD:/work" -w /work timesenclip python experiments/verify/upstream_bugs.py
```

---

## 1. `zeroshot.py` is not valid Python  — blocks everything

```
SyntaxError line 29: unterminated string literal
offending line:  "    )'"
```

`repo/zeroshot.py:29` ends the `--checkpoint` argparse call with a stray
apostrophe. The file cannot be imported or run at all, so `test.sh` fails
immediately.

**Fix:** delete the `'` on line 29.

---

## 2. `--label_type crop` and `--label_type bioregion` score against land-cover labels

`src/Evaluation/zeroshot_train_eval.py::test_zeroshot` routes labels with
substring tests that do not match the CLI's own `choices`:

| `--label_type` (from `zeroshot.py` `choices`) | branch tested | reads | should read |
|---|---|---|---|
| `lc` | *(else)* | `lc_label` | `lc_label` ✅ |
| `lu` | `'lu' in ...` | `lu_label` | `lu_label` ✅ |
| `eunis` | `'eunis' in ...` | `eunis_label` | `eunis_label` ✅ |
| **`crop`** | `'crops' in 'crop'` → **False** | **`lc_label`** | `crop_label` ❌ |
| **`bioregion`** | `'bio_region' in 'bioregion'` → **False** | **`lc_label`** | `bioregion_label` ❌ |

So crop-type and bioregion runs build prompts from the crop/bioregion class
names but compare the argmax against 8 land-cover indices. The resulting
number is meaningless.

**Fix:** match on equality, not substring. This package uses an explicit
`CSV_COLUMN` dict (`timesenclip/taxonomy.py`) instead.

---

## 3. `NameError: nuts_labels` on `--label_type nuts`

`test_zeroshot` calls `nuts_labels[...]` in two places, but the name is never
imported into `src/Evaluation/zeroshot_train_eval.py` (it lives in
`src/Data/lucas_class_mapping.py`). `nuts` is also missing from `zeroshot.py`'s
`choices`, so the path is unreachable from the CLI — but `val_run_tsms` hits it.

---

## 4. Crop-type evaluation must use `filtered_test_label.csv`

`Sen4Map_Test_all_labels.csv` has 50,205 rows; only **10,617** carry a crop
label. The remaining **39,588** are written as `NA`, which
`Sen4MapDataset_wImages_alllabels` maps to `-1`.

`metrics.accuracy()` compares against `-1` directly, so every non-crop point is
counted as a wrong prediction. **The top-1 accuracy of a perfect crop classifier
would be capped at 21.15 %.** The repo ships `filtered_test_label.csv`
(exactly 10,617 rows) for this, but `dataloader.py` hard-codes the unfiltered
CSV and never uses it.

This package treats label `-1` as *ignore* in every metric, so both CSVs give
the same (correct) answer.

---

## 5. Two incompatible accuracy conventions

`src/Evaluation/metrics.py::accuracy` returns a **count** of correct
predictions. `zeroshot.py` correctly divides by `logits.size(0)`, but
`zeroshot_train_eval.py::val_run_tsms` divides by `total_samples` *and* prints
the result as if it were already a fraction. Numbers from the two paths are not
comparable.

Also, `topk=(1, 5)` is unguarded: it would raise on a taxonomy with fewer than
5 classes. All shipped taxonomies have ≥ 8, so this never fires in practice, but
it will if you add a binary task. This package clips `k` to the class count.

---

## 6. Train/eval normalisation mismatch — the clamp is dropped

| code path | normalise | clamp to [0, 1] |
|---|---|---|
| `lucas_sen_data.py::CrossViewDataset` (**training**) | ✅ | ✅ |
| `utils/image_preprocessor.py::TimeSenCLIPPreprocessor` | ✅ | ✅ |
| `sen4map_data.py::Sen4MapDataset_*` (**evaluation**) | ✅ | ❌ |

The Sen4Map statistics are unusual — mean ≈ 67–174 against std ≈ 2089–5141 — so
`(x − mean) / std` maps a plausible reflectance range of ~[67, 2156] onto
[0, 1]. The model was trained only ever seeing values in [0, 1]; the evaluation
dataset feeds it values outside that range.

Measured on real data: **8.06 %** of values fall outside [0, 1], but only just
(observed range [−0.047, 1.019]), and accuracy moves by **≤ 1.5 pp** in either
direction. So this is a real train/eval inconsistency worth fixing, not a large
accuracy leak — on data with snow, bright rock or unmasked cloud it would matter
more. This package clamps by default; `--no-clamp` reproduces upstream.
See `docs/RESULTS.md` §5.

---

## 7. Files referenced in the docs that do not exist

| referenced by | missing file |
|---|---|
| `train.sh` header | `scripts/precompute_embeddings.py` |
| `test.sh` header | `push_to_hub.py` |
| — | `requirements.txt` |

`test.sh` also points `--checkpoint` at `TimeSenCLIP_TSMixAug_encoder.pt`, but
the HuggingFace repo publishes a single file named `TimeSenCLIP_1x1.ckpt`.
They are the same model: the checkpoint's internal zip prefix is
`TimeSenCLIP_TSMixAug_new` and its top-level `model_type` is `TimeSenCLIP`.

`src/Data/`, `src/models/`, `src/Evaluation/` and `src/utils/` have no
`__init__.py`. Python 3 namespace packages make the imports work anyway, so this
is cosmetic.

---

## 8. Transductive logit normalisation is reported as a headline number

`zeroshot.py` prints, as its first result:

```python
logits_norm = logits / (logits.mean(0, keepdim=True) + 1e-6)
```

Dividing each class column by its mean **over the whole evaluation set** is a
per-class prior correction that uses the test set as a batch. It reliably beats
the raw number, but it is transductive: you cannot compute it for a single
incoming sample, and it partly encodes the test-set class balance.

This package reports raw and normalised side by side, and `--normalize-logits`
is opt-in. Compare like with like when quoting against the paper.

---

## 9. Not a bug, but the trap that will bite any reimplementation

Upstream composites monthly medians with `torch.median`, which for an
even-length axis returns the **lower** of the two middle values. `np.median`
averages them. Reimplementing the pipeline with numpy silently shifts every
month that has an even number of acquisitions — which is most of them.

```
np.median([1,2,3,4])    = 2.5
torch.median([1,2,3,4]) = 2.0
```

Measured: using `np.median` moved normalised inputs by up to **0.55**. See
`docs/RESULTS.md` §2.

---

## 10. At `T = 1`, training and inference use different positional encodings

Found 2026-11-04 by `experiments/verify/pipeline_equivalence.py`. In
`src/models/encoder.py`, the single-timestep case is handled **two different
ways**:

```python
# forward()  -- training
if self.training:
    if x.size(1) > 1:
        time_pos = time_pos[:, mask]
    else:
        time_pos = time_pos.mean(dim=1, keepdim=True)     # MEAN of 12

# inference()
if n == 1:
    # time_pos = time_pos.mean(dim=1, keepdim=True)       # <- commented out
    time_pos = F.interpolate(
            time_pos.permute(0, 2, 1).unsqueeze(-1),
            size=(1, 1),
            mode='nearest'
        ).squeeze(-1).permute(0, 2, 1)                     # NEAREST of 12
```

`mode='nearest'` downsampling 12 → 1 selects **input index 0** — the January
position — and discards the other eleven. Training averaged all twelve.
Measured with positions labelled 0…11:

```
inference() nearest -> 0.0      (= January)
forward()   mean    -> 5.5      (= mean of 0..11)
IDENTICAL? False
```

The commented-out `mean` line directly above shows the author switched from
mean to nearest at some point and did not change training to match. So a model
trained with the averaged encoding is evaluated with January's, at `T = 1`
only. `T = 12` is unaffected, and `T = 4` uses `median(dim=2)` in both paths.

**Consequence for this repo:** any `T = 1` number is evaluating a configuration
the encoder was never trained for. Combined with the separate input-side
deviation documented in `RESULTS.md` §2c, `T = 1` results should be treated as
indicative only.

---

## Things that are *not* bugs

- `test_zeroshot` calls `ts_model(images)` (i.e. `forward`) rather than
  `inference`. With `dropout_type="None"` and `model.eval()` these are
  numerically identical at `T = 12` — verified by
  `experiments/setup/smoke_test.py`. They diverge only for `--time_frames 1` or `4`,
  where `forward` asserts and `inference` handles the reshape.
- The `+1` in `calculate_annual_composite` is deliberate, and
  `logits = cos / 2 + 1` is a monotone map that leaves the argmax unchanged.
