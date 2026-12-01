# experiments/

Grouped by what they are for. **Run everything from the repository root** — the
scripts resolve the package relative to their own location, but data paths are
relative to the working directory:

```bash
python experiments/setup/smoke_test.py          # right
cd experiments/setup && python smoke_test.py   # wrong: data/ is then unreachable
```

In Docker the root is the mount point:

```bash
docker run --rm -v "$PWD:/work" -w /work tsclip-cpu python experiments/setup/smoke_test.py
```

---

## setup/ — once per machine

| script | what |
|---|---|
| `download_weights.py` | fetch the 32 MB checkpoint. `--with-clip` adds the 354 MB CLIP backbone, needed only to build text classifiers |
| `smoke_test.py` | verify the install, the checkpoint and the whole inference path. Synthesises its own data, so no dataset required. **Run this first on a new machine** |
| `build_text_classifier.py` | precompute CLIP text embeddings into `artifacts/text_classifiers.pt`. Run once anywhere CLIP is installed; afterwards inference needs no CLIP at all |

## data/ — getting pixels into HDF5

| script | what |
|---|---|
| `prepare_sen4map.py` | raw Sen4Map country file → compact 1×1 HDF5. 174 GB of official test split becomes ~50 MB, because the model only ever reads the centre pixel of 12 monthly composites |
| `shapefiles_to_points.py` | a folder of field shapefiles → one WGS84 GeoJSON + CSV, ready to upload to Earth Engine |
| `parse_field_labels.py` | the survey `.docx` → labels, joined to polygons **spatially** rather than by row order |
| `gee_export_timeseries.js` | **runs in the Earth Engine code editor, not here.** Samples individual interior pixels per field, 30 m inside the boundary, and reuses the same pixels across all 12 months |
| `make_pixel_dataset.py` | the Earth Engine CSV → HDF5, one sample per pixel |
| `make_dataset_from_csv.py` | any table of `(point, month, 10 bands)` → HDF5, for points that are not polygons |
| `qc_timeseries.py` | check a time series **before** inference: missing months, snow, out-of-range values, a growing season that does not look like one |

## zeroshot/ — the published method, on any dataset

| script | what |
|---|---|
| `infer.py` | main entry point. Reads the compact HDF5 or a raw Sen4Map file directly; writes per-point predictions and optionally the 512-d embeddings |
| `sweep.py` | prompt bank × clamp × temporal mode for one taxonomy. Encodes each distinct input configuration once and reuses the embeddings, so the whole grid is nearly free |

## kazakhstan/ — the crop-classification study

Run in this order. The four heads scripts share `train_heads.py` as a module,
which is why they sit in one directory.

| script | what |
|---|---|
| `zeroshot_kz.py` | the complete zero-shot method, written to be read: four steps, tensor shape printed at each |
| `evaluate_kz.py` | field-level zero-shot across wordings × prompt banks, plus a probe with north/south spatial CV |
| `evaluate_kz_pixels.py` | the same at pixel level with every audit fix applied: nested prompt selection, mean-centred results reported alongside raw |
| `train_heads.py` | the head comparison — leakage ablation, model zoo, aggregation, input variants, binary. **Imported as a module by the three below** |
| `final_metrics.py` | macro-F1, accuracy, per-class P/R/F1, confusion and bootstrap CIs for the candidate heads |
| `robustness.py` | what no error bar covered: the pixel draw, the 2 km grouping threshold, and the 61 km north↔south holdout |
| `export_viz.py` | runs the honest protocol once and writes the data behind `viz/` |
| `crop_predictor.py` | **the deliverable.** `fit` / `predict`, no CLIP, no prompts, no network |

## internal/

| script | what |
|---|---|
| `_gen_taxonomy.py` | regenerate `timesenclip/taxonomy.py` from the upstream clone. Needs `repo/` present and must be run from the root. Run once; rerun only if upstream changes |

---

## Why the heads scripts import each other

`final_metrics.py`, `robustness.py` and `export_viz.py` all do
`import train_heads` to reuse its protocol — `run_cv`, `spatial_groups`,
`build`, `aggregate`, `macro_f1`, `boot_ci`. They add their own directory to
`sys.path`, so all four must stay in the same folder. Moving one out breaks the
other three.

## Verification lives elsewhere

`experiments/verify/` holds the proofs that the reimplementation matches upstream: bit-exact
preprocessing, a bit-identical encoder, a 37-check pipeline audit, and the CLIP
text geometry that explains the zero-shot failure. See `verify/README.md`.
