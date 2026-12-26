# experiments/

**Run everything from the repository root** — the scripts resolve the package
relative to their own location, but data paths are relative to the working
directory:

```bash
python experiments/kazakhstan/final_metrics.py          # right
cd experiments/kazakhstan && python final_metrics.py    # wrong: data/ is then unreachable
```

In Docker the root is the mount point:

```bash
docker run --rm -v "$PWD:/work" -w /work timesenclip \
    python experiments/kazakhstan/final_metrics.py
```

---

## kazakhstan/ — the crop-classification study

This is the whole of it. Run in this order; the three scripts below
`train_heads.py` import it as a module, which is why they sit in one directory.

| script | what |
|---|---|
| `train_heads.py` | the head comparison — leakage ablation, model zoo, aggregation, input variants, binary. Also holds the protocol everything else reuses: `run_cv`, `spatial_groups`, `build`, `aggregate`, `macro_f1`, `boot_ci`. **Imported as a module by the three below** |
| `final_metrics.py` | macro-F1, accuracy, per-class P/R/F1, confusion and bootstrap CIs for the candidate heads |
| `robustness.py` | what no error bar covered: the pixel draw, the 2 km grouping threshold, and the 61 km north↔south holdout. This is where the seed-to-seed sd of 3.6 points comes from, and nothing in the metrics means anything without it |
| `export_viz.py` | runs the honest protocol once and writes the data behind `viz/` |

### Why they import each other

`final_metrics.py`, `robustness.py` and `export_viz.py` all do
`import train_heads` to reuse the protocol. They add their own directory to
`sys.path`, so all four must stay in the same folder. Moving one out breaks the
other three.

### The protocol, in one paragraph

Fields are grouped into 2 km single-linkage haversine clusters, split with
`StratifiedGroupKFold(5)`, and every pixel of a field is scored by the one fold
that did **not** train on it. The per-field prediction is the argmax of the mean
of the per-pixel probability vectors — `mean(model(x))`, not `model(mean(x))`;
averaging before the encoder instead of after costs about 7 points. The reported
figure is **pooled**, not an average of per-fold scores: all 198 predictions go
into one vector and are scored once. That matters because barley has 6 fields
across 5 folds, so a per-fold macro-F1 for barley is either 0 or 100.

---

## What used to be here

Zero-shot (`zeroshot_kz.py`, `evaluate_kz.py`, `evaluate_kz_pixels.py`,
`setup/build_text_classifier.py`), the Sen4Map / Europe work (`europe/`), the
upstream bit-exactness proofs (`verify/`) and `internal/_gen_taxonomy.py` were
removed when the repository was cut down to the pixel pipeline. They are in git
history on the `census-pipeline` branch.

Zero-shot is not a loss: all four crop text anchors sit above cosine 0.76 of
each other, and the method scored at or below the majority baseline.
