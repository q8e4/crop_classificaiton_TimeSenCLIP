# viz/

`akmola.html` is the classification viewer: the out-of-fold prediction for every
field, every sampled pixel in true colour by month, and the predicted class mask
beside the surveyed one.

## Running it

**Do not open the file directly.** The page loads its data with `fetch()`, which
browsers refuse over `file://`, so a double-click shows an empty page whatever
data is present. One command does everything:

```bash
python viz/serve.py          # -> http://localhost:8000/akmola.html
```

That writes the two files the page wants next to it, then serves the folder:

| the page fetches | built from |
|---|---|
| `fields.json` | `outputs/viz_data.json` — geometry, predictions, per-pixel class, median colour |
| `monthly.txt` | `outputs/viz_monthly.bin`, base64 — 12 months × 107,500 px × 3 bytes |

Both are gitignored: ~7.6 MB together, and derived from field data that is not
published. `--port 8080` moves the port; `--no-serve` only writes the files.

If `outputs/` is empty, produce the export first:

```bash
python experiments/kazakhstan/export_viz.py \
    --pixels data/prepared/kz2025_pixels500.h5 \
    --cache outputs/emb500.npy
```

That runs the honest protocol once — 2 km grouped `StratifiedGroupKFold(5)`,
pixel-trained, pooled out-of-fold — and prints the metrics it wrote. The page
reads those numbers out of `fields.json`, so a rerun needs no hand-editing.

Without `monthly.txt` the page still works: the median and both masks render,
and only the month chips retire.

## Reading it honestly

The surveyed mask is **uniform by construction** — the survey gives one label per
field, never per pixel. So it is the target, and the scatter in the predicted
mask is exactly what averaging 500 probability vectors removes.

Everything shown is within-block: each field is predicted by a model that saw
neither it nor any field within 2 km. Across the 61 km north–south gap the same
models fall to about 58 macro-F1 and barley recall goes to 0 of 6
(`_attic/docs/HONEST_ASSESSMENT.md` §4.2b).

There is no raster anywhere. The encoder reads one pixel, so Earth Engine only
ever returned reflectance at sampled points — every dot is a real 10 m pixel at
its real coordinates, and each field is drawn to its own scale.

The dashed month chips (Jan–Mar, Nov–Dec) clip to white because they are snow:
66–80 % of values in those months sit at the clamp, and February's spread across
all 107,500 pixels is 0.013, which is no per-field information at all.

## Note on the file

`akmola.html` is the page as published, so it carries the small HTML skeleton the
artifact platform wraps around it. It is standalone otherwise: no build step, no
dependencies, no external requests.
