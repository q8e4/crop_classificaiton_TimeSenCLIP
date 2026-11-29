# viz/

`akmola.html` is the source of the classification viewer: the out-of-fold
prediction for every field, every sampled pixel in true colour by month, and
the predicted class mask beside the surveyed one.

It is a standalone page with no build step. It reads two files that
`scripts/kazakhstan/export_viz.py` writes into `outputs/`:

| the page fetches | produced as |
|---|---|
| `fields.json` | `outputs/viz_fields.json` — geometry, predictions, per-pixel class, median colour |
| `monthly.txt` | `outputs/viz_monthly.bin`, base64-encoded — 12 months x 107,500 px x 3 bytes |

## Regenerating

```bash
# writes outputs/viz_data.json and outputs/viz_monthly.bin
python scripts/kazakhstan/export_viz.py \
    --pixels data/prepared/kz2025_pixels500.h5 \
    --cache outputs/emb500.npy

# split the summary out of the field array, and base64 the binary
python - <<'PY'
import base64, json
d = json.load(open("outputs/viz_data.json"))
fields = d.pop("fields")
json.dump({"fields": fields}, open("outputs/viz_fields.json", "w"),
          separators=(",", ":"))
json.dump(d, open("outputs/viz_summary.json", "w"), indent=1)
open("outputs/viz_monthly.b64.txt", "w").write(
    base64.b64encode(open("outputs/viz_monthly.bin", "rb").read()).decode())
PY
```

The small summary block (classes, protocol, metrics) is inlined at the top of
the page's `<script>` so the first frame is complete before the data arrives;
`outputs/viz_summary.json` is what to paste there after a rerun.

## Reading it honestly

The surveyed mask is **uniform by construction** — the survey gives one label
per field, never per pixel. So it is the target, and the scatter in the
predicted mask is exactly what averaging 500 probability vectors removes.

Everything on the page is within-block: each field predicted by a model that
saw neither it nor any field within 2 km. Across the 61 km north-south gap the
same models fall to about 58 macro-F1 and barley recall goes to 0 of 6. There is
no raster anywhere — the encoder reads one pixel, so Earth Engine only ever
returned values at sampled points.
