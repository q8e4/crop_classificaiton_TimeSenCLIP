# data/

Everything here is gitignored. The field boundaries and the crop survey are
real data from working farms in Akmola, so they are not published; the code
runs on your own data instead.

## What the scripts expect

```
data/
  prepared/                   compact 1x1 HDF5, what the model reads
    kz2025_pixels.h5            1.8 MB  215 fields x 25 px
    kz2025_pixels500.h5         35 MB   215 fields x 500 px   <- the reference run
    kz2025_allpx_s3.h5         492 MB   1,615,363 px, the full census
  kz_fields.geojson           field polygons, WGS84
  kz_fields.csv               field_id, lon, lat, area_ha
  kz_fields.zip               the shapefile, for upload to Earth Engine
  kz_labels.csv               field_id, crop_en, n_labels, area_ha
  kz_labels_raw.csv           parsed survey points before the spatial join
  timesenclip_kz_*.csv        Earth Engine exports, one row per pixel-month
```

## How to produce them

Two chains, both starting from field polygons.

**500 pixels per field** — the reference run:

```
shapefiles
  -> inference/prepare/shapefiles_to_points.py     WGS84 GeoJSON + CSV
  -> Earth Engine: inference/prepare/gee_export_timeseries.js
  -> inference/prepare/make_pixel_dataset.py       -> kz2025_pixels500.h5
```

**Every interior pixel** — the census:

```
the same GeoJSON
  -> Earth Engine: _attic/inference/prepare/gee_export_allpixels.js  (N_BATCHES tasks)
     queued and polled by _attic/inference/prepare/gee_export_allpixels.py
  -> _attic/inference/prepare/make_pixel_dataset_wide.py  -> kz2025_allpx_s3.h5

(The census is finished and its products are on disk, so these three scripts
were demoted to _attic/ rather than kept in the tracked tree. They still work
from there; `git checkout pre-cleanup-2 -- <path>` puts any of them back.)
```

Labels for either come from `inference/prepare/parse_field_labels.py`, which
reads the survey `.docx` and joins to polygons **spatially**, not by row order.

### If you are short of disk

`kz2025_allpx_s3.h5` is the expensive one: the source CSVs for it were
14.5 million rows across eight Drive exports, and they have already been
deleted. Regenerating it means re-running the Earth Engine export. Everything
else here is cheap by comparison.
