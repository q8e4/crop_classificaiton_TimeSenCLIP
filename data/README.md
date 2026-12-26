# data/

Everything here is gitignored. The field boundaries and the crop survey are
real data from working farms in Akmola, so they are not published; the code
runs on your own data instead.

## What the scripts expect

```
data/
  raw/                        raw Sen4Map country files, as downloaded
    Malta.h5                    354 MB
    Luxembourg.h5               1.2 GB
  prepared/                   compact 1x1 HDF5, what the model reads
    mt_lu_1x1.h5                365 KB  <- every Europe number comes from this
    kz2025_pixels.h5            1.8 MB  215 fields x 25 px
    kz2025_pixels500.h5         35 MB   215 fields x 500 px
  kz_fields.geojson           field polygons, WGS84
  kz_fields.csv               field_id, lon, lat, area_ha
  kz_fields.zip               the shapefile, for upload to Earth Engine
  kz_labels.csv               field_id, crop_en, n_labels, area_ha
  kz_labels_raw.csv           parsed survey points before the spatial join
  timesenclip_kz_*.csv        Earth Engine exports, one row per pixel-month
```

## How to produce them

Sen4Map (Europe) is a public download:

```bash
# https://datapub.fz-juelich.de/sen4map/
python experiments/europe/prepare_sen4map.py \
    --input data/raw/Malta.h5 data/raw/Luxembourg.h5 \
    --output data/prepared/mt_lu_1x1.h5
```

For your own fields, the chain is in the root README: shapefiles ->
`inference/prepare/shapefiles_to_points.py` -> Earth Engine
(`inference/prepare/gee_export_timeseries.js`) ->
`inference/prepare/make_pixel_dataset.py`.

If your points are not polygons at all, `inference/prepare/make_dataset_from_csv.py`
takes any table of `(point, month, 10 bands)`.
