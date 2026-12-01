#!/usr/bin/env python
"""Merge a folder of field shapefiles into one WGS84 layer for Earth Engine.

Reads every .shp in a directory, reprojects to EPSG:4326, and writes:
  * <out>.geojson  - the field polygons, to upload to GEE as an asset
  * <out>.csv      - one row per field: field_id, lon, lat, area_ha

Also sanity-checks that the result lands where you expect, because a wrong or
mislabelled .prj is the most common way this silently goes wrong.

    python inference/prepare/shapefiles_to_points.py \
        --input-dir ../crop_classification/pole_Id_0_218 \
        --out data/kz_fields \
        --expect-bbox 46 40 88 56          # Kazakhstan: W S E N
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True, help="Folder containing .shp files.")
    ap.add_argument("--out", required=True, help="Output path prefix (no extension).")
    ap.add_argument("--id-field", default=None,
                    help="Attribute holding the field id. Default: the filename stem.")
    ap.add_argument("--src-crs", default=None,
                    help="Override the .prj, e.g. 'EPSG:32641'. Use when the .prj "
                         "is wrong or missing.")
    ap.add_argument("--expect-bbox", nargs=4, type=float, default=None,
                    metavar=("W", "S", "E", "N"),
                    help="Warn loudly if reprojected centroids fall outside this "
                         "lon/lat box.")
    args = ap.parse_args()

    import geopandas as gpd
    import pandas as pd

    paths = sorted(glob.glob(os.path.join(args.input_dir, "*.shp")))
    if not paths:
        sys.exit(f"No .shp files in {args.input_dir}")
    print(f"Found {len(paths)} shapefiles")

    frames = []
    for p in paths:
        g = gpd.read_file(p)
        if args.src_crs:
            g = g.set_crs(args.src_crs, allow_override=True)
        elif g.crs is None:
            sys.exit(f"{p} has no CRS and --src-crs was not given.")
        stem = os.path.splitext(os.path.basename(p))[0]
        g["field_id"] = (g[args.id_field].astype(str) if args.id_field
                         and args.id_field in g.columns else stem)
        frames.append(g.to_crs("EPSG:4326"))

    fields = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")

    # Area needs a metric CRS; use the appropriate UTM zone for the data.
    utm = fields.estimate_utm_crs()
    fields["area_ha"] = fields.to_crs(utm).geometry.area / 10_000.0

    # representative_point() is guaranteed inside the polygon; centroid is not.
    pts = fields.geometry.representative_point()
    fields["lon"] = pts.x
    fields["lat"] = pts.y

    w, s, e, n = fields.total_bounds
    print(f"\nReprojected extent (EPSG:4326):")
    print(f"  lon {w:.4f} .. {e:.4f}")
    print(f"  lat {s:.4f} .. {n:.4f}")
    print(f"  UTM zone inferred from data: {utm}")
    print(f"  field area: min {fields['area_ha'].min():.1f} ha, "
          f"median {fields['area_ha'].median():.1f} ha, "
          f"max {fields['area_ha'].max():.1f} ha")

    if args.expect_bbox:
        ew, es, ee_, en = args.expect_bbox
        inside = ((fields["lon"].between(ew, ee_)) & (fields["lat"].between(es, en)))
        if not inside.all():
            print(f"\n  !! {(~inside).sum()}/{len(fields)} fields fall OUTSIDE the "
                  f"expected box {args.expect_bbox}.")
            print("     The .prj is probably wrong. Re-run with --src-crs set to the "
                  "true projection before going any further.")
        else:
            print(f"\n  OK: all {len(fields)} fields inside the expected box.")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    keep = ["field_id", "lon", "lat", "area_ha", "geometry"]
    fields[keep].to_file(f"{args.out}.geojson", driver="GeoJSON")
    fields[["field_id", "lon", "lat", "area_ha"]].to_csv(f"{args.out}.csv", index=False)

    print(f"\nWrote {args.out}.geojson  ({len(fields)} polygons) -> upload to GEE")
    print(f"Wrote {args.out}.csv")


if __name__ == "__main__":
    main()
