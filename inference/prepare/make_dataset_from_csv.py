#!/usr/bin/env python
"""Build a TimeSenCLIP-ready HDF5 from your own Sentinel-2 reflectance table.

Use this when your points are NOT in Sen4Map -- your own field sites, a regular
grid, anything with coordinates.  You supply one row per (point, month) with the
ten band values; this writes the compact layout `experiments/europe/infer.py` reads.

Expected long-format CSV (column names are configurable):

    im_id,month,B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12
    site_001,1,412,655,540,912,1877,2260,2410,2555,1980,1180
    site_001,2,430,670,559,940,1901,2301,2455,2600,2010,1205
    ...                                    <- 12 rows per point, months 1..12
    site_002,1,...

Values must be Sentinel-2 **L2A surface reflectance digital numbers**, i.e.
reflectance x 10000 in roughly [0, 10000] -- exactly what Google Earth Engine's
COPERNICUS/S2_SR_HARMONIZED returns.  Do NOT divide by 10000: the normalisation
constants this model was trained with expect the DN scale.

Months with no row are filled with the median of that point's observed months
(matching how the reference pipeline handles gaps).

    python inference/prepare/make_dataset_from_csv.py \
        --input my_points.csv --output data/prepared/my_points.h5
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd

from timesenclip.preprocess import BAND_NAMES


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Long-format CSV.")
    ap.add_argument("--output", required=True, help="Compact .h5 to write.")
    ap.add_argument("--id-col", default="im_id")
    ap.add_argument("--month-col", default="month",
                    help="Integer 1-12, or a date-like column (parsed to month).")
    ap.add_argument("--bands", nargs="+", default=BAND_NAMES,
                    help="Column names for the ten bands, in model order.")
    ap.add_argument("--lon-col", default="lon")
    ap.add_argument("--lat-col", default="lat")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="Multiply band values by this first "
                         "(use 10000 if yours are 0-1 reflectance).")
    ap.add_argument("--missing", choices=["masked", "median"], default="masked",
                    help="How to fill a month with no usable observation. "
                         "'masked' writes 1.0, which is exactly what the training "
                         "pipeline produced for a fully cloud/snow-masked month "
                         "(pixels zeroed, then +1) -- in-distribution for the model. "
                         "'median' substitutes the point's own annual median, which "
                         "looks like a real observation the model never saw. Use "
                         "'masked' unless you have a reason not to.")
    ap.add_argument("--drop-snow", action="store_true",
                    help="Treat snow-covered months as unobserved. Sentinel-2's "
                         "SCL routinely fails to flag snow over farmland, so those "
                         "months arrive as bright 'valid' observations that "
                         "saturate to 1.0 after normalisation. Detected per "
                         "(field, month) with NDSI=(B3-B11)/(B3+B11) > "
                         "--snow-ndsi and B3 > --snow-b3.")
    ap.add_argument("--snow-ndsi", type=float, default=0.4)
    ap.add_argument("--snow-b3", type=float, default=3000.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if os.path.exists(args.output) and not args.overwrite:
        sys.exit(f"{args.output} exists; pass --overwrite to replace it.")

    df = pd.read_csv(args.input)
    missing = [c for c in [args.id_col, args.month_col, *args.bands]
               if c not in df.columns]
    if missing:
        sys.exit(f"CSV is missing columns: {missing}\nHas: {list(df.columns)}")

    months = pd.to_numeric(df[args.month_col], errors="coerce")
    if months.isna().any():
        months = pd.to_datetime(df[args.month_col], errors="coerce").dt.month
    if months.isna().any():
        sys.exit(f"Could not read {args.month_col!r} as a month (1-12) or a date.")
    df["_month"] = months.astype(int)
    bad = df.loc[~df["_month"].between(1, 12), "_month"].unique()
    if len(bad):
        sys.exit(f"Month values out of range 1-12: {sorted(bad)[:10]}")

    n_snow = 0
    if args.drop_snow:
        if not {"B3", "B11"}.issubset(df.columns):
            sys.exit("--drop-snow needs B3 and B11 columns.")
        b3, b11 = df["B3"].astype(float), df["B11"].astype(float)
        ndsi = (b3 - b11) / (b3 + b11 + 1e-9)
        snow = (ndsi > args.snow_ndsi) & (b3 > args.snow_b3)
        n_snow = int(snow.sum())
        df.loc[snow, list(args.bands)] = np.nan
        print(f"--drop-snow: flagged {n_snow}/{len(df)} observations "
              f"({100 * n_snow / len(df):.1f}%) as snow -> treated as unobserved")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    n_written = n_gapfilled = n_months_filled = 0
    with h5py.File(args.output, "w") as out:
        out.attrs["channels"] = list(args.bands)
        out.attrs["crop_size"] = 1
        out.attrs["cloud_masked"] = False
        out.attrs["layout"] = "image: (12, C, 1, 1) float32, raw reflectance DN"
        out.attrs["source_files"] = [os.path.basename(args.input)]

        for pid, grp in df.groupby(args.id_col, sort=False):
            # Average duplicate rows for the same month, then reindex to 1..12.
            vals = (grp.groupby("_month")[list(args.bands)]
                       .mean()
                       .reindex(range(1, 13)))
            if vals.isna().all(axis=1).all():
                print(f"  ! {pid}: no usable rows, skipped", file=sys.stderr)
                continue
            if vals.isna().any(axis=1).any():
                n_gapfilled += 1
                n_months_filled += int(vals.isna().any(axis=1).sum())
                # 1.0 is the value the training pipeline produced for a fully
                # masked month: pixels set to 0, then the +1 composite offset.
                vals = (vals.fillna(1.0) if args.missing == "masked"
                        else vals.fillna(vals.median()))

            arr = vals.to_numpy(dtype=np.float32) * args.scale   # (12, C)
            arr = arr[:, :, None, None]                          # (12, C, 1, 1)

            g = out.create_group(str(pid))
            g.create_dataset("image", data=arr, compression="gzip",
                             compression_opts=4)
            for col, name in ((args.lon_col, "lon"), (args.lat_col, "lat")):
                if col in grp.columns:
                    g.attrs[name] = float(grp[col].iloc[0])
            n_written += 1

    print(f"Wrote {args.output}: {n_written} points "
          f"({n_gapfilled} had gaps; {n_months_filled} month-slots filled with '{args.missing}'), "
          f"{os.path.getsize(args.output) / 1e6:.2f} MB")
    print("\nNext:")
    print(f"  python experiments/europe/infer.py --input {args.output} --taxonomy lc")


if __name__ == "__main__":
    main()
