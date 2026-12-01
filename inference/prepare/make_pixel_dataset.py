#!/usr/bin/env python
"""Build a TimeSenCLIP HDF5 from a per-pixel Sentinel-2 export.

Input is the long CSV written by inference/prepare/gee_export_timeseries.js:
    field_id, plon, plat, month, B2..B12          (one row per pixel-month)

Each PIXEL becomes one sample, so the 1x1 encoder sees exactly what it was
trained on. Field-level aggregation happens later, on the embeddings.

    python inference/prepare/make_pixel_dataset.py \
        --input data/timesenclip_kz_pixels_2025.csv \
        --output data/prepared/kz2025_pixels.h5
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
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bands", nargs="+", default=BAND_NAMES)
    ap.add_argument("--missing", choices=["masked", "median"], default="masked",
                    help="Fill for an unobserved month. 'masked' writes 1.0, "
                         "which is what the training pipeline produced for a "
                         "fully cloud-masked month (pixels zeroed, then +1).")
    ap.add_argument("--drop-snow", action="store_true",
                    help="Treat snow months as unobserved. NOTE: at Kazakh "
                         "latitudes this removes ~5 of 12 timesteps, which is "
                         "itself a large distribution shift -- see "
                         "docs/archive/KAZAKHSTAN_REPORT.md section 6.1.")
    ap.add_argument("--snow-ndsi", type=float, default=0.4)
    ap.add_argument("--snow-b3", type=float, default=3000.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if os.path.exists(args.output) and not args.overwrite:
        sys.exit(f"{args.output} exists; pass --overwrite.")

    df = pd.read_csv(args.input)
    need = {"field_id", "plon", "plat", "month", *args.bands}
    missing_cols = need - set(df.columns)
    if missing_cols:
        sys.exit(f"CSV missing columns: {sorted(missing_cols)}")

    df["month"] = df["month"].astype(float).astype(int)
    if not df["month"].between(1, 12).all():
        sys.exit("month values outside 1..12")

    # A pixel is identified by its coordinates within its field.
    df["pix_id"] = (df["field_id"].astype(str) + "|"
                    + df["plon"].round(6).astype(str) + "|"
                    + df["plat"].round(6).astype(str))

    n_snow = 0
    if args.drop_snow:
        b3, b11 = df["B3"].astype(float), df["B11"].astype(float)
        ndsi = (b3 - b11) / (b3 + b11 + 1e-9)
        snow = (ndsi > args.snow_ndsi) & (b3 > args.snow_b3)
        n_snow = int(snow.sum())
        df.loc[snow, list(args.bands)] = np.nan
        print(f"--drop-snow: {n_snow}/{len(df)} observations "
              f"({100 * n_snow / len(df):.1f}%) flagged as snow")

    # ── pivot to (pixel, 12, bands) ──────────────────────────────────────────
    df = df.sort_values(["field_id", "pix_id", "month"])
    pix_ids = df["pix_id"].drop_duplicates().to_numpy()
    pix_row = {p: i for i, p in enumerate(pix_ids)}
    n_pix, n_b = len(pix_ids), len(args.bands)

    arr = np.full((n_pix, 12, n_b), np.nan, dtype=np.float32)
    ri = df["pix_id"].map(pix_row).to_numpy()
    mi = df["month"].to_numpy() - 1
    arr[ri, mi] = df[list(args.bands)].to_numpy(dtype=np.float32)

    gaps = np.isnan(arr).any(axis=2)                    # (n_pix, 12)
    n_gap_months = int(gaps.sum())
    print(f"pixels {n_pix}   month-slots missing {n_gap_months} "
          f"({100 * n_gap_months / (n_pix * 12):.1f}%)")

    if args.missing == "masked":
        arr = np.where(np.isnan(arr), 1.0, arr)
    else:
        med = np.nanmedian(arr, axis=1, keepdims=True)
        med = np.where(np.isnan(med), 1.0, med)
        arr = np.where(np.isnan(arr), np.broadcast_to(med, arr.shape), arr)

    dead = gaps.all(axis=1)
    if dead.any():
        print(f"  !! {int(dead.sum())} pixels have no observation at all")

    arr = arr[:, :, :, None, None]                      # (n_pix, 12, C, 1, 1)

    # ── write packed ─────────────────────────────────────────────────────────
    field_of = df.drop_duplicates("pix_id").set_index("pix_id").loc[pix_ids]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with h5py.File(args.output, "w") as out:
        out.attrs["channels"] = list(args.bands)
        out.attrs["crop_size"] = 1
        out.attrs["cloud_masked"] = True
        out.attrs["layout"] = "packed"
        out.attrs["source_files"] = [os.path.basename(args.input)]
        out.attrs["level"] = "pixel"

        out.create_dataset("images", data=arr, compression="gzip",
                           compression_opts=4, shuffle=True,
                           chunks=(min(512, n_pix), 12, n_b, 1, 1))
        out.create_dataset("im_ids", data=np.asarray(pix_ids, dtype=object),
                           dtype=h5py.string_dtype())
        meta = out.create_group("meta")
        meta.create_dataset("field_id",
                            data=np.asarray(field_of["field_id"].astype(str),
                                            dtype=object),
                            dtype=h5py.string_dtype())
        meta.create_dataset("lon", data=field_of["plon"].to_numpy(float))
        meta.create_dataset("lat", data=field_of["plat"].to_numpy(float))
        meta.create_dataset("n_missing_months",
                            data=gaps.sum(axis=1).astype(np.int32))

    mb = os.path.getsize(args.output) / 1e6
    print(f"\nWrote {args.output}: {n_pix} pixels across "
          f"{field_of['field_id'].nunique()} fields, {mb:.2f} MB")


if __name__ == "__main__":
    main()
