#!/usr/bin/env python
"""Quality-check a GEE-exported Sentinel-2 time series before inference.

Looks for the failure modes that silently produce plausible-but-wrong results:
missing months, snow contamination, out-of-range values, and a growing season
that does not look like a growing season.

    python inference/prepare/qc_timeseries.py --input data/timesenclip_kz_2025.csv
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd

from timesenclip.preprocess import BAND_NAMES

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--id-col", default="field_id")
    ap.add_argument("--month-col", default="month")
    ap.add_argument("--labels", default=None,
                    help="Optional kz_labels.csv, to show per-crop profiles.")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    df[args.month_col] = df[args.month_col].astype(float).astype(int)
    ids = df[args.id_col].unique()

    print(f"rows {len(df)}   fields {len(ids)}   "
          f"expected {len(ids) * 12} rows for 12 months each")

    # ── completeness ─────────────────────────────────────────────────────────
    per = df.groupby(args.id_col)[args.month_col].nunique()
    short = per[per < 12]
    print(f"\nfields with all 12 months : {(per == 12).sum()}/{len(per)}")
    if len(short):
        print(f"fields with gaps          : {len(short)}  (min {short.min()} months)")

    nan_by_month = df.groupby(args.month_col)[BAND_NAMES].apply(
        lambda g: g.isna().all(axis=1).sum())
    print("\nfully-missing observations per month:")
    print("  " + "  ".join(f"{MONTHS[m - 1]}:{int(nan_by_month.get(m, 0)):>3}"
                           for m in range(1, 13)))

    # ── value range ──────────────────────────────────────────────────────────
    vals = df[BAND_NAMES].to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    print(f"\nvalue range: {finite.min():.0f} .. {finite.max():.0f}  "
          f"(expect ~0..10000 for L2A DN)")
    if finite.max() <= 1.5:
        print("  !! looks like 0-1 reflectance -> pass --scale 10000 downstream")
    if finite.max() > 20000:
        print("  !! values above 20000 -- check the harmonisation offset")

    # ── seasonal profile ─────────────────────────────────────────────────────
    prof = df.groupby(args.month_col)[BAND_NAMES].median()
    ndvi = ((prof["B8"] - prof["B4"]) / (prof["B8"] + prof["B4"] + 1e-9))
    # Normalised Difference Snow Index: snow is bright in green, dark in SWIR.
    ndsi = ((prof["B3"] - prof["B11"]) / (prof["B3"] + prof["B11"] + 1e-9))

    print("\nmonthly medians (all fields):")
    print(f"  {'':5s} {'B2':>7} {'B4':>7} {'B8':>7} {'B11':>7} {'NDVI':>7} {'NDSI':>7}  flag")
    for m in range(1, 13):
        if m not in prof.index:
            print(f"  {MONTHS[m-1]:5s} {'-- no data --':>39}")
            continue
        r = prof.loc[m]
        flag = ""
        if ndsi.loc[m] > 0.4 and r["B2"] > 3000:
            flag = "SNOW"
        elif ndvi.loc[m] > 0.4:
            flag = "green"
        print(f"  {MONTHS[m-1]:5s} {r['B2']:7.0f} {r['B4']:7.0f} {r['B8']:7.0f} "
              f"{r['B11']:7.0f} {ndvi.loc[m]:7.3f} {ndsi.loc[m]:7.3f}  {flag}")

    snow_months = [MONTHS[m - 1] for m in prof.index
                   if ndsi.loc[m] > 0.4 and prof.loc[m, "B2"] > 3000]
    green_months = [MONTHS[m - 1] for m in prof.index if ndvi.loc[m] > 0.4]
    print(f"\nsnow-contaminated months : {snow_months or 'none'}")
    print(f"green (NDVI>0.4) months  : {green_months or 'none'}")

    if snow_months:
        print("\n  NOTE: these months passed the SCL<9 filter but are snow.")
        print("  Sentinel-2's scene classifier frequently mislabels snow over")
        print("  farmland as cloud-free land. They are in the series as if they")
        print("  were valid observations. Consider --drop-snow downstream.")

    # ── per-crop profiles ────────────────────────────────────────────────────
    if args.labels and os.path.exists(args.labels):
        lab = pd.read_csv(args.labels)
        merged = df.merge(lab[["field_id", "crop_en"]], on=args.id_col, how="inner")
        print(f"\nNDVI by crop and month ({merged[args.id_col].nunique()} labelled fields):")
        piv = merged.groupby(["crop_en", args.month_col]).apply(
            lambda g: ((g["B8"] - g["B4"]) / (g["B8"] + g["B4"] + 1e-9)).median(),
            include_groups=False).unstack()
        counts = lab["crop_en"].value_counts()
        print(f"  {'crop':<20} {'n':>4}  " + " ".join(f"{m:>5}" for m in MONTHS))
        for crop in piv.index:
            if counts.get(crop, 0) < 5:
                continue
            row = " ".join(f"{piv.loc[crop, m]:5.2f}" if m in piv.columns
                           and pd.notna(piv.loc[crop, m]) else "    -"
                           for m in range(1, 13))
            print(f"  {crop:<20} {counts.get(crop, 0):>4}  {row}")
        print("\n  Distinct curves between crops => the model has signal to use.")
        print("  Near-identical curves => do not expect separation.")


if __name__ == "__main__":
    main()
