#!/usr/bin/env python
"""Build a TimeSenCLIP HDF5 from the WIDE all-pixel export, streaming.

Companion to make_pixel_dataset.py, which reads the LONG layout
(field_id, plon, plat, month, B2..B12 -- one row per pixel-month).

This one reads the wide layout written by gee_export_allpixels.js:

    field_id, plon, plat, m01_B2, m01_B3, ..., m12_B11, m12_B12

WHY A SEPARATE SCRIPT

A full pixel census of the Kazakh fields is ~6.2 M pixels at 10 m. Melting that
to long format is 74 M rows, which will not fit in pandas memory, and the long
reader pivots the entire frame at once. This one never holds more than
--chunk-rows pixels: it reads the CSV in chunks and appends straight into a
resizable HDF5. Peak memory is about

    chunk_rows x 12 x 10 x 4 bytes   (= 48 MB at the default 100,000)

The output is byte-for-byte the same STRUCTURE as make_pixel_dataset.py writes
-- same datasets, same attrs, same pix_id convention -- so everything
downstream (encode.py, predict.py) works unchanged.

    python inference/prepare/make_pixel_dataset_wide.py \
        --input 'data/raw/timesenclip_kz_allpx_*.csv' \
        --output data/prepared/kz2025_allpx.h5
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd

# Deliberately NOT `from timesenclip.preprocess import BAND_NAMES`: that import
# runs timesenclip/__init__.py, which pulls in the encoder and therefore torch.
# Turning a CSV into an HDF5 has nothing to do with the model, and requiring a
# ~800 MB torch install to run a file converter is wrong. The list is pinned
# here and cross-checked against the package whenever the package is loadable,
# so a divergence is caught rather than silently tolerated.
BAND_NAMES = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
try:
    from timesenclip.preprocess import BAND_NAMES as _PKG_BANDS
except Exception:                                             # noqa: BLE001
    pass
else:
    if list(_PKG_BANDS) != BAND_NAMES:
        sys.exit(f"Band list drift: this script has {BAND_NAMES}, "
                 f"timesenclip.preprocess has {list(_PKG_BANDS)}. "
                 f"Reconcile them before building a dataset.")

ID_COLS = ["field_id", "plon", "plat"]


def wide_columns(bands: list[str]) -> list[str]:
    """Month-major column names, matching the GEE selectors exactly."""
    return [f"m{m:02d}_{b}" for m in range(1, 13) for b in bands]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+",
                    help="One or more wide CSVs, or glob patterns. Batches from "
                         "gee_export_allpixels.js are disjoint, so order does "
                         "not matter.")
    ap.add_argument("--output", required=True)
    ap.add_argument("--bands", nargs="+", default=BAND_NAMES)
    ap.add_argument("--chunk-rows", type=int, default=100_000,
                    help="Pixels held in memory at once. Lower it if the box "
                         "is tight; it changes nothing about the output.")
    ap.add_argument("--missing", choices=["masked", "median"], default="masked",
                    help="Fill for an unobserved month. 'masked' writes 1.0, "
                         "which is what the training pipeline produced for a "
                         "fully cloud-masked month (pixels zeroed, then +1).")
    ap.add_argument("--drop-snow", action="store_true",
                    help="Treat snow months as unobserved. NOTE: at Kazakh "
                         "latitudes this removes ~5 of 12 timesteps, which is "
                         "itself a large distribution shift.")
    ap.add_argument("--snow-ndsi", type=float, default=0.4)
    ap.add_argument("--snow-b3", type=float, default=3000.0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if os.path.exists(args.output) and not args.overwrite:
        sys.exit(f"{args.output} exists; pass --overwrite.")

    paths: list[str] = []
    for pat in args.input:
        hits = sorted(glob.glob(pat))
        if not hits:
            sys.exit(f"No file matches {pat!r}")
        paths.extend(hits)
    # A batch accidentally passed twice would duplicate pixels silently.
    if len(set(paths)) != len(paths):
        sys.exit(f"Duplicate input paths: {sorted({p for p in paths if paths.count(p) > 1})}")
    print(f"inputs ({len(paths)}):")
    for p in paths:
        print(f"  {p}  ({os.path.getsize(p) / 1e6:.1f} MB)")

    bands = list(args.bands)
    n_b = len(bands)
    wcols = wide_columns(bands)

    # Fail before writing anything if a file has the wrong layout.
    for p in paths:
        head = pd.read_csv(p, nrows=0)
        missing = [c for c in ID_COLS + wcols if c not in head.columns]
        if missing:
            sys.exit(
                f"{p} is missing {len(missing)} expected columns, e.g. "
                f"{missing[:6]}\nHas: {list(head.columns)[:8]} ...\n"
                f"If this file is the LONG layout (has a 'month' column), use "
                f"make_pixel_dataset.py instead.")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    n_pix = 0
    n_gap_months = 0
    n_dead = 0
    n_blank = 0
    n_snow = 0
    n_obs = 0
    seen_fields: set[str] = set()
    str_dt = h5py.string_dtype()

    with h5py.File(args.output, "w") as out:
        out.attrs["channels"] = bands
        out.attrs["crop_size"] = 1
        out.attrs["cloud_masked"] = True
        out.attrs["layout"] = "packed"
        out.attrs["source_files"] = [os.path.basename(p) for p in paths]
        out.attrs["level"] = "pixel"

        dimg = out.create_dataset(
            "images", shape=(0, 12, n_b, 1, 1),
            maxshape=(None, 12, n_b, 1, 1), dtype=np.float32,
            compression="gzip", compression_opts=4, shuffle=True,
            chunks=(512, 12, n_b, 1, 1))
        dids = out.create_dataset("im_ids", shape=(0,), maxshape=(None,),
                                  dtype=str_dt)
        meta = out.create_group("meta")
        dfld = meta.create_dataset("field_id", shape=(0,), maxshape=(None,),
                                   dtype=str_dt)
        dlon = meta.create_dataset("lon", shape=(0,), maxshape=(None,),
                                   dtype=np.float64)
        dlat = meta.create_dataset("lat", shape=(0,), maxshape=(None,),
                                   dtype=np.float64)
        dmis = meta.create_dataset("n_missing_months", shape=(0,),
                                   maxshape=(None,), dtype=np.int32)

        def append(ds, values) -> None:
            k = len(values)
            ds.resize(ds.shape[0] + k, axis=0)
            ds[-k:] = values

        for p in paths:
            for chunk in pd.read_csv(p, usecols=ID_COLS + wcols,
                                     chunksize=args.chunk_rows):
                if chunk.empty:
                    continue

                # Drop pixels with no observation in ANY month.
                #
                # gee_export_allpixels.js applies the STRIDE lattice with
                # updateMask on the whole stack, which masks plon/plat too, and
                # samples with dropNulls:false. Decimated-out pixels therefore
                # come back as all-null CSV rows ("Id_1,,,,,,,") rather than
                # vanishing -- in the 2025 export that is 89% of the rows.
                #
                # Without this guard --missing masked would turn each of them
                # into a pixel whose 120 values are all 1.0, and those fabricated
                # pixels would then outvote the real ones in every field mean.
                # Silently. They must never reach the HDF5.
                blank = chunk[wcols].isna().all(axis=1).to_numpy()
                n_blank += int(blank.sum())
                if blank.any():
                    chunk = chunk.loc[~blank]
                    if chunk.empty:
                        continue

                # Month-major reshape. The column order of `wcols` IS the
                # (month, band) order, so this is a pure view change -- but
                # assert it, because a silent transpose here would scramble
                # the time axis and still produce a plausible-looking file.
                flat = chunk[wcols].to_numpy(dtype=np.float32, copy=False)
                assert flat.shape[1] == 12 * n_b, flat.shape
                arr = flat.reshape(len(chunk), 12, n_b)
                assert np.array_equal(arr[:, 0, :], flat[:, :n_b], equal_nan=True)

                if args.drop_snow:
                    i3, i11 = bands.index("B3"), bands.index("B11")
                    b3, b11 = arr[:, :, i3], arr[:, :, i11]
                    ndsi = (b3 - b11) / (b3 + b11 + 1e-9)
                    snow = (ndsi > args.snow_ndsi) & (b3 > args.snow_b3)
                    n_snow += int(snow.sum())
                    arr[snow] = np.nan

                gaps = np.isnan(arr).any(axis=2)                # (n, 12)
                n_gap_months += int(gaps.sum())
                n_obs += gaps.size
                dead = gaps.all(axis=1)
                n_dead += int(dead.sum())

                if args.missing == "masked":
                    arr = np.where(np.isnan(arr), np.float32(1.0), arr)
                else:
                    # Per-pixel median over observed months -- row-local, so
                    # chunking cannot change the result.
                    with np.errstate(all="ignore"):
                        med = np.nanmedian(arr, axis=1, keepdims=True)
                    med = np.where(np.isnan(med), np.float32(1.0), med)
                    arr = np.where(np.isnan(arr),
                                   np.broadcast_to(med, arr.shape), arr)

                append(dimg, arr.astype(np.float32)[:, :, :, None, None])

                fid = chunk["field_id"].astype(str).to_numpy()
                lon = chunk["plon"].to_numpy(dtype=np.float64)
                lat = chunk["plat"].to_numpy(dtype=np.float64)
                # Same pix_id convention as the long reader, so an HDF5 from
                # either script is interchangeable downstream.
                pix = np.char.add(np.char.add(fid, "|"), np.char.add(
                    np.char.add(np.round(lon, 6).astype(str), "|"),
                    np.round(lat, 6).astype(str)))

                append(dids, pix)
                append(dfld, fid)
                append(dlon, lon)
                append(dlat, lat)
                append(dmis, gaps.sum(axis=1).astype(np.int32))

                seen_fields.update(fid.tolist())
                n_pix += len(chunk)
                print(f"\r  {n_pix:>10,} pixels", end="", flush=True)

        print()
        if n_pix == 0:
            sys.exit("No rows read -- the inputs are empty.")

        # The census must not contain the same pixel twice. Checking 6 M
        # strings costs ~1 GB, so only do it on request-sized data.
        ids = dids[:]
        if len(np.unique(ids)) != n_pix:
            print(f"  !! {n_pix - len(np.unique(ids))} DUPLICATE pix_ids -- "
                  f"batches overlap. The _batch seed in the GEE script was "
                  f"probably changed between runs.")

    if args.drop_snow:
        print(f"--drop-snow: {n_snow}/{n_obs} month-slots "
              f"({100 * n_snow / n_obs:.1f}%) flagged as snow")
    if n_blank:
        print(f"skipped {n_blank:,} all-null rows "
              f"({100 * n_blank / (n_blank + n_pix):.1f}% of the CSV) -- these are\n"
              f"  the pixels the STRIDE lattice removed; see the note in the loop.")
    print(f"pixels {n_pix:,}   fields {len(seen_fields)}   "
          f"month-slots missing {n_gap_months:,} "
          f"({100 * n_gap_months / n_obs:.1f}%)")
    if n_dead:
        print(f"  !! {n_dead} pixels have no observation at all")

    mb = os.path.getsize(args.output) / 1e6
    print(f"\nWrote {args.output}: {n_pix:,} pixels across "
          f"{len(seen_fields)} fields, {mb:.1f} MB")


if __name__ == "__main__":
    main()
