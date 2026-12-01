#!/usr/bin/env python
"""Convert raw Sen4Map HDF5 files into the compact 1x1 format TimeSenCLIP wants.

Raw Sen4Map stores, per LUCAS point, every cloud-screened Sentinel-2 acquisition
of 2018 over a 64x64 patch.  That is ~4 MB per point and 174 GB for the official
test split.  TimeSenCLIP only ever looks at the centre pixel of 12 monthly
composites, i.e. 12 x 10 x 4 bytes = 480 bytes per point.

This script streams the raw file and writes the reduced array, shrinking the
official test split from ~174 GB to ~40 MB.  Run it once per raw file.

    python experiments/europe/prepare_sen4map.py \
        --input  data/raw/test.h5 \
        --output data/prepared/test_1x1.h5

Memory use is one point at a time, so it runs anywhere.  Use --workers on a
server to parallelise the compositing (reads stay read-only and per-worker).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np

from timesenclip.preprocess import BAND_NAMES, preprocess_raw_patch

# LUCAS survey attributes worth carrying over; everything else is dropped.
CARRY_ATTRS = (
    "lc1", "lc1_label", "lu1", "lu1_label", "nuts0", "nuts1", "nuts2", "nuts3",
    "year", "survey_date", "lc1_perc", "lu1_perc", "_id", "Feature_id",
)


def _decode(v):
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    return v


def _process_one(src_path: str, key: str, channels, crop_size: int, mask: bool):
    """Read one raw point and return (composite array, attrs dict)."""
    with h5py.File(src_path, "r", libver="latest", swmr=True) as f:
        ds = f[key]
        rec = ds[:]
        fields = {ch: rec[ch] for ch in channels}
        if mask:
            if "SCL" not in rec.dtype.names:
                raise KeyError(
                    f"{key}: no SCL field; re-run with --no-cloud-mask"
                )
            fields["SCL"] = rec["SCL"]

        image_ids = [_decode(s) for s in ds.attrs["Image_ID"]]
        arr = preprocess_raw_patch(fields, image_ids, channels, crop_size, mask)

        coords = np.asarray(ds.attrs.get("Coordinates", [np.nan, np.nan]),
                            dtype=np.float64)
        attrs = {"lon": float(coords[0]), "lat": float(coords[1]),
                 "n_acquisitions": int(rec.shape[0])}
        for a in CARRY_ATTRS:
            if a in ds.attrs:
                attrs[a] = _decode(ds.attrs[a])
    return arr.astype(np.float32), attrs


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+",
                    help="One or more raw Sen4Map .h5 files (merged into one output).")
    ap.add_argument("--output", required=True, help="Compact .h5 to write.")
    ap.add_argument("--crop-size", type=int, default=1,
                    help="Centre crop kept per frame (1 for the released model).")
    ap.add_argument("--channels", nargs="+", default=BAND_NAMES,
                    help="Bands to store, in order. Keep the default.")
    ap.add_argument("--no-cloud-mask", action="store_true",
                    help="Skip the SCL<9 mask (use only if SCL is absent).")
    ap.add_argument("--keys-from", default=None,
                    help="CSV with an im_id column; only those points are kept.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Stop after N points (for a quick trial run).")
    ap.add_argument("--workers", type=int, default=0,
                    help="Parallel worker processes (0 = serial).")
    ap.add_argument("--layout", choices=["packed", "groups"], default="packed",
                    help="packed: one (N,12,C,S,S) array -- ~25 MB for the full "
                         "test split. groups: one HDF5 group per point, matching "
                         "upstream's layout, but ~14x larger because per-point "
                         "metadata dominates at this array size.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if os.path.exists(args.output) and not args.overwrite:
        sys.exit(f"{args.output} exists; pass --overwrite to replace it.")

    wanted = None
    if args.keys_from:
        import pandas as pd
        wanted = set(pd.read_csv(args.keys_from, dtype={"im_id": str})["im_id"])
        print(f"Restricting to {len(wanted)} ids from {args.keys_from}")

    jobs = []
    for src in args.input:
        with h5py.File(src, "r") as f:
            keys = list(f.keys())
        if wanted is not None:
            keys = [k for k in keys if k in wanted]
        jobs += [(src, k) for k in keys]
        print(f"{src}: {len(keys)} points selected")

    if args.limit:
        jobs = jobs[:args.limit]
    if not jobs:
        sys.exit("No points selected -- check --keys-from / --input.")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    mask = not args.no_cloud_mask
    t0 = time.time()
    written = failed = 0

    collected: list = []          # packed layout accumulates here

    with h5py.File(args.output, "w") as out:
        out.attrs["channels"] = list(args.channels)
        out.attrs["crop_size"] = args.crop_size
        out.attrs["cloud_masked"] = mask
        out.attrs["layout"] = args.layout
        out.attrs["source_files"] = [os.path.basename(s) for s in args.input]

        def _store(key, arr, attrs):
            if args.layout == "packed":
                collected.append((key, arr, attrs))
                return
            g = out.create_group(key)
            g.create_dataset("image", data=arr, compression="gzip",
                             compression_opts=4, shuffle=True)
            for k, v in attrs.items():
                g.attrs[k] = v

        if args.workers > 0:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {
                    ex.submit(_process_one, src, k, list(args.channels),
                              args.crop_size, mask): k
                    for src, k in jobs
                }
                for i, fut in enumerate(as_completed(futs), 1):
                    key = futs[fut]
                    try:
                        arr, attrs = fut.result()
                        _store(key, arr, attrs)
                        written += 1
                    except Exception as exc:                     # noqa: BLE001
                        failed += 1
                        print(f"  ! {key}: {exc}", file=sys.stderr)
                    if i % 500 == 0 or i == len(jobs):
                        el = time.time() - t0
                        print(f"  {i}/{len(jobs)}  {el:.0f}s  "
                              f"({i / max(el, 1e-9):.1f} pts/s)", flush=True)
        else:
            for i, (src, key) in enumerate(jobs, 1):
                try:
                    arr, attrs = _process_one(src, key, list(args.channels),
                                              args.crop_size, mask)
                    _store(key, arr, attrs)
                    written += 1
                except Exception as exc:                          # noqa: BLE001
                    failed += 1
                    print(f"  ! {key}: {exc}", file=sys.stderr)
                if i % 500 == 0 or i == len(jobs):
                    el = time.time() - t0
                    print(f"  {i}/{len(jobs)}  {el:.0f}s  "
                          f"({i / max(el, 1e-9):.1f} pts/s)", flush=True)

        if args.layout == "packed" and collected:
            collected.sort(key=lambda r: r[0])
            ids = [r[0] for r in collected]
            images = np.stack([r[1] for r in collected]).astype(np.float32)
            out.create_dataset("images", data=images, compression="gzip",
                               compression_opts=4, shuffle=True,
                               chunks=(min(256, len(images)), *images.shape[1:]))
            out.create_dataset("im_ids", data=np.asarray(ids, dtype=object),
                               dtype=h5py.string_dtype())

            meta = out.create_group("meta")
            fields: dict = {}
            for _, _, a in collected:
                for k in a:
                    fields.setdefault(k, [])
            for key, _, a in collected:
                for k in fields:
                    fields[k].append(a.get(k, ""))
            for k, vals in fields.items():
                arr = (np.asarray(vals, dtype=object)
                       if any(isinstance(v, str) for v in vals)
                       else np.asarray(vals))
                meta.create_dataset(
                    k, data=arr,
                    dtype=h5py.string_dtype() if arr.dtype == object else None)

    size_mb = os.path.getsize(args.output) / 1e6
    print(f"\nWrote {args.output}: {written} points, {failed} failed, "
          f"{size_mb:.1f} MB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
