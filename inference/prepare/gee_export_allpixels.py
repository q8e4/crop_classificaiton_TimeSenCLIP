#!/usr/bin/env python
"""Queue the all-pixel Sentinel-2 export from the Earth Engine Python API.

Same computation as gee_export_allpixels.js, but it queues every batch in one
command and then watches them to completion, instead of editing BATCH by hand
and clicking RUN in the Tasks tab N times.

CREDENTIALS ARE NOT READ FROM .env. Earth Engine uses an OAuth token that you
mint yourself:

    earthengine authenticate          # once, interactive, opens a browser

The token lands in ~/.config/earthengine/credentials on your machine. Nothing
secret belongs in .env -- only the project id, asset path and export settings,
all of which are non-secret configuration.

    # see what the run WOULD do; no task is queued, nothing is charged
    python inference/prepare/gee_export_allpixels.py --dry-run

    # queue every batch and watch until Drive has the files
    python inference/prepare/gee_export_allpixels.py --watch

Env vars (see .env.example). Every one can also be given as a CLI flag, which
wins over the environment.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

try:
    import ee
except ImportError:
    sys.exit("earthengine-api is not installed.  pip install earthengine-api")

# Optional: load .env if python-dotenv happens to be present. Not a hard
# dependency -- plain environment variables work just as well.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
MONTHS = list(range(1, 13))          # the model needs all 12


def env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def native_proj(s2: "ee.ImageCollection"):
    """The source imagery's own grid: a true metric 10 m UTM projection.

    Needed in TWO places -- the STRIDE lattice and sample() itself. Leaving
    either on a geographic or Mercator grid distorts the spacing by a power of
    1/cos(latitude): the 2025 export sampled on EPSG:3857 (1/cos^2 = 2.35x too
    many pixels at 51 deg N) and, once that was fixed, on the WGS84 default
    (1/cos = 1.61x, because a cell is then 6.3 m east-west by 10 m north-south).

    Akmola spans UTM 42N/43N; first() fixes one of them for every field. A
    decimation grid only has to be constant, and 10 m in either zone is 10 m.
    """
    return s2.first().select("B2").projection()


def build_stack(s2: "ee.ImageCollection", stride: int, scale: int) -> "ee.Image":
    """120-band month-major stack: m01_B2 ... m12_B12, plus plon/plat."""
    parts = []
    for m in MONTHS:
        names = [f"m{m:02d}_{b}" for b in BANDS]

        # Do not "improve" SCL < 9. The checkpoint was trained on it and the
        # preprocessing is verified bit-exact against upstream (0.000e+00).
        coll = (s2.filter(ee.Filter.calendarRange(m, m, "month"))
                  .map(lambda img: img.updateMask(img.select("SCL").lt(9)))
                  .select(BANDS))

        # A month with no scene would make median() return a band-less image
        # and rename() would throw. Fall back to a fully masked image, so the
        # month arrives as null in the CSV -- which is the truth.
        comp = ee.Image(ee.Algorithms.If(
            coll.size().gt(0),
            coll.median().rename(names),
            ee.Image.constant([0] * len(BANDS)).rename(names).selfMask(),
        ))
        parts.append(comp.toFloat())

    stack = ee.Image.cat(parts)

    # Pixel coordinates travel as bands, so every CSV row carries the identity
    # the downstream code keys on: (field_id, plon, plat).
    stack = stack.addBands(ee.Image.pixelLonLat().rename(["plon", "plat"]))

    if stride > 1:
        # pixelCoordinates in a fixed projection gives integer pixel indices,
        # so the modulo is a FIXED LATTICE, identical for every field and every
        # batch -- not a random subsample.
        #
        # The projection is the NATIVE Sentinel-2 grid, not EPSG:3857. Web
        # Mercator is not equal-area: at 51 deg N a "10 m" Mercator pixel spans
        # 10 * cos(51) = 6.3 m on the ground, so the 2025 run produced an 18.9 m
        # lattice instead of 30 m and 2.35x more pixels than asked for. Measured
        # on that export: consecutive plon differed by 0.00026949 deg, which at
        # 70,060 m/deg is 18.88 m = 30 * cos(51). Taking the projection from the
        # imagery keeps the lattice on the native UTM grid the model expects.
        # See native_proj: NOT parts[0], whose .projection() is the WGS84
        # and an EE reducer drops the projection, so its .projection() would be
        # the default WGS84 at 1 degree and the lattice would be meaningless.
        # Akmola spans UTM 42N/43N; first() fixes one of them for the whole
        # lattice, which is all a decimation grid needs -- only constancy.
        proj = native_proj(s2)
        xy = ee.Image.pixelCoordinates(proj)
        keep = (xy.select("x").toInt().mod(stride).eq(0)
                .And(xy.select("y").toInt().mod(stride).eq(0)))
        stack = stack.updateMask(keep)

    return stack


def batch_fields(kept: "ee.FeatureCollection", b: int, n: int):
    lo, hi = b / n, (b + 1) / n
    upper = (ee.Filter.lte("_batch", 1.0) if b == n - 1
             else ee.Filter.lt("_batch", hi))
    return kept.filter(ee.Filter.And(ee.Filter.gte("_batch", lo), upper))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=env("EE_PROJECT", ""),
                    help="Cloud project registered for Earth Engine.")
    ap.add_argument("--asset", default=env("EE_ASSET", ""),
                    help="FeatureCollection of field polygons.")
    ap.add_argument("--year", type=int, default=int(env("EE_YEAR", "2025")))
    ap.add_argument("--stride", type=int, default=int(env("EE_STRIDE", "3")),
                    help="1 = every 10 m pixel, 2 = 20 m grid, 3 = 30 m grid.")
    ap.add_argument("--batches", type=int, default=int(env("EE_BATCHES", "4")))
    ap.add_argument("--only-batch", type=int, default=None,
                    help="Queue just this one batch (for a retry).")
    ap.add_argument("--folder", default=env("EE_DRIVE_FOLDER", "EarthEngine"),
                    help="Drive folder for the CSVs.")
    ap.add_argument("--min-area-ha", type=float,
                    default=float(env("EE_MIN_AREA_HA", "2")))
    ap.add_argument("--edge-buf", type=float,
                    default=float(env("EE_EDGE_BUF", "-30")),
                    help="Metres; negative shrinks inward, dropping field edges.")
    ap.add_argument("--scale", type=int, default=int(env("EE_SCALE", "10")))
    ap.add_argument("--tile-scale", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7,
                    help="Batch partition seed. CHANGING THIS BETWEEN RUNS "
                         "makes the batches overlap and leave holes.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the checks, queue nothing.")
    ap.add_argument("--watch", action="store_true",
                    help="Poll task status until every task finishes.")
    ap.add_argument("--poll", type=int, default=60, help="Seconds between polls.")
    args = ap.parse_args()

    if not args.project:
        sys.exit("Set EE_PROJECT (or pass --project). See .env.example.")
    if not args.asset:
        sys.exit("Set EE_ASSET (or pass --asset). See .env.example.")

    try:
        ee.Initialize(project=args.project)
    except Exception as exc:                                  # noqa: BLE001
        sys.exit(f"ee.Initialize failed: {exc}\n"
                 f"Run `earthengine authenticate` first, and check that "
                 f"{args.project!r} is registered for Earth Engine.")

    # ── fields, partitioned into stable disjoint batches ─────────────────────
    all_fields = ee.FeatureCollection(args.asset)
    kept = (all_fields.filter(ee.Filter.gt("area_ha", args.min_area_ha))
                      .randomColumn("_batch", args.seed))

    n_all = all_fields.size().getInfo()
    n_kept = kept.size().getInfo()
    ha_kept = kept.aggregate_sum("area_ha").getInfo()
    print(f"fields in asset          : {n_all}")
    print(f"fields kept (>{args.min_area_ha:g} ha) : {n_kept}")
    print(f"hectares kept            : {ha_kept:,.0f}")

    px_total = ha_kept * 100 / (args.stride ** 2)
    print(f"stride {args.stride}  ->  {px_total:,.0f} pixels, "
          f"~{px_total * 640 / 1e6:,.0f} MB of CSV across all batches")
    if args.stride == 1:
        print("  !! stride 1 is the full census. inference/predict.py loads the\n"
              "     whole HDF5 into RAM (predict.py:79), which at this size\n"
              "     needs roughly 32 GB and will be killed. Use stride 3, or\n"
              "     rewrite embed_pixels to stream first.")

    scenes = ee.List(MONTHS).map(
        lambda m: ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(kept)
        .filterDate(f"{args.year}-01-01", f"{args.year + 1}-01-01")
        .filter(ee.Filter.calendarRange(m, m, "month")).size()).getInfo()
    print(f"scenes per month Jan..Dec: {scenes}")
    if min(scenes[5:8]) == 0:
        sys.exit("A summer month has no scene at all. Something is wrong with "
                 "the asset footprint or the year -- stopping.")

    # S2_SR_HARMONIZED puts post-2022 data back on the pre-2022 radiometric
    # scale, which is what the 2018-trained normalisation constants expect.
    # Values stay in raw DN (reflectance x 10000) -- do NOT divide by 10000.
    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterBounds(kept)
          .filterDate(f"{args.year}-01-01", f"{args.year + 1}-01-01"))

    stack = build_stack(s2, args.stride, args.scale)
    selectors = (["field_id", "plon", "plat"]
                 + [f"m{m:02d}_{b}" for m in MONTHS for b in BANDS])

    which = ([args.only_batch] if args.only_batch is not None
             else list(range(args.batches)))

    # ── per batch ────────────────────────────────────────────────────────────
    tasks, counted = [], 0
    for b in which:
        fields = batch_fields(kept, b, args.batches)
        n_f = fields.size().getInfo()
        ha = fields.aggregate_sum("area_ha").getInfo() or 0.0
        counted += n_f
        px = ha * 100 / (args.stride ** 2)
        desc = (f"timesenclip_kz_allpx_s{args.stride}_{args.year}"
                f"_b{b}of{args.batches}")
        print(f"\nbatch {b}/{args.batches}: {n_f} fields, {ha:,.0f} ha, "
              f"~{px:,.0f} px, ~{px * 640 / 1e6:,.0f} MB  ->  {desc}.csv")

        if n_f == 0:
            print("  !! empty batch -- check --batches against the field count")
            continue

        def sample_field(f):
            # The inward buffer removes the 1-3 pixel ring where a field's
            # spectrum is mixed with the road or margin beside it.
            inner = f.geometry().buffer(args.edge_buf)
            return stack.sample(
                region=inner,
                scale=args.scale,
                projection=native_proj(s2),   # see native_proj: true 10 m UTM
                geometries=False,      # plon/plat are bands already
                tileScale=args.tile_scale,
                # dropNulls=True, not False. The STRIDE lattice is applied with
                # updateMask over the WHOLE stack, plon/plat included, so a
                # decimated-out pixel has no value in any band. With
                # dropNulls=False those came back as all-null CSV rows
                # ("Id_1,,,,,,,") instead of vanishing: 89% of the 2025 export,
                # 2.6 GB of the 2.9 GB downloaded.
                #
                # The cost is that a pixel masked in EVERY month -- cloud or
                # snow all year -- is dropped too rather than exported as a gap.
                # That is a far smaller loss: it was 0.2% of month-slots, and
                # make_pixel_dataset_wide.py would have filled such a pixel with
                # 1.0 everywhere, which carries no information anyway.
                dropNulls=True,
            ).map(lambda p: p.set("field_id", f.get("field_id")))

        rows = ee.FeatureCollection(fields.map(sample_field)).flatten()

        task = ee.batch.Export.table.toDrive(
            collection=rows,
            description=desc,
            folder=args.folder,
            fileFormat="CSV",
            selectors=selectors,
        )
        if args.dry_run:
            print("  dry run: not started")
        else:
            task.start()
            print(f"  started, task id {task.id}")
        tasks.append((desc, task))

    if args.only_batch is None and counted != n_kept:
        sys.exit(f"\nBATCH PARTITION IS BROKEN: batches cover {counted} fields "
                 f"but {n_kept} were kept. Do not use the output.")
    if args.only_batch is None:
        print(f"\npartition check OK: {counted} fields across "
              f"{args.batches} disjoint batches")

    if args.dry_run or not tasks:
        print("\nNothing queued. Drop --dry-run to run it for real.")
        return

    print(f"\n{len(tasks)} task(s) queued to Drive folder {args.folder!r}.")
    if not args.watch:
        print("Watch them in the Tasks tab of the Code Editor, or re-run with "
              "--watch.")
        return

    # ── watch ────────────────────────────────────────────────────────────────
    print("Watching. Earth Engine queues these; an hour or more is normal.\n")
    t0 = time.time()
    pending = {d: t for d, t in tasks}
    failed = []
    while pending:
        time.sleep(args.poll)
        for desc in list(pending):
            st = pending[desc].status()
            state = st.get("state", "UNKNOWN")
            if state in ("COMPLETED", "FAILED", "CANCELLED"):
                del pending[desc]
                mins = (time.time() - t0) / 60
                if state == "COMPLETED":
                    print(f"[{mins:5.1f} min] {desc}: COMPLETED")
                else:
                    msg = st.get("error_message", "")
                    print(f"[{mins:5.1f} min] {desc}: {state}  {msg}")
                    failed.append((desc, msg))
        if pending:
            print(f"[{(time.time() - t0) / 60:5.1f} min] waiting on "
                  f"{len(pending)}: {', '.join(sorted(pending))}")

    if failed:
        print("\nFAILED:")
        for desc, msg in failed:
            print(f"  {desc}: {msg}")
        print("\n'Computed value is too large' or 'User memory limit exceeded':\n"
              "  raise --stride first, then --batches. --tile-scale is already\n"
              "  at its maximum useful value (16).\n"
              "Retry one batch with --only-batch N.")
        sys.exit(1)

    print(f"\nAll {len(tasks)} task(s) completed in "
          f"{(time.time() - t0) / 60:.1f} min.")
    print(f"Download from Drive/{args.folder}/ into data/raw/, then:\n\n"
          f"  python inference/prepare/make_pixel_dataset_wide.py \\\n"
          f"      --input 'data/raw/timesenclip_kz_allpx_s{args.stride}"
          f"_{args.year}_b*of{args.batches}.csv' \\\n"
          f"      --output data/prepared/kz{args.year}_allpx_s{args.stride}.h5")


if __name__ == "__main__":
    main()
