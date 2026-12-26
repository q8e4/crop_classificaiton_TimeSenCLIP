#!/usr/bin/env python
"""Export the validated classification as per-field RASTERS, not a point cloud.

Companion to export_viz.py. Same honest protocol (2 km spatially-grouped
StratifiedGroupKFold(5), pixel-trained, pooled out-of-fold), different output.

WHY A SECOND EXPORTER

export_viz.py ships every pixel's RGB as a flat byte array the page draws as
dots. At 500 px/field that is 3.87 MB. The full census is 1,615,363 px, so the
same layout would be 58 MB of monthly RGB -- 78 MB once base64'd for an
artifact. No page loads that.

But the census pixels sit on a REGULAR LATTICE (verified: step irregularity
0.000 on both axes, 1:1 cell mapping, 46-68% fill of each field's bounding
box, 54% over all 215 -- a polygon inside a rectangle), so each field is an
actual image. Written as PNG the same information is a fraction of the size,
and the mask -- four flat colours -- compresses to almost nothing.

OUTPUT  (--outdir, default outputs/viz_raster)

    fields.json              metadata, geo bounds, class names, metrics
    <field_id>_atlas.png     3 panels side by side: median RGB | pred | truth
    <field_id>_months.png    12 panels: January..December true colour

    Panels are W x H each; the atlas is 3W x H and the months strip 12W x H.
    A cell with no pixel (the ~46% of the bounding box outside the polygon,
    plus whatever the inward buffer removed) is fully transparent, so the page
    can lay a field straight onto a map without a cutout mask.

MEMORY

Everything is streamed. The embeddings come in as a read-only memmap and the
HDF5 is read in slabs, so peak RSS is set by --chunk-rows, not by the dataset.
The one place that cannot be streamed is fitting a head: sklearn needs its
training matrix resident, and at 512 features a row costs ~16 bytes per feature
once the float32 matrix, the StandardScaler copy and the float64 copy lbfgs
makes are all live. --fit-sample caps it; see inference/predict.py for the same
arithmetic.

    python experiments/kazakhstan/export_viz_raster.py \
        --pixels data/prepared/kz2025_allpx_s3.h5 \
        --cache artifacts/emb_allpx_s3.npy
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd
from PIL import Image

import train_heads as T

HEAD = "logreg_scaled"          # C=1; C=10 was withdrawn 2026-11-04
SEED = 0
GROW = [4, 5, 6, 7]             # May-August; months 1-3 and 11-12 saturate on snow
BANDS = {"B2": 0, "B3": 1, "B4": 2}

# Okabe-Ito, colourblind-safe. Index order must match `keep`, which train_heads
# derives from T.CANON, so the page's legend and these pixels cannot disagree.
PALETTE = [
    (230, 159, 0),      # wheat        orange
    (86, 180, 233),     # flax         sky blue
    (0, 158, 115),      # fallow land  bluish green
    (204, 121, 167),    # barley       reddish purple
]


# ── stage 1: per-pixel colour, streamed ─────────────────────────────────────
def pixel_colour(h5: str, chunk: int, cache: str | None = None):
    """(median RGB uint8, monthly RGB uint8) for every pixel.

    Cached to `cache` as an .npz, because this is the one pass that reads the
    whole 492 MB gzipped HDF5 and it has to be redone in full after any
    interruption. The arrays are small -- 58 MB of monthly RGB and 5 MB of
    median -- so caching them costs almost nothing and makes a restart cheap.

    Two passes. The first samples DN values to fix one 2-98 percentile stretch;
    the second applies it. One stretch for all twelve months keeps the months
    comparable, so winter clips to white -- which is the truth, not a bug:
    months 1-3 and 11-12 are 66-80% saturated on snow and February's spread
    across all pixels is 0.013, a constant token.
    """
    if cache and os.path.exists(cache):
        z = np.load(cache)
        print(f"colour from cache {cache} "
              f"({os.path.getsize(cache) / 1e6:.0f} MB, stretch DN "
              f"{z['lo']:.0f} .. {z['hi']:.0f})")
        return z["med"], z["mon"], float(z["lo"]), float(z["hi"])

    with h5py.File(h5, "r") as f:
        dset = f["images"]
        n = dset.shape[0]

        # Percentiles from a sample: at 1.6 M pixels a 200 k subsample pins the
        # 2nd and 98th percentile to well inside a DN, and a full pass just to
        # collect them would double the I/O.
        rng = np.random.default_rng(0)
        probe_rows = np.sort(rng.choice(n, min(200_000, n), replace=False))
        acc = []
        for i in range(0, len(probe_rows), chunk):
            idx = probe_rows[i:i + chunk]
            blk = dset[idx[0]:idx[-1] + 1][idx - idx[0]]
            flat = blk.reshape(len(idx), blk.shape[1], blk.shape[2])
            comp = np.median(flat[:, GROW, :], axis=1)
            acc.append(np.stack([comp[:, BANDS["B4"]], comp[:, BANDS["B3"]],
                                 comp[:, BANDS["B2"]]], axis=1))
        rgbs = np.concatenate(acc)
        lo, hi = (float(v) for v in np.percentile(rgbs, [2, 98]))
        print(f"true-colour stretch from {len(rgbs):,} sampled pixels: "
              f"DN {lo:.0f} .. {hi:.0f}")

        def stretch(a):
            out = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
            return (np.power(out, 1 / 1.6) * 255).round().astype(np.uint8)

        med = np.empty((n, 3), dtype=np.uint8)
        mon = np.empty((n, 12, 3), dtype=np.uint8)
        for i in range(0, n, chunk):
            blk = dset[i:i + chunk]
            flat = blk.reshape(blk.shape[0], blk.shape[1], blk.shape[2])
            assert flat.shape[1] == 12, flat.shape
            rgb12 = np.stack([flat[:, :, BANDS["B4"]], flat[:, :, BANDS["B3"]],
                              flat[:, :, BANDS["B2"]]], axis=2)   # (k, 12, 3)
            mon[i:i + chunk] = stretch(rgb12)
            comp = np.median(flat[:, GROW, :], axis=1)
            med[i:i + chunk] = stretch(np.stack(
                [comp[:, BANDS["B4"]], comp[:, BANDS["B3"]],
                 comp[:, BANDS["B2"]]], axis=1))
            print(f"\r  colour {min(i + chunk, n):>10,} / {n:,}",
                  end="", flush=True)
    print()
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)) or ".", exist_ok=True)
        np.savez(cache, med=med, mon=mon, lo=lo, hi=hi)
        print(f"cached colour to {cache} "
              f"({os.path.getsize(cache) / 1e6:.0f} MB)")
    return med, mon, lo, hi


# ── stage 2: the honest protocol, out-of-fold ───────────────────────────────
def out_of_fold(E, pf, used, y, g, pix_rows, rows_of, keep, fit_sample, score_chunk):
    from sklearn.model_selection import StratifiedGroupKFold

    def subsample(rows_list, labels, cap):
        """Same fraction of every field, so the field and class mix survive."""
        total = sum(len(r) for r in rows_list)
        if not cap or total <= cap:
            sel = [np.asarray(r) for r in rows_list]
        else:
            rng = np.random.default_rng(SEED)
            frac = cap / total
            sel = [rng.choice(r, max(1, int(round(len(r) * frac))), replace=False)
                   for r in rows_list]
        idx = np.concatenate(sel)
        lab = np.concatenate([np.full(len(s), labels[k])
                              for k, s in enumerate(sel)])
        order = np.argsort(idx, kind="stable")       # memmap reads in order
        return idx[order], lab[order], sum(len(s) for s in sel), total

    def score_into(S, head, rows):
        rows = np.sort(rows)
        for i in range(0, len(rows), score_chunk):
            sl = rows[i:i + score_chunk]
            S[sl] = head.scores(np.asarray(E[sl]))

    S = np.zeros((len(E), len(keep)), dtype=np.float32)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    fold_of = np.full(len(y), -1)
    for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups=g)):
        idx, lab, got, tot = subsample([pix_rows[i] for i in tr], y[tr], fit_sample)
        h = T.build(HEAD, len(keep), SEED).fit(np.ascontiguousarray(E[idx]), lab)
        score_into(S, h, np.concatenate([pix_rows[i] for i in te]))
        fold_of[te] = k
        print(f"  fold {k}: train {len(tr)} fields / {got:,} of {tot:,} px, "
              f"test {len(te)} fields")

    field_prob = T.aggregate(S, pix_rows, "mean")
    pred = field_prob.argmax(1)
    f1 = T.macro_f1(y, pred, len(keep))
    acc = 100.0 * (pred == y).mean()
    y_px = np.concatenate([np.full(len(r), y[i]) for i, r in enumerate(pix_rows)])
    px_f1 = T.macro_f1(y_px, S.argmax(1)[np.concatenate(pix_rows)], len(keep))
    print(f"\nOUT-OF-FOLD  field macro-F1 {f1:.1f}  accuracy {acc:.1f}%   "
          f"pixel macro-F1 {px_f1:.1f}")

    # The fields with embeddings but no usable label never entered training, so
    # a model fitted on all 198 labelled fields may predict them. They carry no
    # ground truth and must stay excluded from every metric above.
    extra = sorted(set(pf) - set(used["field_id"]))
    if extra:
        idx, lab, got, tot = subsample(pix_rows, y, fit_sample)
        h_all = T.build(HEAD, len(keep), SEED).fit(
            np.ascontiguousarray(E[idx]), lab)
        print(f"{len(extra)} fields without usable labels -> predicted by a head "
              f"fitted on {got:,} of {tot:,} labelled px")
        for fid in extra:
            score_into(S, h_all, rows_of[fid])
    return S, pred, fold_of, f1, acc, px_f1, extra


# ── stage 3: rasterise ──────────────────────────────────────────────────────
def field_raster(lon, lat):
    """Pixel lon/lat -> (col, row, width, height, step_lon, step_lat).

    The export lattice is regular, so the step is the median gap between
    distinct coordinates. Anything else means the input is not a census of one
    lattice and the raster would be wrong -- hence the collision check.
    """
    ulon = np.unique(np.round(lon, 7))
    ulat = np.unique(np.round(lat, 7))
    sx = float(np.median(np.diff(ulon))) if len(ulon) > 1 else 1e-4
    sy = float(np.median(np.diff(ulat))) if len(ulat) > 1 else 1e-4
    col = np.round((lon - lon.min()) / sx).astype(np.int32)
    row = np.round((lat.max() - lat) / sy).astype(np.int32)
    w, h = int(col.max()) + 1, int(row.max()) + 1
    lin = row.astype(np.int64) * w + col
    if len(np.unique(lin)) != len(lin):
        raise ValueError(f"{len(lin) - len(np.unique(lin))} pixels collide on "
                         f"the same raster cell -- the input is not a single "
                         f"regular lattice")
    return col, row, w, h, sx, sy


def paste(panels, w, h):
    """Lay panels left to right into one RGBA image."""
    atlas = np.zeros((h, w * len(panels), 4), dtype=np.uint8)
    for i, p in enumerate(panels):
        atlas[:, i * w:(i + 1) * w] = p
    return Image.fromarray(atlas, mode="RGBA")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pixels", default="data/prepared/kz2025_allpx_s3.h5")
    ap.add_argument("--cache", default="artifacts/emb_allpx_s3.npy",
                    help=".npy of per-pixel embeddings; read as a memmap")
    ap.add_argument("--outdir", default="outputs/viz_raster")
    ap.add_argument("--chunk-rows", type=int, default=50_000)
    ap.add_argument("--colour-cache", default="outputs/viz_colour.npz",
                    help="Cache the per-pixel RGB pass here. It reads the whole "
                         "gzipped HDF5, so without this an interrupted run "
                         "repeats it in full. Pass '' to disable.")
    ap.add_argument("--score-chunk", type=int, default=100_000)
    ap.add_argument("--fit-sample", type=int, default=150_000,
                    help="Cap on training rows per head. See the MEMORY note.")
    ap.add_argument("--no-months", action="store_true",
                    help="Skip the 12-month strips, which dominate the size.")
    args = ap.parse_args()

    if not os.path.exists(args.cache):
        sys.exit(f"{args.cache} not found. Build it with:\n"
                 f"  python inference/predict.py fit --pixels {args.pixels} "
                 f"--labels data/kz_labels.csv --embed-cache {args.cache} ...")

    with h5py.File(args.pixels, "r") as f:
        pf = np.array([s.decode() if isinstance(s, bytes) else str(s)
                       for s in f["meta"]["field_id"][:]])
        plon = f["meta"]["lon"][:]
        plat = f["meta"]["lat"][:]
    E = np.load(args.cache, mmap_mode="r")
    if len(E) != len(pf):
        sys.exit(f"{args.cache} has {len(E)} rows but {args.pixels} has {len(pf)}")
    print(f"{len(pf):,} pixels, {len(set(pf))} fields, embeddings {E.shape}")

    med, mon, lo, hi = pixel_colour(args.pixels, args.chunk_rows,
                                    args.colour_cache or None)

    # ── labels, geometry, grouping ──────────────────────────────────────────
    fields = pd.read_csv("data/kz_fields.csv")
    lab = pd.read_csv("data/kz_labels.csv").merge(
        fields[["field_id", "lon", "lat", "area_ha"]], on="field_id", how="left")
    lab = lab[lab["field_id"].isin(set(pf))].reset_index(drop=True)
    vc = lab["crop_en"].value_counts()
    keep = [c for c in T.CANON if vc.get(c, 0) >= 5]
    used = lab[lab["crop_en"].isin(keep)].reset_index(drop=True)
    y = used["crop_en"].map({c: i for i, c in enumerate(keep)}).to_numpy()

    bf = pd.DataFrame({"f": pf, "r": np.arange(len(pf))})
    rows_of = {k: v["r"].to_numpy() for k, v in bf.groupby("f")}
    pix_rows = [rows_of[f] for f in used["field_id"]]
    g = T.spatial_groups(used["lon"].to_numpy(), used["lat"].to_numpy(), 2.0)
    print(f"{len(y)} labelled fields, {len(np.unique(g))} clusters at 2 km")

    S, pred, fold_of, f1, acc, px_f1, extra = out_of_fold(
        E, pf, used, y, g, pix_rows, rows_of, keep,
        args.fit_sample, args.score_chunk)
    px_pred = S.argmax(1)

    # ── write one atlas per field ───────────────────────────────────────────
    os.makedirs(args.outdir, exist_ok=True)
    truth = dict(zip(used["field_id"], y))
    predmap = dict(zip(used["field_id"], pred))
    area = dict(zip(fields["field_id"], fields["area_ha"]))
    clu = dict(zip(used["field_id"], g))
    fold = dict(zip(used["field_id"], fold_of))
    pal = np.array(PALETTE, dtype=np.uint8)

    out_fields, n_bytes = [], 0
    ordered = sorted(set(pf), key=lambda s: int(s.split("_")[1]))
    for nth, fid in enumerate(ordered):
        r = rows_of[fid]
        col, row, w, h, sx, sy = field_raster(plon[r], plat[r])

        def layer(rgb):
            a = np.zeros((h, w, 4), dtype=np.uint8)
            a[row, col, :3] = rgb
            a[row, col, 3] = 255           # cells with no pixel stay transparent
            return a

        panels = [layer(med[r]), layer(pal[px_pred[r]])]
        t = truth.get(fid)
        # The true-class panel is a flat fill: ground truth is per FIELD, there
        # is no per-pixel survey. Fields without a usable label get nothing
        # rather than a misleading colour.
        panels.append(layer(np.broadcast_to(pal[t], (len(r), 3)))
                      if t is not None else np.zeros((h, w, 4), dtype=np.uint8))

        p_atlas = os.path.join(args.outdir, f"{fid}_atlas.png")
        paste(panels, w, h).save(p_atlas, optimize=True)
        n_bytes += os.path.getsize(p_atlas)

        if not args.no_months:
            p_mon = os.path.join(args.outdir, f"{fid}_months.png")
            paste([layer(mon[r, m]) for m in range(12)], w, h).save(
                p_mon, optimize=True)
            n_bytes += os.path.getsize(p_mon)

        # Half a cell outwards, so the image covers the ground its pixels do.
        out_fields.append({
            "id": fid,
            "w": w, "h": h, "n_px": int(len(r)),
            "bounds": [round(float(plon[r].min() - sx / 2), 7),
                       round(float(plat[r].min() - sy / 2), 7),
                       round(float(plon[r].max() + sx / 2), 7),
                       round(float(plat[r].max() + sy / 2), 7)],
            "area_ha": round(float(area.get(fid, float("nan"))), 1),
            "truth": int(t) if t is not None else None,
            "pred": int(predmap[fid]) if fid in predmap else int(
                np.bincount(px_pred[r], minlength=len(keep)).argmax()),
            "px_for_pred": [int(v) for v in
                            np.bincount(px_pred[r], minlength=len(keep))],
            "cluster": int(clu[fid]) if fid in clu else None,
            "fold": int(fold[fid]) if fid in fold else None,
            "labelled": fid in truth,
        })
        print(f"\r  rasterised {nth + 1:>4} / {len(ordered)}  "
              f"({n_bytes / 1e6:.1f} MB)", end="", flush=True)
    print()

    doc = {
        "classes": keep,
        "palette": ["#%02x%02x%02x" % c for c in PALETTE],
        "panels": ["median", "pred", "truth"],
        "months": None if args.no_months else
                  ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        "stretch_dn": [round(lo), round(hi)],
        "metrics": {"field_macro_f1": round(float(f1), 1),
                    "field_accuracy": round(float(acc), 1),
                    "pixel_macro_f1": round(float(px_f1), 1),
                    "n_labelled_fields": int(len(y)),
                    "n_unlabelled_fields": int(len(extra)),
                    "n_pixels": int(len(pf)),
                    "protocol": "2 km StratifiedGroupKFold(5), pixel-trained, "
                                "pooled out-of-fold, field = mean of pixel "
                                "probabilities"},
        "fields": out_fields,
    }
    p_json = os.path.join(args.outdir, "fields.json")
    with open(p_json, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    print(f"\nwrote {args.outdir}/  "
          f"{len(out_fields)} fields, {n_bytes / 1e6:.1f} MB of PNG, "
          f"fields.json {os.path.getsize(p_json) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
