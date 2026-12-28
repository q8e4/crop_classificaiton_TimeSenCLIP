#!/usr/bin/env python
"""Export the validated classification for visualisation.

Runs the honest protocol once (2 km spatially-grouped StratifiedGroupKFold(5),
pixel-trained, pooled out-of-fold) and writes, per field: the true crop, the
out-of-fold predicted crop, the polygon, and every sampled pixel with its true
colour and its own out-of-fold predicted class.

There is no raster anywhere in this project -- the encoder is 1x1 and Earth
Engine only ever returned values at sampled points. The "RGB" here is therefore
the real B4/B3/B2 reflectance of each sampled pixel, drawn at its own
coordinates: a dense point cloud, not an image.

The 17 fields that have embeddings but no usable label never entered training,
so they are predicted by a model fitted on all 198 labelled fields and marked
as having no ground truth.

    python experiments/kazakhstan/export_viz.py --pixels data/prepared/kz2025_pixels500.h5 \
        --cache outputs/emb500.npy --out outputs/viz_data.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd

import train_heads as T

HEAD = "logreg_scaled"          # C=1; C=10 was withdrawn 2026-11-04
SEED = 0
GROW = [4, 5, 6, 7]            # May-August; months 1-3 and 11-12 saturate on snow
BANDS = {"B2": 0, "B3": 1, "B4": 2}


def encode(h5, cache):
    import torch
    with h5py.File(h5, "r") as f:
        raw = f["images"][:]
        pf = np.array([s.decode() if isinstance(s, bytes) else str(s)
                       for s in f["meta"]["field_id"][:]])
        plon = f["meta"]["lon"][:]
        plat = f["meta"]["lat"][:]
    if cache and os.path.exists(cache):
        E = np.load(cache)
        assert len(E) == len(raw)
        print(f"embeddings from cache {cache}  {E.shape}")
    else:
        x = T.normalize(raw.reshape(-1, raw.shape[2], 1, 1), clamp=True
                        ).reshape(len(raw), 12, raw.shape[2], 1, 1)
        m = T.load_encoder("checkpoints/TimeSenCLIP_1x1.ckpt", device="cpu")
        ch = []
        with torch.no_grad():
            for i in range(0, len(x), 4096):
                ch.append(m.inference(torch.from_numpy(
                    np.ascontiguousarray(x[i:i + 4096]))).float())
        E = torch.cat(ch)
        E = (E / E.norm(dim=-1, keepdim=True)).numpy()
        if cache:
            # outputs/ is gitignored and no longer held open by a tracked
            # README, so a fresh clone has no such directory until something
            # creates it.
            os.makedirs(os.path.dirname(os.path.abspath(cache)) or ".",
                        exist_ok=True)
            np.save(cache, E)
    return raw, pf, plon, plat, E


def monthly_colour(raw, lo, hi):
    """True colour for every pixel in every month, as (N, 12, 3) uint8.

    One stretch for all twelve months, taken from the growing season, so the
    months are comparable to each other. Winter therefore clips to white --
    which is the truth: months 1-3 and 11-12 are 66-80 % saturated on snow,
    and February's std across all pixels is 0.013, a constant token.
    """
    flat = raw.reshape(raw.shape[0], raw.shape[1], raw.shape[2])   # (N, 12, C)
    rgb = np.stack([flat[:, :, BANDS["B4"]],
                    flat[:, :, BANDS["B3"]],
                    flat[:, :, BANDS["B2"]]], axis=2)              # (N, 12, 3)
    assert rgb.shape == (raw.shape[0], raw.shape[1], 3), rgb.shape
    out = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)
    out = np.power(out, 1 / 1.6)
    return (out * 255).round().astype(np.uint8)


def true_colour(raw):
    """Growing-season true colour per pixel, as 0-255 RGB.

    raw is (N, 12, C, 1, 1) of L2A digital numbers (reflectance x 10000).
    A percentile stretch computed over all pixels keeps the three channels on
    one scale, so colour differences between fields are real.
    """
    # Drop the trailing 1x1 spatial dims by reshape, NOT by integer indexing:
    # raw[:, GROW, :, 0, 0] mixes a list with scalar indices separated by a
    # slice, so numpy moves the list's axis to the FRONT and the result is
    # (len(GROW), C) instead of (N, C).
    flat = raw.reshape(raw.shape[0], raw.shape[1], raw.shape[2])   # (N, 12, C)
    comp = np.median(flat[:, GROW, :], axis=1)                     # (N, C)
    assert comp.shape == (raw.shape[0], raw.shape[2]), comp.shape
    rgb = np.stack([comp[:, BANDS["B4"]],
                    comp[:, BANDS["B3"]],
                    comp[:, BANDS["B2"]]], axis=1)           # R, G, B
    assert rgb.shape == (raw.shape[0], 3), rgb.shape
    lo, hi = np.percentile(rgb, [2, 98])
    print(f"true-colour stretch: DN {lo:.0f} .. {hi:.0f}")
    out = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)
    out = np.power(out, 1 / 1.6)                             # mild gamma lift
    return (out * 255).round().astype(int), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixels", default="data/prepared/kz2025_pixels500.h5")
    ap.add_argument("--cache", default="outputs/emb500.npy")
    ap.add_argument("--out", default="outputs/viz_data.json")
    args = ap.parse_args()

    raw, pf, plon, plat, E = encode(args.pixels, args.cache)
    rgb, stretch_lo, stretch_hi = true_colour(raw)
    monthly = monthly_colour(raw, stretch_lo, stretch_hi)        # (N, 12, 3) u8
    del raw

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
    print(f"{len(y)} labelled fields, {len(np.unique(g))} clusters at 2 km, "
          f"{len(pf)} pixels total")

    # ── honest protocol, folds run serially to keep memory flat ─────────────
    from sklearn.model_selection import StratifiedGroupKFold
    S = np.zeros((len(E), len(keep)), dtype=np.float32)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    fold_of = np.full(len(y), -1)
    for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups=g)):
        rtr = np.concatenate([pix_rows[i] for i in tr])
        ytr = np.concatenate([np.full(len(pix_rows[i]), y[i]) for i in tr])
        h = T.build(HEAD, len(keep), SEED).fit(E[rtr], ytr)
        rte = np.concatenate([pix_rows[i] for i in te])
        S[rte] = h.scores(E[rte])
        fold_of[te] = k
        print(f"  fold {k}: train {len(tr)} fields / {len(rtr)} px, "
              f"test {len(te)} fields")

    field_prob = T.aggregate(S, pix_rows, "mean")
    pred = field_prob.argmax(1)
    f1 = T.macro_f1(y, pred, len(keep))
    acc = 100.0 * (pred == y).mean()
    px_pred = S.argmax(1)
    y_px = np.concatenate([np.full(len(r), y[i]) for i, r in enumerate(pix_rows)])
    px_f1 = T.macro_f1(y_px, px_pred[np.concatenate(pix_rows)], len(keep))
    print(f"\nfield-level macro-F1 {f1:.1f}  accuracy {acc:.1f}%   "
          f"pixel-level macro-F1 {px_f1:.1f}")

    # ── the 17 unlabelled fields: fit on everything, predict, no truth ──────
    rall = np.concatenate(pix_rows)
    yall = np.concatenate([np.full(len(r), y[i]) for i, r in enumerate(pix_rows)])
    h_all = T.build(HEAD, len(keep), SEED).fit(E[rall], yall)
    extra = sorted(set(pf) - set(used["field_id"]))
    print(f"{len(extra)} fields without usable labels -> predicted only")
    for fid in extra:
        r = rows_of[fid]
        S[r] = h_all.scores(E[r])
    px_pred = S.argmax(1)

    # ── polygons ────────────────────────────────────────────────────────────
    with open("data/kz_fields.geojson") as fh:
        gj = json.load(fh)
    poly = {}
    for feat in gj["features"]:
        p = feat.get("properties", {})
        fid = p.get("field_id") or p.get("Id") or p.get("id")
        geom = feat["geometry"]
        rings = (geom["coordinates"] if geom["type"] == "Polygon"
                 else max(geom["coordinates"], key=lambda c: len(c[0])))
        if fid is not None:
            poly[str(fid)] = rings[0]

    # ── assemble ────────────────────────────────────────────────────────────
    truth = dict(zip(used["field_id"], y))
    predmap = dict(zip(used["field_id"], pred))
    area = dict(zip(fields["field_id"], fields["area_ha"]))
    clu = dict(zip(used["field_id"], g))
    fold = dict(zip(used["field_id"], fold_of))
    lat0 = float(np.mean(plat))
    MPD_LAT = 111320.0
    mpd_lon = 111320.0 * math.cos(math.radians(lat0))

    out_fields = []
    mon_chunks, mon_offsets, mon_at = [], [], 0
    for fid in sorted(set(pf), key=lambda s: int(s.split("_")[1])):
        r = rows_of[fid]
        # monthly RGB for this field, laid out month-major so one month of one
        # field is a contiguous slice the page can read without copying:
        #   byte = (( fieldOffset + month * nPx + pixel ) * 3) + channel
        blk = np.ascontiguousarray(monthly[r].transpose(1, 0, 2))   # (12, nPx, 3)
        mon_chunks.append(blk.tobytes())
        mon_offsets.append(mon_at)
        mon_at += blk.size
        clon, clat = float(np.mean(plon[r])), float(np.mean(plat[r]))
        dx = np.round((plon[r] - clon) * mpd_lon).astype(int)
        dy = np.round((plat[r] - clat) * MPD_LAT).astype(int)
        ring = poly.get(fid, [])
        prx = [[round((lo - clon) * mpd_lon, 1), round((la - clat) * MPD_LAT, 1)]
               for lo, la in ring]
        has = fid in truth
        rec = {
            "id": fid,
            "lon": round(clon, 6), "lat": round(clat, 6),
            "area": round(float(area.get(fid, float("nan"))), 1),
            "truth": int(truth[fid]) if has else None,
            "pred": int(predmap[fid]) if has else int(S[r].mean(0).argmax()),
            "cluster": int(clu[fid]) if has else None,
            "fold": int(fold[fid]) if has else None,
            "prob": [round(float(v), 3) for v in S[r].mean(0)],
            "ring": prx,
            "n": int(len(r)),
            "mo": int(mon_offsets[-1] // 3),      # in pixels, not bytes
            "px": {
                "dx": dx.tolist(), "dy": dy.tolist(),
                "r": rgb[r, 0].tolist(), "g": rgb[r, 1].tolist(),
                "b": rgb[r, 2].tolist(),
                "c": px_pred[r].astype(int).tolist(),
            },
        }
        out_fields.append(rec)

    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    cm = confusion_matrix(y, pred, labels=list(range(len(keep)))).tolist()
    pr, rc, fs, su = precision_recall_fscore_support(
        y, pred, labels=list(range(len(keep))), zero_division=0)

    mon_path = os.path.join(os.path.dirname(args.out), "viz_monthly.bin")
    with open(mon_path, "wb") as fh:
        for ch in mon_chunks:
            fh.write(ch)
    print(f"wrote {mon_path}  {os.path.getsize(mon_path) / 1e6:.2f} MB  "
          f"(12 months x {len(pf)} px x 3 bytes)")

    doc = {
        "classes": keep,
        "monthly": {"file": "monthly.bin", "months": 12,
                    "stretch": [round(stretch_lo), round(stretch_hi)]},
        "protocol": {
            "head": HEAD, "seed": SEED, "folds": 5,
            "grouping_km": 2.0, "clusters": int(len(np.unique(g))),
            "px_per_field": int(min(len(r) for r in pix_rows)),
            "n_labelled": int(len(y)), "n_total": int(len(set(pf))),
            "n_pixels": int(len(pf)),
        },
        "metrics": {
            "field_macro_f1": round(float(f1), 1),
            "field_accuracy": round(float(acc), 1),
            "pixel_macro_f1": round(float(px_f1), 1),
            "baseline_macro_f1": round(float(T.macro_f1(
                y, np.full(len(y), np.bincount(y).argmax()), len(keep))), 1),
            "confusion": cm,
            "precision": [round(100 * v, 1) for v in pr],
            "recall": [round(100 * v, 1) for v in rc],
            "f1": [round(100 * v, 1) for v in fs],
            "support": [int(v) for v in su],
        },
        "fields": out_fields,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    print(f"\nwrote {args.out}  {os.path.getsize(args.out) / 1e6:.1f} MB  "
          f"({len(out_fields)} fields)")


if __name__ == "__main__":
    main()
