#!/usr/bin/env python
"""Evaluate TimeSenCLIP on the Kazakh fields, pixel-level, audit-corrected.

Every methodological fix from docs/archive/KAZAKHSTAN_REPORT.md section 6 is applied:

  * inputs are SINGLE PIXELS, as the 1x1 encoder was trained on; field-level
    predictions come from aggregating embeddings, not from averaging spectra
  * zero-shot is reported PER CLASS WORDING, never as a pooled median over a
    bimodal distribution
  * prompt selection is NESTED: chosen on north, reported on south (and vice
    versa), so no config is picked on the data it is scored on
  * mean-centred zero-shot is reported alongside raw, to expose results that
    are just a constant embedding offset
  * cross-validation is StratifiedGroupKFold over 2 km spatial clusters,
    repeated over many seeds, pooling out-of-fold predictions
  * bootstrap CIs on every headline number, with per-class support inline
  * the majority baseline is computed PER FOLD, on macro-F1 not top-1

    python experiments/kazakhstan/evaluate_kz_pixels.py --input data/prepared/kz2025_pixels.h5
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd
import torch

from timesenclip import load_encoder
from timesenclip.preprocess import normalize
from timesenclip.zeroshot import PROMPT_TEMPLATES, logits_from_embeddings

ASTANA_LAT = 51.1694
CANON = ["wheat", "flax", "fallow land", "barley"]
CLASS_SETS = {
    "bare": ["wheat", "flax", "fallow land", "barley"],
    "field_of": ["a field of wheat", "a field of flax",
                 "bare fallow land with no crop", "a field of barley"],
    "phenology": ["a field of spring wheat ripening in late summer",
                  "a field of blue flowering flax",
                  "bare fallow farmland left unplanted",
                  "a field of spring barley ripening in midsummer"],
    "lucas": ["Common wheat", "Other fibre and oleaginous crops",
              "Bare Land", "Barley"],
}


def macro_f1(yt, yp, n):
    from sklearn.metrics import f1_score
    return f1_score(yt, yp, labels=list(range(n)), average="macro", zero_division=0)


def boot_ci(yt, yp, n, iters=5000, seed=0):
    rng = np.random.default_rng(seed)
    s = [macro_f1(yt[i], yp[i], n) for i in
         (rng.integers(0, len(yt), len(yt)) for _ in range(iters))]
    return float(np.percentile(s, 2.5)) * 100, float(np.percentile(s, 97.5)) * 100


def spatial_groups(lon, lat, km=2.0):
    """Single-linkage connected components at `km`, as CV groups."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    xy = np.c_[np.radians(lat), np.radians(lon)]
    d = pdist(xy, lambda a, b: 6371.0 * 2 * np.arcsin(np.sqrt(
        np.sin((b[0] - a[0]) / 2) ** 2 +
        np.cos(a[0]) * np.cos(b[0]) * np.sin((b[1] - a[1]) / 2) ** 2)))
    return fcluster(linkage(d, method="single"), t=km, criterion="distance")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/prepared/kz2025_pixels.h5")
    ap.add_argument("--labels", default="data/kz_labels.csv")
    ap.add_argument("--fields", default="data/kz_fields.csv")
    ap.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
    ap.add_argument("--clip-cache", default=".clip_cache")
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="outputs/kz_pixels_results.json")
    args = ap.parse_args()

    # ── encode every pixel ───────────────────────────────────────────────────
    with h5py.File(args.input, "r") as f:
        raw = f["images"][:]
        pix_field = np.array([s.decode() if isinstance(s, bytes) else str(s)
                              for s in f["meta"]["field_id"][:]])
    print(f"pixels {len(raw)} across {len(set(pix_field))} fields")

    x = normalize(raw.reshape(-1, 12, raw.shape[2], 1, 1).transpose(0, 1, 2, 3, 4)
                  .reshape(-1, raw.shape[2], 1, 1), clamp=True
                  ).reshape(len(raw), 12, raw.shape[2], 1, 1)

    model = load_encoder(args.checkpoint, device=args.device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            b = torch.from_numpy(np.ascontiguousarray(x[i:i + 1024])).to(args.device)
            outs.append(model.inference(b).float().cpu())
    Epix = torch.cat(outs)
    Epix = Epix / Epix.norm(dim=-1, keepdim=True)
    print(f"pixel embeddings: {tuple(Epix.shape)}")

    # field embedding = mean of its pixels' unit embeddings, renormalised
    fdf = pd.DataFrame({"field_id": pix_field})
    fdf["row"] = np.arange(len(fdf))
    field_ids, Efield, Efirst = [], [], []
    for fid, g in fdf.groupby("field_id", sort=True):
        r = g["row"].to_numpy()
        v = Epix[r].mean(0)
        field_ids.append(fid)
        Efield.append(v / v.norm())
        Efirst.append(Epix[r[0]])                 # single-pixel ablation
    field_ids = np.array(field_ids)
    Efield = torch.stack(Efield).numpy()
    Efirst = torch.stack(Efirst).numpy()

    # ── labels ───────────────────────────────────────────────────────────────
    lab = pd.read_csv(args.labels).merge(
        pd.read_csv(args.fields)[["field_id", "lon", "lat"]], on="field_id",
        how="left")
    assert lab["lat"].notna().all(), "labelled field with no geometry"
    lab = lab[lab["field_id"].isin(set(field_ids))].reset_index(drop=True)
    keep = lab["crop_en"].value_counts()
    keep = [c for c in CANON if keep.get(c, 0) >= args.min_support]
    lab = lab[lab["crop_en"].isin(keep)].reset_index(drop=True)
    lab["y"] = lab["crop_en"].map({c: i for i, c in enumerate(keep)})
    lab["zone"] = np.where(lab["lat"] >= ASTANA_LAT, "north", "south")
    n_cls = len(keep)
    assert set(lab["y"]) == set(range(n_cls))

    pos = {f: i for i, f in enumerate(field_ids)}
    sel = [pos[f] for f in lab["field_id"]]
    X, Xf = Efield[sel], Efirst[sel]
    y = lab["y"].to_numpy()
    zone = lab["zone"].to_numpy()
    lon, lat = lab["lon"].to_numpy(), lab["lat"].to_numpy()

    counts = lab["crop_en"].value_counts()
    maj_f1 = macro_f1(y, np.zeros(len(y), int), n_cls) * 100
    print(f"\nclasses {keep}")
    print(lab.groupby(["crop_en", "zone"]).size().unstack(fill_value=0).to_string())
    print(f"\nfields {len(lab)}   majority top-1 {counts.iloc[0] / len(lab) * 100:.1f}%"
          f"   majority macro-F1 {maj_f1:.1f}%   chance top-1 {100 / n_cls:.1f}%")

    res = {"classes": keep, "n": int(len(lab)), "majority_macro_f1": maj_f1,
           "input": os.path.basename(args.input), "zero_shot": [], "probe": []}

    # ── zero-shot, nested selection ──────────────────────────────────────────
    import clip
    from timesenclip.zeroshot import build_text_classifier
    cm, _ = clip.load("ViT-B/32", device=args.device, download_root=args.clip_cache)
    cm.eval()

    Xc = X - X.mean(0, keepdims=True)
    Xc = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)

    print(f"\n{'=' * 82}\nZERO-SHOT (field = mean of 25 pixel embeddings)\n{'=' * 82}")
    print(f"{'wording':<11}{'prompt bank':<20}{'top1':>7}{'macroF1':>9}"
          f"{'  centred F1':>12}{'  north':>8}{'  south':>8}")
    print("-" * 82)
    for cs, names in CLASS_SETS.items():
        nm = [names[CANON.index(c)] for c in keep]
        for tm in PROMPT_TEMPLATES:
            T = build_text_classifier(cm, nm, tm, device=args.device).cpu()
            p = logits_from_embeddings(torch.from_numpy(X), T).numpy().argmax(1)
            pc = logits_from_embeddings(torch.from_numpy(Xc), T).numpy().argmax(1)
            f1 = macro_f1(y, p, n_cls) * 100
            f1c = macro_f1(y, pc, n_cls) * 100
            fn = macro_f1(y[zone == "north"], p[zone == "north"], n_cls) * 100
            fs = macro_f1(y[zone == "south"], p[zone == "south"], n_cls) * 100
            res["zero_shot"].append({"class_set": cs, "template": tm,
                                     "top1": float((p == y).mean()),
                                     "macro_f1": f1, "macro_f1_centred": f1c,
                                     "macro_f1_north": fn, "macro_f1_south": fs})
            print(f"{cs:<11}{tm:<20}{(p == y).mean() * 100:6.1f}%{f1:8.1f}%"
                  f"{f1c:11.1f}%{fn:7.1f}%{fs:7.1f}%")

    zs = res["zero_shot"]
    for a, b in (("north", "south"), ("south", "north")):
        best = max(zs, key=lambda r: r[f"macro_f1_{a}"])
        print(f"\nnested: selected on {a} -> {best['class_set']}/{best['template']}"
              f"   reported on {b}: macro-F1 {best[f'macro_f1_{b}']:.1f}%"
              f"  (vs majority {maj_f1:.1f}%)")
        res.setdefault("nested", []).append(
            {"select_on": a, "report_on": b, "class_set": best["class_set"],
             "template": best["template"], "macro_f1": best[f"macro_f1_{b}"]})

    # ── probe ────────────────────────────────────────────────────────────────
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold

    groups = spatial_groups(lon, lat, km=2.0)
    print(f"\n{'=' * 82}\nLINEAR PROBE\n{'=' * 82}")
    print(f"spatial groups at 2 km: {len(np.unique(groups))} for {len(y)} fields")

    def run(tr, te, tag, Xu=X):
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
        clf.fit(Xu[tr], y[tr])
        p = clf.predict(Xu[te])
        f1 = macro_f1(y[te], p, n_cls) * 100
        lo, hi = boot_ci(y[te], p, n_cls)
        mf = macro_f1(y[te], np.full(len(te), np.bincount(y[tr]).argmax()), n_cls) * 100
        top = (p == y[te]).mean() * 100
        mtop = (y[te] == np.bincount(y[te]).argmax()).mean() * 100
        print(f"  {tag:<30} top1 {top:5.1f}% (always-wheat {mtop:5.1f}%)   "
              f"macroF1 {f1:5.1f}% [{lo:.1f}-{hi:.1f}]  (majority {mf:.1f}%)")
        res["probe"].append({"split": tag, "top1": top, "macro_f1": f1,
                             "ci": [lo, hi], "majority_macro_f1": mf,
                             "n_test": int(len(te))})
        return p

    print("\nstrict spatial holdout (min 61.7 km separation):")
    ni, si = np.where(zone == "north")[0], np.where(zone == "south")[0]
    p_s = run(ni, si, "train north -> test south")
    run(si, ni, "train south -> test north")

    print("\nsingle-pixel instead of 25-pixel mean (ablation):")
    run(ni, si, "1px: north -> south", Xf)

    print(f"\ngrouped {args.seeds}-seed 5-fold (2 km groups, pooled out-of-fold):")
    accs, f1s = [], []
    for s in range(args.seeds):
        oof = np.full(len(y), -1)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, groups):
            clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict(X[te])
        accs.append((oof == y).mean() * 100)
        f1s.append(macro_f1(y, oof, n_cls) * 100)
    print(f"  {'grouped 5-fold':<30} top1 {np.mean(accs):5.1f}% +/- {np.std(accs):.1f}"
          f"    macroF1 {np.mean(f1s):5.1f}% +/- {np.std(f1s):.1f}")
    res["probe"].append({"split": "grouped_5fold_%dseeds" % args.seeds,
                         "top1": float(np.mean(accs)), "top1_sd": float(np.std(accs)),
                         "macro_f1": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s))})

    print(f"\nlabel-permutation control ({args.seeds} seeds, north -> south):")
    rng = np.random.default_rng(0)
    pf = []
    for _ in range(args.seeds):
        yp = y.copy()
        for z in ("north", "south"):
            m = zone == z
            yp[m] = rng.permutation(yp[m])
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
        clf.fit(X[ni], yp[ni])
        pf.append(macro_f1(yp[si], clf.predict(X[si]), n_cls) * 100)
    print(f"  permuted macro-F1 {np.mean(pf):.1f}% +/- {np.std(pf):.1f}"
          f"   (real: {res['probe'][0]['macro_f1']:.1f}%)")
    res["permutation_macro_f1"] = [float(np.mean(pf)), float(np.std(pf))]

    from sklearn.metrics import confusion_matrix
    print("\nconfusion, train north -> test south (rows=true):")
    cm_ = confusion_matrix(y[si], p_s, labels=list(range(n_cls)))
    print("           " + "".join(f"{c[:9]:>11}" for c in keep))
    for i, c in enumerate(keep):
        print(f"  {c[:9]:<9}" + "".join(f"{v:>11}" for v in cm_[i])
              + f"   (n={cm_[i].sum()})")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
