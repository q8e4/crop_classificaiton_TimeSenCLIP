#!/usr/bin/env python
"""Full metrics (macro-F1, accuracy, per-class P/R/F1, confusion) for the
candidate heads, under the honest protocol only.

Protocol: pixel embeddings from the frozen encoder, StratifiedGroupKFold(5)
over 67 two-km spatial clusters, 10 seeds, pooled out-of-fold, field-level
prediction by averaging a field's probability vectors.

    HEAD_JOBS=4 python experiments/kazakhstan/final_metrics.py

    # the 500-px dataset, only the metric-reshaping heads and their reference
    HEAD_JOBS=4 python experiments/kazakhstan/final_metrics.py \
        --input data/prepared/kz2025_pixels500.h5 --seeds 10 \
        --heads logreg_scaled,logreg_wfwhiten,lda_shrinkage
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd

import train_heads as T

CAND = [
    ("logreg", "field", "deployed probe (kz_probe.joblib)"),
    ("logreg", "pixel", "pixel-trained, unscaled"),
    ("logreg_scaled", "pixel", "pixel-trained + StandardScaler, C=1"),
    ("logreg_scaled_C10", "pixel", "pixel-trained + StandardScaler, C=10"),
    # Metric reshaping. These are the comparison that matters for the
    # whitening/LDA question: all three see the same embeddings, the same
    # folds and the same seeds, so a difference between them is a difference
    # in how the space is measured, not in what the encoder produced.
    ("logreg_wfwhiten", "pixel", "within-field whitened, C=1"),
    ("logreg_wfwhiten_C10", "pixel", "within-field whitened, C=10"),
    ("lda_shrinkage", "pixel", "LDA, lsqr + automatic shrinkage"),
]


def stack():
    """The library versions this run actually used.

    Recorded in every result file because reading a number off disk months
    later is otherwise guesswork. The December 2026 archive took a day to
    explain: identical code and identical data, but scikit-learn 1.5.2 split
    the folds differently from 1.9.1 and the reported macro-F1 was 7.5 points
    lower for it. Nothing in the JSON said which version had written it.
    """
    import importlib.metadata as md
    import sys
    out = {"python": sys.version.split()[0]}
    for pkg in ("torch", "numpy", "scipy", "scikit-learn", "pandas", "h5py",
                "einops", "joblib"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def load(path):
    with h5py.File(path, "r") as f:
        raw = f["images"][:]
        pf = np.array([s.decode() if isinstance(s, bytes) else str(s)
                       for s in f["meta"]["field_id"][:]])
    x = T.normalize(raw.reshape(-1, raw.shape[2], 1, 1), clamp=True
                    ).reshape(len(raw), 12, raw.shape[2], 1, 1)
    import torch
    m = T.load_encoder("checkpoints/TimeSenCLIP_1x1.ckpt", device="cpu")
    ch = []
    with torch.no_grad():
        for i in range(0, len(x), 2048):
            ch.append(m.inference(
                torch.from_numpy(np.ascontiguousarray(x[i:i + 2048]))).float())
    E = torch.cat(ch)
    E = (E / E.norm(dim=-1, keepdim=True)).numpy()

    lab = pd.read_csv("data/kz_labels.csv").merge(
        pd.read_csv("data/kz_fields.csv")[["field_id", "lon", "lat"]],
        on="field_id", how="left")
    lab = lab[lab["field_id"].isin(set(pf))].reset_index(drop=True)
    vc = lab["crop_en"].value_counts()
    keep = [c for c in T.CANON if vc.get(c, 0) >= 5]
    lab = lab[lab["crop_en"].isin(keep)].reset_index(drop=True)
    lab["y"] = lab["crop_en"].map({c: i for i, c in enumerate(keep)})
    bf = pd.DataFrame({"f": pf, "r": np.arange(len(pf))})
    rows_of = {k: v["r"].to_numpy() for k, v in bf.groupby("f")}
    pix_rows = [rows_of[f] for f in lab["field_id"]]
    g = T.spatial_groups(lab["lon"].to_numpy(), lab["lat"].to_numpy(), 2.0)
    return (E, T.field_means(E, pix_rows), lab["y"].to_numpy(), pix_rows, g,
            keep, lab["lat"].to_numpy())


def report(tag, desc, y, p, classes):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    n = len(classes)
    f1 = T.macro_f1(y, p, n)
    acc = 100.0 * (p == y).mean()
    lo, hi = T.boot_ci(y, p, n)
    pr, rc, fs, su = precision_recall_fscore_support(
        y, p, labels=list(range(n)), zero_division=0)
    print(f"\n{tag}  --  {desc}")
    print(f"  macro-F1 {f1:.1f}  [95% CI {lo:.1f}-{hi:.1f}]     accuracy {acc:.1f}%")
    print(f"  {'class':<13}{'n':>5}{'precision':>11}{'recall':>9}{'F1':>8}")
    for i, c in enumerate(classes):
        print(f"  {c:<13}{su[i]:>5}{100 * pr[i]:>10.1f}%{100 * rc[i]:>8.1f}%"
              f"{100 * fs[i]:>7.1f}%")
    print("  confusion (rows = true, cols = predicted):")
    cm = confusion_matrix(y, p, labels=list(range(n)))
    print("    " + "".join(f"{c[:7]:>9}" for c in classes))
    for i, c in enumerate(classes):
        print(f"  {c[:11]:<12}" + "".join(f"{v:>9d}" for v in cm[i]))
    return {"macro_f1": f1, "accuracy": acc, "ci95": [lo, hi],
            "recall": [round(100 * v, 1) for v in rc],
            "precision": [round(100 * v, 1) for v in pr],
            "f1": [round(100 * v, 1) for v in fs]}


def permutation_control(args, cand, E, Ef, y, pix_rows, g, zone, n, classes,
                        out, baseline_f1):
    """Refit the whole pipeline on labels that have been shuffled among fields.

    The question this answers is not "is the model good" but "can this
    pipeline manufacture a score out of nothing".  Every number in the
    repository shares one code path -- pixel fit, pooled out-of-fold scores,
    per-field probability averaging, argmax -- and a leak anywhere in it (a
    test field's label reaching a training fold, a scaler fitted on all rows,
    an aggregation that peeks) would lift *every* number together and stay
    invisible in any comparison between heads.  Breaking the only real link,
    embedding to crop, and re-running the code unchanged is the one check
    that separates signal from plumbing.

    Labels are permuted *within* a zone, not globally, so the coarse
    north/south class composition survives the shuffle: the null keeps
    whatever a classifier could earn from geography alone and removes only
    the crop identity of the individual field.  That is the conservative
    choice; a global shuffle would be easier to beat.

    Expected result, written down before the run so it cannot be
    rationalised afterwards: a field's label is now independent of its
    pixels, so the best available strategy is to answer with the majority
    class, and the permuted macro-F1 should land at the always-wheat
    baseline (22.4 on these 198 fields) or below -- never near the real
    score.  A permuted score above the baseline by more than the draw-to-draw
    spread means the pipeline scores without a signal, and every headline
    number in the repository is then suspect.
    """
    if args.permute_head:
        pname, _, punit = args.permute_head.partition("/")
        punit = punit or "pixel"
    else:
        pname, punit = cand[-1][0], cand[-1][1]
    key = pname + "/" + punit
    real = out.get(key, {}).get("macro_f1_10seed_mean")

    print("\n" + "=" * 62)
    print("LABEL-PERMUTATION CONTROL")
    print("=" * 62)
    print(f"  config         {key}")
    print(f"  draws          {args.permute} (one fresh shuffle and one fold "
          f"split each)")
    print("  shuffled within zones: " + ", ".join(
        f"{z}={int((zone == z).sum())} fields" for z in np.unique(zone)))
    print(f"  always-wheat baseline macro-F1  {baseline_f1:.1f}")
    if real is not None:
        print(f"  real labels, {args.seeds}-seed mean  {real:.1f}")
    print("  expectation: permuted ~= baseline; a permuted score well above "
          "it means the pipeline leaks.\n")

    rng = np.random.default_rng(12345)
    draws = []
    for i in range(args.permute):
        yp = y.copy()
        for z in np.unique(zone):
            m = zone == z
            yp[m] = rng.permutation(yp[m])
        moved = float(100.0 * (yp != y).mean())
        r = T.run_cv(name=pname, X_pix=E, X_fld=Ef, y=yp, pix_rows=pix_rows,
                     groups=g, n_cls=n, seeds=[i], unit=punit,
                     protocol="spatial", folds=5)
        v = float(r["field_mean"][0])
        draws.append(v)
        print(f"  draw {i:>2}  seed {i}  labels moved {moved:5.1f}pc  "
              f"macro-F1 {v:5.1f}", flush=True)

    mu, sd = float(np.mean(draws)), float(np.std(draws))
    print(f"\n  permuted: {mu:.1f} +-{sd:.1f}   "
          f"(min {min(draws):.1f}, max {max(draws):.1f})")
    print(f"  baseline: {baseline_f1:.1f}")
    gap = None
    if real is not None:
        gap = real - mu
        print(f"  real:     {real:.1f}")
        print(f"  gap real - permuted = {gap:.1f} points")
    ok = mu <= baseline_f1 + 2 * max(sd, 0.5)
    verdict = ("PASS -- permuted score sits at the majority baseline, the "
               "pipeline earns nothing without a real label"
               if ok else
               "FAIL -- permuted labels still score above the baseline; the "
               "pipeline scores without a signal")
    print(f"  {verdict}")
    return {"config": key, "draws": args.permute,
            "baseline_macro_f1": baseline_f1, "real_macro_f1": real,
            "permuted_mean": mu, "permuted_std": sd, "gap": gap,
            "permuted_runs": draws, "pass": bool(ok), "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/prepared/kz2025_pixels.h5")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--heads", default="",
                    help="comma-separated subset of CAND names; default all")
    ap.add_argument("--out", default="outputs/final_metrics.json")
    ap.add_argument("--skip-binary", action="store_true")
    ap.add_argument("--permute", type=int, default=0, metavar="N",
                    help="run the label-permutation control with N draws "
                         "(0 = skip). Each draw reshuffles crop labels among "
                         "fields within a zone and re-runs the whole CV.")
    ap.add_argument("--permute-head", default="",
                    help="head for the permutation control, as name/unit; "
                         "default: the last head in --heads")
    args = ap.parse_args()

    cand = CAND
    if args.heads:
        want = [h.strip() for h in args.heads.split(",") if h.strip()]
        unknown = set(want) - {c[0] for c in CAND}
        if unknown:
            ap.error(f"unknown head(s): {sorted(unknown)}; "
                     f"CAND has {sorted({c[0] for c in CAND})}")
        cand = [c for c in CAND if c[0] in want]

    E, Ef, y, pix_rows, g, classes, lat = load(args.input)
    zone = np.where(lat >= T.ASTANA_LAT, "north", "south")
    n = len(classes)
    seeds = list(range(args.seeds))
    print(f"input {args.input}")
    print("stack: " + ", ".join(f"{k} {v}" for k, v in stack().items()))
    print(f"{len(y)} fields, {sum(len(r) for r in pix_rows)} pixels, "
          f"{len(np.unique(g))} clusters, {len(seeds)} seeds, "
          f"N_JOBS={T.N_JOBS}")
    print(f"support: " + ", ".join(
        f"{c}={int((y == i).sum())}" for i, c in enumerate(classes)))
    maj = np.bincount(y).argmax()
    base = report("BASELINE always-wheat", "majority class", y,
                  np.full(len(y), maj), classes)

    out = {}
    for name, unit, desc in cand:
        r = T.run_cv(name=name, X_pix=E, X_fld=Ef, y=y, pix_rows=pix_rows,
                     groups=g, n_cls=n, seeds=seeds, unit=unit,
                     protocol="spatial", folds=5)
        p = r.pop("_last_pred")
        m = report(f"{name} / {unit}", desc, y, p, classes)
        m["macro_f1_10seed_mean"] = r["field_mean"][0]
        m["macro_f1_10seed_std"] = r["field_mean"][1]
        print(f"  (10-seed mean macro-F1 {r['field_mean'][0]:.1f} "
              f"+-{r['field_mean'][1]:.1f}; the block above is one seed)")
        out[f"{name}/{unit}"] = m

    if args.permute:
        out["permutation"] = permutation_control(
            args, cand, E, Ef, y, pix_rows, g, zone, n, classes, out,
            base["macro_f1"])

    # binary wheat vs other
    binary = () if args.skip_binary else (("logreg_scaled", "pixel"),
                                          ("logreg_scaled_C10", "pixel"))
    if binary:
        print("\n" + "=" * 62 + "\nWHEAT vs OTHER\n" + "=" * 62)
    yb = (y != classes.index("wheat")).astype(int)
    bc = ["wheat", "other"]
    if binary:
        report("BASELINE always-wheat", "majority class", yb,
               np.zeros(len(yb), int), bc)
    for name, unit in binary:
        r = T.run_cv(name=name, X_pix=E, X_fld=Ef, y=yb, pix_rows=pix_rows,
                     groups=g, n_cls=2, seeds=seeds, unit=unit,
                     protocol="spatial", folds=5)
        p = r.pop("_last_pred")
        m = report(f"{name} / {unit}", "binary", yb, p, bc)
        m["macro_f1_10seed_mean"] = r["field_mean"][0]
        m["macro_f1_10seed_std"] = r["field_mean"][1]
        print(f"  (10-seed mean macro-F1 {r['field_mean'][0]:.1f} "
              f"+-{r['field_mean'][1]:.1f})")
        out[f"binary:{name}/{unit}"] = m

    import json
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"classes": classes, "input": args.input,
                   "n_seeds": len(seeds), "stack": stack(),
                   "results": out}, f, indent=2, default=float)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
