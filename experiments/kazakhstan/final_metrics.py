#!/usr/bin/env python
"""Full metrics (macro-F1, accuracy, per-class P/R/F1, confusion) for the
candidate heads, under the honest protocol only.

Protocol: pixel embeddings from the frozen encoder, StratifiedGroupKFold(5)
over 67 two-km spatial clusters, 10 seeds, pooled out-of-fold, field-level
prediction by averaging a field's 25 probability vectors.

    HEAD_JOBS=4 python experiments/kazakhstan/final_metrics.py
"""
from __future__ import annotations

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
]


def load():
    with h5py.File("data/prepared/kz2025_pixels.h5", "r") as f:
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
    return E, T.field_means(E, pix_rows), lab["y"].to_numpy(), pix_rows, g, keep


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


def main():
    E, Ef, y, pix_rows, g, classes = load()
    n = len(classes)
    seeds = list(range(10))
    print(f"{len(y)} fields, {sum(len(r) for r in pix_rows)} pixels, "
          f"{len(np.unique(g))} clusters, N_JOBS={T.N_JOBS}")
    print(f"support: " + ", ".join(
        f"{c}={int((y == i).sum())}" for i, c in enumerate(classes)))
    maj = np.bincount(y).argmax()
    report("BASELINE always-wheat", "majority class", y,
           np.full(len(y), maj), classes)

    out = {}
    for name, unit, desc in CAND:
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

    # binary wheat vs other
    print("\n" + "=" * 62 + "\nWHEAT vs OTHER\n" + "=" * 62)
    yb = (y != classes.index("wheat")).astype(int)
    bc = ["wheat", "other"]
    report("BASELINE always-wheat", "majority class", yb,
           np.zeros(len(yb), int), bc)
    for name, unit in (("logreg_scaled", "pixel"), ("logreg_scaled_C10", "pixel")):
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
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/final_metrics.json", "w") as f:
        json.dump({"classes": classes, "results": out}, f, indent=2,
                  default=float)
    print("\nwrote outputs/final_metrics.json")


if __name__ == "__main__":
    main()
