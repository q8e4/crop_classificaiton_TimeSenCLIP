#!/usr/bin/env python
"""Deployable Kazakh crop classifier: TimeSenCLIP encoder + linear probe.

No CLIP, no prompts, no text. The encoder is frozen; only a 2,052-parameter
linear layer is fitted from your labels.

    # train once
    python experiments/kazakhstan/crop_predictor.py fit \
        --pixels data/prepared/kz2025_pixels.h5 \
        --labels data/kz_labels.csv \
        --model  artifacts/kz_probe.joblib

    # predict on new fields
    python experiments/kazakhstan/crop_predictor.py predict \
        --pixels data/prepared/new_fields.h5 \
        --model  artifacts/kz_probe.joblib \
        --out    outputs/predictions.csv

Expected performance (198 fields, 61.7 km spatial holdout):
    macro-F1 ~55%   vs 22.4% for always-guessing-wheat
    +13.7 points over the same classifier on raw spectra
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd
import torch

from timesenclip import load_encoder
from timesenclip.preprocess import normalize

CLASSES = ["wheat", "flax", "fallow land", "barley"]


def embed_fields(pixels_h5: str, checkpoint: str, device: str = "cpu"):
    """pixel HDF5 -> (field_ids, field embeddings).

    Each pixel is encoded independently (the model is 1x1), then a field's
    unit embeddings are averaged and renormalised. Averaging AFTER the encoder
    matters: averaging spectra first costs ~7 macro-F1 points, and averaging a
    whole 265 ha polygon costs far more.
    """
    with h5py.File(pixels_h5, "r") as f:
        raw = f["images"][:]
        pix_field = np.array([s.decode() if isinstance(s, bytes) else str(s)
                              for s in f["meta"]["field_id"][:]])

    n_bands = raw.shape[2]
    x = normalize(raw.reshape(-1, n_bands, 1, 1), clamp=True
                  ).reshape(len(raw), 12, n_bands, 1, 1)

    model = load_encoder(checkpoint, device=device, spectral_bands=n_bands)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            b = torch.from_numpy(np.ascontiguousarray(x[i:i + 1024])).to(device)
            chunks.append(model.inference(b).float().cpu())
    E = torch.cat(chunks)
    E = E / E.norm(dim=-1, keepdim=True)

    rows = pd.DataFrame({"f": pix_field, "r": np.arange(len(pix_field))})
    ids, vecs, npix = [], [], []
    for fid, g in rows.groupby("f", sort=True):
        v = E[g["r"].to_numpy()].mean(0)
        ids.append(fid)
        vecs.append((v / v.norm()).numpy())
        npix.append(len(g))
    return np.array(ids), np.stack(vecs), np.array(npix)


def cmd_fit(args) -> None:
    from joblib import dump
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report

    ids, X, npix = embed_fields(args.pixels, args.checkpoint, args.device)
    print(f"embedded {len(ids)} fields ({npix.min()}-{npix.max()} pixels each)")

    lab = pd.read_csv(args.labels)
    idx = {c: i for i, c in enumerate(CLASSES)}
    ymap = {r.field_id: idx[r.crop_en] for r in lab.itertuples()
            if r.crop_en in idx}
    keep = np.array([f in ymap for f in ids])
    if not keep.any():
        sys.exit("No labelled field matched the HDF5 keys.")
    Xt, y = X[keep], np.array([ymap[f] for f in ids[keep]])
    print(f"training on {len(y)} labelled fields: "
          + ", ".join(f"{CLASSES[i]}={int((y == i).sum())}" for i in range(4)))

    # class_weight='balanced' trades top-1 accuracy for minority recall. With
    # 81% wheat this is the right call, but it means top-1 will sit BELOW the
    # always-wheat baseline by design. Judge on macro-F1.
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
    clf.fit(Xt, y)

    print("\nin-sample report (optimistic -- see docs/archive/KAZAKHSTAN_REPORT_V2.md "
          "for held-out numbers):")
    print(classification_report(y, clf.predict(Xt), labels=list(range(4)),
                                target_names=CLASSES, zero_division=0, digits=3))

    os.makedirs(os.path.dirname(os.path.abspath(args.model)) or ".", exist_ok=True)
    dump({"clf": clf, "classes": CLASSES, "n_train": int(len(y))}, args.model)
    print(f"Wrote {args.model}  ({os.path.getsize(args.model) / 1024:.0f} KB)")


def cmd_predict(args) -> None:
    from joblib import load

    bundle = load(args.model)
    clf, classes = bundle["clf"], bundle["classes"]

    ids, X, npix = embed_fields(args.pixels, args.checkpoint, args.device)
    proba = clf.predict_proba(X)
    pred = proba.argmax(1)

    out = pd.DataFrame({
        "field_id": ids,
        "pred_class": [classes[i] for i in pred],
        "confidence": proba.max(1).round(4),
        "n_pixels": npix,
    })
    for i, c in enumerate(classes):
        out[f"p_{c.replace(' ', '_')}"] = proba[:, i].round(4)

    if args.labels and os.path.exists(args.labels):
        lab = pd.read_csv(args.labels)[["field_id", "crop_en"]]
        out = out.merge(lab, on="field_id", how="left")
        # Only score fields whose true crop is one the model was trained on --
        # kz_labels.csv also carries rare classes that were excluded (n<5).
        m = out["crop_en"].isin(classes)
        n_other = int(out["crop_en"].notna().sum() - m.sum())
        if n_other:
            print(f"  ({n_other} labelled fields are in classes the model does "
                  f"not predict -- excluded from scoring)")
        if m.any():
            out.loc[m, "correct"] = (out.loc[m, "pred_class"]
                                     == out.loc[m, "crop_en"])
            from sklearn.metrics import f1_score
            yt = np.array([classes.index(c) for c in out.loc[m, "crop_en"]])
            yp = np.array([classes.index(c) for c in out.loc[m, "pred_class"]])
            print(f"\nscored on {int(m.sum())} labelled fields:")
            print(f"  accuracy {100 * (yt == yp).mean():.1f}%   macro-F1 "
                  f"{100 * f1_score(yt, yp, labels=list(range(len(classes))), average='macro', zero_division=0):.1f}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\n{len(out)} fields -> {args.out}")
    print(out["pred_class"].value_counts().to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--pixels", required=True,
                       help="HDF5 from inference/prepare/make_pixel_dataset.py")
        p.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
        p.add_argument("--model", default="artifacts/kz_probe.joblib")
        p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
        if name == "fit":
            p.add_argument("--labels", required=True)
        else:
            p.add_argument("--out", default="outputs/predictions.csv")
            p.add_argument("--labels", default=None,
                           help="Optional, to score the predictions.")
    args = ap.parse_args()
    (cmd_fit if args.cmd == "fit" else cmd_predict)(args)


if __name__ == "__main__":
    main()
