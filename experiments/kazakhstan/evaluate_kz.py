#!/usr/bin/env python
"""Evaluate TimeSenCLIP on the Kazakhstan field dataset.

Encodes each field once, then scores:
  1. zero-shot, across several candidate class-name wordings x prompt banks
  2. a supervised linear probe on the same embeddings, with north/south
     SPATIAL cross-validation (train on one cluster, test on the other)

Everything is reported against the majority-class baseline, because the label
set is 79% wheat and plain top-1 accuracy is close to meaningless here.

    python experiments/kazakhstan/evaluate_kz.py --input data/prepared/kz2025_nosnow.h5
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from timesenclip import load_encoder
from timesenclip.datasets import Sen4Map1x1Dataset, collate
from timesenclip.zeroshot import PROMPT_TEMPLATES, logits_from_embeddings

ASTANA_LAT = 51.1694

# Candidate wordings for the same four crops. Zero-shot performance is very
# sensitive to phrasing, so this is a real experimental knob, not decoration.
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
CANON = ["wheat", "flax", "fallow land", "barley"]


def macro_f1(y_true, y_pred, n):
    from sklearn.metrics import f1_score
    return f1_score(y_true, y_pred, labels=list(range(n)),
                    average="macro", zero_division=0)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--labels", default="data/kz_labels.csv")
    ap.add_argument("--fields", default="data/kz_fields.csv")
    ap.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
    ap.add_argument("--clip-cache", default=".clip_cache")
    ap.add_argument("--min-support", type=int, default=5,
                    help="Drop classes with fewer labelled fields than this.")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="outputs/kz_results.json")
    args = ap.parse_args()

    # ── labels + geography ───────────────────────────────────────────────────
    lab = pd.read_csv(args.labels)
    geo = pd.read_csv(args.fields)[["field_id", "lon", "lat", "area_ha"]]
    lab = lab.merge(geo, on="field_id", how="left")
    if lab["lat"].isna().any():
        bad = lab.loc[lab["lat"].isna(), "field_id"].tolist()
        sys.exit(f"{len(bad)} labelled fields have no geometry: {bad[:5]}. "
                 "A NaN latitude would silently be assigned to the south zone.")
    lab["zone"] = np.where(lab["lat"] >= ASTANA_LAT, "north", "south")

    # Drop fields absent from the HDF5 BEFORE deriving classes and baselines --
    # otherwise the printed baseline describes a different set than the one
    # evaluated, and a class wiped out by the drop still contributes a
    # guaranteed 0.0 F1 to every macro-F1.
    ds = Sen4Map1x1Dataset(args.input)
    present = set(ds.keys)
    missing = sorted(set(lab["field_id"]) - present)
    if missing:
        print(f"  !! {len(missing)} labelled fields absent from the HDF5 "
              f"(dropped before computing baselines): {missing[:5]}")
        lab = lab[lab["field_id"].isin(present)].reset_index(drop=True)

    keep = lab["crop_en"].value_counts()
    keep = keep[keep >= args.min_support].index.tolist()
    keep = [c for c in CANON if c in keep]
    lab = lab[lab["crop_en"].isin(keep)].reset_index(drop=True)
    cls_idx = {c: i for i, c in enumerate(keep)}
    lab["y"] = lab["crop_en"].map(cls_idx)

    n_cls = len(keep)
    assert set(lab["y"].unique()) == set(range(n_cls)), "empty class in `keep`"
    print(f"Classes kept (support >= {args.min_support}): {keep}")
    print(lab.groupby(["crop_en", "zone"]).size().unstack(fill_value=0).to_string())

    counts = lab["crop_en"].value_counts()
    majority = counts.iloc[0] / len(lab)
    print(f"\nfields {len(lab)}   majority baseline {majority * 100:.1f}% "
          f"('{counts.index[0]}')   chance {100 / n_cls:.1f}%")
    print(f"majority-class macro-F1 baseline: "
          f"{macro_f1(lab['y'], np.zeros(len(lab), int), n_cls) * 100:.1f}%")

    model = load_encoder(args.checkpoint, device=args.device)
    loader = DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate)
    embs, ids = [], []
    with torch.no_grad():
        for b in loader:
            embs.append(model.inference(b["image"].to(args.device)).float().cpu())
            ids += list(b["im_id"])
    E = torch.cat(embs)
    E = E / E.norm(dim=-1, keepdim=True)
    row = {k: i for i, k in enumerate(ids)}
    X = E[[row[f] for f in lab["field_id"]]].numpy()
    y = lab["y"].to_numpy()
    zone = lab["zone"].to_numpy()
    print(f"\nembeddings: {X.shape}")

    results = {"classes": keep, "n": len(lab),
               "majority_baseline": float(majority),
               "input": os.path.basename(args.input), "zero_shot": [], "probe": []}

    # ── zero-shot ────────────────────────────────────────────────────────────
    import clip
    clip_model, _ = clip.load("ViT-B/32", device=args.device,
                              download_root=args.clip_cache)
    clip_model.eval()
    from timesenclip.zeroshot import build_text_classifier

    print(f"\n{'=' * 78}\nZERO-SHOT\n{'=' * 78}")
    print(f"{'class wording':<12}{'prompt bank':<20}{'top1':>8}{'macroF1':>9}"
          f"{'north':>8}{'south':>8}")
    print("-" * 78)
    for cs_name, names in CLASS_SETS.items():
        names = [names[CANON.index(c)] for c in keep]
        for tmpl in PROMPT_TEMPLATES:
            T = build_text_classifier(clip_model, names, tmpl, device=args.device)
            lg = logits_from_embeddings(torch.from_numpy(X), T.cpu()).numpy()
            pred = lg.argmax(1)
            acc = float((pred == y).mean())
            f1 = macro_f1(y, pred, n_cls)
            an = float((pred[zone == "north"] == y[zone == "north"]).mean())
            as_ = float((pred[zone == "south"] == y[zone == "south"]).mean())
            results["zero_shot"].append(
                {"class_set": cs_name, "template": tmpl, "top1": acc,
                 "macro_f1": f1, "top1_north": an, "top1_south": as_})
            print(f"{cs_name:<12}{tmpl:<20}{acc * 100:7.1f}%{f1 * 100:8.1f}%"
                  f"{an * 100:7.1f}%{as_ * 100:7.1f}%")

    best = max(results["zero_shot"], key=lambda r: r["macro_f1"])
    print(f"\nbest zero-shot by macro-F1: {best['class_set']} / {best['template']}"
          f"  top1={best['top1'] * 100:.1f}%  macroF1={best['macro_f1'] * 100:.1f}%")

    # ── linear probe, spatial CV ─────────────────────────────────────────────
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedKFold

    print(f"\n{'=' * 78}\nLINEAR PROBE on the same embeddings\n{'=' * 78}")

    def fit_eval(tr, te, tag):
        if len(np.unique(y[tr])) < 2:
            return None
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        acc, f1 = float((p == y[te]).mean()), macro_f1(y[te], p, n_cls)
        print(f"  {tag:<34} n_train={len(tr):4d} n_test={len(te):4d}  "
              f"top1={acc * 100:5.1f}%  macroF1={f1 * 100:5.1f}%")
        results["probe"].append({"split": tag, "n_train": len(tr),
                                 "n_test": len(te), "top1": acc, "macro_f1": f1})
        return p

    print("\nSPATIAL holdout (no spatial autocorrelation leakage):")
    n_i = np.where(zone == "north")[0]
    s_i = np.where(zone == "south")[0]
    p_s = fit_eval(n_i, s_i, "train north -> test south")
    p_n = fit_eval(s_i, n_i, "train south -> test north")

    print("\nRandom 5-fold (optimistic -- neighbouring fields leak across folds):")
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    accs, f1s = [], []
    for k, (tr, te) in enumerate(skf.split(X, y)):
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0)
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        accs.append((p == y[te]).mean()); f1s.append(macro_f1(y[te], p, n_cls))
    print(f"  {'random 5-fold mean':<34} {'':>21}  "
          f"top1={np.mean(accs) * 100:5.1f}%  macroF1={np.mean(f1s) * 100:5.1f}%")
    results["probe"].append({"split": "random_5fold", "top1": float(np.mean(accs)),
                             "macro_f1": float(np.mean(f1s))})

    if p_s is not None:
        print(f"\nconfusion, train north -> test south (rows=true, cols=pred):")
        cm = confusion_matrix(y[s_i], p_s, labels=list(range(n_cls)))
        print("      " + "".join(f"{c[:9]:>10}" for c in keep))
        for i, c in enumerate(keep):
            print(f"  {c[:9]:<9}" + "".join(f"{v:>10}" for v in cm[i]))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
