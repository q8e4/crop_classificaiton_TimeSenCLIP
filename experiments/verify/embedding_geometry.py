#!/usr/bin/env python
"""Is there room for a better representation, or is the ceiling the labels?

The gate to run BEFORE investing in supervised-contrastive training. It asks
one question of the embeddings we already have: in this 512-d space, are two
pixels of the same crop from DIFFERENT fields closer to each other than two
pixels of different crops?

If they already are, reshaping the space cannot buy much -- the 198 labelled
fields are the ceiling. If they are not, a SupCon objective has something real
to fix.

    python experiments/verify/embedding_geometry.py
    python experiments/verify/embedding_geometry.py --per-field 500 --pairs 400000

Reads artifacts/emb_allpx_s3.npy as a memmap and trains nothing. Peak RSS is
set by --per-field x 198 x 512 x 4 bytes, about 120 MB at the default.

THE THREE QUANTITIES

    A  same field                        pixels that are near-duplicates
    B  same class, different field       the one that matters
    C  different class, different field  the baseline to beat

Embeddings are L2-normalised by predict.py, so cosine similarity is a plain dot
product and lives in [-1, 1]. Higher means closer.

WHAT TO CONCLUDE

    B - C large    same crops cluster across fields already -> little headroom
    B - C ~ 0      the space does not encode crop identity across fields at all
                   -> SupCon has a real target
    A - B large    the space mostly encodes WHERE a pixel is, not WHAT it is
                   -> cross-field positives are exactly the right correction

The thresholds printed below are heuristic. Read the effect size and the
histograms, not the verdict line alone.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "kazakhstan"))


def load(pixels: str, cache: str, labels: str, per_field: int, seed: int):
    """Sample `per_field` pixels from every labelled field.

    Rows are read from the memmap in sorted order: a 3.3 GB file punished
    random access badly enough on the laptop to matter.
    """
    import h5py

    import train_heads as T

    with h5py.File(pixels, "r") as f:
        fid = np.array([x.decode() if isinstance(x, bytes) else str(x)
                        for x in f["meta"]["field_id"][:]])

    lab = pd.read_csv(labels)
    lab = lab[lab["field_id"].isin(set(fid))].reset_index(drop=True)
    vc = lab["crop_en"].value_counts()
    keep = [c for c in T.CANON if vc.get(c, 0) >= 5]
    used = lab[lab["crop_en"].isin(keep)].reset_index(drop=True)
    cls_of = dict(zip(used["field_id"], used["crop_en"].map(
        {c: i for i, c in enumerate(keep)})))

    rng = np.random.default_rng(seed)
    rows, field_of, class_of = [], [], []
    order = {f: i for i, f in enumerate(sorted(cls_of))}
    for f in sorted(cls_of):
        r = np.flatnonzero(fid == f)
        if len(r) == 0:
            continue
        take = r if len(r) <= per_field else rng.choice(r, per_field,
                                                        replace=False)
        rows.append(take)
        field_of.append(np.full(len(take), order[f]))
        class_of.append(np.full(len(take), cls_of[f]))

    sel = np.concatenate(rows)
    srt = np.argsort(sel, kind="stable")
    E = np.load(cache, mmap_mode="r")
    X = np.ascontiguousarray(E[sel[srt]])
    return (X, np.concatenate(field_of)[srt], np.concatenate(class_of)[srt],
            keep, len(order))


def sample_pairs(kind: str, field, klass, n_pairs: int, rng):
    """Random index pairs of a given kind, rejection-sampled.

    Rejection is cheap here: at 198 fields and 4 classes every kind has a
    healthy share of the space, so a handful of oversampled rounds suffice.
    """
    out_i, out_j = [], []
    tries = 0
    while sum(len(a) for a in out_i) < n_pairs and tries < 40:
        tries += 1
        k = 4 * n_pairs
        i = rng.integers(0, len(field), k)
        j = rng.integers(0, len(field), k)
        same_f = field[i] == field[j]
        same_c = klass[i] == klass[j]
        if kind == "A":
            m = same_f & (i != j)
        elif kind == "B":
            m = (~same_f) & same_c
        else:
            m = (~same_f) & (~same_c)
        out_i.append(i[m]); out_j.append(j[m])
    i = np.concatenate(out_i)[:n_pairs]
    j = np.concatenate(out_j)[:n_pairs]
    return i, j


def describe(name, sims):
    q = np.percentile(sims, [5, 25, 50, 75, 95])
    print(f"  {name}  n={len(sims):>7,}  mean {sims.mean():+.4f}  "
          f"sd {sims.std():.4f}   p5/p50/p95 "
          f"{q[0]:+.3f} / {q[2]:+.3f} / {q[4]:+.3f}")
    return sims.mean(), sims.std()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pixels", default="data/prepared/kz2025_allpx_s3.h5")
    ap.add_argument("--cache", default="artifacts/emb_allpx_s3.npy")
    ap.add_argument("--labels", default="data/kz_labels.csv")
    ap.add_argument("--per-field", type=int, default=300)
    ap.add_argument("--pairs", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="outputs/embedding_geometry.npz",
                    help="Similarity samples, for the notebook to plot. "
                         "Empty string to skip.")
    args = ap.parse_args()

    for p in (args.pixels, args.cache, args.labels):
        if not os.path.exists(p):
            sys.exit(f"missing {p}")

    X, field, klass, classes, n_fields = load(
        args.pixels, args.cache, args.labels, args.per_field, args.seed)
    print(f"{len(X):,} pixels from {n_fields} fields, {X.shape[1]} dims, "
          f"classes {classes}")

    norms = np.linalg.norm(X, axis=1)
    print(f"norms: min {norms.min():.6f} max {norms.max():.6f}  "
          f"(predict.py L2-normalises, so cosine == dot)")
    if abs(norms.mean() - 1) > 1e-3:
        print("  !! not unit-norm -- the numbers below are not cosines")

    rng = np.random.default_rng(args.seed)
    print("\ncosine similarity by pair kind")
    stats, samples = {}, {}
    for kind, label in [("A", "A same field                       "),
                        ("B", "B same class, different field      "),
                        ("C", "C different class, different field ")]:
        i, j = sample_pairs(kind, field, klass, args.pairs, rng)
        s = np.einsum("ij,ij->i", X[i], X[j])
        stats[kind] = describe(label, s)
        samples[kind] = s.astype(np.float32)

    (ma, sa), (mb, sb), (mc, sc) = stats["A"], stats["B"], stats["C"]

    # Effect size of B over C in units of C's spread: how many standard
    # deviations of the "different crop" distribution separate the two.
    d_bc = (mb - mc) / sc
    d_ab = (ma - mb) / sb

    print(f"\n  B - C = {mb - mc:+.4f}   effect size {d_bc:+.2f} sd of C")
    print(f"  A - B = {ma - mb:+.4f}   effect size {d_ab:+.2f} sd of B")

    # ── per-class B: rare classes can behave nothing like wheat ─────────────
    print("\nB broken down by class (same crop, different fields)")
    for c, name in enumerate(classes):
        idx = np.flatnonzero(klass == c)
        if len(np.unique(field[idx])) < 2:
            print(f"  {name:<14} only one field -- no cross-field pairs")
            continue
        sub_f, sub_c = field[idx], klass[idx]
        ii, jj = sample_pairs("B", sub_f, sub_c, min(args.pairs, 50_000), rng)
        s = np.einsum("ij,ij->i", X[idx][ii], X[idx][jj])
        print(f"  {name:<14} {len(np.unique(sub_f)):>3} fields   "
              f"mean {s.mean():+.4f}  sd {s.std():.4f}")

    # ── a parameter-free anchor ─────────────────────────────────────────────
    # Nearest class centroid, leaving the field out of its own centroid. No
    # fitting at all: if this already works, the space separates the classes.
    print("\nleave-one-field-out nearest class centroid (no training at all)")
    cent_sum = np.zeros((len(classes), X.shape[1]))
    cent_n = np.zeros(len(classes))
    fmean = np.zeros((n_fields, X.shape[1]))
    fcls = np.zeros(n_fields, dtype=int)
    for f in range(n_fields):
        m = field == f
        if not m.any():
            continue
        fmean[f] = X[m].mean(0)
        fcls[f] = klass[m][0]
        cent_sum[fcls[f]] += fmean[f]
        cent_n[fcls[f]] += 1
    hit = 0
    present = [f for f in range(n_fields) if cent_n[fcls[f]] > 1]
    for f in present:
        c = cent_sum.copy(); n = cent_n.copy()
        c[fcls[f]] -= fmean[f]; n[fcls[f]] -= 1
        cen = c / np.maximum(n, 1)[:, None]
        cen /= np.linalg.norm(cen, axis=1, keepdims=True)
        hit += int(np.argmax(cen @ fmean[f]) == fcls[f])
    print(f"  {hit}/{len(present)} fields = {100 * hit / len(present):.1f}% "
          f"accuracy (majority class alone would give "
          f"{100 * cent_n.max() / cent_n.sum():.1f}%)")

    # ── verdict ─────────────────────────────────────────────────────────────
    print("\nVERDICT")
    if d_bc < 0.15:
        print("  The space barely distinguishes crops across fields "
              f"(B-C is {d_bc:.2f} sd). A cross-field contrastive objective "
              "has a real target. Worth trying.")
    elif d_bc < 0.5:
        print(f"  Weak but present cross-field crop structure ({d_bc:.2f} sd). "
              "SupCon might sharpen it, but expect a gain inside the +-4.0 pp "
              "run-to-run noise -- plan how you would MEASURE it first.")
    else:
        print(f"  Same crops already cluster across fields ({d_bc:.2f} sd). "
              "The ceiling is the 198 labels, not the representation. "
              "Reshaping this space is unlikely to pay.")
    if d_ab > 1.0:
        print(f"  Field identity dominates ({d_ab:.2f} sd between A and B): "
              "pixels know WHERE they are far better than WHAT they are. "
              "That is the specific thing cross-field positives correct, and "
              "also why same-field positives would have been a trap.")

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        np.savez_compressed(
            args.save, A=samples["A"], B=samples["B"], C=samples["C"],
            classes=np.array(classes), field=field, klass=klass,
            field_means=fmean.astype(np.float32), field_class=fcls)
        print(f"\nwrote {args.save} "
              f"({os.path.getsize(args.save) / 2**20:.1f} MB) "
              f"-- server/embedding_analysis.ipynb plots it")


if __name__ == "__main__":
    main()
