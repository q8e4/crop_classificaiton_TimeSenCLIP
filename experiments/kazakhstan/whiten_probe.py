#!/usr/bin/env python
"""STATUS: NEVER RUN TO COMPLETION. Written, syntax-checked, never finished a
run -- the only local smoke test was killed partway. Treat every line as
unverified and read the first minutes of output before trusting a result.

Does re-shaping the embedding space buy anything? Three heads, one protocol.

The question this answers, before anyone writes a contrastive training loop:

    logreg_scaled     the deployed head -- the baseline, recomputed here so the
                      comparison is same-run, same-folds, same-rows
    logreg_wfwhiten   whitened by the WITHIN-FIELD covariance. Crop is constant
                      inside a polygon, so within-field variance is nuisance by
                      construction, and field membership is not a label. The
                      closed-form half of "pull same-crop pixels together".
    lda_shrinkage     the closed-form UPPER BOUND on linear re-shaping. LDA
                      maximises precisely the ratio a contrastive loss descends
                      towards. If LDA does not beat the baseline, a linear
                      SupCon projection will not either.

If all three land inside each other's error bars, the ceiling is the 198
labelled fields and no amount of representation work moves it. That is a
result, and it costs one run instead of weeks.

    python experiments/kazakhstan/whiten_probe.py                 # defaults
    python experiments/kazakhstan/whiten_probe.py --seeds 10 --fit-sample 150000
    python experiments/kazakhstan/whiten_probe.py --heads logreg_scaled,lda_shrinkage

PROTOCOL -- identical to export_viz.py and export_viz_raster.py

    2 km single-linkage spatial clusters, StratifiedGroupKFold(5) over those
    clusters, heads trained on PIXELS, per-field probabilities averaged, argmax.
    Repeated over --seeds CV seeds; the spread across seeds is the error bar
    you must compare differences against.

WHY THE BASELINE IS RECOMPUTED RATHER THAN QUOTED

The published 69.2 came from 500 pixels per field, an older sklearn, and a
different pixel draw. Quoting it next to a number from this census would
compare four things at once. Everything here moves together or not at all.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "kazakhstan"))

import h5py                                                      # noqa: E402

import train_heads as T                                          # noqa: E402

DEFAULT_HEADS = ["logreg_scaled", "logreg_wfwhiten", "lda_shrinkage"]


def subsample(rows_list, labels, field_ids, cap, seed):
    """The same fraction of every field, so the field and class mix survive."""
    total = sum(len(r) for r in rows_list)
    if not cap or total <= cap:
        sel = [np.asarray(r) for r in rows_list]
    else:
        rng = np.random.default_rng(seed)
        frac = cap / total
        sel = [rng.choice(r, max(1, int(round(len(r) * frac))), replace=False)
               for r in rows_list]
    idx = np.concatenate(sel)
    lab = np.concatenate([np.full(len(s), labels[k]) for k, s in enumerate(sel)])
    fld = np.concatenate([np.full(len(s), field_ids[k]) for k, s in enumerate(sel)])
    order = np.argsort(idx, kind="stable")        # memmap likes sorted reads
    return idx[order], lab[order], fld[order], len(idx), total


def one_run(E, head, y, g, pix_rows, keep, cap, seed, score_chunk):
    """One complete CV at one seed. Returns per-field predictions."""
    from sklearn.model_selection import StratifiedGroupKFold

    n_pix = len(E)
    S = np.zeros((n_pix, len(keep)), dtype=np.float32)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    degraded = False

    for tr, te in cv.split(np.zeros(len(y)), y, groups=g):
        idx, lab, fld, got, tot = subsample(
            [pix_rows[i] for i in tr], y[tr], tr, cap, seed)
        X = np.ascontiguousarray(E[idx])
        h = T.build(head, len(keep), seed)
        # `fields` is the FIELD index, finer than the 2 km cluster in `groups`:
        # within-field whitening needs the polygon, not the neighbourhood.
        # Both are indexed by field, so g[fld] lines up row for row.
        h.fit(X, lab, groups=g[fld], fields=fld)
        degraded |= bool(getattr(h, "degraded_", False))
        del X

        rte = np.concatenate([pix_rows[i] for i in te])
        rte.sort()
        for i in range(0, len(rte), score_chunk):
            sl = rte[i:i + score_chunk]
            S[sl] = h.scores(np.asarray(E[sl]))

    field_prob = T.aggregate(S, pix_rows, "mean")
    pred = field_prob.argmax(1)
    px_true = np.concatenate([np.full(len(r), y[i]) for i, r in enumerate(pix_rows)])
    px_pred = S.argmax(1)[np.concatenate(pix_rows)]
    return pred, T.macro_f1(px_true, px_pred, len(keep)), degraded


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pixels", default="data/prepared/kz2025_allpx_s3.h5")
    ap.add_argument("--cache", default="artifacts/emb_allpx_s3.npy")
    ap.add_argument("--labels", default="data/kz_labels.csv")
    ap.add_argument("--fields", default="data/kz_fields.csv")
    ap.add_argument("--heads", default=",".join(DEFAULT_HEADS))
    ap.add_argument("--seeds", type=int, default=5,
                    help="CV seeds. The spread across them IS the error bar; "
                         "with fewer than 5 you cannot tell a real difference "
                         "from a lucky split.")
    ap.add_argument("--fit-sample", type=int, default=100_000,
                    help="Rows per fold's training matrix. Budget ~16 bytes "
                         "per row per feature; whitening adds a float64 copy "
                         "of the same matrix on top.")
    ap.add_argument("--score-chunk", type=int, default=100_000)
    ap.add_argument("--out", default="outputs/whiten_probe.json")
    args = ap.parse_args()

    for p in (args.pixels, args.cache, args.labels, args.fields):
        if not os.path.exists(p):
            sys.exit(f"missing {p}")

    with h5py.File(args.pixels, "r") as f:
        pf = np.array([s.decode() if isinstance(s, bytes) else str(s)
                       for s in f["meta"]["field_id"][:]])
    E = np.load(args.cache, mmap_mode="r")
    if len(E) != len(pf):
        sys.exit(f"{args.cache} has {len(E)} rows, {args.pixels} has {len(pf)}")

    fields = pd.read_csv(args.fields)
    lab = pd.read_csv(args.labels).merge(
        fields[["field_id", "lon", "lat"]], on="field_id", how="left")
    lab = lab[lab["field_id"].isin(set(pf))].reset_index(drop=True)
    vc = lab["crop_en"].value_counts()
    keep = [c for c in T.CANON if vc.get(c, 0) >= 5]
    used = lab[lab["crop_en"].isin(keep)].reset_index(drop=True)
    y = used["crop_en"].map({c: i for i, c in enumerate(keep)}).to_numpy()

    bf = pd.DataFrame({"f": pf, "r": np.arange(len(pf))})
    rows_of = {k: v["r"].to_numpy() for k, v in bf.groupby("f")}
    pix_rows = [rows_of[f] for f in used["field_id"]]
    g = T.spatial_groups(used["lon"].to_numpy(), used["lat"].to_numpy(), 2.0)

    print(f"{len(E):,} pixels, {len(y)} labelled fields, "
          f"{len(np.unique(g))} clusters at 2 km, classes {keep}")
    print(f"class counts: "
          f"{ {keep[c]: int((y == c).sum()) for c in range(len(keep))} }")
    print(f"{args.seeds} CV seeds x 5 folds, --fit-sample {args.fit_sample:,}\n")

    heads = [h.strip() for h in args.heads.split(",") if h.strip()]
    results = {}
    for head in heads:
        f1s, accs, pxf1s, t0 = [], [], [], time.perf_counter()
        for seed in range(args.seeds):
            pred, px_f1, degraded = one_run(
                E, head, y, g, pix_rows, keep, args.fit_sample, seed,
                args.score_chunk)
            if degraded:
                print(f"  !! {head}: whitening had no field grouping -- "
                      f"this row is NOT a measurement of whitening")
            f1s.append(T.macro_f1(y, pred, len(keep)))
            accs.append(100.0 * (pred == y).mean())
            pxf1s.append(px_f1)
            print(f"  {head:<20} seed {seed}  field macro-F1 {f1s[-1]:5.1f}  "
                  f"acc {accs[-1]:5.1f}%  pixel macro-F1 {px_f1:5.1f}")
        dt = time.perf_counter() - t0
        results[head] = {
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
            "macro_f1_per_seed": [float(v) for v in f1s],
            "accuracy_mean": float(np.mean(accs)),
            "pixel_macro_f1_mean": float(np.mean(pxf1s)),
            "seconds": round(dt, 1),
        }
        print(f"  {head:<20} MEAN {np.mean(f1s):5.1f} "
              f"+- {results[head]['macro_f1_std']:.1f}   ({dt / 60:.1f} min)\n")

    # ── the comparison, with the only caveat that matters ───────────────────
    base = heads[0]
    bm = results[base]["macro_f1_mean"]
    print(f"{'head':<22}{'macro-F1':>12}{'vs baseline':>14}")
    for h in heads:
        r = results[h]
        d = r["macro_f1_mean"] - bm
        tag = "  (baseline)" if h == base else f"{d:+13.1f}"
        print(f"{h:<22}{r['macro_f1_mean']:7.1f} +-{r['macro_f1_std']:4.1f}{tag}")

    sds = [results[h]["macro_f1_std"] for h in heads]
    pooled = float(np.sqrt(np.mean(np.square(sds)))) if any(sds) else 0.0
    best = max(heads, key=lambda h: results[h]["macro_f1_mean"])
    gain = results[best]["macro_f1_mean"] - bm
    print(f"\npooled seed-to-seed sd: {pooled:.1f} pp")
    if best == base or gain < pooled:
        print(f"VERDICT  nothing beats the baseline by more than the noise "
              f"({gain:+.1f} pp vs {pooled:.1f} pp sd). Linear re-shaping of "
              f"this space does not pay, so a linear contrastive objective "
              f"will not either. The 198 labels are the ceiling.")
    else:
        print(f"VERDICT  {best} leads by {gain:+.1f} pp against a {pooled:.1f} "
              f"pp sd. Worth following up -- but confirm with more seeds and a "
              f"label-permutation control before believing it.")
    print("\nNote: seed spread is NOT the full uncertainty. It holds the pixel "
          "draw and the 198 fields fixed; the measured pixel-draw sd alone is "
          "1.67 pp and the combined figure is about 4.0.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"classes": keep, "n_fields": int(len(y)),
                   "n_clusters": int(len(np.unique(g))),
                   "seeds": args.seeds, "fit_sample": args.fit_sample,
                   "results": results}, fh, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
