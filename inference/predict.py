#!/usr/bin/env python
"""Kazakh crop classifier, path B: classify every pixel, average the probabilities.

    # fit once
    python inference/predict.py fit \
        --pixels data/prepared/kz2025_pixels.h5 \
        --labels data/kz_labels.csv \
        --model  artifacts/kz_head.joblib

    # predict new fields
    python inference/predict.py predict \
        --pixels data/prepared/new_fields.h5 \
        --model  artifacts/kz_head.joblib \
        --out    outputs/predictions.csv \
        --per-pixel outputs/predictions_pixels.csv

What distinguishes path B from averaging embeddings first (the older
crop_predictor.py, no longer in this repository -- see git history):

    path A   mean of 512-d EMBEDDINGS  -> one classification per field
    path B   classify EVERY pixel      -> mean of 4-d PROBABILITIES -> argmax

Both read the same HDF5 and the same frozen encoder. Path B trains on pixel
rows, standardises the 512 features, and only aggregates at the very end. The
difference is large under 2 km grouped CV (54.2 -> 69.8 macro-F1) and much
smaller across the 61 km north-south gap (53.7 -> 58.1), so read
docs/HONEST_ASSESSMENT.md before quoting either number.

The field's class is the argmax of the MEAN probability vector, not a majority
vote over the pixels: a class can win on under half the pixels.
"""
from __future__ import annotations

import argparse
import os
import sys

import h5py
import numpy as np
import pandas as pd


def _project_root(start: str) -> str:
    """Walk up until the directory holding the `timesenclip` package.

    Depth-independent on purpose: the scripts in this repository were broken
    once already by being moved one level deeper while still computing the root
    as a fixed number of dirname() calls.
    """
    p = os.path.dirname(os.path.abspath(start))
    while not os.path.isdir(os.path.join(p, "timesenclip")):
        q = os.path.dirname(p)
        if q == p:
            raise RuntimeError("project root (the folder holding timesenclip/) "
                               "not found above " + start)
        p = q
    return p


sys.path.insert(0, _project_root(__file__))

import torch                                                     # noqa: E402

from timesenclip import load_encoder                             # noqa: E402
from timesenclip.preprocess import normalize                     # noqa: E402

CLASSES = ["wheat", "flax", "fallow land", "barley"]


# ── stage 1-4: pixels -> embeddings (identical in both paths) ────────────────
def embed_pixels(pixels_h5: str, checkpoint: str, device: str = "cpu",
                 batch: int = 2048, cache: str | None = None,
                 reuse: bool = False):
    """HDF5 -> (per-pixel embeddings, field id of each pixel).

    Every pixel goes through the encoder on its own: the model is 1x1 and knows
    nothing about fields. The link to a field lives only in meta/field_id.

    Streamed, one `batch` of pixels at a time. The earlier version read
    `f["images"][:]`, normalised the whole array, then concatenated every
    encoder output -- four full-size copies live at once, which for the
    1.6 M-pixel census is about 9 GB and gets the process killed on anything
    smaller than a workstation.

    At the default `batch` of 2048 -- what the pre-rewrite code used -- this is
    BIT-IDENTICAL to the old path. `normalize` applies per-channel constants
    element-wise, so moving it inside the loop is exact, and the encoder then
    sees the same 2048-row tensors it saw before.

    At other batch sizes the embeddings drift by up to 5.5e-07: float32 GEMM
    reduces in an order that depends on the batch shape. Verified in
    experiments/verify/encoder_stream_invariance.py (removed in the cleanup;
    it is on the census-pipeline branch), which also confirmed that
    every per-pixel and per-field argmax is unchanged. Treat 2048 as the
    reproducible setting and anything else as equivalent-but-not-identical.

    With `cache` the embeddings go to a float32 .npy memmap instead of RAM, so
    peak memory is set by `batch`, not by the dataset. The caller gets a
    read-only memmap and must not assume it can be indexed arbitrarily without
    paying disk I/O.
    """
    with h5py.File(pixels_h5, "r") as f:
        dset = f["images"]
        n, n_t, n_b = dset.shape[0], dset.shape[1], dset.shape[2]
        pix_field = np.array([s.decode() if isinstance(s, bytes) else str(s)
                              for s in f["meta"]["field_id"][:]])

        # Reuse a finished cache instead of re-encoding. Encoding the 1.6 M
        # census takes far longer than fitting the head, so without this an
        # interrupted run throws away the only expensive part. The shape check
        # is the safety: a cache built from a different HDF5 is refused rather
        # than silently mixed in. It does NOT prove the cache is complete --
        # open_memmap allocates the full file up front, so a run killed midway
        # leaves a correctly-shaped file whose tail is zeros. Use --reuse-embed-
        # cache only when the encode phase reported that it finished.
        if cache and reuse and os.path.exists(cache):
            E = np.load(cache, mmap_mode="r")
            if E.shape[0] != n:
                sys.exit(f"{cache} holds {E.shape[0]} rows but {pixels_h5} has "
                         f"{n}. Delete the cache or drop --reuse-embed-cache.")
            zero_tail = int(np.count_nonzero(
                np.abs(E[-min(4096, n):]).sum(axis=1) == 0))
            print(f"reusing {cache} ({os.path.getsize(cache) / 1e9:.2f} GB, "
                  f"{E.shape[0]:,} x {E.shape[1]})")
            if zero_tail:
                print(f"  !! {zero_tail} of the last {min(4096, n)} rows are "
                      f"all-zero -- the cache looks TRUNCATED. Delete it and "
                      f"re-encode, or every pixel in that tail scores as noise.")
            return E, pix_field

        model = load_encoder(checkpoint, device=device, spectral_bands=n_b,
                             time_frames=n_t)

        # Probe the embedding width rather than hard-coding 512.
        with torch.no_grad():
            probe = model.inference(torch.from_numpy(np.ascontiguousarray(
                normalize(dset[0:1].reshape(-1, n_b, 1, 1), clamp=True)
                .reshape(1, n_t, n_b, 1, 1))).to(device))
        dim = int(probe.shape[-1])

        if cache:
            os.makedirs(os.path.dirname(os.path.abspath(cache)) or ".",
                        exist_ok=True)
            E = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float32,
                                          shape=(n, dim))
        else:
            E = np.empty((n, dim), dtype=np.float32)

        with torch.no_grad():
            for i in range(0, n, batch):
                raw = dset[i:i + batch]
                # Collapse (N, T) into N*T rows so normalize's per-channel
                # broadcast works, then restore. clamp=True follows how the
                # checkpoint was trained.
                x = normalize(raw.reshape(-1, n_b, 1, 1), clamp=True
                              ).reshape(len(raw), n_t, n_b, 1, 1)
                e = model.inference(torch.from_numpy(
                    np.ascontiguousarray(x)).to(device)).float().cpu()
                e = e / e.norm(dim=-1, keepdim=True)
                E[i:i + batch] = e.numpy()
                if n > 200_000:
                    print(f"\r  encoded {min(i + batch, n):>10,} / {n:,}",
                          end="", flush=True)
    if n > 200_000:
        print()

    if cache:
        E.flush()
        E = np.load(cache, mmap_mode="r")
        print(f"encoded {n} pixels over {len(set(pix_field))} fields -> "
              f"{E.shape}, cached in {cache} "
              f"({os.path.getsize(cache) / 1e9:.2f} GB)")
    else:
        print(f"encoded {n} pixels over {len(set(pix_field))} fields -> {E.shape}")
    return E, pix_field


def field_index(pix_field: np.ndarray):
    """field id -> the row indices of its pixels, in a stable order."""
    t = pd.DataFrame({"f": pix_field, "r": np.arange(len(pix_field))})
    g = {k: v["r"].to_numpy() for k, v in t.groupby("f", sort=True)}
    ids = np.array(sorted(g))
    return ids, [g[f] for f in ids]


# ── the head: standardised logistic regression on pixel rows ────────────────
class PixelHead:
    """StandardScaler + LogisticRegression, with class-order padding.

    The padding matters: if a class is absent from the training rows, sklearn
    returns fewer columns than there are classes and a naive argmax silently
    returns the wrong label.
    """

    def __init__(self, n_cls: int, C: float = 1.0):
        self.n_cls, self.C = n_cls, C

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.sc_ = StandardScaler().fit(X)
        self.m_ = LogisticRegression(max_iter=5000, class_weight="balanced",
                                     C=self.C)
        self.m_.fit(self.sc_.transform(X), y)
        return self

    def scores(self, X):
        """(n_pix, 512) -> (n_pix, n_cls) probabilities, canonical class order."""
        S = self.m_.predict_proba(self.sc_.transform(X))
        cls = np.asarray(self.m_.classes_, dtype=int)
        if len(cls) == self.n_cls and (cls == np.arange(self.n_cls)).all():
            return S
        out = np.zeros((len(S), self.n_cls))
        out[:, cls] = S
        return out


def aggregate(S: np.ndarray, pix_rows) -> np.ndarray:
    """(n_pix, k) pixel probabilities -> (n_fields, k) field probabilities."""
    return np.stack([S[r].mean(0) for r in pix_rows])


# ── commands ─────────────────────────────────────────────────────────────────
def cmd_fit(args) -> None:
    from joblib import dump

    E, pix_field = embed_pixels(args.pixels, args.checkpoint, args.device,
                                cache=args.embed_cache,
                                reuse=args.reuse_embed_cache)
    ids, pix_rows = field_index(pix_field)

    lab = pd.read_csv(args.labels)
    idx = {c: i for i, c in enumerate(CLASSES)}
    ymap = {r.field_id: idx[r.crop_en] for r in lab.itertuples()
            if r.crop_en in idx}
    keep = [i for i, f in enumerate(ids) if f in ymap]
    if not keep:
        sys.exit("no labelled field matched the HDF5 keys")
    y_field = np.array([ymap[ids[i]] for i in keep])
    rows = [pix_rows[i] for i in keep]

    # Optional subsample. The head is 2,052 parameters; 1.6 M pixel rows is
    # orders of magnitude more than it can use, and materialising them from a
    # memmap costs 512 floats each. Sampling the SAME FRACTION of every field
    # keeps both the field and the class distribution intact.
    n_avail = sum(len(r) for r in rows)
    if args.fit_sample and n_avail > args.fit_sample:
        rng = np.random.default_rng(args.seed)
        frac = args.fit_sample / n_avail
        rows = [rng.choice(r, max(1, int(round(len(r) * frac))), replace=False)
                for r in rows]
        print(f"subsampled {sum(len(r) for r in rows):,} of {n_avail:,} pixel "
              f"rows ({100 * frac:.1f}% of each field) -- --fit-sample 0 uses all")

    # one training row per PIXEL, carrying its field's label
    sel = np.concatenate(rows)
    ytr = np.concatenate([np.full(len(r), y_field[k])
                          for k, r in enumerate(rows)])
    fld_of_row = np.concatenate([np.full(len(r), k) for k, r in enumerate(rows)])

    # Reading a memmap in increasing offset order turns 200k random seeks into
    # a near-sequential scan. y and the field index are permuted to match.
    order = np.argsort(sel, kind="stable")
    Xtr = np.ascontiguousarray(E[sel[order]])
    ytr, fld_of_row = ytr[order], fld_of_row[order]

    print(f"training on {len(ytr)} pixel rows from {len(y_field)} fields: "
          + ", ".join(f"{CLASSES[i]}={int((y_field == i).sum())}"
                      for i in range(len(CLASSES))))

    head = PixelHead(len(CLASSES), C=args.C).fit(Xtr, ytr)

    S = head.scores(Xtr)
    pf = aggregate(S, [np.flatnonzero(fld_of_row == k)
                       for k in range(len(y_field))])
    from sklearn.metrics import classification_report
    print("\nin-sample only — NOT a performance estimate. For held-out numbers "
          "see docs/HONEST_ASSESSMENT.md:")
    print(classification_report(y_field, pf.argmax(1),
                                labels=list(range(len(CLASSES))),
                                target_names=CLASSES, zero_division=0, digits=3))

    os.makedirs(os.path.dirname(os.path.abspath(args.model)) or ".", exist_ok=True)
    dump({"head": head, "classes": CLASSES, "path": "B",
          "n_train_fields": int(len(y_field)),
          "n_train_pixels": int(len(ytr)), "C": args.C}, args.model)
    print(f"wrote {args.model}  ({os.path.getsize(args.model) / 1024:.0f} KB)")


def cmd_predict(args) -> None:
    from joblib import load

    bundle = load(args.model)
    head, classes = bundle["head"], bundle["classes"]
    if bundle.get("path") != "B":
        sys.exit(f"{args.model} is not a path-B model (it has no per-pixel "
                 f"head). Fit one with: predict.py fit ...")

    E, pix_field = embed_pixels(args.pixels, args.checkpoint, args.device,
                                cache=args.embed_cache,
                                reuse=args.reuse_embed_cache)
    ids, pix_rows = field_index(pix_field)

    # Scored in slabs. head.scores() on 1.6 M rows at once would hold the
    # standardised copy, the decision function and the probabilities
    # simultaneously; (n_pix, 4) float32 for the result is only 26 MB.
    S = np.empty((len(pix_field), len(classes)), dtype=np.float32)
    step = max(args.score_batch, 1)
    for i in range(0, len(S), step):
        S[i:i + step] = head.scores(np.asarray(E[i:i + step]))
        if len(S) > 200_000:
            print(f"\r  scored {min(i + step, len(S)):>10,} / {len(S):,}",
                  end="", flush=True)
    if len(S) > 200_000:
        print()

    px_pred = S.argmax(1)
    proba = aggregate(S, pix_rows)           # (n_fields, 4)
    pred = proba.argmax(1)

    out = pd.DataFrame({
        "field_id": ids,
        "pred_class": [classes[i] for i in pred],
        "confidence": proba.max(1).round(4),
        "n_pixels": [len(r) for r in pix_rows],
        "pixels_for_answer": [int((px_pred[r] == p).sum())
                              for r, p in zip(pix_rows, pred)],
    })
    for i, c in enumerate(classes):
        out[f"p_{c.replace(' ', '_')}"] = proba[:, i].round(4)

    if args.labels and os.path.exists(args.labels):
        lab = pd.read_csv(args.labels)[["field_id", "crop_en"]]
        out = out.merge(lab, on="field_id", how="left")
        m = out["crop_en"].isin(classes)
        if m.any():
            from sklearn.metrics import f1_score
            out.loc[m, "correct"] = out.loc[m, "pred_class"] == out.loc[m, "crop_en"]
            yt = np.array([classes.index(c) for c in out.loc[m, "crop_en"]])
            yp = np.array([classes.index(c) for c in out.loc[m, "pred_class"]])
            print(f"\nscored on {int(m.sum())} labelled fields "
                  f"(in-sample if you fitted on them):")
            print(f"  accuracy {100 * (yt == yp).mean():.1f}%   macro-F1 "
                  f"{100 * f1_score(yt, yp, labels=list(range(len(classes))), average='macro', zero_division=0):.1f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\n{len(out)} fields -> {args.out}")
    print(out["pred_class"].value_counts().to_string())

    if args.per_pixel:
        px = pd.DataFrame({
            "field_id": pix_field,
            "pred_class": [classes[i] for i in px_pred],
        })
        for i, c in enumerate(classes):
            px[f"p_{c.replace(' ', '_')}"] = S[:, i].round(4)
        px.to_csv(args.per_pixel, index=False)
        print(f"{len(px)} pixels -> {args.per_pixel}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "predict"):
        p = sub.add_parser(name)
        p.add_argument("--pixels", required=True,
                       help="HDF5 from inference/prepare/make_pixel_dataset.py")
        p.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
        p.add_argument("--model", default="artifacts/kz_head.joblib")
        p.add_argument("--embed-cache", default=None,
                       help="Write per-pixel embeddings to this .npy memmap "
                            "instead of RAM. Needed for large censuses: at "
                            "1.6 M pixels the in-RAM path peaks near 9 GB. "
                            "Costs n_pixels x 512 x 4 bytes of disk.")
        p.add_argument("--reuse-embed-cache", action="store_true",
                       help="Load --embed-cache if it already exists instead "
                            "of encoding again. Encoding the 1.6 M census "
                            "dominates the runtime, so this is how an "
                            "interrupted run is resumed. Only safe once the "
                            "encode phase has reported that it finished.")
        p.add_argument("--device",
                       default="cuda:0" if torch.cuda.is_available() else "cpu")
        if name == "fit":
            p.add_argument("--labels", required=True)
            p.add_argument("--C", type=float, default=1.0,
                           help="inverse regularisation; C=10 scored higher "
                                "under CV but reversed across the 61 km gap "
                                "and is withdrawn")
            p.add_argument("--fit-sample", type=int, default=400_000,
                           help="Cap the pixel rows the head trains on, "
                                "sampling the same fraction of every field. "
                                "The head has 2,052 parameters, so a census of "
                                "1.6 M rows is far past what it can use. "
                                "0 uses every row. BUDGET ~16 BYTES PER ROW "
                                "PER FEATURE: the float32 matrix, the "
                                "StandardScaler copy, and the float64 copy "
                                "lbfgs makes inside LogisticRegression all "
                                "live at once, so N rows x 512 features needs "
                                "about N x 8 KB. 400,000 is ~3.3 GB and was "
                                "OOM-killed under a 3 GB cap; 150,000 (~1.2 GB) "
                                "fits and costs nothing measurable in quality.")
            p.add_argument("--seed", type=int, default=42,
                           help="Seed for --fit-sample.")
        else:
            p.add_argument("--score-batch", type=int, default=100_000,
                           help="Pixels scored per slab. Lower it if memory "
                                "is tight; it changes nothing about the result.")
            p.add_argument("--out", default="outputs/predictions.csv")
            p.add_argument("--per-pixel", default=None,
                           help="also write one row per pixel")
            p.add_argument("--labels", default=None,
                           help="optional, to score the predictions")
    args = ap.parse_args()
    (cmd_fit if args.cmd == "fit" else cmd_predict)(args)


if __name__ == "__main__":
    main()
