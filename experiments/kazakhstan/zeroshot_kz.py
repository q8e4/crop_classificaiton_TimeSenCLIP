#!/usr/bin/env python
"""Zero-shot crop classification on the Kazakh fields — the complete method.

This is the whole inference, start to finish, with nothing hidden in imports.
It is deliberately written to be read: the four steps are separated and the
tensor shape is printed at each one.

    python experiments/kazakhstan/zeroshot_kz.py
    python experiments/kazakhstan/zeroshot_kz.py --wording phenology --aggregate mean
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

# ── the four ways of naming the same four crops ──────────────────────────────
# Index order is fixed: wheat, flax, fallow land, barley.
WORDINGS = {
    # upstream zeroshot.py hardcodes list(template_generic.items())[0], which is
    # the bare class name. This row IS the paper's method.
    "bare": ["wheat", "flax", "fallow land", "barley"],

    "field_of": ["a field of wheat",
                 "a field of flax",
                 "bare fallow land with no crop",
                 "a field of barley"],

    # written from agronomy: flax flowers blue, barley ripens before wheat
    "phenology": ["a field of spring wheat ripening in late summer",
                  "a field of blue flowering flax",
                  "bare fallow farmland left unplanted",
                  "a field of spring barley ripening in midsummer"],

    # the verbatim LUCAS/Sen4Map taxonomy strings TimeSenCLIP was aligned to
    "lucas": ["Common wheat", "Other fibre and oleaginous crops",
              "Bare Land", "Barley"],
}
CLASSES = ["wheat", "flax", "fallow land", "barley"]

# Sen4Map normalisation constants. NOT optional -- the model was trained with
# these exact numbers, applied to raw L2A digital numbers.
MEAN = np.array([67.0, 122.0, 93.27, 158.5, 160.77,
                 174.27, 162.27, 149.0, 84.5, 66.27], dtype=np.float32)
STD = np.array([2089.0, 2598.45, 3214.5, 3620.45, 4033.61,
                4613.0, 4825.45, 4945.72, 5140.84, 4414.45], dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/prepared/kz2025_pixels.h5")
    ap.add_argument("--labels", default="data/kz_labels.csv")
    ap.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
    ap.add_argument("--clip-cache", default=".clip_cache")
    ap.add_argument("--wording", default="all", choices=[*WORDINGS, "all"])
    ap.add_argument("--aggregate", default="both", choices=["none", "mean", "both"],
                    help="none = per pixel (the paper's protocol). "
                         "mean = average the 25 pixel embeddings per field.")
    args = ap.parse_args()

    # ── STEP 1: load the raw pixel time series ───────────────────────────────
    with h5py.File(args.input, "r") as f:
        raw = f["images"][:]                      # (N_pix, 12, 10, 1, 1) raw DN
        pix_field = np.array([s.decode() if isinstance(s, bytes) else str(s)
                              for s in f["meta"]["field_id"][:]])
    print(f"STEP 1  raw reflectance            {raw.shape}   DN "
          f"{raw.min():.0f}..{raw.max():.0f}")

    # ── STEP 2: normalise, exactly as in training ────────────────────────────
    # (x - mean) / std per band, then clamp to [0, 1].
    x = (raw - MEAN[None, None, :, None, None]) / STD[None, None, :, None, None]
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    print(f"STEP 2  normalised + clamped       {x.shape}   "
          f"range {x.min():.3f}..{x.max():.3f}")

    # ── STEP 3: the satellite encoder. CLIP is NOT involved here. ────────────
    model = load_encoder(args.checkpoint, device="cpu")
    embs = []
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            batch = torch.from_numpy(np.ascontiguousarray(x[i:i + 1024]))
            embs.append(model.inference(batch).float())
    E = torch.cat(embs)
    E = E / E.norm(dim=-1, keepdim=True)          # L2 normalise
    print(f"STEP 3  TimeSenCLIP embeddings     {tuple(E.shape)}   "
          f"(8.17M params, no CLIP)")

    # ── ground truth ─────────────────────────────────────────────────────────
    lab = pd.read_csv(args.labels)
    idx = {c: i for i, c in enumerate(CLASSES)}
    ymap = {r.field_id: idx[r.crop_en] for r in lab.itertuples()
            if r.crop_en in idx}
    keep = np.array([f in ymap for f in pix_field])
    E, pix_field = E[keep], pix_field[keep]
    y_pix = np.array([ymap[f] for f in pix_field])
    print(f"        labelled pixels            {len(y_pix)} "
          f"across {len(set(pix_field))} fields")

    # ── STEP 4: the text side. THIS is where CLIP enters. ────────────────────
    import clip
    clip_model, _ = clip.load("ViT-B/32", device="cpu",
                              download_root=args.clip_cache)
    clip_model.eval()

    from sklearn.metrics import classification_report, f1_score

    todo = list(WORDINGS) if args.wording == "all" else [args.wording]
    modes = (["none", "mean"] if args.aggregate == "both" else [args.aggregate])

    print(f"\n{'=' * 72}")
    print(f"{'wording':<12}{'aggregation':<14}{'accuracy':>10}{'macro-F1':>10}")
    print("=" * 72)

    for name in todo:
        names = WORDINGS[name]

        # Encode the class NAMES into a (4, 512) matrix.
        # This is the entire "zero-shot classifier": one row per class.
        with torch.no_grad():
            tokens = clip.tokenize(names)                 # (4, 77) BPE tokens
            W = clip_model.encode_text(tokens).float()    # (4, 512)
        W = W / W.norm(dim=-1, keepdim=True)

        for mode in modes:
            if mode == "none":
                # The paper's protocol: every pixel is an independent sample,
                # exactly as every LUCAS point is.
                emb, y = E, y_pix
            else:
                # Average each field's 25 unit embeddings, then renormalise.
                # NOT in the paper -- the paper's data is points, not polygons.
                rows = pd.DataFrame({"f": pix_field,
                                     "r": np.arange(len(pix_field))})
                ids, vecs = [], []
                for fid, g in rows.groupby("f", sort=True):
                    v = E[g["r"].to_numpy()].mean(0)
                    ids.append(fid)
                    vecs.append(v / v.norm())
                emb = torch.stack(vecs)
                y = np.array([ymap[f] for f in ids])

            # The classification itself: cosine similarity, then argmax.
            # /2 + 1 maps [-1,1] -> [0,1.5]; monotonic, so argmax is unchanged.
            logits = (emb @ W.T) / 2 + 1                  # (n, 4)
            pred = logits.argmax(dim=1).numpy()

            acc = (pred == y).mean() * 100
            f1 = f1_score(y, pred, labels=list(range(4)),
                          average="macro", zero_division=0) * 100
            tag = "per pixel" if mode == "none" else "25-px mean"
            star = "  <- paper's method" if (name == "bare" and mode == "none") else ""
            print(f"{name:<12}{tag:<14}{acc:9.1f}%{f1:9.1f}%{star}")

            if name == "phenology" and mode == "mean":
                print()
                print(classification_report(y, pred, labels=list(range(4)),
                                            target_names=CLASSES,
                                            zero_division=0, digits=3))

    # baselines, for context
    maj = np.bincount(y_pix).argmax()
    print("=" * 72)
    print(f"{'BASELINE':<12}{'always wheat':<14}"
          f"{(y_pix == maj).mean() * 100:9.1f}%"
          f"{f1_score(y_pix, np.full(len(y_pix), maj), labels=list(range(4)), average='macro', zero_division=0) * 100:9.1f}%")
    print(f"{'BASELINE':<12}{'random guess':<14}{25.0:9.1f}%{'':>10}")


if __name__ == "__main__":
    main()
