#!/usr/bin/env python
"""Run TimeSenCLIP zero-shot inference over an HDF5 of Sentinel-2 pixel series.

    # compact file produced by prepare_sen4map.py (recommended)
    python experiments/europe/infer.py --input data/prepared/test_1x1.h5 --taxonomy lc

    # straight off a raw Sen4Map download, no preparation pass
    python experiments/europe/infer.py --input data/raw/Malta.h5 --raw --taxonomy lc

Writes a per-point prediction CSV and, optionally, the 512-d embeddings.
If ground-truth labels are available it also prints accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import torch
from torch.utils.data import DataLoader

from timesenclip import load_encoder
from timesenclip.datasets import (
    ArrayDataset, Sen4Map1x1Dataset, Sen4MapRawDataset, collate,
)
from timesenclip.taxonomy import TAXONOMIES
from timesenclip.zeroshot import (
    DEFAULT_TEMPLATE, PROMPT_TEMPLATES, logits_from_embeddings, normalize_logits,
    per_class_report, topk_accuracy,
)


def get_text_classifier(args, class_names, device):
    """Load a pre-computed text matrix, or build it with CLIP on the fly."""
    if args.text_classifiers and os.path.exists(args.text_classifiers):
        bank = torch.load(args.text_classifiers, map_location="cpu",
                          weights_only=False)
        key = f"{args.taxonomy}|{args.template}"
        if key not in bank["classifiers"]:
            sys.exit(f"{key!r} not in {args.text_classifiers}; "
                     f"available: {sorted(bank['classifiers'])[:6]} ...")
        stored = bank["class_names"][args.taxonomy]
        if list(stored) != list(class_names):
            sys.exit("Class names in the classifier bank do not match the "
                     "current taxonomy -- rebuild with build_text_classifier.py")
        print(f"Text classifier: {args.text_classifiers} [{key}]")
        return bank["classifiers"][key].to(device)

    print("Text classifier: building with CLIP (pass --text-classifiers to skip)")
    import clip
    from timesenclip.zeroshot import build_text_classifier
    model, _ = clip.load(args.clip_arch, device=device,
                         download_root=os.environ.get("CLIP_CACHE"))
    model.eval()
    return build_text_classifier(model, class_names, args.template, device=device)


def build_dataset(args):
    common = dict(
        channels=args.channels, crop_size=args.crop_size,
        time_frames=args.time_frames, clamp=not args.no_clamp,
    )
    if args.raw:
        return Sen4MapRawDataset(args.input, mask_clouds=not args.no_cloud_mask,
                                 **common)
    if args.input.endswith((".npy", ".npz")):
        arr = np.load(args.input)
        if hasattr(arr, "files"):
            arr = arr[arr.files[0]]
        return ArrayDataset(arr, channels=args.channels,
                            time_frames=args.time_frames, clamp=not args.no_clamp)
    return Sen4Map1x1Dataset(args.input, labels_csv=args.labels_csv, **common)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True,
                    help="Compact 1x1 .h5, raw Sen4Map .h5 (with --raw), or .npy "
                         "of shape (N, 12, 10) / (N, 12, 10, S, S).")
    ap.add_argument("--raw", action="store_true",
                    help="Input is a raw Sen4Map download; composite on the fly.")
    ap.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
    ap.add_argument("--text-classifiers", default="artifacts/text_classifiers.pt",
                    help="Pre-computed CLIP text matrices; falls back to CLIP.")
    ap.add_argument("--clip-arch", default="ViT-B/32")
    ap.add_argument("--labels-csv", default=None,
                    help="CSV with im_id + label columns, for scoring.")

    ap.add_argument("--taxonomy", default="lc",
                    help="Built-in: " + " ".join(sorted(TAXONOMIES)) +
                         ". Or any custom name present in --text-classifiers "
                         "(see build_text_classifier.py --classes).")
    ap.add_argument("--template", default=DEFAULT_TEMPLATE,
                    choices=sorted(PROMPT_TEMPLATES))
    ap.add_argument("--normalize-logits", action="store_true",
                    help="Apply upstream's transductive per-class calibration. "
                         "Needs the whole evaluation set; raises accuracy.")

    ap.add_argument("--channels", nargs="+",
                    default=["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A",
                             "B11", "B12"])
    ap.add_argument("--crop-size", type=int, default=1)
    ap.add_argument("--time-frames", type=int, default=12, choices=[1, 4, 12])
    ap.add_argument("--no-clamp", action="store_true",
                    help="Skip the [0,1] clamp (reproduces upstream zeroshot.py).")
    ap.add_argument("--no-cloud-mask", action="store_true")

    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device",
                    default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--save-embeddings", action="store_true")
    ap.add_argument("--tag", default=None, help="Suffix for output filenames.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag or f"{os.path.splitext(os.path.basename(args.input))[0]}_{args.taxonomy}"
    device = args.device

    if args.taxonomy in TAXONOMIES:
        class_names = TAXONOMIES[args.taxonomy]
    else:
        # A custom taxonomy lives only in the classifier bank.
        if not (args.text_classifiers and os.path.exists(args.text_classifiers)):
            sys.exit(f"Unknown taxonomy {args.taxonomy!r} and no classifier bank "
                     f"to look it up in. Built-in: {sorted(TAXONOMIES)}")
        _bank = torch.load(args.text_classifiers, map_location="cpu",
                           weights_only=False)
        if args.taxonomy not in _bank["class_names"]:
            sys.exit(f"Taxonomy {args.taxonomy!r} not in {args.text_classifiers}. "
                     f"Available: {sorted(_bank['class_names'])}")
        class_names = _bank["class_names"][args.taxonomy]

    print(f"Device        : {device}")
    print(f"Taxonomy      : {args.taxonomy}  ({len(class_names)} classes)")
    print(f"Prompt bank   : {args.template} -> {PROMPT_TEMPLATES[args.template]}")
    print(f"Bands         : {args.channels}")
    print(f"Time frames   : {args.time_frames}   clamp={not args.no_clamp}")

    ds = build_dataset(args)
    print(f"Samples       : {len(ds)}")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate,
                        pin_memory=device.startswith("cuda"))

    model = load_encoder(args.checkpoint, device=device,
                         image_size=args.crop_size,
                         spectral_bands=len(args.channels))
    text = get_text_classifier(args, class_names, device)

    t0 = time.time()
    embs, meta = [], {}
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            embs.append(model.inference(x).float().cpu())
            for k, v in batch.items():
                if k == "image":
                    continue
                meta.setdefault(k, []).extend(
                    v.tolist() if isinstance(v, torch.Tensor) else list(v))
    embeddings = torch.cat(embs, dim=0)
    dt = time.time() - t0
    print(f"Encoded {len(embeddings)} points in {dt:.1f}s "
          f"({len(embeddings) / max(dt, 1e-9):.0f}/s)")

    logits = logits_from_embeddings(embeddings, text.cpu())
    scores = normalize_logits(logits) if args.normalize_logits else logits

    k = min(5, len(class_names))
    top = scores.topk(k, dim=1)
    pred = top.indices[:, 0].numpy()

    # ── Write predictions ────────────────────────────────────────────────────
    import pandas as pd
    df = pd.DataFrame({"im_id": meta.get("im_id", list(range(len(pred))))})
    for col in ("lon", "lat"):
        if col in meta:
            df[col] = meta[col]
    df["pred_index"] = pred
    df["pred_class"] = [class_names[i] for i in pred]
    df["score"] = top.values[:, 0].numpy()
    df["top5_classes"] = ["|".join(class_names[j] for j in row)
                          for row in top.indices.numpy()]

    label_key = f"{args.taxonomy}_label"
    have_labels = label_key in meta
    if have_labels:
        targets = torch.tensor(meta[label_key], dtype=torch.long)
        df["true_index"] = targets.numpy()
        df["true_class"] = [class_names[i] if i >= 0 else "" for i in targets.numpy()]
        df["correct"] = (targets.numpy() == pred) & (targets.numpy() >= 0)

    pred_path = os.path.join(args.out_dir, f"predictions_{tag}.csv")
    df.to_csv(pred_path, index=False)
    print(f"Predictions   : {pred_path}")

    if args.save_embeddings:
        emb_path = os.path.join(args.out_dir, f"embeddings_{tag}.npy")
        np.save(emb_path, embeddings.numpy())
        print(f"Embeddings    : {emb_path}  {tuple(embeddings.shape)}")

    # ── Score ────────────────────────────────────────────────────────────────
    if not have_labels:
        print("\nNo ground-truth labels available -- predictions only.")
        return

    targets = torch.tensor(meta[label_key], dtype=torch.long)
    n_valid = int((targets >= 0).sum())
    if n_valid == 0:
        print(f"\nNo valid {args.taxonomy} labels in this file (all -1).")
        return

    raw_acc = topk_accuracy(logits, targets, (1, 5))
    nrm_acc = topk_accuracy(normalize_logits(logits), targets, (1, 5))
    report, avg_cls, overall = per_class_report(
        normalize_logits(logits) if args.normalize_logits else logits,
        targets, class_names)

    print(f"\n=== {args.taxonomy.upper()} | {args.template} | "
          f"{n_valid} labelled points ===")
    print(f"Top-1 (raw)         : {raw_acc[1] * 100:6.2f}%")
    print(f"Top-5 (raw)         : {raw_acc[5] * 100:6.2f}%")
    print(f"Top-1 (normalised)  : {nrm_acc[1] * 100:6.2f}%")
    print(f"Top-5 (normalised)  : {nrm_acc[5] * 100:6.2f}%")
    print(f"Mean class accuracy : {avg_cls * 100:6.2f}%  "
          f"(over classes present in this split)")

    metrics = {
        "taxonomy": args.taxonomy, "template": args.template,
        "n_samples": len(pred), "n_labelled": n_valid,
        "time_frames": args.time_frames, "clamp": not args.no_clamp,
        "top1_raw": raw_acc[1], "top5_raw": raw_acc[5],
        "top1_norm": nrm_acc[1], "top5_norm": nrm_acc[5],
        "mean_class_accuracy": avg_cls, "overall_accuracy": overall,
        "per_class": report,
    }
    mpath = os.path.join(args.out_dir, f"metrics_{tag}.json")
    with open(mpath, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics       : {mpath}")


if __name__ == "__main__":
    main()
