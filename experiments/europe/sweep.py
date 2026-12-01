#!/usr/bin/env python
"""Sweep prompt bank x clamp x temporal mode for one taxonomy, on one file.

Encodes each distinct (clamp, time_frames) input configuration once and reuses
the embeddings across prompt banks, so the whole grid costs almost nothing.

    python experiments/europe/sweep.py --input data/prepared/test_1x1.h5 --taxonomy lc
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch
from torch.utils.data import DataLoader

from timesenclip import load_encoder
from timesenclip.datasets import Sen4Map1x1Dataset, Sen4MapRawDataset, collate
from timesenclip.taxonomy import TAXONOMIES
from timesenclip.zeroshot import (
    PROMPT_TEMPLATES, logits_from_embeddings, normalize_logits, per_class_report,
    topk_accuracy,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
    ap.add_argument("--text-classifiers", default="artifacts/text_classifiers.pt")
    ap.add_argument("--labels-csv", default=None)
    ap.add_argument("--taxonomy", default="lc", choices=sorted(TAXONOMIES))
    ap.add_argument("--time-frames", nargs="+", type=int, default=[12])
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device",
                    default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="outputs/sweep.json")
    args = ap.parse_args()

    device = args.device
    class_names = TAXONOMIES[args.taxonomy]
    bank = torch.load(args.text_classifiers, map_location="cpu", weights_only=False)
    model = load_encoder(args.checkpoint, device=device)

    label_key = f"{args.taxonomy}_label"
    rows = []

    for clamp, tf in itertools.product([True, False], args.time_frames):
        common = dict(time_frames=tf, clamp=clamp)
        ds = (Sen4MapRawDataset(args.input, **common) if args.raw
              else Sen4Map1x1Dataset(args.input, labels_csv=args.labels_csv,
                                     **common))
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate)

        embs, labels = [], []
        with torch.no_grad():
            for b in loader:
                embs.append(model.inference(b["image"].to(device)).float().cpu())
                if label_key in b:
                    v = b[label_key]
                    labels.extend(v.tolist() if isinstance(v, torch.Tensor) else v)
        embs = torch.cat(embs)
        if not labels:
            sys.exit(f"No {label_key} available -- pass --labels-csv.")
        targets = torch.tensor(labels, dtype=torch.long)
        n_valid = int((targets >= 0).sum())

        for tmpl in PROMPT_TEMPLATES:
            text = bank["classifiers"][f"{args.taxonomy}|{tmpl}"]
            logits = logits_from_embeddings(embs, text)
            raw = topk_accuracy(logits, targets, (1, 5))
            nrm = topk_accuracy(normalize_logits(logits), targets, (1, 5))
            _, avg_cls, _ = per_class_report(logits, targets, class_names)
            rows.append({
                "taxonomy": args.taxonomy, "template": tmpl, "clamp": clamp,
                "time_frames": tf, "n_labelled": n_valid,
                "top1_raw": raw[1], "top5_raw": raw[5],
                "top1_norm": nrm[1], "top5_norm": nrm[5],
                "mean_class_acc": avg_cls,
            })

    rows.sort(key=lambda r: -r["top1_raw"])
    hdr = (f"{'template':<20}{'clamp':<7}{'T':<4}{'top1':>8}{'top5':>8}"
           f"{'top1_nrm':>10}{'mean_cls':>10}")
    print(f"\n=== {args.taxonomy.upper()}  ({rows[0]['n_labelled']} labelled) ===")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['template']:<20}{str(r['clamp']):<7}{r['time_frames']:<4}"
              f"{r['top1_raw'] * 100:7.2f}%{r['top5_raw'] * 100:7.2f}%"
              f"{r['top1_norm'] * 100:9.2f}%{r['mean_class_acc'] * 100:9.2f}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
