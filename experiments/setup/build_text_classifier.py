#!/usr/bin/env python
"""Pre-compute the CLIP text classifiers for every taxonomy and prompt bank.

Run this ONCE (anywhere with CLIP installed and ~350 MB to spare).  It writes a
~2 MB `.pt` file containing the L2-normalised text embedding matrix for each
(taxonomy, template) pair.  After that, inference needs only torch + h5py +
numpy + einops -- no CLIP, no 350 MB download, no network.

    python experiments/setup/build_text_classifier.py --out artifacts/text_classifiers.pt
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch

from timesenclip.taxonomy import TAXONOMIES
from timesenclip.zeroshot import PROMPT_TEMPLATES, build_text_classifier


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="artifacts/text_classifiers.pt")
    ap.add_argument("--clip-arch", default="ViT-B/32",
                    help="Must match the CLIP backbone TimeSenCLIP was aligned to.")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--download-root", default=os.environ.get("CLIP_CACHE", None),
                    help="Directory holding ViT-B-32.pt for offline use.")
    ap.add_argument("--classes", nargs="+", default=None,
                    help="Custom class names instead of the built-in taxonomies. "
                         "Zero-shot means any wording works -- no retraining. "
                         'e.g. --classes "spring wheat" "barley" "sunflower"')
    ap.add_argument("--name", default="custom",
                    help="Taxonomy name for the custom classes, used as the key "
                         "prefix and by infer.py --taxonomy.")
    ap.add_argument("--merge-into", default=None,
                    help="Existing .pt to extend rather than replace.")
    args = ap.parse_args()

    import clip

    print(f"Loading CLIP {args.clip_arch} on {args.device} ...")
    model, _ = clip.load(args.clip_arch, device=args.device,
                         download_root=args.download_root)
    model.eval()

    taxonomies = ({args.name: list(args.classes)} if args.classes
                  else dict(TAXONOMIES))

    bank: dict = {}
    names_out: dict = {}
    if args.merge_into and os.path.exists(args.merge_into):
        prev = torch.load(args.merge_into, map_location="cpu", weights_only=False)
        bank.update(prev["classifiers"])
        names_out.update(prev["class_names"])
        print(f"Extending {args.merge_into} ({len(bank)} existing classifiers)")

    for tax, names in taxonomies.items():
        names_out[tax] = list(names)
        for tmpl in PROMPT_TEMPLATES:
            w = build_text_classifier(model, names, tmpl, device=args.device)
            bank[f"{tax}|{tmpl}"] = w.cpu()
            print(f"  {tax:10s} {tmpl:20s} -> {tuple(w.shape)}")

    payload = {
        "classifiers": bank,
        "class_names": names_out,
        "clip_arch": args.clip_arch,
        "templates": {k: list(v) for k, v in PROMPT_TEMPLATES.items()},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(payload, args.out)
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"\nWrote {args.out}  ({size_mb:.2f} MB, {len(bank)} classifiers)")


if __name__ == "__main__":
    main()
