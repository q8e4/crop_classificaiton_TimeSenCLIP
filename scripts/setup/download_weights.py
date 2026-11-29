#!/usr/bin/env python
"""Fetch the published TimeSenCLIP checkpoint (and optionally CLIP ViT-B/32).

    python scripts/setup/download_weights.py                # 32 MB, TimeSenCLIP only
    python scripts/setup/download_weights.py --with-clip    # + 354 MB CLIP backbone

`--with-clip` is only needed if you intend to build text classifiers on this
machine.  If you copy `artifacts/text_classifiers.pt` across instead, you never
need CLIP on the server.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

CKPT_URL = ("https://huggingface.co/pallavijainpj/TimeSenCLIP/resolve/main/"
            "TimeSenCLIP_1x1.ckpt")
CKPT_BYTES = 32_708_583

CLIP_URL = ("https://openaipublic.azureedge.net/clip/models/"
            "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/"
            "ViT-B-32.pt")
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    print(f"  {url}\n  -> {dest}")

    def hook(blocks, bs, total):
        if total <= 0:
            return
        done = min(blocks * bs, total)
        pct = 100 * done / total
        sys.stdout.write(f"\r     {pct:5.1f}%  {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, reporthook=hook)
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="checkpoints/TimeSenCLIP_1x1.ckpt")
    ap.add_argument("--with-clip", action="store_true")
    ap.add_argument("--clip-dir", default=".clip_cache")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    print("TimeSenCLIP checkpoint (32 MB)")
    if os.path.exists(args.out) and not args.force:
        print(f"  already present: {args.out}")
    else:
        download(CKPT_URL, args.out)

    size = os.path.getsize(args.out)
    if size != CKPT_BYTES:
        print(f"  WARNING: expected {CKPT_BYTES} bytes, got {size}. "
              f"Re-run with --force.")
    else:
        print(f"  size ok ({size:,} bytes)")

    if args.with_clip:
        dest = os.path.join(args.clip_dir, "ViT-B-32.pt")
        print("\nCLIP ViT-B/32 (354 MB)")
        if os.path.exists(dest) and not args.force:
            print(f"  already present: {dest}")
        else:
            download(CLIP_URL, dest)
        h = hashlib.sha256(open(dest, "rb").read()).hexdigest()
        print("  sha256 ok" if h == CLIP_SHA else f"  WARNING: sha256 mismatch ({h})")
        print(f"\n  Point CLIP at it with:  export CLIP_CACHE={os.path.abspath(args.clip_dir)}")

    print("\nNext:  python scripts/setup/smoke_test.py")


if __name__ == "__main__":
    main()
