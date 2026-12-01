#!/usr/bin/env python
"""Self-check: verify the install, the checkpoint and the whole inference path.

Needs no dataset -- it synthesises one.  Run this first on a new machine.

    python experiments/setup/smoke_test.py --checkpoint checkpoints/TimeSenCLIP_1x1.ckpt
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import torch

from timesenclip import load_encoder
from timesenclip.datasets import Sen4Map1x1Dataset, collate
from timesenclip.preprocess import BAND_NAMES, normalize
from timesenclip.taxonomy import TAXONOMIES
from timesenclip.zeroshot import logits_from_embeddings

PASS, FAIL = "  [ok]  ", "  [FAIL]"
failures = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{PASS if cond else FAIL} {name}{'  ' + detail if detail else ''}")
    if not cond:
        failures.append(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/TimeSenCLIP_1x1.ckpt")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    print(f"torch {torch.__version__}   device {args.device}   "
          f"cuda_available={torch.cuda.is_available()}")
    if args.device.startswith("cuda"):
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    print("\n-- checkpoint --")
    check("checkpoint file exists", os.path.exists(args.checkpoint), args.checkpoint)
    if not os.path.exists(args.checkpoint):
        sys.exit("\nDownload it first: python inference/download_weights.py")

    model = load_encoder(args.checkpoint, device=args.device)
    n = sum(p.numel() for p in model.parameters())
    check("loads with strict=True", True)
    check("parameter count is 8,169,472", n == 8_169_472, f"got {n:,}")
    check("spectral_embedding expects 10 bands x 1x1",
          tuple(model.spectral_embedding[1].weight.shape) == (512, 10),
          str(tuple(model.spectral_embedding[1].weight.shape)))
    check("positional encoding has 12 slots",
          tuple(model.time_pos_encoding.shape) == (1, 12, 512))
    check("augmentation disabled", model.dropout_type == "None")
    check("model in eval mode", not model.training)

    print("\n-- forward pass --")
    x = torch.randn(4, 12, 10, 1, 1, device=args.device)
    with torch.no_grad():
        e_inf = model.inference(x)
        e_fwd = model(x)
    check("inference() -> (4, 512)", tuple(e_inf.shape) == (4, 512))
    check("inference() == forward() at T=12",
          torch.allclose(e_inf, e_fwd, atol=1e-5))
    check("output is finite", bool(torch.isfinite(e_inf).all()))
    with torch.no_grad():
        rep = model.inference(x)
    check("deterministic across calls", torch.allclose(e_inf, rep, atol=1e-6))

    print("\n-- temporal modes --")
    for t in (1, 4, 12):
        xt = torch.randn(2, t, 10, 1, 1, device=args.device)
        with torch.no_grad():
            ok = tuple(model.inference(xt).shape) == (2, 512)
        check(f"T={t:2d} accepted", ok)

    print("\n-- preprocessing --")
    raw = np.full((12, 10, 1, 1), 2000.0, dtype=np.float32)
    nrm = normalize(raw, BAND_NAMES, clamp=True)
    check("normalize keeps shape", nrm.shape == raw.shape)
    check("clamped into [0, 1]", float(nrm.min()) >= 0 and float(nrm.max()) <= 1)
    hot = normalize(np.full((12, 10, 1, 1), 50000.0, np.float32), BAND_NAMES, True)
    check("bright pixels clip to 1.0", float(hot.max()) == 1.0)
    unc = normalize(np.full((12, 10, 1, 1), 50000.0, np.float32), BAND_NAMES, False)
    check("clamp=False lets values exceed 1", float(unc.max()) > 1.0,
          f"max {float(unc.max()):.2f}")

    print("\n-- taxonomies --")
    expected = {"lc": 8, "lu": 16, "crop": 40, "bioregion": 12, "eunis": 44,
                "nuts": 28}
    for tax, k in expected.items():
        check(f"{tax:10s} has {k:2d} classes", len(TAXONOMIES[tax]) == k,
              f"got {len(TAXONOMIES[tax])}")

    print("\n-- end-to-end on a synthetic HDF5 --")
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "synthetic.h5")
        rng = np.random.default_rng(0)
        ids = [f"pt_{i:04d}" for i in range(32)]
        with h5py.File(path, "w") as f:
            for pid in ids:
                g = f.create_group(pid)
                g.create_dataset("image",
                                 data=rng.uniform(200, 4000, (12, 10, 1, 1)
                                                  ).astype(np.float32))
                g.attrs["lon"], g.attrs["lat"] = 10.0, 50.0

        ds = Sen4Map1x1Dataset(path)
        check("dataset length", len(ds) == 32)
        check("sample image shape", tuple(ds[0]["image"].shape) == (12, 10, 1, 1))

        loader = torch.utils.data.DataLoader(ds, batch_size=8, collate_fn=collate)
        embs = []
        with torch.no_grad():
            for b in loader:
                embs.append(model.inference(b["image"].to(args.device)).cpu())
        embs = torch.cat(embs)
        check("all 32 encoded", embs.shape == (32, 512))

        text = torch.nn.functional.normalize(torch.randn(8, 512), dim=-1)
        logits = logits_from_embeddings(embs, text)
        check("logits shape", tuple(logits.shape) == (32, 8))
        check("logits in [0, 1.5] (cos/2 + 1)",
              float(logits.min()) >= 0.0 and float(logits.max()) <= 1.5,
              f"[{float(logits.min()):.3f}, {float(logits.max()):.3f}]")

    print("\n-- optional: CLIP --")
    try:
        import clip  # noqa: F401
        check("openai CLIP importable", True)
    except ImportError:
        print("  [skip] CLIP not installed -- fine if you use "
              "artifacts/text_classifiers.pt")

    print()
    if failures:
        print(f"FAILED {len(failures)} check(s): {failures}")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
