"""Prove this package's ENCODER equals upstream's, numerically.

`preprocessing_bit_exact.py` proves the model's *input* is identical to what
upstream produces. This script closes the other half: it loads the published
checkpoint into upstream's own `TimeSenCLIPEncoder` (imported straight from
`repo/src/models/encoder.py`) and into ours, feeds both the same tensors, and
compares the 512-d embeddings.

Together the two scripts turn "same code + same weights + same input, therefore
same output" from a constructive argument into a measurement.

    python experiments/verify/encoder_bit_exact.py
"""
import importlib.util
import os
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from timesenclip.encoder import TimeSenCLIPEncoder as OursEncoder  # noqa: E402
from timesenclip.preprocess import normalize, temporal_reduce      # noqa: E402

CKPT = "checkpoints/TimeSenCLIP_1x1.ckpt"
UPSTREAM_SRC = "repo/src/models/encoder.py"

# Identical construction for both. dropout_type="None" disables augmentation so
# forward() is deterministic and agrees with inference().
ARGS = dict(image_size=1, dim=512, depth=6, heads=8, mlp_dim=256,
            time_frames=12, spectral_bands=10, dim_head=64,
            dropout=0.2, dropout_type="None")


def load_upstream_class(path):
    """Import upstream's encoder module directly by file path."""
    spec = importlib.util.spec_from_file_location("upstream_encoder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TimeSenCLIPEncoder


def state_dict_from(path):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    return ckpt


def build(cls, state):
    m = cls(**ARGS)
    m.load_state_dict(state, strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def compare(name, a, b):
    d = (a - b).abs()
    mx = d.max().item()
    # cosine per row, to catch a difference that is small in absolute terms but
    # rotates the embedding
    an = a / a.norm(dim=-1, keepdim=True)
    bn = b / b.norm(dim=-1, keepdim=True)
    cos = (an * bn).sum(-1)
    exact = int((d == 0).all(dim=-1).sum().item())
    print(f"  {name:<34} max|diff| = {mx:.3e}   "
          f"min cos = {cos.min().item():.9f}   "
          f"bit-identical rows = {exact}/{len(a)}")
    return mx


def real_pixels(h5_path, n, t_frames=12):
    """Load n real preprocessed pixels from a prepared HDF5 file."""
    with h5py.File(h5_path, "r") as f:
        raw = f["images"][:n]
    c = raw.shape[2]
    x = normalize(raw.reshape(-1, c, 1, 1), clamp=True
                  ).reshape(len(raw), raw.shape[1], c, 1, 1)
    if t_frames != 12:
        x = np.stack([temporal_reduce(s, t_frames) for s in x])
    return torch.from_numpy(np.ascontiguousarray(x))


def main():
    for p in (CKPT, UPSTREAM_SRC):
        if not os.path.exists(p):
            sys.exit(f"missing {p}")

    print("=" * 72)
    print("ENCODER EQUIVALENCE: upstream repo/src/models/encoder.py  vs  ours")
    print("=" * 72)

    UpEncoder = load_upstream_class(UPSTREAM_SRC)
    print(f"upstream class : {UpEncoder.__module__}.{UpEncoder.__name__} "
          f"<- {UPSTREAM_SRC}")
    print(f"ours           : timesenclip.encoder.{OursEncoder.__name__}")

    state = state_dict_from(CKPT)
    up, ours = build(UpEncoder, state), build(OursEncoder, state)

    n_up = sum(p.numel() for p in up.parameters())
    n_ours = sum(p.numel() for p in ours.parameters())
    print(f"\nparameters     : upstream {n_up:,}   ours {n_ours:,}   "
          f"{'MATCH' if n_up == n_ours else 'DIFFER'}")

    # every weight tensor must be identical after strict=True load
    su, so = up.state_dict(), ours.state_dict()
    assert set(su) == set(so), "state_dict keys differ"
    wmax = max((su[k] - so[k]).abs().max().item() for k in su)
    print(f"loaded weights : max|diff| over all {len(su)} tensors = {wmax:.3e}")

    worst = 0.0
    torch.manual_seed(0)

    print("\n--- synthetic input, 64 samples -------------------------------")
    xs = torch.rand(64, 12, 10, 1, 1)
    with torch.no_grad():
        worst = max(worst, compare("inference(), T=12", up.inference(xs),
                                   ours.inference(xs)))
        worst = max(worst, compare("forward(),   T=12", up(xs), ours(xs)))

    print("\n--- real Kazakh pixels, 512 samples ---------------------------")
    kz = "data/prepared/kz2025_pixels.h5"
    if os.path.exists(kz):
        with torch.no_grad():
            for t in (12, 4, 1):
                x = real_pixels(kz, 512, t)
                worst = max(worst, compare(
                    f"inference(), T={t:<2} {tuple(x.shape)}",
                    up.inference(x), ours.inference(x)))
    else:
        print(f"  skipped: {kz} not found")

    print("\n--- real LUCAS points (Malta + Luxembourg) --------------------")
    eu = "data/prepared/mt_lu_1x1.h5"
    if os.path.exists(eu):
        with torch.no_grad():
            x = real_pixels(eu, 419, 12)
            worst = max(worst, compare(f"inference(), T=12 {tuple(x.shape)}",
                                       up.inference(x), ours.inference(x)))
    else:
        print(f"  skipped: {eu} not found")

    print("\n" + "=" * 72)
    if worst == 0.0:
        print("PASS: the encoders are BIT-IDENTICAL on every input tested.")
        print("      Our forward pass is upstream's, numerically, not just by")
        print("      construction.")
    elif worst < 1e-5:
        print(f"PASS (within float noise): worst max|diff| = {worst:.3e}")
    else:
        print(f"FAIL: worst max|diff| = {worst:.3e} -- a real divergence")
        sys.exit(1)
    print("=" * 72)


if __name__ == "__main__":
    main()
