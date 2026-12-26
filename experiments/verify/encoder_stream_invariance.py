"""Does streaming the encoder change the answer?

Not bit-identically, it turns out: float32 batched GEMM reduces in an order
that depends on the batch shape, so embeddings move by ~5e-7. This script
separates two questions.

  1. Is that round-off MINE, from the streaming loop, or the encoder's own?
     Encoding everything in ONE batch -- no loop at all -- is compared against
     batch 2048, which is what the pre-rewrite code used. If those already
     differ by the same order, the loop is not the cause.

  2. Does it change any decision? The embeddings feed a logistic head, so what
     matters is whether the per-pixel argmax and the per-field mean survive.
"""
import os
import sys

import numpy as np

sys.path.insert(0, "/work")
from inference.predict import embed_pixels          # noqa: E402

H5 = "data/prepared/kz2025_pixels.h5"               # 25 px/field, 5,375 rows
CKPT = "checkpoints/TimeSenCLIP_1x1.ckpt"
CACHE = "/tmp/emb_invariance.npy"

E_one, _ = embed_pixels(H5, CKPT, "cpu", batch=10_000)      # single batch
E_2048, f = embed_pixels(H5, CKPT, "cpu", batch=2048)       # the old default
E_777, _ = embed_pixels(H5, CKPT, "cpu", batch=777)
E_mm, _ = embed_pixels(H5, CKPT, "cpu", batch=333, cache=CACHE)
E_mm = np.asarray(E_mm)


def md(a, b):
    return float(np.max(np.abs(a - b)))


print()
print("--- 1. where the round-off comes from")
print(f"one batch   vs 2048    max|diff| = {md(E_one, E_2048):.3e}   "
      f"<- no streaming loop involved in either")
print(f"2048        vs 777     max|diff| = {md(E_2048, E_777):.3e}")
print(f"2048        vs memmap  max|diff| = {md(E_2048, E_mm):.3e}")
print(f"777         vs memmap  max|diff| = {md(E_777, E_mm):.3e}")

print()
print("--- 2. does any decision move")
# A fixed random linear head stands in for the fitted one: same shape, same
# arithmetic, and it needs no labels.
rng = np.random.default_rng(0)
W = rng.normal(size=(512, 4)).astype(np.float32)
agree = []
for name, Ex in (("777", E_777), ("memmap", E_mm)):
    p_a, p_b = E_2048 @ W, Ex @ W
    same_px = float(np.mean(p_a.argmax(1) == p_b.argmax(1)))
    fields = np.unique(f)
    m_a = np.stack([p_a[f == k].mean(0) for k in fields])
    m_b = np.stack([p_b[f == k].mean(0) for k in fields])
    same_fl = float(np.mean(m_a.argmax(1) == m_b.argmax(1)))
    print(f"2048 vs {name:<7} per-pixel argmax agreement {100 * same_px:.4f}%   "
          f"per-field {100 * same_fl:.4f}%")
    agree += [same_px, same_fl]

print()
print(f"rows unit-norm  max|1-|e||  = "
      f"{float(np.max(np.abs(np.linalg.norm(E_2048, axis=1) - 1))):.3e}")

os.remove(CACHE)

TOL = 1e-5
worst = max(md(E_one, E_2048), md(E_2048, E_777), md(E_2048, E_mm))
ok = worst < TOL and all(a == 1.0 for a in agree)
print(f"\n{'PASS' if ok else 'FAIL'}: worst drift {worst:.3e} < {TOL:.0e}, "
      f"every decision identical" if ok else
      f"\nFAIL: drift {worst:.3e} or a decision moved {agree}")
sys.exit(0 if ok else 1)
