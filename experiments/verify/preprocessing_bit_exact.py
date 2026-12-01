"""Prove this package's preprocessing equals upstream's reference implementation.

Upstream's `BaseSen4MapDataset.get_data` (src/Data/lucas_sen_data.py) is the
code that produced the arrays the checkpoint was trained on.  This script runs
it verbatim against the same raw points our pipeline reads, and compares.
"""
import numpy as np
import torch
import h5py
from torchvision import transforms

import sys
sys.path.insert(0, ".")

from timesenclip.preprocess import (
    BAND_NAMES, SEN4MAP_SENTINEL_MEAN, SEN4MAP_SENTINEL_STD,
    preprocess_raw_patch, normalize,
)

# ── upstream code, transcribed verbatim ──────────────────────────────────────

def _upstream_normalize_tensor(tensor, mean, std):
    mean = torch.tensor(mean).view(1, -1, 1, 1).to(tensor.device)
    std = torch.tensor(std).view(1, -1, 1, 1).to(tensor.device)
    transform = transforms.Compose([transforms.Normalize(mean, std)])
    return transform(tensor)


def _upstream_calculate_annual_composite(img, image_ids):
    months = [f'2018{str(m).zfill(2)}' for m in range(1, 13)]
    composites = []
    for month in months:
        idxs = [i for i, id_ in enumerate(image_ids) if month in id_]
        idxs = idxs if idxs else list(range(img.shape[1]))
        stack = torch.stack([img[:, i, :, :] for i in idxs])
        composites.append(torch.median(stack, dim=0)[0])
    return torch.stack(composites) + 1


def _upstream_crop_center(img, cropx, cropy):
    _, t, y, x = img.shape
    startx = x // 2 - cropx // 2
    starty = y // 2 - cropy // 2
    return img[:, :, starty:starty + cropy, startx:startx + cropx]


def upstream_get_data(im, channels, crop_size=1):
    """Verbatim src/Data/lucas_sen_data.py::BaseSen4MapDataset.get_data"""
    mask = torch.tensor(im['SCL'] < 9, dtype=torch.bool)
    image = torch.stack([
        torch.tensor(np.where(mask, im[ch], 0), dtype=torch.float32)
        for ch in channels
    ])
    img = _upstream_calculate_annual_composite(image, im.attrs['Image_ID'].tolist())
    if crop_size < img.shape[2]:
        img = _upstream_crop_center(img, crop_size, crop_size)
    mean = [SEN4MAP_SENTINEL_MEAN[BAND_NAMES.index(c)] for c in channels]
    std = [SEN4MAP_SENTINEL_STD[BAND_NAMES.index(c)] for c in channels]
    return _upstream_normalize_tensor(img, mean, std)


# ── comparison ───────────────────────────────────────────────────────────────

f = h5py.File("data/raw/Malta.h5", "r")
keys = list(f.keys())
print(f"Comparing {len(keys)} Malta points\n")

max_raw_diff = 0.0
max_norm_diff = 0.0
for k in keys:
    ds = f[k]
    rec = ds[:]

    # upstream path: needs the h5py dataset interface for im['SCL'] / im[ch]
    up = upstream_get_data(ds, BAND_NAMES, crop_size=1).numpy()

    # our path
    fields = {ch: rec[ch] for ch in BAND_NAMES}
    fields["SCL"] = rec["SCL"]
    ids = [s.decode() if isinstance(s, bytes) else str(s) for s in ds.attrs["Image_ID"]]
    ours_raw = preprocess_raw_patch(fields, ids, BAND_NAMES, 1, True)
    ours = normalize(ours_raw, BAND_NAMES, clamp=False)

    max_norm_diff = max(max_norm_diff, float(np.abs(up - ours).max()))

print(f"max |upstream - ours|  (normalised, no clamp) : {max_norm_diff:.3e}")
assert max_norm_diff < 1e-4, "MISMATCH -- preprocessing differs from upstream!"
print("\nPASS: preprocessing is numerically identical to upstream's reference "
      "implementation.")

# Show what the clamp actually changes.
ds = f[keys[0]]
rec = ds[:]
fields = {ch: rec[ch] for ch in BAND_NAMES}
fields["SCL"] = rec["SCL"]
ids = [s.decode() if isinstance(s, bytes) else str(s) for s in ds.attrs["Image_ID"]]
raw = preprocess_raw_patch(fields, ids, BAND_NAMES, 1, True)
no_clamp = normalize(raw, BAND_NAMES, clamp=False)
print(f"\nvalue range without clamp : [{no_clamp.min():.3f}, {no_clamp.max():.3f}]")

# Fraction of all Malta values that fall outside [0, 1].
allv = []
for k in keys:
    ds = f[k]; rec = ds[:]
    fl = {ch: rec[ch] for ch in BAND_NAMES}; fl["SCL"] = rec["SCL"]
    ids = [s.decode() if isinstance(s, bytes) else str(s) for s in ds.attrs["Image_ID"]]
    allv.append(normalize(preprocess_raw_patch(fl, ids, BAND_NAMES, 1, True),
                          BAND_NAMES, clamp=False).ravel())
allv = np.concatenate(allv)
out = ((allv < 0) | (allv > 1)).mean()
print(f"fraction of values outside [0,1] : {out * 100:.2f}%  "
      f"({(allv > 1).mean() * 100:.2f}% above 1, {(allv < 0).mean() * 100:.2f}% below 0)")
