"""Sentinel-2 preprocessing for TimeSenCLIP.

The pipeline that turns a raw Sen4Map patch time series into a model-ready
tensor, reproducing upstream `src/Data/lucas_sen_data.py::BaseSen4MapDataset.get_data`:

    1. cloud-mask with the Scene Classification Layer:  keep SCL < 9,
       set everything else to 0
    2. per-calendar-month median over the 2018 acquisitions  ->  12 frames
    3. add +1  (upstream offset, keeps masked-out zeros distinguishable)
    4. centre-crop to `crop_size` x `crop_size`  (1x1 for the released model)
    5. channel-wise standardisation with the Sen4Map statistics
    6. clamp to [0, 1]

Steps 1-4 produce the *stored* array; steps 5-6 run at load time.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

# Band order is fixed by the checkpoint: spectral_embedding.1.weight is (512, 10)
# and the linear layer's input columns follow this order.  Do not reorder.
BAND_NAMES: List[str] = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# Upstream Sen4Map statistics (src/Data/dataset_utils.py).  Applied to raw
# L2A digital numbers (scaled reflectance, i.e. reflectance x 10000).
SEN4MAP_SENTINEL_MEAN: List[float] = [
    67.0, 122.0, 93.27, 158.5, 160.77, 174.27, 162.27, 149.0, 84.5, 66.27,
]
SEN4MAP_SENTINEL_STD: List[float] = [
    2089.0, 2598.45, 3214.5, 3620.45, 4033.61, 4613.0, 4825.45, 4945.72,
    5140.84, 4414.45,
]

# SCL classes 9, 10, 11 are cloud-high-probability, thin cirrus and snow/ice.
SCL_VALID_MAX = 9

MONTHS_2018 = [f"2018{m:02d}" for m in range(1, 13)]


def _median(a: np.ndarray, axis: int = 0) -> np.ndarray:
    """Median with torch's tie-breaking, NOT numpy's.

    For an even-length axis `torch.median` returns the LOWER of the two middle
    elements while `np.median` averages them.  Upstream composites with
    `torch.median`, so the model was trained on lower-middle values; using
    `np.median` here shifts inputs by up to ~0.55 after normalisation.
    Months with an even number of acquisitions are common, so this matters.
    """
    n = a.shape[axis]
    if n % 2:
        return np.median(a, axis=axis)
    return np.partition(a, (n - 1) // 2, axis=axis).take((n - 1) // 2, axis=axis)


def band_indices(channels: Sequence[str]) -> List[int]:
    """Map band names to their column index in `BAND_NAMES`."""
    try:
        return [BAND_NAMES.index(c) for c in channels]
    except ValueError as exc:
        raise ValueError(
            f"Unknown band in {list(channels)}; valid bands are {BAND_NAMES}"
        ) from exc


def monthly_composite(
    stack: np.ndarray,
    image_ids: Iterable[str],
    months: Sequence[str] = MONTHS_2018,
) -> np.ndarray:
    """Median-composite an irregular acquisition stack into one frame per month.

    Args:
        stack: (T_acq, C, H, W) array of cloud-masked reflectance.
        image_ids: T_acq Sentinel-2 product identifiers; the month is matched as
            a substring, e.g. "201803" inside "20180309T095019_...".
        months: the target months, in output order.

    Returns:
        (len(months), C, H, W) array, with upstream's +1 offset applied.

    A month with no acquisition falls back to the median over *all* frames,
    matching upstream behaviour (an all-zero frame would otherwise be produced).
    """
    ids = [str(i) for i in image_ids]
    out = np.empty((len(months), *stack.shape[1:]), dtype=np.float32)

    for m, month in enumerate(months):
        idx = [i for i, name in enumerate(ids) if month in name]
        if not idx:
            idx = list(range(stack.shape[0]))
        out[m] = _median(stack[idx], axis=0)

    return out + 1.0


def cloud_mask(scl: np.ndarray) -> np.ndarray:
    """Boolean keep-mask from the Scene Classification Layer: True where valid."""
    return scl < SCL_VALID_MAX


def centre_crop(arr: np.ndarray, size: int) -> np.ndarray:
    """Centre-crop the trailing (H, W) axes to `size` x `size`.

    Uses upstream's offset convention: `start = H // 2 - size // 2`, so for a
    64x64 patch and size=1 the pixel taken is [32, 32].
    """
    h, w = arr.shape[-2:]
    if size >= min(h, w):
        return arr
    sy = h // 2 - size // 2
    sx = w // 2 - size // 2
    return arr[..., sy:sy + size, sx:sx + size]


def normalize(
    arr: np.ndarray,
    channels: Sequence[str] = tuple(BAND_NAMES),
    clamp: bool = True,
) -> np.ndarray:
    """Standardise (T, C, H, W) reflectance with the Sen4Map statistics.

    Args:
        arr: (T, C, H, W) raw composite values.
        channels: band names matching axis 1 of `arr`.
        clamp: clip the result to [0, 1].  The training pipeline
            (`CrossViewDataset.__getitem__`) and the upstream standalone
            `TimeSenCLIPPreprocessor` both clamp; upstream's evaluation dataset
            `Sen4MapDataset_wImages_alllabels` does not.  Keep True to match how
            the checkpoint was trained.  See git history for the upstream defect this works around.
    """
    idx = band_indices(channels)
    mean = np.asarray([SEN4MAP_SENTINEL_MEAN[i] for i in idx], dtype=np.float32)
    std = np.asarray([SEN4MAP_SENTINEL_STD[i] for i in idx], dtype=np.float32)

    out = (arr.astype(np.float32) - mean[None, :, None, None]) / (
        std[None, :, None, None] + 1e-6
    )
    if clamp:
        np.clip(out, 0.0, 1.0, out=out)
    return out


def temporal_reduce(arr: np.ndarray, time_frames: int) -> np.ndarray:
    """Reduce 12 monthly frames to `time_frames` in {1, 4, 12}.

    1 -> median over the year; 4 -> median within each calendar quarter.
    """
    if time_frames == 12 or arr.shape[0] != 12:
        return arr
    if time_frames == 1:
        return _median(arr, axis=0)[None]
    if time_frames == 4:
        return _median(arr.reshape(4, 3, *arr.shape[1:]), axis=1)
    raise ValueError(f"time_frames must be 1, 4 or 12; got {time_frames}")


def preprocess_raw_patch(
    fields: dict,
    image_ids: Iterable[str],
    channels: Sequence[str] = tuple(BAND_NAMES),
    crop_size: int = 1,
    mask_clouds: bool = True,
) -> np.ndarray:
    """Full raw-patch -> stored-composite path (steps 1-4).

    Args:
        fields: band name -> (T_acq, H, W) array, plus "SCL" if `mask_clouds`.
        image_ids: T_acq product identifiers carrying the acquisition date.
        channels: bands to keep, in output order.
        crop_size: centre-crop size.
        mask_clouds: apply the SCL mask.

    Returns:
        (12, len(channels), crop_size, crop_size) float32 array of raw
        reflectance composites — NOT normalised.
    """
    keep = cloud_mask(fields["SCL"]) if mask_clouds else None

    bands = []
    for ch in channels:
        b = fields[ch]
        bands.append(np.where(keep, b, 0) if keep is not None else b)
    stack = np.stack(bands, axis=1).astype(np.float32)  # (T_acq, C, H, W)

    comp = monthly_composite(stack, image_ids)          # (12, C, H, W)
    return centre_crop(comp, crop_size)
