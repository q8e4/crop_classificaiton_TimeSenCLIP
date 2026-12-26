"""Dataset readers for TimeSenCLIP inference.

Two on-disk layouts are supported.

RAW Sen4Map (what https://datapub.fz-juelich.de/sen4map/ serves)
---------------------------------------------------------------
    /<Lucas_Point_xxxxxxxx>            HDF5 *dataset*, compound dtype,
                                       shape (T_acq, 64, 64)
        fields: B2 B3 B4 B5 B6 B7 B8 B8A B11 B12  (uint16), SCL (uint8)
        attrs:  Image_ID (T_acq product ids), Coordinates [lon, lat],
                lc1, lu1, nuts0, lc1_label, ... (full LUCAS survey record)

COMPACT 1x1 (what `experiments/europe/prepare_sen4map.py` writes, and what the model wants)
--------------------------------------------------------------------------------
    /<Lucas_Point_xxxxxxxx>            HDF5 *group*
        image                          (12, 10, S, S) float32 raw composites
        attrs: lon, lat, lc1, lu1, nuts0, ...

Both yield samples of `{"image": (T, C, S, S) float32 normalised, "im_id": str}`
plus any label columns.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import (
    BAND_NAMES, band_indices, normalize, preprocess_raw_patch, temporal_reduce,
)
from .taxonomy import CSV_COLUMN, TAXONOMIES


def collate(batch: List[dict]) -> dict:
    """Stack tensors, keep everything else as a plain list."""
    out = {}
    for key in batch[0]:
        vals = [b[key] for b in batch]
        out[key] = torch.stack(vals) if isinstance(vals[0], torch.Tensor) else vals
    return out


class _LazyH5:
    """Per-worker HDF5 handle, so `num_workers > 0` is safe."""

    def __init__(self, path: str):
        self.path = path
        self._f: Optional[h5py.File] = None

    @property
    def file(self) -> h5py.File:
        if self._f is None:
            self._f = h5py.File(self.path, "r", libver="latest", swmr=True)
        return self._f

    def __del__(self):
        if self._f is not None:
            try:
                self._f.close()
            except Exception:
                pass


class Sen4Map1x1Dataset(Dataset):
    """Reads the compact preprocessed layout: one `image` array per point.

    Args:
        h5_path: compact HDF5 written by `experiments/europe/prepare_sen4map.py`.
        channels: band subset/order; must match how the model was built.
        crop_size: centre-crop applied on top of what is stored.
        time_frames: 12 (as stored), or 1 / 4 for temporal-ablation modes.
        clamp: clip normalised values to [0, 1] (matches training).
        labels_csv: optional CSV with `im_id` + label columns; when given, label
            indices for every taxonomy are attached to each sample.
        return_coords: attach [lon, lat].
    """

    def __init__(
        self,
        h5_path: str,
        channels: Sequence[str] = tuple(BAND_NAMES),
        crop_size: int = 1,
        time_frames: int = 12,
        clamp: bool = True,
        labels_csv: Optional[str] = None,
        return_coords: bool = True,
    ):
        self.h5 = _LazyH5(h5_path)
        self.channels = list(channels)
        self.band_idx = band_indices(self.channels)
        self.crop_size = crop_size
        self.time_frames = time_frames
        self.clamp = clamp
        self.return_coords = return_coords

        with h5py.File(h5_path, "r") as f:
            # "packed": root arrays `images` + `im_ids` (compact, the default
            # written by prepare_sen4map.py).  Otherwise one group per point,
            # each holding an `image` dataset (upstream's layout).
            self.packed = "images" in f and "im_ids" in f
            if self.packed:
                self.keys: List[str] = [
                    s.decode() if isinstance(s, bytes) else str(s)
                    for s in f["im_ids"][:]
                ]
                self._meta = {
                    k: f["meta"][k][:] for k in f["meta"]
                } if "meta" in f else {}
            else:
                self.keys = list(f.keys())
                self._meta = {}

        # Row index into the packed arrays, which `_attach_labels` may reorder.
        self._row = {k: i for i, k in enumerate(self.keys)}
        self.order = list(range(len(self.keys)))

        self.label_cols: List[str] = []
        self.labels: Dict[str, np.ndarray] = {}
        if labels_csv:
            self._attach_labels(labels_csv)
        else:
            self._labels_from_lucas_attrs()

    def _labels_from_lucas_attrs(self) -> None:
        """Derive lc / lu / crop labels from the carried-over LUCAS codes.

        Lets a prepared file be scored without a CSV. Bioregion and EUNIS are
        not part of the LUCAS record, so those still need `labels_csv`.
        """
        from .taxonomy import crop_to_index, lc1_to_index, lu1_to_index

        if not self.packed or "lc1" not in self._meta:
            return

        def _dec(v):
            return v.decode() if isinstance(v, bytes) else str(v)

        lc1 = [_dec(v) for v in self._meta["lc1"]]
        self.labels["lc_label"] = np.array([lc1_to_index(c) for c in lc1])
        self.labels["crop_label"] = np.array([crop_to_index(c) for c in lc1])
        self.label_cols += ["lc_label", "crop_label"]

        if "lu1" in self._meta:
            lu1 = [_dec(v) for v in self._meta["lu1"]]
            self.labels["lu_label"] = np.array([lu1_to_index(c) for c in lu1])
            self.label_cols.append("lu_label")

    def _attach_labels(self, labels_csv: str) -> None:
        import pandas as pd

        meta = pd.read_csv(labels_csv, dtype={"im_id": str})
        meta = meta[meta["im_id"].isin(set(self.keys))]
        if meta.empty:
            raise ValueError(
                f"No im_id in {labels_csv} matches a key in the HDF5 file. "
                f"Example HDF5 key: {self.keys[0]!r}"
            )
        # Intersect and reorder the sample list to the CSV rows we can label.
        meta = meta.drop_duplicates("im_id").reset_index(drop=True)
        self.keys = meta["im_id"].tolist()
        self.order = [self._row[k] for k in self.keys]

        for tax, col in CSV_COLUMN.items():
            if col not in meta.columns:
                continue
            encoder = {name: i for i, name in enumerate(TAXONOMIES[tax])}
            # Unmapped / NaN (e.g. crop_label on non-crop points) -> -1, which
            # every metric in this package treats as "ignore".
            idx = meta[col].map(encoder).fillna(-1).astype(int).to_numpy()
            self.labels[f"{tax}_label"] = idx
            self.label_cols.append(f"{tax}_label")

        if {"lat", "lon"}.issubset(meta.columns):
            # NOTE: in the shipped Sen4Map_Test_all_labels.csv the `lat` and
            # `lon` columns are swapped relative to their names (`lat` holds
            # longitude).  We read positionally from the HDF5 attrs instead and
            # only fall back to the CSV when the attrs are absent.
            self._csv_lonlat = meta[["lat", "lon"]].to_numpy(dtype=np.float32)
        else:
            self._csv_lonlat = None

    def __len__(self) -> int:
        return len(self.keys)

    def _read_meta(self, row: int, name: str):
        if name not in self._meta:
            return None
        v = self._meta[name][row]
        return v.decode() if isinstance(v, bytes) else v

    def __getitem__(self, i: int) -> dict:
        im_id = self.keys[i]
        row = self.order[i]

        if self.packed:
            arr = np.asarray(self.h5.file["images"][row], dtype=np.float32)
        else:
            arr = np.asarray(self.h5.file[im_id]["image"][:], dtype=np.float32)
        arr = arr[:, self.band_idx]                           # (12, C, S, S)
        if self.crop_size < arr.shape[-1]:
            s = arr.shape[-1] // 2 - self.crop_size // 2
            arr = arr[..., s:s + self.crop_size, s:s + self.crop_size]

        arr = normalize(arr, self.channels, clamp=self.clamp)
        arr = temporal_reduce(arr, self.time_frames)

        sample = {"image": torch.from_numpy(np.ascontiguousarray(arr)), "im_id": im_id}
        for col in self.label_cols:
            sample[col] = int(self.labels[col][i])

        if self.return_coords:
            if self.packed:
                lon, lat = self._read_meta(row, "lon"), self._read_meta(row, "lat")
            else:
                attrs = self.h5.file[im_id].attrs
                lon, lat = attrs.get("lon"), attrs.get("lat")
            if lon is not None and lat is not None:
                sample["lon"], sample["lat"] = float(lon), float(lat)
        return sample


class Sen4MapRawDataset(Dataset):
    """Reads the raw Sen4Map download directly — no preprocessing pass needed.

    Convenient for a single country file, but it re-does the monthly compositing
    on every epoch and reads a full (T_acq, 64, 64, 11) record per sample.  For
    anything repeated, run `experiments/europe/prepare_sen4map.py` once instead.

    Labels are derived from the LUCAS `lc1` / `lu1` / `nuts0` attributes, so LC,
    LU and crop are available without a CSV.  Bioregion and EUNIS are NOT in the
    raw attributes — supply `labels_csv` for those.
    """

    def __init__(
        self,
        h5_path: str,
        channels: Sequence[str] = tuple(BAND_NAMES),
        crop_size: int = 1,
        time_frames: int = 12,
        clamp: bool = True,
        mask_clouds: bool = True,
        keys: Optional[Sequence[str]] = None,
    ):
        self.h5 = _LazyH5(h5_path)
        self.channels = list(channels)
        self.crop_size = crop_size
        self.time_frames = time_frames
        self.clamp = clamp
        self.mask_clouds = mask_clouds

        with h5py.File(h5_path, "r") as f:
            all_keys = list(f.keys())
        self.keys = [k for k in (keys if keys is not None else all_keys)
                     if k in set(all_keys)]

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int) -> dict:
        from .taxonomy import crop_to_index, lc1_to_index, lu1_to_index

        im_id = self.keys[i]
        ds = self.h5.file[im_id]
        rec = ds[:]                       # compound (T_acq, 64, 64)

        fields = {ch: rec[ch] for ch in self.channels}
        if self.mask_clouds:
            fields["SCL"] = rec["SCL"]

        image_ids = [
            s.decode() if isinstance(s, bytes) else str(s)
            for s in ds.attrs["Image_ID"]
        ]
        arr = preprocess_raw_patch(
            fields, image_ids, self.channels, self.crop_size, self.mask_clouds,
        )
        arr = normalize(arr, self.channels, clamp=self.clamp)
        arr = temporal_reduce(arr, self.time_frames)

        def _attr(name, default=""):
            v = ds.attrs.get(name, default)
            return v.decode() if isinstance(v, bytes) else v

        lc1, lu1 = str(_attr("lc1")), str(_attr("lu1"))
        coords = np.asarray(ds.attrs.get("Coordinates", [np.nan, np.nan]),
                            dtype=np.float32)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(arr)),
            "im_id": im_id,
            "lc_label": lc1_to_index(lc1),
            "lu_label": lu1_to_index(lu1),
            "crop_label": crop_to_index(lc1),
            "lc1": lc1,
            "lu1": lu1,
            "nuts0": str(_attr("nuts0")),
            "lon": float(coords[0]),
            "lat": float(coords[1]),
        }


class ArrayDataset(Dataset):
    """Wraps an in-memory (N, 12, C, S, S) array of RAW reflectance.

    The escape hatch for bring-your-own data: build the array however you like
    (Google Earth Engine, sentinelhub, a stack of GeoTIFFs), hand it over, and
    normalisation plus temporal reduction are applied consistently here.
    """

    def __init__(
        self,
        array: np.ndarray,
        ids: Optional[Sequence[str]] = None,
        channels: Sequence[str] = tuple(BAND_NAMES),
        time_frames: int = 12,
        clamp: bool = True,
        already_normalized: bool = False,
    ):
        array = np.asarray(array, dtype=np.float32)
        if array.ndim == 3:                       # (N, 12, C) -> add 1x1 spatial
            array = array[:, :, :, None, None]
        if array.ndim != 5:
            raise ValueError(
                f"Expected (N, T, C, H, W) or (N, T, C); got shape {array.shape}"
            )
        if array.shape[2] != len(channels):
            raise ValueError(
                f"Channel axis is {array.shape[2]} but {len(channels)} band names "
                f"were given: {list(channels)}"
            )
        self.array = array
        self.channels = list(channels)
        self.time_frames = time_frames
        self.clamp = clamp
        self.already_normalized = already_normalized
        self.ids = list(ids) if ids is not None else [f"sample_{i}" for i in range(len(array))]

    def __len__(self) -> int:
        return len(self.array)

    def __getitem__(self, i: int) -> dict:
        arr = self.array[i]
        if not self.already_normalized:
            arr = normalize(arr, self.channels, clamp=self.clamp)
        arr = temporal_reduce(arr, self.time_frames)
        return {"image": torch.from_numpy(np.ascontiguousarray(arr)), "im_id": self.ids[i]}
