#!/usr/bin/env python
"""STATUS: NEVER SUCCESSFULLY EXECUTED. Written but never run to completion --
the one attempt was interrupted before it produced output, so typos may remain.
Verify against check_env.py, which IS smoke-tested, before relying on a verdict.

Measure, don't guess: will this machine finish the census run?

check_env.py answers "are the pieces present". This answers "are they big
enough", by actually running each expensive stage at small size and
extrapolating. Takes a couple of minutes and touches nothing on disk.

    python server/probe_resources.py                  # everything
    python server/probe_resources.py --fit-sample 0   # plan for every pixel
    python server/probe_resources.py --skip-encoder   # head only

WHAT IT MEASURES

  stage 2  encoder throughput in pixels/second on --device, extrapolated to the
           full census; peak VRAM if CUDA.
  stage 3  peak RSS and wall time of one head fit at three row counts, fitted
           to a line and extrapolated to --fit-sample. This is the stage that
           was OOM-killed twice on the laptop, so it is the one worth probing.

CAVEATS, STATED UP FRONT

  * ru_maxrss is a high-water mark for the whole process and never falls, so
    the row counts are probed in increasing order and each reading is read as
    the peak for the largest fit so far. Good enough to size a machine; not a
    profiler.
  * Without an embedding cache the head is probed on random vectors. Memory
    does not depend on the values, so that figure stands. Wall time does --
    lbfgs iterates until it converges -- so the time estimate is marked
    UNRELIABLE in that case.
"""
from __future__ import annotations

import argparse
import os
import resource
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "kazakhstan"))

PIXELS = "data/prepared/kz2025_allpx_s3.h5"
CACHE = "artifacts/emb_allpx_s3.npy"
CKPT = "checkpoints/TimeSenCLIP_1x1.ckpt"
N_CENSUS = 1_615_363          # rows in the census; re-read from the HDF5 below
FOLD_FRACTION = 0.8           # StratifiedGroupKFold(5) trains on 4/5 of fields


def maxrss_gib() -> float:
    """Peak RSS of this process. Linux reports KiB, macOS bytes."""
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 2**20 if sys.platform != "darwin" else kb / 2**30


def total_ram_gib() -> float | None:
    try:
        return (os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / 2**30
    except (ValueError, OSError):
        return None


def available_ram_gib() -> float | None:
    """MemAvailable, which is what the OOM killer effectively goes by."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


# ── stage 2: the encoder ────────────────────────────────────────────────────
def probe_encoder(device: str, n_probe: int, batch: int) -> None:
    import h5py
    import torch

    from timesenclip import load_encoder
    from timesenclip.preprocess import normalize

    print("\n=== stage 2: encoder ===")
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("  CUDA requested but torch reports none -- this wheel is "
                  "CPU-only. Reinstall torch before timing anything.")
            return
        p = torch.cuda.get_device_properties(0)
        print(f"  device    {p.name}, {p.total_memory / 2**30:.1f} GiB VRAM")
        torch.cuda.reset_peak_memory_stats()
    else:
        print(f"  device    {device}")

    with h5py.File(PIXELS, "r") as f:
        dset = f["images"]
        n, n_t, n_b = dset.shape[:3]
        model = load_encoder(CKPT, device=device, spectral_bands=n_b,
                             time_frames=n_t)
        k = min(n_probe, n)

        # One warm-up batch: the first CUDA call pays kernel compilation and
        # allocator setup, and timing that would flatter nothing.
        with torch.no_grad():
            raw = dset[0:batch]
            x = normalize(raw.reshape(-1, n_b, 1, 1), clamp=True
                          ).reshape(len(raw), n_t, n_b, 1, 1)
            model.inference(torch.from_numpy(np.ascontiguousarray(x)).to(device))
        if device.startswith("cuda"):
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, k, batch):
                raw = dset[i:i + batch]
                x = normalize(raw.reshape(-1, n_b, 1, 1), clamp=True
                              ).reshape(len(raw), n_t, n_b, 1, 1)
                e = model.inference(torch.from_numpy(
                    np.ascontiguousarray(x)).to(device)).float().cpu()
                e = e / e.norm(dim=-1, keepdim=True)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

    rate = k / dt
    full = n / rate
    print(f"  probed    {k:,} pixels in {dt:.1f} s  ->  {rate:,.0f} px/s")
    print(f"  full run  {n:,} pixels  ->  {full / 60:.1f} min")
    if device.startswith("cuda"):
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"  peak VRAM {peak:.2f} GiB at batch {batch} "
              f"(the model is 8.2 M params; this is tiny on purpose)")
    if full > 3600:
        print("  WARNING   over an hour. On a GPU that means the HDF5 read is "
              "the bottleneck, not the model -- check the disk.")


# ── stage 3: the head ───────────────────────────────────────────────────────
def probe_head(fit_sample: int, sizes: list[int]) -> None:
    from sklearn.exceptions import ConvergenceWarning
    import warnings

    import train_heads as T

    print("\n=== stage 3: head fit ===")
    real = os.path.exists(CACHE)
    if real:
        E = np.load(CACHE, mmap_mode="r")
        dim = E.shape[1]
        print(f"  source    {CACHE}, real embeddings, {E.shape[1]} features")
    else:
        dim = 512
        print("  source    no embedding cache yet -> RANDOM vectors. "
              "The memory figure holds; the TIME figure does not.")

    rng = np.random.default_rng(0)
    base = maxrss_gib()
    rows_seen, gib_seen, secs_seen = [], [], []

    for s in sizes:
        if real:
            idx = np.sort(rng.choice(len(E), min(s, len(E)), replace=False))
            X = np.ascontiguousarray(E[idx])
        else:
            X = rng.standard_normal((s, dim), dtype=np.float32)
            X /= np.linalg.norm(X, axis=1, keepdims=True)
        # Four classes in the same proportion the census has: wheat dominates.
        y = rng.choice(4, len(X), p=[0.80, 0.09, 0.08, 0.03])

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            T.build("logreg_scaled", 4, 0).fit(X, y)
        dt = time.perf_counter() - t0
        peak = maxrss_gib() - base
        rows_seen.append(len(X)); gib_seen.append(peak); secs_seen.append(dt)
        print(f"  {len(X):>9,} rows   peak +{peak:5.2f} GiB   {dt:6.1f} s")
        del X, y

    # Both cost curves are linear in rows; fit a line through the probes.
    gib_per_row = np.polyfit(rows_seen, gib_seen, 1)[0]
    sec_per_row = np.polyfit(rows_seen, secs_seen, 1)[0]
    bytes_per_row_per_feat = gib_per_row * 2**30 / dim
    print(f"  measured  {bytes_per_row_per_feat:.1f} bytes per row per feature "
          f"(the documented rule of thumb is ~16)")

    target = fit_sample if fit_sample else N_CENSUS
    per_fold = target * FOLD_FRACTION if not fit_sample else target
    need = per_fold * gib_per_row
    secs = per_fold * sec_per_row * 5          # five folds

    print(f"\n  plan      --fit-sample {fit_sample} "
          f"({'every pixel' if not fit_sample else f'{fit_sample:,} rows'})")
    print(f"  per fold  {per_fold:,.0f} rows  ->  {need:.1f} GiB, "
          f"{secs / 60:.1f} min for all five folds"
          + ("" if real else "   <-- TIME UNRELIABLE, random data"))

    tot, avail = total_ram_gib(), available_ram_gib()
    if avail is not None:
        print(f"  machine   {tot:.0f} GiB total, {avail:.0f} GiB available now")
        if need > avail:
            print(f"  VERDICT   WILL BE KILLED. Needs {need:.1f} GiB, "
                  f"{avail:.0f} GiB free. Lower --fit-sample to about "
                  f"{int(avail * 0.6 / gib_per_row):,}.")
        elif need > avail * 0.7:
            print(f"  VERDICT   TIGHT. {need:.1f} of {avail:.0f} GiB. It may "
                  f"run, but anything else starting on this box will push it "
                  f"into swap -- which looks like a hang, not a crash.")
        else:
            print(f"  VERDICT   fits, {need:.1f} of {avail:.0f} GiB "
                  f"({100 * need / avail:.0f}%).")
    else:
        print(f"  machine   could not read /proc/meminfo; needs {need:.1f} GiB")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-sample", type=int, default=None,
                    help="Rows the head would train on. 0 = every pixel. "
                         "Default: whatever run_pipeline.sh would pick.")
    ap.add_argument("--device", default=None)
    ap.add_argument("--encode-probe", type=int, default=20480)
    ap.add_argument("--encode-batch", type=int, default=2048,
                    help="2048 is the reproducible setting; see predict.py")
    ap.add_argument("--skip-encoder", action="store_true")
    ap.add_argument("--sizes", default="25000,50000,100000",
                    help="Row counts to probe the head at, increasing")
    args = ap.parse_args()

    for p in (PIXELS, CKPT):
        if not os.path.exists(p):
            sys.exit(f"missing {p} -- run server/check_env.py first")

    if args.device is None:
        import torch
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if args.fit_sample is None:
        gib = total_ram_gib() or 8
        args.fit_sample = (0 if gib >= 48 else 1_200_000 if gib >= 32
                           else 500_000 if gib >= 16
                           else 200_000 if gib >= 8 else 40_000)
        print(f"--fit-sample not given; using {args.fit_sample} "
              f"(what run_pipeline.sh picks at {gib:.0f} GiB)")

    if not args.skip_encoder:
        probe_encoder(args.device, args.encode_probe, args.encode_batch)
    probe_head(args.fit_sample, [int(s) for s in args.sizes.split(",")])
    print("\nNothing was written. Re-run with a different --fit-sample to "
          "re-plan.")


if __name__ == "__main__":
    main()
