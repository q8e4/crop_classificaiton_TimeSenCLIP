#!/usr/bin/env python
"""Pre-flight check: is this server able to run the census pipeline?

Checks the things that actually go wrong -- a CPU-only torch wheel, a missing
input file, not enough RAM for the head -- and prints the --fit-sample the
machine can afford. Exits non-zero if anything is a hard blocker.

    python server/check_env.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

ok, warn, fail = [], [], []


def check(name, fn):
    try:
        msg, level = fn()
    except Exception as exc:                                   # noqa: BLE001
        fail.append(f"{name}: raised {type(exc).__name__}: {exc}")
        return
    {"ok": ok, "warn": warn, "fail": fail}[level].append(f"{name}: {msg}")


def _python():
    v = sys.version_info
    return f"{v.major}.{v.minor}.{v.micro}", "ok" if v >= (3, 10) else "fail"


def _torch():
    import torch
    if not torch.cuda.is_available():
        return (f"{torch.__version__} but CUDA NOT available -- the encoder "
                f"will run on CPU (hours, not minutes)"), "warn"
    i = torch.cuda.get_device_properties(0)
    return (f"{torch.__version__}, {i.name}, {i.total_memory / 2**30:.1f} GiB "
            f"VRAM, sm_{i.major}{i.minor}"), "ok"


def _packages():
    import h5py, numpy, pandas, sklearn          # noqa: F401
    from PIL import Image                        # noqa: F401
    import einops                                # noqa: F401
    return (f"numpy {numpy.__version__}, pandas {pandas.__version__}, "
            f"sklearn {sklearn.__version__}, h5py {h5py.__version__}"), "ok"


def _ram():
    try:
        pages = os.sysconf("SC_PHYS_PAGES"); size = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return "could not read; pass --fit-sample yourself", "warn"
    gib = pages * size / 2**30
    # ~16 bytes per row per feature at 512 features, and a fold trains on 4/5
    # of the rows. Leave half the machine for everything else.
    afford = int(gib / 2 * 2**30 / (16 * 512))
    return (f"{gib:.0f} GiB total -> --fit-sample up to about "
            f"{afford:,} rows (half the machine)"), "ok"


def _inputs():
    need = {
        "data/prepared/kz2025_allpx_s3.h5": 400 * 2**20,
        "checkpoints/TimeSenCLIP_1x1.ckpt": 30 * 2**20,
        "data/kz_labels.csv": 1_000,
        "data/kz_fields.csv": 1_000,
    }
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        return "MISSING " + ", ".join(missing), "fail"
    small = [f"{p} is only {os.path.getsize(p) / 2**20:.1f} MiB"
             for p, m in need.items() if os.path.getsize(p) < m]
    if small:
        return "present but suspicious: " + "; ".join(small), "warn"
    return ", ".join(f"{p.split('/')[-1]} {os.path.getsize(p) / 2**20:.0f} MiB"
                     for p in need), "ok"


def _pixels():
    import h5py
    with h5py.File("data/prepared/kz2025_allpx_s3.h5", "r") as f:
        n, t, b = f["images"].shape[:3]
        nf = len(set(x.decode() if isinstance(x, bytes) else x
                     for x in f["meta"]["field_id"][:]))
    if (t, b) != (12, 10):
        return f"expected 12 months x 10 bands, got {t} x {b}", "fail"
    return f"{n:,} pixels, {nf} fields, {t} months x {b} bands", "ok"


def _disk():
    st = os.statvfs(".")
    free = st.f_bavail * st.f_frsize / 2**30
    # The embedding cache is n_pixels x 512 x 4 bytes = 3.31 GB, plus PNGs.
    return (f"{free:.1f} GiB free (need about 5 GiB: 3.4 for the embedding "
            f"cache, the rest for PNGs)"), ("ok" if free > 5 else "fail")


for name, fn in [("python", _python), ("torch", _torch),
                 ("packages", _packages), ("ram", _ram),
                 ("inputs", _inputs), ("pixels", _pixels), ("disk", _disk)]:
    check(name, fn)

for line in ok:
    print(f"  ok    {line}")
for line in warn:
    print(f"  WARN  {line}")
for line in fail:
    print(f"  FAIL  {line}")
print()
if fail:
    print(f"{len(fail)} blocker(s) -- fix these before running the pipeline.")
    sys.exit(1)
print("ready." + ("  Warnings above are not blockers." if warn else ""))
