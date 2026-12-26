"""Synthetic round-trip for make_pixel_dataset_wide.py.

Every cell is encoded as month*1000 + band_index, so a scrambled time or band
axis is immediately visible rather than merely plausible. Also forces chunking
(3 chunks over 7 pixels) so a chunk-boundary bug shows up.
"""
import importlib.util as u
import os
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd

HERE = "/tmp"
SCRIPT = "/work/inference/prepare/make_pixel_dataset_wide.py"
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

N = 7
rows = []
for i in range(N):
    r = {"field_id": f"Id_{i // 3}", "plon": 70.0 + i / 1000, "plat": 51.0 + i / 1000}
    for m in range(1, 13):
        for bi, b in enumerate(BANDS):
            r[f"m{m:02d}_{b}"] = m * 1000 + bi
    rows.append(r)
df = pd.DataFrame(rows)

# pixel 2 is an all-null row: what the STRIDE lattice leaves behind in the CSV
# when dropNulls is false. It must be skipped, not turned into 120 ones.
for b in BANDS:
    for m in range(1, 13):
        df.loc[2, f"m{m:02d}_{b}"] = np.nan
df.loc[2, "plon"] = np.nan
df.loc[2, "plat"] = np.nan

# pixel 3 loses March entirely; pixel 5 loses only B8 in July (partial month)
for b in BANDS:
    df.loc[3, f"m03_{b}"] = np.nan
df.loc[5, "m07_B8"] = np.nan

csv = os.path.join(HERE, "wide_synth.csv")
h5 = os.path.join(HERE, "wide_synth.h5")
df.to_csv(csv, index=False)
for p in (h5,):
    if os.path.exists(p):
        os.remove(p)

subprocess.run([sys.executable, "/work/inference/prepare/make_pixel_dataset_wide.py",
                "--input", "/tmp/wide_synth.csv",
                "--output", "/tmp/wide_synth.h5",
                "--chunk-rows", "3", "--overwrite"], check=True)

with h5py.File(h5, "r") as f:
    img = f["images"][:]
    ids = [s.decode() if isinstance(s, bytes) else s for s in f["im_ids"][:]]
    fld = [s.decode() if isinstance(s, bytes) else s for s in f["meta"]["field_id"][:]]
    mis = f["meta"]["n_missing_months"][:]
    lon = f["meta"]["lon"][:]
    chans = list(f.attrs["channels"])

ok = True


def check(name, cond, detail=""):
    global ok
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")
    ok = ok and bool(cond)


# CSV row 2 is all-null and must be skipped, so the HDF5 holds N-1 pixels.
# `h[i]` maps a CSV row index to its row in the HDF5.
KEPT = [0, 1, 3, 4, 5, 6]
NK = len(KEPT)
h = {csv_row: k for k, csv_row in enumerate(KEPT)}

check("all-null row skipped", img.shape == (NK, 12, 10, 1, 1), str(img.shape))
check("channels attr", chans == BANDS)
check("n pixels", len(ids) == NK and len(fld) == NK)
check("field ids", fld == [f"Id_{i // 3}" for i in KEPT], str(fld))
check("lon preserved", np.allclose(lon, [70.0 + i / 1000 for i in KEPT]))

a = img[:, :, :, 0, 0]

# pixel 0: every (month, band) cell must equal month*1000 + band_index.
want = np.array([[m * 1000 + bi for bi in range(10)] for m in range(1, 13)],
                dtype=np.float32)
check("month-major layout, pixel 0", np.array_equal(a[h[0]], want))
check("month axis not transposed", a[h[0]][0, 0] == 1000 and a[h[0]][11, 0] == 12000,
      f"jan_B2={a[h[0]][0, 0]} dec_B2={a[h[0]][11, 0]}")
check("band axis order", a[h[0]][5, 9] == 6009, f"jun_B12={a[h[0]][5, 9]}")

# pixel 6 is alone in the last chunk of 3+3+1 -- a boundary bug lands here.
check("chunk boundary, pixel 6", np.array_equal(a[h[6]], want))

# missing handling: --missing masked writes 1.0
check("full month gap -> 1.0", np.all(a[h[3]][2] == 1.0), str(a[h[3]][2][:3]))
check("other months of that pixel intact", np.array_equal(a[h[3]][3], want[3]))
# A partially-missing month is COUNTED as missing (gaps uses .any(axis=2)) but
# only the NaN band is replaced -- the other nine keep their real values. That
# is exactly what make_pixel_dataset.py:89,95 does, so the two readers agree.
# Matching the verified path matters more than tidiness here. It is also
# unreachable from this export: updateMask(SCL<9) masks a pixel across all ten
# bands at once, so a month is either wholly present or wholly null.
check("partial month: only the NaN band filled",
      a[h[5]][6][BANDS.index("B8")] == 1.0
      and np.array_equal(np.delete(a[h[5]][6], BANDS.index("B8")),
                         np.delete(want[6], BANDS.index("B8"))),
      f"B8={a[h[5]][6][BANDS.index('B8')]} B2={a[h[5]][6][0]}")
check("n_missing_months", list(mis) == [0, 0, 1, 0, 1, 0], str(list(mis)))

check("pix_id format", ids[0] == "Id_0|70.0|51.0", ids[0])
check("pix_id unique", len(set(ids)) == NK)

print("\nALL PASS" if ok else "\nFAILURES ABOVE")
sys.exit(0 if ok else 1)
