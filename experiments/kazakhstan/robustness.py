#!/usr/bin/env python
"""Robustness of the Kazakh crop head to choices that were never swept.

Three questions, none of which the reported +-figures cover:

  pixels    The 25 pixels per field were drawn ONCE in GEE with SEED=42. How
            much would a different draw change the answer? A truly independent
            draw needs a new export, but splitting each field's 25 into two
            DISJOINT halves of 12 gives two genuinely independent pixel samples
            of the same fields. Also sweeps the pixel count, never tuned.

  grouping  The 2 km single-linkage threshold was chosen, not justified. Sweeps
            0 (field-level only) -> 3 km. Beyond 3 km the 198 fields collapse
            into 4 clusters and 5-fold CV is impossible; at 10 km into 2, which
            IS the north/south split.

  zones     The endpoint: 2-fold north<->south across the ~61 km gap, with a
            size-matched random-zone control that separates "spatial
            extrapolation" from "smaller training set", and a matched
            comparison of all four candidate configurations.

    HEAD_JOBS=4 python experiments/kazakhstan/robustness.py --part all \
        | tee outputs/robustness.log
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import h5py
import numpy as np
import pandas as pd

import train_heads as T

CANDIDATES = [
    ("logreg", "field", "field-mean, unscaled  <- DEPLOYED"),
    ("logreg", "pixel", "pixel-trained, unscaled"),
    ("logreg_scaled", "pixel", "pixel + StandardScaler, C=1"),
    ("logreg_scaled_C10", "pixel", "pixel + StandardScaler, C=10"),
]
SCALED = ["logreg_scaled", "logreg_scaled_C10"]
CVSEEDS = list(range(3))
QUOTED = "logreg_scaled"          # C=1; C=10 was withdrawn on 2026-11-04


# ── shared loading ───────────────────────────────────────────────────────────
def load(h5="data/prepared/kz2025_pixels.h5", cache=None):
    """Frozen encoder, one forward pass, plus labels and geometry.

    `cache` is an .npy path for the embeddings; the 500-pixel file takes several
    minutes to encode and the sweeps re-use it across invocations.
    """
    import torch
    with h5py.File(h5, "r") as f:
        raw = f["images"][:]
        pf = np.array([s.decode() if isinstance(s, bytes) else str(s)
                       for s in f["meta"]["field_id"][:]])
    if cache and os.path.exists(cache):
        E = np.load(cache)
        assert len(E) == len(raw), f"{cache} has {len(E)} rows, h5 has {len(raw)}"
        print(f"embeddings loaded from {cache}  {E.shape}")
    else:
        x = T.normalize(raw.reshape(-1, raw.shape[2], 1, 1), clamp=True
                        ).reshape(len(raw), 12, raw.shape[2], 1, 1)
        m = T.load_encoder("checkpoints/TimeSenCLIP_1x1.ckpt", device="cpu")
        ch = []
        with torch.no_grad():
            for i in range(0, len(x), 4096):
                ch.append(m.inference(
                    torch.from_numpy(np.ascontiguousarray(x[i:i + 4096]))).float())
        E = torch.cat(ch)
        E = (E / E.norm(dim=-1, keepdim=True)).numpy()
        del x, ch
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.save(cache, E)
            print(f"embeddings cached to {cache}  {E.shape}")

    lab = pd.read_csv("data/kz_labels.csv").merge(
        pd.read_csv("data/kz_fields.csv")[["field_id", "lon", "lat"]],
        on="field_id", how="left")
    lab = lab[lab["field_id"].isin(set(pf))].reset_index(drop=True)
    vc = lab["crop_en"].value_counts()
    keep = [c for c in T.CANON if vc.get(c, 0) >= 5]
    lab = lab[lab["crop_en"].isin(keep)].reset_index(drop=True)
    y = lab["crop_en"].map({c: i for i, c in enumerate(keep)}).to_numpy()
    bf = pd.DataFrame({"f": pf, "r": np.arange(len(pf))})
    rows_of = {k: v["r"].to_numpy() for k, v in bf.groupby("f")}
    pix_rows = [rows_of[f] for f in lab["field_id"]]
    return dict(E=E, Ef=T.field_means(E, pix_rows), y=y, pix_rows=pix_rows,
                classes=keep, lon=lab["lon"].to_numpy(),
                lat=lab["lat"].to_numpy())


def go(d, name, unit, groups, seeds, folds, pix_rows=None):
    r = T.run_cv(name=name, X_pix=d["E"], X_fld=d["Ef"], y=d["y"],
                 pix_rows=pix_rows if pix_rows is not None else d["pix_rows"],
                 groups=groups, n_cls=len(d["classes"]), seeds=seeds,
                 unit=unit, protocol="spatial", folds=folds)
    p = r.pop("_last_pred", None)
    return r["field_mean"][0], r["field_mean"][1], r.get("acc"), p


def barley_recall(d, p):
    bi = d["classes"].index("barley")
    return 100.0 * (p[d["y"] == bi] == bi).mean()


def compact(d, sel):
    """Restrict the embedding matrix to the selected rows and remap pix_rows.

    Without this, every loky worker receives the full (107500, 512) matrix --
    220 MB per worker. Compacting a 25-pixel draw brings it back to 10 MB, so
    a draw from the 500-pixel file costs no more than the original export did.
    """
    flat = np.concatenate(sel)
    uniq, inv = np.unique(flat, return_inverse=True)
    E2 = np.ascontiguousarray(d["E"][uniq])
    rows, off = [], 0
    for s in sel:
        rows.append(inv[off:off + len(s)])
        off += len(s)
    return dict(d, E=E2, Ef=T.field_means(E2, rows), pix_rows=rows)


def disjoint_draws(pix_rows, k, seed, n_draws):
    """`n_draws` sets of k pixels per field, pairwise DISJOINT within each field.

    A field's pixels are permuted once, then cut into consecutive blocks of k,
    so no pixel appears in two draws. This is what makes the draws independent;
    sampling k-of-N repeatedly would overlap by k^2/N and understate the spread.
    """
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(r) for r in pix_rows]
    avail = min(len(r) for r in pix_rows) // k
    n = min(n_draws, avail)
    return [[p[i * k:(i + 1) * k] for p in perms] for i in range(n)], n


# ── part 1: the pixel draw ───────────────────────────────────────────────────
def part_pixels(d):
    print("=" * 78)
    print("PART 1  Does the random draw of 25 pixels matter?")
    print("=" * 78)
    g = T.spatial_groups(d["lon"], d["lat"], 2.0)
    pr = d["pix_rows"]

    print("\n1a. Disjoint halves -- 12 pixels each, NO pixel shared between A and B")
    print(f"    {'split':<10}{'half A':>16}{'half B':>16}{'|A-B|':>10}")
    gaps = []
    for s in range(3):
        rng = np.random.default_rng(100 + s)
        A, B = [], []
        for r in pr:
            q = rng.permutation(r)
            A.append(q[:12]); B.append(q[12:24])
        ma, sa, _, _ = go(d, "logreg_scaled_C10", "pixel", g, CVSEEDS, 5, A)
        mb, sb, _, _ = go(d, "logreg_scaled_C10", "pixel", g, CVSEEDS, 5, B)
        gaps.append(abs(ma - mb))
        print(f"    split {s:<4}{ma:>10.1f} +-{sa:<4.1f}{mb:>10.1f} +-{sb:<4.1f}"
              f"{abs(ma - mb):>10.1f}")
    print(f"\n    mean |A-B| = {np.mean(gaps):.1f} pp, max = {np.max(gaps):.1f} pp")
    print(f"    E|A-B| = 1.13*sigma for independent A,B, so sigma(12 px) ~ "
          f"{np.mean(gaps) / 1.13:.1f} pp.")
    print("    Extrapolating as 1/sqrt(k) gives sigma(25 px) ~ "
          f"{np.mean(gaps) / 1.13 / np.sqrt(25 / 12):.1f} pp, which is COMPARABLE")
    print("    to the +-3.6 fold-partition spread, not larger. They are")
    print("    independent sources, so the honest combined figure is ~+-5 pp,")
    print("    and the reported +-3.6 omits half of it. Run --part draws on the")
    print("    500-pixel export to measure sigma(25) instead of extrapolating.")

    print("\n1b. Pixel count (subsampled without replacement, 2 draws each)")
    print(f"    {'k px':<8}{'draw 0':>16}{'draw 1':>16}{'spread':>10}")
    for k in (1, 5, 12, 20, 25):
        vals = []
        for i in range(1 if k == 25 else 2):
            prk = pr if k == 25 else [
                np.random.default_rng(200 + 10 * k + i).choice(r, k, replace=False)
                for r in pr]
            m, s, _, _ = go(d, "logreg_scaled_C10", "pixel", g, CVSEEDS, 5, prk)
            vals.append((m, s))
        cells = "".join(f"{m:>10.1f} +-{s:<4.1f}" for m, s in vals)
        sp = (f"{abs(vals[0][0] - vals[1][0]):>10.1f}" if len(vals) > 1
              else f"{'-':>10}")
        print(f"    {k:<8}{cells}{sp}")
    print("\n    The curve has NOT saturated at 25, so 25 is the export limit,")
    print("    not an optimum. CAUTION: do NOT read the 'spread' column as a")
    print("    variance -- both draws come from the same 25 pixels, so they")
    print("    overlap by k^2/25 (48 % at k=12, 80 % at k=20) and the apparent")
    print("    spread collapses for that reason alone. --part count on the")
    print("    500-pixel export uses pairwise-disjoint draws instead.")


# ── part 2: the grouping threshold ───────────────────────────────────────────
def part_grouping(d):
    print("\n" + "=" * 78)
    print("PART 2  Was 2 km the right grouping threshold?")
    print("=" * 78)
    print(f"{'grouping':<26}{'clusters':>9}", end="")
    for h in SCALED:
        print(f"{h:>22}", end="")
    print()
    for km in (0.0, 0.5, 1.0, 2.0, 3.0):
        g = ((np.arange(len(d["y"])) + 1) if km == 0
             else T.spatial_groups(d["lon"], d["lat"], km))
        tag = "field only (no spatial)" if km == 0 else f"single-linkage {km} km"
        print(f"{tag:<26}{len(np.unique(g)):>9}", end="")
        for h in SCALED:
            m, s, _, _ = go(d, h, "pixel", g, CVSEEDS, 5)
            print(f"{m:>14.1f} +-{s:<5.1f}", end="")
        print()
    print("\nMonotone, and flat between 2 and 3 km: 2 km captures essentially")
    print("all the neighbour leakage that CV can capture. Finer thresholds")
    print("inflate. Beyond 3 km CV is impossible -- 5 km leaves 4 clusters,")
    print("10 km leaves 2, which IS the north/south split (part 3).")


# ── part 3: the zones ────────────────────────────────────────────────────────
def part_zones(d):
    y, n = d["y"], len(d["classes"])
    zone = (d["lat"] > T.ASTANA_LAT).astype(int)
    g2 = T.spatial_groups(d["lon"], d["lat"], 2.0)
    n_north = int((zone == 1).sum())

    print("\n" + "=" * 78)
    print("PART 3  North <-> south across the ~61 km gap")
    print("=" * 78)
    print(f"north {n_north} / south {len(y) - n_north}; 2 folds, pooled: every")
    print("field predicted by a model trained on the OTHER zone only.\n")

    print(f"{'configuration':<40}{'2 km CV':>12}{'N<->S':>10}{'drop':>8}"
          f"{'barley R':>10}")
    print("-" * 80)
    res = {}
    for name, unit, desc in CANDIDATES:
        cv, cvs, _, _ = go(d, name, unit, g2, CVSEEDS, 5)
        zo, _, _, p = go(d, name, unit, zone, [0], 2)
        res[(name, unit)] = (cv, zo)
        print(f"{desc:<40}{cv:>7.1f} +-{cvs:<3.1f}{zo:>10.1f}{zo - cv:>8.1f}"
              f"{barley_recall(d, p):>9.0f}%")
    maj = np.full(len(y), np.bincount(y).argmax())
    print(f"{'always-wheat baseline':<40}{T.macro_f1(y, maj, n):>12.1f}"
          f"{T.macro_f1(y, maj, n):>10.1f}{0.0:>8.1f}{0:>9.0f}%")

    dep, best = res[("logreg", "field")], res[("logreg_scaled", "pixel")]
    print(f"\nThe headline gain, measured two ways:")
    print(f"  under 2 km grouped CV : {dep[0]:.1f} -> {best[0]:.1f}"
          f"  = {best[0] - dep[0]:+.1f} pp")
    print(f"  across the 61 km gap  : {dep[1]:.1f} -> {best[1]:.1f}"
          f"  = {best[1] - dep[1]:+.1f} pp")
    print("  The reported gain is largely a property of the CV protocol.")

    print("\n" + "-" * 78)
    print("Size-matched control: is the drop geography, or a smaller train set?")
    print("Randomly relabel 124 fields 'north' and 74 'south' -- same fold")
    print("sizes, same 2-fold protocol, geography destroyed. 10 assignments.")
    print("-" * 78)
    for h in SCALED:
        real, _, _, p = go(d, h, "pixel", zone, [0], 2)
        vals, brs = [], []
        for s in range(10):
            rng = np.random.default_rng(1000 + s)
            fake = np.zeros(len(y), int)
            fake[rng.permutation(len(y))[:n_north]] = 1
            m, _, _, pp = go(d, h, "pixel", fake, [0], 2)
            vals.append(m)
            brs.append(barley_recall(d, pp))
        print(f"\n  {h}")
        print(f"    real zones (61 km gap)      : {real:5.1f}"
              f"   barley recall {barley_recall(d, p):.0f}%")
        print(f"    random zones, same 124/74   : {np.mean(vals):5.1f}"
              f" +-{np.std(vals):.1f}   barley recall "
              f"{np.mean(brs):.0f}% +-{np.std(brs):.0f}")
        print(f"    -> spatial extrapolation costs {np.mean(vals) - real:.1f} pp;"
              f" the rest is the 2-fold split itself")


# ── part 4: the pixel draw, MEASURED (needs the 500-pixel export) ────────────
def part_draws(d, k=25, n_draws=20, seeds=(0, 1)):
    """Direct measurement of the pixel-draw variance.

    With 500 pixels per field, 20 draws of 25 fit side by side with no pixel
    shared between any two. The spread across those 20 IS the quantity that the
    reported +-figures omit -- no 1/sqrt(k) extrapolation, no overlap artefact.
    """
    print("=" * 78)
    print(f"PART 4  Pixel-draw variance, MEASURED: {n_draws} disjoint draws of {k}")
    print("=" * 78)
    g = T.spatial_groups(d["lon"], d["lat"], 2.0)
    draws, n = disjoint_draws(d["pix_rows"], k, 7, n_draws)
    print(f"{n} pairwise-disjoint draws of {k} px/field available "
          f"(from {min(len(r) for r in d['pix_rows'])} px/field)")
    print(f"head {QUOTED}, 2 km grouping, {len(seeds)} CV seeds per draw\n")
    print(f"    {'draw':<8}{'macro-F1':>12}{'seed spread':>14}")
    vals = []
    for i, sel in enumerate(draws):
        sub = compact(d, sel)
        g_ = g  # grouping is per-field, unchanged by the pixel subset
        m, s, _, _ = go(sub, QUOTED, "pixel", g_, list(seeds), 5)
        vals.append(m)
        print(f"    {i:<8}{m:>12.1f}{s:>13.1f}")
    v = np.asarray(vals)
    print(f"\n    across {n} disjoint draws of {k} px:")
    print(f"      mean   {v.mean():.1f}")
    print(f"      sigma  {v.std(ddof=1):.2f} pp   <- THE PIXEL-DRAW UNCERTAINTY")
    print(f"      range  {v.min():.1f} .. {v.max():.1f}   (spread {v.ptp():.1f} pp)")
    print(f"      mean |pairwise diff| {np.mean([abs(a - b) for i, a in enumerate(v) for b in v[i + 1:]]):.1f} pp")
    print("\n    Reference: the fold-partition spread reported elsewhere is +-3.6.")
    print("    These are independent sources, so the honest combined sigma is")
    print(f"      sqrt({v.std(ddof=1):.2f}^2 + 3.6^2) = "
          f"{np.sqrt(v.std(ddof=1) ** 2 + 3.6 ** 2):.1f} pp")
    return v


def part_count(d, seeds=(0, 1)):
    """Pixel-count sweep with DISJOINT draws at each k -- no overlap confound."""
    print("\n" + "=" * 78)
    print("PART 5  How many pixels per field are actually needed?")
    print("=" * 78)
    g = T.spatial_groups(d["lon"], d["lat"], 2.0)
    navail = min(len(r) for r in d["pix_rows"])
    print(f"{navail} px/field available; draws at each k are pairwise disjoint\n")
    print(f"    {'k px':<8}{'draws':>7}{'mean':>9}{'sigma':>8}{'min':>8}{'max':>8}")
    for k in (5, 10, 25, 50, 100, 250, 500):
        if k > navail:
            continue
        draws, n = disjoint_draws(d["pix_rows"], k, 11, 4)
        vals = []
        for sel in draws:
            m, _, _, _ = go(compact(d, sel), QUOTED, "pixel", g, list(seeds), 5)
            vals.append(m)
        v = np.asarray(vals)
        sd = f"{v.std(ddof=1):>8.2f}" if n > 1 else f"{'-':>8}"
        print(f"    {k:<8}{n:>7}{v.mean():>9.1f}{sd}{v.min():>8.1f}{v.max():>8.1f}")
    print("\n    sigma here is across disjoint draws at the same k, so it is the")
    print("    pixel-draw uncertainty at that k. It should fall roughly as")
    print("    1/sqrt(k) if per-pixel noise is the dominant term.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all",
                    choices=["all", "pixels", "grouping", "zones",
                             "draws", "count", "all500"])
    ap.add_argument("--pixels", default="data/prepared/kz2025_pixels.h5",
                    help="prepared HDF5; use kz2025_pixels500.h5 for parts "
                         "draws/count")
    ap.add_argument("--cache", default=None,
                    help=".npy cache for the embeddings (the 500-px file takes "
                         "minutes to encode)")
    args = ap.parse_args()
    d = load(args.pixels, args.cache)
    print(f"{len(d['y'])} fields, {sum(len(r) for r in d['pix_rows'])} pixels, "
          f"{min(len(r) for r in d['pix_rows'])} px/field, "
          f"classes {d['classes']}, N_JOBS={T.N_JOBS}\n")
    if args.part in ("all", "pixels"):
        part_pixels(d)
    if args.part in ("all", "grouping"):
        part_grouping(d)
    if args.part in ("all", "zones"):
        part_zones(d)
    if args.part in ("draws", "all500"):
        part_draws(d)
    if args.part in ("count", "all500"):
        part_count(d)
    if args.part == "all500":
        part_grouping(d)
        part_zones(d)


if __name__ == "__main__":
    main()
