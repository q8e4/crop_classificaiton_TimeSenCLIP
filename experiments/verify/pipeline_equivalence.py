"""Audit EVERY component of this package against the upstream repository.

`preprocessing_bit_exact.py` checks the model input; `encoder_bit_exact.py`
checks the forward pass. This script checks everything else, exhaustively and
programmatically rather than by eye:

  1. normalisation constants and band order
  2. prompt template banks (exact strings, all six)
  3. taxonomy class lists, including ORDER (index i must be label id i)
  4. label -> index mappings
  5. preprocessing conventions (SCL threshold, +1 offset, crop centring)
  6. the CLIP text classifier, numerically
  7. the zero-shot logit formula, numerically
  8. temporal reduction T=4 and T=1 against upstream's own paths
  9. the clamp -- the one deliberate deviation

Exit code 0 = everything either matches or is a documented deviation.

    python experiments/verify/pipeline_equivalence.py              # sections 1-5, 7-9
    python experiments/verify/pipeline_equivalence.py --with-clip  # + section 6 (needs CLIP)
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "repo"))

from timesenclip import preprocess as P                      # noqa: E402
from timesenclip import taxonomy as TX                       # noqa: E402
from timesenclip import zeroshot as ZS                       # noqa: E402

PASS, FAIL, DEV = [], [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'OK  ' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return ok


def deviation(name, detail):
    DEV.append(name)
    print(f"  [DEV ] {name}  -- {detail}")


def head(n, title):
    print(f"\n{'=' * 74}\n{n}. {title}\n{'=' * 74}")


# ── 1. normalisation constants ───────────────────────────────────────────────
def sec1():
    head(1, "Normalisation constants and band order")
    from src.Data import dataset_utils as U
    check("SEN4MAP_SENTINEL_MEAN identical",
          list(P.SEN4MAP_SENTINEL_MEAN) == list(U.SEN4MAP_SENTINEL_MEAN),
          f"{len(P.SEN4MAP_SENTINEL_MEAN)} values")
    check("SEN4MAP_SENTINEL_STD identical",
          list(P.SEN4MAP_SENTINEL_STD) == list(U.SEN4MAP_SENTINEL_STD))
    check("BAND_NAMES identical AND in the same order",
          list(P.BAND_NAMES) == list(U.BAND_NAMES), " ".join(P.BAND_NAMES))

    # upstream uses transforms.Normalize -> (x-mean)/std, with no epsilon.
    # ours adds 1e-6 to std. Confirm it is below float32 resolution here.
    x = torch.rand(4, 10, 1, 1) * 3000
    up = (x - torch.tensor(U.SEN4MAP_SENTINEL_MEAN).view(1, -1, 1, 1)) / \
         torch.tensor(U.SEN4MAP_SENTINEL_STD).view(1, -1, 1, 1)
    ours = torch.from_numpy(P.normalize(x.numpy(), clamp=False))
    d = (up - ours).abs().max().item()
    check("the +1e-6 epsilon in our divisor is numerically invisible",
          d == 0.0, f"max|diff| = {d:.3e}")


# ── 2. prompt banks ──────────────────────────────────────────────────────────
def sec2():
    head(2, "Prompt template banks")
    from src.utils.prompt_template import template_generic as UT
    check("same set of bank names", set(ZS.PROMPT_TEMPLATES) == set(UT),
          f"{sorted(ZS.PROMPT_TEMPLATES)}")
    for bank in sorted(set(ZS.PROMPT_TEMPLATES) & set(UT)):
        ours, up = list(ZS.PROMPT_TEMPLATES[bank]), list(UT[bank])
        ok = ours == up
        check(f"bank '{bank}' byte-identical and same order", ok,
              f"{len(up)} prompts" if ok else f"ours={ours}\n        up  ={up}")


# ── 3. taxonomy class lists, with order ──────────────────────────────────────
def sec3():
    head(3, "Taxonomy class lists (order matters: index i == label id i)")
    from src.Data.lucas_label_mapping import class_list_lc, class_list_lu
    from src.Data.lucas_class_mapping import (
        crop_class_list, bio_class_list, eunis_class_list, nuts_labels,
    )
    pairs = [
        ("lc", TX.CLASS_LIST_LC, class_list_lc),
        ("lu", TX.CLASS_LIST_LU, class_list_lu),
        ("crop", TX.CLASS_LIST_CROP, crop_class_list),
        ("bioregion", TX.CLASS_LIST_BIOREGION, bio_class_list),
        ("eunis", TX.CLASS_LIST_EUNIS, eunis_class_list),
        ("nuts", TX.CLASS_LIST_NUTS, list(nuts_labels.values())),
    ]
    for name, ours, up in pairs:
        ours, up = list(ours), list(up)
        if ours == up:
            check(f"{name:<10} {len(up):>3} classes, identical and same order", True)
        else:
            same_set = set(ours) == set(up)
            first = next((i for i, (a, b) in enumerate(zip(ours, up)) if a != b), None)
            check(f"{name:<10} identical and same order", False,
                  f"len ours={len(ours)} up={len(up)}; same set={same_set}; "
                  f"first difference at index {first}: "
                  f"{ours[first]!r} vs {up[first]!r}" if first is not None else
                  f"len ours={len(ours)} up={len(up)}; same set={same_set}")


# ── 4. label -> index maps ───────────────────────────────────────────────────
def sec4():
    head(4, "Label -> class-index mappings")
    from src.Data.lucas_label_mapping import labels as LC_MAP, lu_labels as LU_MAP
    from src.Data.lucas_class_mapping import crop_class_map
    for name, ours, up in [("lc1 -> idx", getattr(TX, "LC1_TO_INDEX", None), LC_MAP),
                           ("lu1 -> idx", getattr(TX, "LU1_TO_INDEX", None), LU_MAP),
                           ("crop -> idx", getattr(TX, "CROP_TO_INDEX", None), crop_class_map)]:
        if ours is None:
            print(f"  [n/a ] {name} -- not exposed in timesenclip.taxonomy")
            continue
        check(f"{name:<12} identical ({len(up)} entries)", dict(ours) == dict(up),
              "" if dict(ours) == dict(up) else
              f"ours has {len(ours)}, upstream {len(up)}; "
              f"differing keys: "
              f"{sorted(set(ours) ^ set(up))[:6]}")


# ── 5. preprocessing conventions ─────────────────────────────────────────────
def sec5():
    head(5, "Preprocessing conventions")
    src = open(os.path.join(ROOT, "repo/src/Data/lucas_sen_data.py")).read()
    check("SCL cloud threshold is < 9 in upstream source",
          "im['SCL'] < 9" in src, f"ours: SCL_VALID_MAX = {P.SCL_VALID_MAX}")
    check("our SCL threshold matches", P.SCL_VALID_MAX == 9)
    check("upstream adds the +1 offset after compositing",
          "torch.stack(composites) + 1" in src)
    check("upstream crop offset convention is x//2 - cropx//2",
          "startx = x // 2 - cropx // 2" in src)
    # behavioural test of centre_crop against upstream's formula
    a = np.arange(64 * 64, dtype=np.float32).reshape(1, 1, 64, 64)
    ours = P.centre_crop(a, 1).ravel()[0]
    sy = 64 // 2 - 1 // 2
    up = a[:, :, sy:sy + 1, sy:sy + 1].ravel()[0]
    check("centre_crop(1) picks the same pixel as upstream", ours == up,
          f"pixel [32,32] = {ours}")
    check("months are matched as the substring 2018MM",
          "f'2018{str(m).zfill(2)}'" in src, f"ours: {P.MONTHS_2018[:2]} ...")
    # the torch.median tie-break
    even = np.array([1.0, 2.0, 3.0, 4.0]).reshape(4, 1, 1, 1)
    o = P._median(even, axis=0).ravel()[0]
    t = torch.median(torch.from_numpy(even), dim=0).values.ravel()[0].item()
    n = np.median(even, axis=0).ravel()[0]
    check("our _median reproduces torch.median tie-breaking (lower middle)",
          o == t, f"ours={o}, torch={t}, numpy={n}")


# ── 6. CLIP text classifier, numerically ─────────────────────────────────────
def sec6():
    head(6, "CLIP text classifier (numeric)")
    try:
        import clip
    except ImportError:
        print("  [skip] CLIP not importable")
        return
    cache = os.path.join(ROOT, ".clip_cache")
    model, _ = clip.load("ViT-B/32", device="cpu",
                         download_root=cache if os.path.isdir(cache) else None)
    model.eval()

    def upstream_zeroshot_classifier(classnames, templates):
        """Verbatim src/Evaluation/zeroshot_train_eval.py."""
        w = []
        with torch.no_grad():
            for classname in classnames:
                texts = [t.format(classname) for t in templates]
                tokens = torch.cat([clip.tokenize(t) for t in texts])
                e = model.encode_text(tokens)
                e /= e.norm(dim=-1, keepdim=True)
                ce = e.mean(dim=0)
                ce /= ce.norm()
                w.append(ce)
        return torch.stack(w, dim=0)

    for bank in ("class_names", "Generic", "Generic_SATGeneric"):
        names = TX.CLASS_LIST_LC
        up = upstream_zeroshot_classifier(names, ZS.PROMPT_TEMPLATES[bank]).float()
        ours = ZS.build_text_classifier(model, names, bank, device="cpu").float()
        d = (up - ours).abs().max().item()
        check(f"text classifier, bank '{bank}', {len(names)} classes",
              d < 1e-6, f"max|diff| = {d:.3e}")


# ── 7. zero-shot logit formula ───────────────────────────────────────────────
def sec7():
    head(7, "Zero-shot logit formula")
    src = open(os.path.join(ROOT, "repo/src/Evaluation/zeroshot_train_eval.py")).read()
    check("upstream formula is (features @ prompts)/2 + 1",
          "(image_ts_features @ encoded_prompts)/2+1" in src.replace(" ", "")
          or "(image_ts_features @ encoded_prompts) / 2 + 1" in src)
    check("upstream L2-normalises image features first",
          "image_ts_features /= image_ts_features.norm(dim=-1, keepdim=True)" in src)
    torch.manual_seed(0)
    emb = torch.randn(32, 512)
    txt = torch.randn(8, 512)
    txt = txt / txt.norm(dim=-1, keepdim=True)
    z = emb / emb.norm(dim=-1, keepdim=True)
    up = (z @ txt.T) / 2 + 1
    ours = ZS.logits_from_embeddings(emb, txt)
    d = (up - ours).abs().max().item()
    check("our logits_from_embeddings matches it numerically", d == 0.0,
          f"max|diff| = {d:.3e}")


# ── 8. temporal reduction ────────────────────────────────────────────────────
def sec8():
    head(8, "Temporal reduction, T=4 and T=1")
    enc_src = open(os.path.join(ROOT, "repo/src/models/encoder.py")).read()

    # T=4: inference() reduces the positional encoding as 4 groups of 3, which
    # only makes sense if the 4 input frames are quarterly medians of months
    # 1-3, 4-6, 7-9, 10-12. Confirm our temporal_reduce does exactly that.
    check("upstream inference() assumes 4 frames == 4 groups of 3 months",
          "time_pos.view(b, 4, 3, d).median(dim=2).values" in enc_src)
    a = np.arange(12 * 10, dtype=np.float32).reshape(12, 10, 1, 1)
    ours4 = P.temporal_reduce(a, 4)
    exp4 = torch.median(torch.from_numpy(a).view(4, 3, 10, 1, 1), dim=1).values.numpy()
    check("our temporal_reduce(4) == quarterly median, torch tie-break",
          np.abs(ours4 - exp4).max() == 0.0, f"shape {ours4.shape}")

    # T=1: upstream's own T=1 path (annual_composite=False) medians the RAW
    # acquisitions and does NOT add +1. Ours medians the 12 monthly composites,
    # which already carry +1. These are different operations.
    check("upstream T=1 path medians RAW acquisitions (annual_composite=False)",
          "torch.median(image, dim=1, keepdim=True).values.permute(1, 0, 2, 3)"
          in open(os.path.join(ROOT, "repo/src/Data/lucas_sen_data.py")).read())
    deviation(
        "our T=1 is median-of-monthly-composites, not median-of-acquisitions",
        "upstream's annual_composite=False medians the raw acquisitions and "
        "omits the +1 offset; temporal_reduce(1) medians the 12 composites, "
        "which already include +1. Median-of-medians != median. Only affects "
        "the T=1 ablation, never the T=12 results.")

    raw = os.path.join(ROOT, "data/raw/Malta.h5")
    if not os.path.exists(raw):
        print("  [skip] data/raw/Malta.h5 absent -- cannot quantify the T=1 gap")
        return
    import h5py
    with h5py.File(raw, "r") as f:
        keys = list(f.keys())[:40]
        dmax = 0.0
        for k in keys:
            ds = f[k]
            rec = ds[:]
            mask = torch.tensor(rec["SCL"] < 9, dtype=torch.bool)
            image = torch.stack([
                torch.tensor(np.where(mask, rec[ch], 0), dtype=torch.float32)
                for ch in P.BAND_NAMES])                      # (C, T_acq, H, W)
            # upstream annual_composite=False, verbatim
            up_t1 = torch.median(image, dim=1, keepdim=True).values.permute(1, 0, 2, 3)
            up_t1 = up_t1[:, :, 32:33, 32:33]
            up_t1 = torch.from_numpy(P.normalize(up_t1.numpy(), clamp=False))
            # ours
            fields = {ch: rec[ch] for ch in P.BAND_NAMES}
            fields["SCL"] = rec["SCL"]
            ids = [s.decode() if isinstance(s, bytes) else str(s)
                   for s in ds.attrs["Image_ID"]]
            comp = P.preprocess_raw_patch(fields, ids, P.BAND_NAMES, 1, True)
            our_t1 = P.normalize(P.temporal_reduce(comp, 1), clamp=False)
            dmax = max(dmax, float(np.abs(up_t1.numpy() - our_t1).max()))
    print(f"  [    ] measured T=1 gap over {len(keys)} Malta points: "
          f"max|diff| = {dmax:.4f} in normalised units "
          f"({'LARGE' if dmax > 0.05 else 'small'})")


# ── 9. the clamp ─────────────────────────────────────────────────────────────
def sec9():
    head(9, "The clamp -- the one deliberate deviation")
    ev = open(os.path.join(ROOT, "repo/src/Data/lucas_sen_data.py")).read()
    check("upstream's EVAL dataset returns normalize_tensor() with no clamp",
          "return normalize_tensor(img, self.mean, self.std)" in ev)
    deviation("we clamp to [0,1] by default, upstream's eval path does not",
              "training clamps (CrossViewDataset.__getitem__), eval does not -- "
              "UPSTREAM_BUGS.md #6. We follow TRAINING for consistency with how "
              "the checkpoint was fitted. `--no-clamp` reproduces upstream's "
              "eval exactly. Measured cost on 419 LUCAS points: <= 1.5 pp, "
              "both directions.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-clip", action="store_true",
                    help="also run section 6 (loads CLIP ViT-B/32)")
    args = ap.parse_args()

    print("=" * 74)
    print("PIPELINE EQUIVALENCE AUDIT:  this package  vs  repo/ (upstream)")
    print("=" * 74)

    for fn in (sec1, sec2, sec3, sec4, sec5):
        fn()
    if args.with_clip:
        sec6()
    else:
        head(6, "CLIP text classifier (numeric)")
        print("  [skip] pass --with-clip to run (loads ViT-B/32 from .clip_cache)")
    for fn in (sec7, sec8, sec9):
        fn()

    print(f"\n{'=' * 74}")
    print(f"{len(PASS)} checks passed, {len(FAIL)} failed, "
          f"{len(DEV)} documented deviations")
    if DEV:
        print("\nDeliberate / known deviations:")
        for d in DEV:
            print(f"  - {d}")
    if FAIL:
        print("\nFAILURES:")
        for f_ in FAIL:
            print(f"  - {f_}")
        print("=" * 74)
        sys.exit(1)
    print("\nNo unexplained divergence from upstream.")
    print("=" * 74)


if __name__ == "__main__":
    main()
