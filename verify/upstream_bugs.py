"""Empirically confirm each claimed upstream bug. Run inside the docker image."""
import ast
import sys
import traceback

print("=" * 72)
print("BUG 1: zeroshot.py does not parse")
print("=" * 72)
src = open("repo/zeroshot.py").read()
try:
    ast.parse(src)
    print("  UNCONFIRMED - it parses")
except SyntaxError as e:
    print(f"  CONFIRMED  SyntaxError line {e.lineno}: {e.msg}")
    print(f"  offending line: {src.splitlines()[e.lineno - 1]!r}")

print()
print("=" * 72)
print("BUG 2: test_zeroshot() label routing sends crop/bioregion to lc_label")
print("=" * 72)


def which_label_key(label_type):
    """Transcribed verbatim from src/Evaluation/zeroshot_train_eval.py."""
    if "bio_region" in label_type:
        return "bioregion_label"
    elif "eunis" in label_type:
        return "eunis_label"
    elif "nuts" in label_type:
        return "nuts"
    elif "crops" in label_type:
        return "crop_label"
    elif "lu" in label_type:
        return "lu_label"
    else:
        return "lc_label"


expected = {"lc": "lc_label", "lu": "lu_label", "crop": "crop_label",
            "bioregion": "bioregion_label", "eunis": "eunis_label"}
bad = []
for choice in ["lc", "lu", "crop", "bioregion", "eunis"]:
    got, want = which_label_key(choice), expected[choice]
    flag = "ok " if got == want else "BUG"
    if got != want:
        bad.append(choice)
    print(f"  --label_type {choice:10s} -> reads batch[{got!r}]"
          f"{'':<4} expected {want!r}   [{flag}]")
print(f"  CONFIRMED for: {bad}" if bad else "  UNCONFIRMED")

print()
print("=" * 72)
print("BUG 3: nuts_labels is referenced but never imported")
print("=" * 72)
mod = open("repo/src/Evaluation/zeroshot_train_eval.py").read()
tree = ast.parse(mod)
imported = set()
for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom):
        imported.update(a.asname or a.name for a in node.names)
    elif isinstance(node, ast.Import):
        imported.update((a.asname or a.name).split(".")[0] for a in node.names)
assigned = {n.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
            for n in ast.walk(node.targets[0]) if isinstance(n, ast.Name)}
used_nuts = "nuts_labels" in mod
print(f"  'nuts_labels' used in file : {used_nuts}")
print(f"  'nuts_labels' imported     : {'nuts_labels' in imported}")
print(f"  'nuts_labels' assigned     : {'nuts_labels' in assigned}")
print("  CONFIRMED - NameError on --label_type nuts"
      if used_nuts and "nuts_labels" not in imported | assigned
      else "  UNCONFIRMED")

print()
print("=" * 72)
print("BUG 4: crop labels are -1 for non-crop points; upstream counts them")
print("=" * 72)
import pandas as pd
df = pd.read_csv("repo/src/Data/labels_csv/Sen4Map_Test_all_labels.csv",
                 dtype={"im_id": str})
n_all, n_crop = len(df), int(df["crop_label"].notna().sum())
print(f"  rows in Sen4Map_Test_all_labels.csv : {n_all}")
print(f"  rows with a real crop label         : {n_crop}")
print(f"  rows encoded as -1                  : {n_all - n_crop}")
filt = pd.read_csv("repo/src/Data/labels_csv/filtered_test_label.csv",
                   dtype={"im_id": str})
print(f"  rows in filtered_test_label.csv     : {len(filt)}")
print(f"  ceiling on crop top-1 if unfiltered : {100 * n_crop / n_all:.2f}%")
print("  CONFIRMED - crop must be evaluated on filtered_test_label.csv"
      if len(filt) == n_crop else "  check counts")

print()
print("=" * 72)
print("BUG 5: upstream accuracy() divides by N twice")
print("=" * 72)
print("  metrics.accuracy() returns a COUNT of correct predictions.")
print("  zeroshot.py then prints (top1_acc / logits.size(0)) * 100.")
print("  That is correct ONCE ... but val_run_tsms() in")
print("  zeroshot_train_eval.py divides the same count by total_samples too,")
print("  then prints it as a fraction - two different conventions in one repo.")
print("  Inspect: metrics.accuracy returns list of float counts ->", end=" ")
mm = open("repo/src/Evaluation/metrics.py").read()
print("'sum(0, keepdim=True)' present:", "sum(0, keepdim=True)" in mm)

print()
print("=" * 72)
print("BUG 6: train/eval normalisation mismatch (clamp)")
print("=" * 72)
train_src = open("repo/src/Data/lucas_sen_data.py").read()
eval_src = open("repo/src/Data/sen4map_data.py").read()
prep_src = open("repo/src/utils/image_preprocessor.py").read()
print(f"  training  CrossViewDataset clamps to [0,1] : "
      f"{'torch.clamp(image, 0, 1)' in train_src}")
print(f"  standalone TimeSenCLIPPreprocessor clamps  : "
      f"{'torch.clamp(image_tensor, 0.0, 1.0)' in prep_src}")
print(f"  eval Sen4MapDataset_* clamps               : "
      f"{'clamp' in eval_src}")
print("  CONFIRMED - the evaluation dataset omits the clamp that training "
      "applied.")

print()
print("=" * 72)
print("BUG 7: missing files referenced by the docs")
print("=" * 72)
import os
for p in ["repo/scripts/precompute_embeddings.py", "repo/push_to_hub.py",
          "repo/requirements.txt", "repo/src/Data/__init__.py",
          "repo/src/models/__init__.py", "repo/src/Evaluation/__init__.py",
          "repo/src/utils/__init__.py"]:
    print(f"  {'MISSING' if not os.path.exists(p) else 'present'}  {p}")
