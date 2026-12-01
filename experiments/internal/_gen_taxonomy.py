"""Dump upstream class lists into timesenclip/taxonomy.py so the package is
self-contained.  Run once; regenerate if upstream changes."""
import pprint
import sys

sys.path.insert(0, "repo")

from src.Data.lucas_label_mapping import (  # noqa: E402
    class_list_lc, class_list_lu, labels as LC1_TO_IDX, lu_labels as LU1_TO_IDX,
)
from src.Data.lucas_class_mapping import (  # noqa: E402
    bio_class_list, eunis_class_list, crop_class_list, crop_class_map,
    class_list_nuts, nuts_labels,
)

pp = pprint.PrettyPrinter(indent=4, width=96, sort_dicts=False)

HEADER = '''"""Label taxonomies for TimeSenCLIP zero-shot classification.

Generated from upstream `src/Data/lucas_label_mapping.py` and
`src/Data/lucas_class_mapping.py` by `experiments/internal/_gen_taxonomy.py`.

The class-name strings ARE the prompt text fed to the CLIP text encoder, so the
exact wording and order matter: index i in a class list is the label id that the
evaluation compares against.
"""

from __future__ import annotations

from typing import Dict, List

'''

BODY = []
for name, val in [
    ("CLASS_LIST_LC", class_list_lc),
    ("CLASS_LIST_LU", class_list_lu),
    ("CLASS_LIST_CROP", crop_class_list),
    ("CLASS_LIST_BIOREGION", bio_class_list),
    ("CLASS_LIST_EUNIS", eunis_class_list),
    ("CLASS_LIST_NUTS", class_list_nuts),
]:
    BODY.append(f"{name}: List[str] = {pp.pformat(val)}\n")

for name, val in [
    ("LC1_TO_INDEX", LC1_TO_IDX),
    ("LU1_TO_INDEX", LU1_TO_IDX),
    ("CROP_TO_INDEX", crop_class_map),
    ("NUTS0_TO_NAME", nuts_labels),
]:
    BODY.append(f"{name}: Dict[str, int] = {pp.pformat(val)}\n"
                if name != "NUTS0_TO_NAME" else
                f"NUTS0_TO_NAME: Dict[str, str] = {pp.pformat(val)}\n")

FOOTER = '''

TAXONOMIES: Dict[str, List[str]] = {
    "lc":        CLASS_LIST_LC,
    "lu":        CLASS_LIST_LU,
    "crop":      CLASS_LIST_CROP,
    "bioregion": CLASS_LIST_BIOREGION,
    "eunis":     CLASS_LIST_EUNIS,
    "nuts":      CLASS_LIST_NUTS,
}

# CSV column in the Sen4Map label file that holds each taxonomy's string label.
CSV_COLUMN: Dict[str, str] = {
    "lc":        "lc_label",
    "lu":        "lu_label",
    "crop":      "crop_label",
    "bioregion": "bioregion_class",
    "eunis":     "eunis_class",
    "nuts":      "nuts_label",
}


def class_list(taxonomy: str) -> List[str]:
    """Class names for a taxonomy, in label-index order."""
    try:
        return TAXONOMIES[taxonomy]
    except KeyError:
        raise ValueError(
            f"Unknown taxonomy {taxonomy!r}; choose from {sorted(TAXONOMIES)}"
        ) from None


def lc1_to_index(lc1: str) -> int:
    """LUCAS lc1 code (e.g. 'B54') -> land-cover class index. -1 if unmapped."""
    return LC1_TO_INDEX.get(lc1, -1)


def lu1_to_index(lu1: str) -> int:
    """LUCAS lu1 code (e.g. 'U111') -> land-use class index. -1 if unmapped."""
    return LU1_TO_INDEX.get(lu1, -1)


def crop_to_index(lc1: str) -> int:
    """LUCAS lc1 code -> crop-type index. -1 for non-crop points."""
    return CROP_TO_INDEX.get(lc1, -1)
'''

with open("timesenclip/taxonomy.py", "w", encoding="utf-8") as f:
    f.write(HEADER + "\n".join(BODY) + FOOTER)

print("wrote timesenclip/taxonomy.py")
print("  lc       ", len(class_list_lc))
print("  lu       ", len(class_list_lu))
print("  crop     ", len(crop_class_list))
print("  bioregion", len(bio_class_list))
print("  eunis    ", len(eunis_class_list))
print("  nuts     ", len(class_list_nuts))
