#!/usr/bin/env python
"""Parse the Russian field-label .docx and spatially join it to the field polygons.

The label table carries its own X/Y coordinates, so we match each label point to
the polygon that contains it rather than trusting the row numbering to line up
with the shapefile stems (it does not: 277 labels vs 219 polygons, and the
polygon numbers start at 1 while the files are Id_0..Id_218).

    python inference/prepare/parse_field_labels.py \
        --docx reference/field_labels.docx \
        --fields data/kz_fields.geojson \
        --out data/kz_labels
"""

from __future__ import annotations

import argparse
import os
import sys

# Surveyors wrote free-text notes alongside the crop: "пшеница всходы"
# (wheat, seedling stage), "лен засор" (flax, weedy), "пар гербицидный"
# (herbicided fallow).  Match on the crop STEM and ignore the rest.
# Order matters: longer/more specific stems are tested first.
CROP_STEMS = [
    ("озим", "winter wheat"),
    ("яров", "spring wheat"),
    ("пшениц", "wheat"),
    ("ячмен", "barley"),
    ("овес", "oats"), ("овёс", "oats"),
    ("рож", "rye"),
    ("лен", "flax"), ("лён", "flax"),
    ("подсолн", "sunflower"),
    ("рапс", "rapeseed"),
    ("соя", "soybean"),
    ("горох", "peas"),
    ("чечевиц", "lentil"),
    ("нут", "chickpea"),
    ("гречих", "buckwheat"),
    ("прос", "millet"),
    ("кукуруз", "maize"),
    ("картоф", "potato"),
    ("судан", "sudan grass"),
    ("люцерн", "alfalfa"),
    ("эспарцет", "sainfoin"),
    ("донник", "sweet clover"),
    ("житняк", "crested wheatgrass"),
    ("многолетние трав", "perennial grasses"),
    ("однолетние трав", "annual grasses"),
    ("залеж", "abandoned farmland"),
    ("пар", "fallow land"),
    ("сафлор", "safflower"),
    ("горчиц", "mustard"),
]


def normalize_crop(text: str):
    """Free-text Russian crop note -> canonical English name.

    Returns (name, note). `name` is None when nothing matched, or when two
    different crops are named ("суданка /просо") and the record is ambiguous.
    """
    t = text.lower().strip()
    hits = []
    for stem, en in CROP_STEMS:
        if stem in t and en not in hits:
            hits.append(en)
    # "яровая пшеница" legitimately hits both 'яров' and 'пшениц'; the more
    # specific one wins. Genuinely different crops means ambiguous.
    if {"spring wheat", "wheat"} <= set(hits):
        hits = ["spring wheat"]
    if {"winter wheat", "wheat"} <= set(hits):
        hits = ["winter wheat"]
    if not hits:
        return None, "unmatched"
    if len(hits) > 1:
        return None, "ambiguous: " + "/".join(hits)
    return hits[0], ""


# Kept for reference / exact matches.
CROP_RU_EN = {
    "пшеница": "wheat",
    "яровая пшеница": "spring wheat",
    "озимая пшеница": "winter wheat",
    "ячмень": "barley",
    "овес": "oats",
    "овёс": "oats",
    "рожь": "rye",
    "лен": "flax",
    "лён": "flax",
    "подсолнечник": "sunflower",
    "рапс": "rapeseed",
    "соя": "soybean",
    "горох": "peas",
    "чечевица": "lentil",
    "нут": "chickpea",
    "гречиха": "buckwheat",
    "просо": "millet",
    "кукуруза": "maize",
    "картофель": "potato",
    "суданская трава": "sudan grass",
    "люцерна": "alfalfa",
    "эспарцет": "sainfoin",
    "донник": "sweet clover",
    "житняк": "crested wheatgrass",
    "многолетние травы": "perennial grasses",
    "однолетние травы": "annual grasses",
    "пар": "fallow land",
    "залежь": "abandoned farmland",
    "сафлор": "safflower",
    "горчица": "mustard",
    "ячмень яровой": "spring barley",
}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docx", required=True)
    ap.add_argument("--fields", required=True, help="kz_fields.geojson from "
                                                    "shapefiles_to_points.py")
    ap.add_argument("--out", required=True, help="Output prefix (no extension).")
    args = ap.parse_args()

    import docx
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    # ── read the table ───────────────────────────────────────────────────────
    doc = docx.Document(args.docx)
    if not doc.tables:
        sys.exit("No table found in the .docx")
    table = doc.tables[0]

    header = [c.text.strip() for c in table.rows[0].cells]
    print(f"Header: {header}")

    recs = []
    for r in table.rows[1:]:
        cells = [c.text.strip() for c in r.cells]
        if len(cells) < 4 or not cells[0]:
            continue
        try:
            lon, lat = float(cells[2].replace(",", ".")), float(cells[3].replace(",", "."))
        except ValueError:
            continue
        recs.append({"label_no": cells[0], "crop_ru": cells[1].lower(),
                     "lon": lon, "lat": lat})

    labels = pd.DataFrame(recs)
    print(f"Parsed {len(labels)} label rows")

    # ── translate ────────────────────────────────────────────────────────────
    norm = labels["crop_ru"].apply(normalize_crop)
    labels["crop_en"] = [n for n, _ in norm]
    labels["note"] = [m for _, m in norm]

    bad = labels[labels["crop_en"].isna()]
    if len(bad):
        print(f"\n  {len(bad)} row(s) could not be resolved to a single crop:")
        for _, r in bad.iterrows():
            print(f"       {r['crop_ru']!r:<34} {r['note']}")
        print("     -> excluded. Add a stem to CROP_STEMS if one is a real crop.")
    labels = labels[labels["crop_en"].notna()].copy()

    print("\nCrop distribution (normalised):")
    for crop, n in labels["crop_en"].value_counts().items():
        print(f"  {crop:<24} {n:>4}")

    # ── spatial join ─────────────────────────────────────────────────────────
    fields = gpd.read_file(args.fields)
    pts = gpd.GeoDataFrame(
        labels,
        geometry=[Point(xy) for xy in zip(labels["lon"], labels["lat"])],
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, fields[["field_id", "area_ha", "geometry"]],
                       how="left", predicate="within")

    matched = joined["field_id"].notna()
    print(f"\nSpatial join: {matched.sum()}/{len(joined)} labels fell inside a polygon")
    print(f"  polygons covered : {joined.loc[matched, 'field_id'].nunique()}"
          f" / {len(fields)}")

    dupes = joined.loc[matched].groupby("field_id").size()
    multi = dupes[dupes > 1]
    if len(multi):
        print(f"  {len(multi)} polygons contain more than one label point")
        conflict = (joined.loc[matched].groupby("field_id")["crop_en"].nunique() > 1)
        print(f"  of those, {int(conflict.sum())} have CONFLICTING crop names"
              " -> dropped")

    # One row per polygon; keep only unambiguous ones.
    per_field = (joined.loc[matched]
                 .groupby("field_id")
                 .agg(crop_en=("crop_en", lambda s: s.mode().iat[0]),
                      n_labels=("crop_en", "size"),
                      n_distinct=("crop_en", "nunique"),
                      area_ha=("area_ha", "first")))
    clean = per_field[per_field["n_distinct"] == 1].drop(columns=["n_distinct"])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    labels.to_csv(f"{args.out}_raw.csv", index=False)
    clean.reset_index().to_csv(f"{args.out}.csv", index=False)

    print(f"\nFinal labelled set: {len(clean)} fields")
    print(clean["crop_en"].value_counts().to_string())
    print(f"\nWrote {args.out}.csv  and  {args.out}_raw.csv")


if __name__ == "__main__":
    main()
