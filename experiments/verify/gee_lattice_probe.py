"""Count pixels actually sampled for ONE field, to check the STRIDE lattice.

The dry run only estimates from area_ha, so it cannot catch a wrong projection.
This asks Earth Engine for the real count.
"""
import os
import sys

import ee
from dotenv import load_dotenv

sys.path.insert(0, "/work/inference/prepare")
load_dotenv("/work/.env")

ee.Initialize(project=os.environ["EE_PROJECT"])

import importlib.util as u

spec = u.spec_from_file_location("g", "/work/inference/prepare/gee_export_allpixels.py")
g = u.module_from_spec(spec)
spec.loader.exec_module(g)

YEAR = int(os.environ.get("EE_YEAR", "2025"))
SCALE = int(os.environ.get("EE_SCALE", "10"))
BUF = float(os.environ.get("EE_EDGE_BUF", "-30"))

fields = ee.FeatureCollection(os.environ["EE_ASSET"]).filter(
    ee.Filter.gt("area_ha", 2))

# A mid-sized field: big enough that the buffer is a small fraction, small
# enough to count quickly.
f = ee.Feature(fields.filter(ee.Filter.And(
    ee.Filter.gt("area_ha", 120), ee.Filter.lt("area_ha", 160))).first())
fid = f.get("field_id").getInfo()
ha = f.get("area_ha").getInfo()
inner = f.geometry().buffer(BUF)
inner_ha = inner.area(1).divide(1e4).getInfo()

s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
      .filterBounds(f.geometry())
      .filterDate(f"{YEAR}-01-01", f"{YEAR + 1}-01-01"))

print(f"field {fid}: {ha:.1f} ha, {inner_ha:.1f} ha after a {BUF:g} m buffer")
print(f"native projection: {s2.first().select('B2').projection().getInfo()['crs']}")
print()

for stride in (1, 3):
    stack = g.build_stack(s2, stride, SCALE)
    n = stack.sample(region=inner, scale=SCALE, projection=g.native_proj(s2), geometries=False,
                     tileScale=16, dropNulls=True).size().getInfo()
    want = inner_ha * 100 / (stride ** 2)
    print(f"stride {stride}: sampled {n:>8,}   expected ~{want:>10,.0f}   "
          f"ratio {n / want:.2f}")
