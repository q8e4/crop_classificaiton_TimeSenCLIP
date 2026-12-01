/**
 * TimeSenCLIP — Sentinel-2 pixel time series export for field polygons.
 *
 * Samples INDIVIDUAL PIXELS, not polygon means.
 *
 * TimeSenCLIP is a 1x1-pixel model trained on the centre pixel of a LUCAS
 * point. Reducing a whole field to one median spectrum is out of distribution:
 * measured on real LUCAS data, median-reducing the 64x64 Sen4Map patch instead
 * of taking the centre pixel drops zero-shot land cover from 68.0% to 45.3%,
 * and only 54.7% of predictions still agree. Kazakh fields (265 ha median) are
 * far larger than that worst case.
 *
 * The same pixels are reused for all 12 months, so each one is a real time
 * series rather than 12 unrelated observations.
 *
 * USAGE
 *   1. Assets -> NEW -> Shape files -> upload data/kz_fields.zip
 *   2. Set ASSET and YEAR below.
 *   3. Run. Read the Console output.
 *   4. Tasks tab -> Run on the export task.
 *
 * OUTPUT CSV, one row per (pixel, month):
 *   field_id, plon, plat, month, B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
 *
 * A pixel is identified by (field_id, plon, plat).
 */

// ── settings ─────────────────────────────────────────────────────────────────
var ASSET        = 'projects/YOUR_PROJECT/assets/kz_fields';   // <-- edit
var YEAR         = 2025;                                       // <-- edit
// 500 gives 20 DISJOINT draws of 25 pixels, which is what makes the
// pixel-draw variance measurable instead of extrapolated, and lets the
// pixel-count curve be swept to 500 (at 25 it had not yet saturated).
// Use 25 to reproduce the original export.
var N_PIXELS     = 500;    // interior pixels sampled per field
var EDGE_BUF     = -30;    // metres, negative shrinks inward (drops field edges)
var MIN_AREA_HA  = 2;      // skip fields too small to survive the buffer
var SCALE        = 10;     // 20 m bands resampled to 10 m, as Sen4Map does
var SEED         = 42;
var DESC         = 'timesenclip_kz_px' + N_PIXELS + '_' + YEAR;

var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];

// ── fields ───────────────────────────────────────────────────────────────────
var all    = ee.FeatureCollection(ASSET);
var fields = all.filter(ee.Filter.gt('area_ha', MIN_AREA_HA));

print('fields in asset      :', all.size());
print('fields kept (>' + MIN_AREA_HA + ' ha):', fields.size());
print('fields skipped as too small:',
      all.filter(ee.Filter.lte('area_ha', MIN_AREA_HA))
         .aggregate_array('field_id'));

Map.centerObject(fields, 9);
Map.addLayer(fields, {color: 'red'}, 'fields');

// ── sample interior pixels ONCE, reused for every month ─────────────────────
// The inward buffer removes the 1-3 pixel ring where a field's spectrum is
// mixed with the road or margin beside it.
var samples = ee.FeatureCollection(fields.map(function (f) {
  var inner = f.geometry().buffer(EDGE_BUF);
  var pts = ee.FeatureCollection.randomPoints(inner, N_PIXELS, SEED);
  return pts.map(function (p) {
    // Identify each pixel by its own coordinates -- stable across months and
    // independent of feature ordering.
    var c = p.geometry().coordinates();
    return p.set({
      field_id: f.get('field_id'),
      plon: ee.Number(c.get(0)),
      plat: ee.Number(c.get(1))
    });
  });
}).flatten());

print('sample points        :', samples.size());
Map.addLayer(samples, {color: 'yellow'}, 'sample pixels', false);

// ── cloud masking, matching Sen4Map: keep SCL < 9 ───────────────────────────
function maskSCL(img) {
  return img.updateMask(img.select('SCL').lt(9));
}

// S2_SR_HARMONIZED puts post-2022 data back on the pre-2022 radiometric scale,
// which is what the 2018-trained normalisation constants expect.
// Values stay in raw DN (reflectance x 10000) -- do NOT divide by 10000.
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(fields)
    .filterDate(YEAR + '-01-01', (YEAR + 1) + '-01-01');

// ── one median composite per calendar month, read at each sample pixel ──────
var rows = ee.FeatureCollection(
  ee.List.sequence(1, 12).map(function (m) {
    m = ee.Number(m);
    var monthly = s2
        .filter(ee.Filter.calendarRange(m, m, 'month'))
        .map(maskSCL)
        .select(BANDS)
        .median();
    return monthly.reduceRegions({
      collection: samples,
      reducer: ee.Reducer.first(),   // one pixel, not an average
      scale: SCALE,
      tileScale: 4                   // raise to 8 or 16 on memory errors
    }).map(function (f) {
      return f.set('month', m).setGeometry(null);   // smaller CSV
    });
  })
).flatten();

Export.table.toDrive({
  collection: rows,
  description: DESC,
  fileFormat: 'CSV',
  selectors: ['field_id', 'plon', 'plat', 'month'].concat(BANDS)
});

// ── read this before starting the task ──────────────────────────────────────
print('scenes per month (Jan..Dec):', ee.List.sequence(1, 12).map(function (m) {
  return s2.filter(ee.Filter.calendarRange(m, m, 'month')).size();
}));
print('expected CSV rows    :', samples.size().multiply(12));

print(
  'CHECKS:\n' +
  '1. "sample points" should be about 25 x the kept field count. Much less\n' +
  '   means the inward buffer emptied some fields -- raise MIN_AREA_HA.\n' +
  '2. Jun-Aug must have scenes. Nov-Mar near zero is normal (snow), but if\n' +
  '   summer is also empty something is wrong with the filter -- stop.\n' +
  '3. Band values should be roughly 0-10000. If they are 0-1, something\n' +
  '   rescaled them and the normalisation downstream will be wrong.\n' +
  '4. Jan/Feb/Mar/Nov/Dec will look bright (B2 ~8500). That is snow that SCL\n' +
  '   failed to flag. Expected -- it is handled downstream, not here.'
);
