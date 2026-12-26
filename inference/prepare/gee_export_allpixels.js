/**
 * TimeSenCLIP — Sentinel-2 export of EVERY interior pixel of each field polygon.
 *
 * Companion to gee_export_timeseries.js, which sampled N_PIXELS random points
 * per field (25, later 500). This one takes the complete pixel census.
 *
 * TWO THINGS ARE DIFFERENT, AND BOTH MATTER
 *
 * 1. WIDE OUTPUT, not long.
 *    The old script wrote one row per (pixel, month): 500 px x 215 fields x 12
 *    = 1.29 M rows. A full census is 6.17 M pixels, so long format would be
 *    74 M rows. That is not a CSV any more. This script writes one row per
 *    pixel with 120 band columns (12 months x 10 bands), named m01_B2 ...
 *    m12_B12.
 *
 *      field_id, plon, plat, m01_B2, m01_B3, ..., m12_B11, m12_B12
 *
 *    `inference/prepare/make_pixel_dataset.py` expects the LONG layout
 *    (field_id, plon, plat, month, B2..B12). It will reject this file until it
 *    is either melted or taught the wide layout. See the note at the bottom.
 *
 * 2. BATCHED EXPORT.
 *    6.17 M pixels is roughly 4 GB of CSV. A single Export.table task of that
 *    size will usually fail on "Table is too large" or time out. Set N_BATCHES
 *    and run the script once per BATCH value; each run queues one task.
 *    Fields are partitioned by a fixed random column, so the split is stable
 *    and the batches are disjoint and complete.
 *
 * SIZE, MEASURED FROM data/kz_fields.csv
 *
 *      215 fields > 2 ha, 61,739 ha total, median 266 ha, max 1,122 ha
 *      at 10 m  ->  6.17 M pixels   (largest single field: 112,197)
 *      ~800 bytes per wide row      ->  ~4.9 GB across all batches
 *
 *    Before committing to that, read the STRIDE note below. 10 m neighbours in
 *    a sown field are near-duplicates, and the measured pixel-count curve
 *    F(k) = 74.39 - 16.97/sqrt(k) is already flat by k = 100.
 *
 * USAGE
 *   1. Assets -> NEW -> Shape files -> upload data/kz_fields.zip
 *   2. Set ASSET and YEAR.
 *   3. Set N_BATCHES, then run once for BATCH = 0, 1, ... N_BATCHES-1.
 *   4. Tasks tab -> Run each queued task.
 */

// ── settings ─────────────────────────────────────────────────────────────────
var ASSET       = 'projects/YOUR_PROJECT/assets/kz_fields';   // <-- edit
var YEAR        = 2025;                                       // <-- edit

var N_BATCHES   = 8;      // how many Drive tasks to split the census across
var BATCH       = 0;      // <-- bump this and re-run, 0 .. N_BATCHES-1

// STRIDE = 1 is the true census: every 10 m pixel.
// STRIDE = 2 keeps one pixel in 4 (20 m grid), STRIDE = 3 one in 9 (30 m).
// A 30 m grid over a 266 ha field still yields ~2,950 pixels, which is 30x
// past the point where adding pixels stopped changing field-level macro-F1.
// Raise this first if a batch fails, before splitting further.
var STRIDE      = 1;

var EDGE_BUF    = -30;    // metres, negative shrinks inward (drops field edges)
var MIN_AREA_HA = 2;      // skip fields too small to survive the buffer
var SCALE       = 10;     // 20 m bands resampled to 10 m, as Sen4Map does
var TILE_SCALE  = 16;     // raise to 16 only; 4 is not enough at this volume

var MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];   // the model needs all 12
var BANDS  = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];

var DESC = 'timesenclip_kz_allpx_s' + STRIDE + '_' + YEAR +
           '_b' + BATCH + 'of' + N_BATCHES;

// ── fields, partitioned into stable disjoint batches ─────────────────────────
var all = ee.FeatureCollection(ASSET);

// randomColumn with a fixed seed is deterministic, so batch membership is the
// same on every run and across BATCH values. Do NOT change the seed between
// batches or you will get overlaps and holes.
var kept = all.filter(ee.Filter.gt('area_ha', MIN_AREA_HA))
              .randomColumn('_batch', 7);

var lo = BATCH / N_BATCHES;
var hi = (BATCH + 1) / N_BATCHES;
var fields = kept.filter(ee.Filter.and(
    ee.Filter.gte('_batch', lo),
    // The last batch takes the closed upper end so nothing is lost to rounding.
    BATCH === N_BATCHES - 1 ? ee.Filter.lte('_batch', 1.0)
                            : ee.Filter.lt('_batch', hi)
));

print('fields in asset          :', all.size());
print('fields kept (>' + MIN_AREA_HA + ' ha):', kept.size());
print('fields in batch ' + BATCH + '/' + N_BATCHES + '   :', fields.size());
print('field_ids in this batch  :', fields.aggregate_array('field_id').sort());
print('hectares in this batch   :', fields.aggregate_sum('area_ha'));

Map.centerObject(kept, 9);
Map.addLayer(kept,   {color: 'grey'}, 'all fields');
Map.addLayer(fields, {color: 'red'},  'this batch');

// ── cloud masking, matching Sen4Map: keep SCL < 9 ───────────────────────────
// Do not "improve" this. The checkpoint was trained on SCL < 9 and the
// preprocessing is verified bit-exact against upstream (max|diff| = 0.000e+00).
function maskSCL(img) {
  return img.updateMask(img.select('SCL').lt(9));
}

// S2_SR_HARMONIZED puts post-2022 data back on the pre-2022 radiometric scale,
// which is what the 2018-trained normalisation constants expect.
// Values stay in raw DN (reflectance x 10000) -- do NOT divide by 10000.
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(kept)
    .filterDate(YEAR + '-01-01', (YEAR + 1) + '-01-01');

// ── one 120-band stack: month-major, m01_B2 ... m12_B12 ─────────────────────
// Built with a client-side loop so the band names can be concatenated plainly.
// ee.ImageCollection(...).toBands() would prefix an index onto every name.
var parts = [];
for (var i = 0; i < MONTHS.length; i++) {
  var m   = MONTHS[i];
  var pre = 'm' + (m < 10 ? '0' + m : '' + m) + '_';
  var names = BANDS.map(function (b) { return pre + b; });

  var coll = s2.filter(ee.Filter.calendarRange(m, m, 'month'))
               .map(maskSCL)
               .select(BANDS);

  // A month with no scene at all would make median() return a band-less image
  // and rename() would throw. Fall back to a fully masked image so the month
  // arrives as null in the CSV -- honest, and what the prep step expects.
  var comp = ee.Image(ee.Algorithms.If(
      coll.size().gt(0),
      coll.median().rename(names),
      ee.Image.constant(BANDS.map(function () { return 0; }))
            .rename(names).selfMask()
  ));

  parts.push(comp.toFloat());
}
var stack = ee.Image.cat(parts);

// Pixel coordinates travel as bands, so every row carries the identity the
// downstream code keys on: (field_id, plon, plat).
stack = stack.addBands(ee.Image.pixelLonLat().rename(['plon', 'plat']));

// The source imagery's own grid: a true metric 10 m UTM projection. Needed in
// TWO places -- the STRIDE lattice and sample() itself. Leaving either on a
// geographic or Mercator grid distorts spacing by a power of 1/cos(latitude):
// the 2025 export sampled on EPSG:3857 (1/cos^2 = 2.35x too many pixels at
// 51 deg N) and, once fixed, on the WGS84 default (1/cos = 1.61x, a cell being
// 6.3 m east-west by 10 m north-south). Akmola spans UTM 42N/43N; first()
// fixes one for every field -- a decimation grid only has to be constant.
var NATIVE_PROJ = s2.first().select('B2').projection();

// ── optional decimation on the 10 m grid ────────────────────────────────────
// pixelCoordinates in the stack's own projection gives integer pixel indices,
// so the modulo is a fixed lattice -- not a random subsample. The same lattice
// is used for every field and every batch.
if (STRIDE > 1) {
  // NOT EPSG:3857. Web Mercator is not equal-area: at 51 deg N a "10 m"
  // Mercator pixel spans 10 * cos(51) = 6.3 m on the ground, so the 2025 run
  // gave an 18.9 m lattice instead of 30 m and 2.35x too many pixels. Taking
  // the projection from the imagery keeps the lattice on the native UTM grid.
  var proj = NATIVE_PROJ;
  var xy   = ee.Image.pixelCoordinates(proj);
  var keep = xy.select('x').toInt().mod(STRIDE).eq(0)
         .and(xy.select('y').toInt().mod(STRIDE).eq(0));
  stack = stack.updateMask(keep);
}

// ── sample every remaining pixel inside the inward-buffered polygon ─────────
var rows = ee.FeatureCollection(fields.map(function (f) {
  // The inward buffer removes the 1-3 pixel ring where a field's spectrum is
  // mixed with the road or margin beside it.
  var inner = f.geometry().buffer(EDGE_BUF);
  return stack.sample({
    region:     inner,
    scale:      SCALE,
    projection: NATIVE_PROJ,
    geometries: false,       // plon/plat are already bands; geometry doubles size
    tileScale:  TILE_SCALE,
    // true, NOT false. The STRIDE lattice masks the WHOLE stack, plon/plat
    // included, so a decimated-out pixel has no value in any band. With false
    // those returned as all-null rows ("Id_1,,,,,,,") instead of vanishing:
    // 89% of the 2025 export, 2.6 GB of the 2.9 GB downloaded. The cost is
    // that a pixel masked in every month is dropped rather than exported as a
    // gap -- a much smaller loss, and such a pixel carries no information.
    dropNulls:  true
  }).map(function (p) {
    return p.set('field_id', f.get('field_id'));
  });
})).flatten();

// ── export ───────────────────────────────────────────────────────────────────
var selectors = ['field_id', 'plon', 'plat'];
for (var j = 0; j < MONTHS.length; j++) {
  var mj  = MONTHS[j];
  var pj  = 'm' + (mj < 10 ? '0' + mj : '' + mj) + '_';
  for (var k = 0; k < BANDS.length; k++) {
    selectors.push(pj + BANDS[k]);
  }
}

Export.table.toDrive({
  collection:  rows,
  description: DESC,
  fileFormat:  'CSV',
  selectors:   selectors
});

// ── read this before starting the task ──────────────────────────────────────
print('scenes per month (Jan..Dec):', ee.List.sequence(1, 12).map(function (m) {
  return s2.filter(ee.Filter.calendarRange(m, m, 'month')).size();
}));
print('band columns             :', selectors.length - 3);
print('est. pixels in this batch:',
      fields.aggregate_sum('area_ha').multiply(100 / (STRIDE * STRIDE)).round());
print('est. CSV size (MB)       :',
      fields.aggregate_sum('area_ha').multiply(100 / (STRIDE * STRIDE))
            .multiply(800).divide(1e6).round());

print(
  'CHECKS:\n' +
  '1. "fields in batch" summed over all BATCH values must equal "fields kept".\n' +
  '   If it does not, the _batch seed was changed between runs -- start over.\n' +
  '2. Jun-Aug must have scenes. Nov-Mar near zero is normal (snow), but if\n' +
  '   summer is also empty the filter is wrong -- stop.\n' +
  '3. Band values should be roughly 0-10000. If they are 0-1, something\n' +
  '   rescaled them and the normalisation downstream will be wrong.\n' +
  '4. Jan/Feb/Mar/Nov/Dec will look bright (B2 ~8500). That is snow that SCL\n' +
  '   failed to flag. Expected -- handled downstream, not here.\n' +
  '5. If a task fails with "Computed value is too large" or "User memory\n' +
  '   limit exceeded": raise STRIDE first, then N_BATCHES. TILE_SCALE is\n' +
  '   already at its maximum useful value (16).\n' +
  '\n' +
  'DOWNSTREAM: this file is WIDE. make_pixel_dataset.py wants LONG\n' +
  '(field_id, plon, plat, month, B2..B12). Melt it before use, or add a wide\n' +
  'reader -- a 6 M x 120 melt is 74 M rows and will not fit in pandas memory,\n' +
  'so stream it in chunks.'
);
