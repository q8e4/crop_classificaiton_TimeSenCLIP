// ========================================================================
// paper_work / 02_feature_extraction
// Extraction-only satellite feature export for the Akmola 2025 field set.
//
// Adapted from Step 13 Task 02 (research/steps/step13_polygon_batch_218_inventory/
// task02_top4_feature_export/step13_task02_combined_asset_feature_export_gee.js).
// The legacy European classifier (training assets, RandomForest, prediction) has
// been removed: this script ONLY samples satellite features inside our polygons.
//
// Inherited feature list and preprocessing functions originate from the EuCropMap
// 2022 workflow by Babak Ghassemi, Emma Izquierdo-Verdiguier, and Francesco Vuolo.
// Attribution and license review are required before redistributing adapted code.
// ========================================================================

// ------------------------------------------------------------------ config
// Upload paper_work/02_feature_extraction/upload/akmola_fields_2025_gee.zip as a
// GEE table asset, then set its asset id here. The asset must carry a numeric
// `Id` (1..248) and the label field `culture` (= crop_en); `field_id` is also
// preserved for traceability.
var COMBINED_ASSET_ID = "users/meiran1991/akmola_fields_2025_gee";   // uploaded asset

// "single": export only TARGET_ID (use first to validate the pipeline).
// "range":  export the next RUN_COUNT fields starting at START_ID (by Id order,
//           skipping EXCLUDE_IDS and gaps). To continue, just bump START_ID.
var EXPORT_MODE = "single";
var DEBUG_COUNT = false;           // true = diagnose one TARGET_ID (prints pixel count, no export)
var TARGET_ID = 3;                 // single-mode: F003 = wheat, has plow dates
var TARGET_NAME = "id_3";

var START_ID = 1;                  // range-mode: first Id of this run's window
var RUN_COUNT = 20;               // range-mode: how many fields to queue (e.g. 10 or 20)
var EXCLUDE_IDS = [106, 111];     // ambiguous F106/F111 (see upload/export_manifest.csv)

var DRIVE_FOLDER = "akmola_2025_features";
var yearData = "2025";             // observation year (confirm with provider)
var yearModel = "2022";            // naming convention only, matches inherited feature names

// One-time helper: set true to export the inherited feature list + its count to
// Drive (resolves "is it exactly 184?") WITHOUT running any pixel export.
var DUMP_FEATURE_LIST_ONLY = false;

// ------------------------------------------------------- inherited inputs
// Feature list: distinct values of column "0" in the EU "important features" asset.
// Access for a student account is UNVERIFIED — check this loads before scaling.
var f_name1 = ee.FeatureCollection("projects/ee-babakghassemi9/assets/LU22_S1S2MYA_important_features2");
var feat_select = f_name1.aggregate_array("0").distinct();

var functions = require("users/BabakGhassemi9/Eucropmap22:functions");
var clip_lts = functions.clipic;
var feat_s1 = functions.s1_features;
var preproces_S2 = functions.preproS2;
var preproces_S1 = functions.preproS1;
var newNames_func = functions.newNames;
var S2month = functions.generateS2month;
var S1month = functions.generateS1month;
var vegetation_index = functions.vegetation_indices;

var allPolygons = ee.FeatureCollection(COMBINED_ASSET_ID);
print("Combined asset:", COMBINED_ASSET_ID);
print("Polygon count in asset:", allPolygons.size());
print("Inherited feature count (feat_select):", feat_select.size());   // AUDIT: do not assume 184
print("Export mode:", EXPORT_MODE);

// Optional: dump the feature list once and stop (no pixel export queued).
if (DUMP_FEATURE_LIST_ONLY) {
  var featFc = ee.FeatureCollection(
    ee.List(feat_select).map(function (name) {
      return ee.Feature(null, {feature_name: name});
    })
  );
  Export.table.toDrive({
    collection: featFc,
    description: "akmola_2025_inherited_feature_list",
    folder: DRIVE_FOLDER,
    fileFormat: "CSV"
  });
  print("Queued feature-list export only; no pixel export.");
}

// ------------------------------------------------------ feature building
var date_start = ee.Date(yearData + "-01-01");
var date_end = ee.Date(yearData + "-12-31");
var nextYear = (parseInt(yearData, 10) + 1).toString();

var cloud_cover = 50;
var cloud_prob = 75;
var bands = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"];

function buildExportImage(geom) {
  var cloudprob = ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
    .filterDate(date_start, date_end).filterBounds(geom);

  var s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterDate(date_start, date_end)
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_cover))
    .filterBounds(geom);

  var idJoin = ee.Filter.equals({leftField: "system:index", rightField: "system:index"});
  var innerJoin = ee.Join.saveFirst("Cloud", "system:time_start", true, null);
  s2 = ee.ImageCollection(innerJoin.apply(s2, cloudprob, idJoin));
  s2 = preproces_S2(s2, cloud_prob).select(bands);
  var s2idx = vegetation_index(s2);

  // NOTE: months 4..10 (inherited from Step 13). The original EuCropMap source
  // used 3..10. Confirm S2month index semantics before equating to calendar months.
  var months = ee.List.sequence(4, 10);
  var S2_Monthly = S2month(months, s2idx, yearData);
  var S2_Yearly = ee.Image(s2idx.reduce(ee.Reducer.percentile([5, 50, 98])));
  S2_Yearly = S2_Yearly.rename(newNames_func(S2_Yearly, yearData));

  var s1 = ee.ImageCollection("COPERNICUS/S1_GRD");
  var radar = s1.filterBounds(geom)
    .filterDate(yearData + "-01-01", nextYear + "-01-01")
    .filter(ee.Filter.eq("instrumentMode", "IW"))
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    .select("VV", "VH");
  radar = preproces_S1(radar, geom);
  radar = feat_s1(radar);

  var S1_Monthly = S1month(radar, yearData + "-01-01", 12, 1, "month");
  var S1_Yearly = radar.reduce(ee.Reducer.percentile([5, 50, 98]));

  var lst = ee.ImageCollection("MODIS/061/MOD21C3")
    .filterDate(yearData + "-01-01", yearData + "-12-31").select("LST_Day");
  lst = clip_lts(lst, geom).toBands();

  var dem = ee.Image("projects/sat-io/open-datasets/ASTER/GDEM").clip(geom.bounds());

  var data = S2_Monthly.toBands()
    .addBands(S2_Yearly)
    .addBands(S1_Monthly.toBands())
    .addBands(S1_Yearly)
    .addBands(lst)
    .addBands(dem);

  // Band names carry yearData; rename to yearModel so they match the inherited
  // feature naming convention (which uses 2022).
  data = data.rename(data.bandNames().map(function (bn) {
    return ee.String(bn).replace(yearData, yearModel);
  }));

  var available = data.bandNames();
  var feat_ok = ee.List(feat_select).filter(ee.Filter.inList("item", available));
  var final_data = data.select(feat_ok);

  // Fill expected-but-missing features with zero bands. CAVEAT: this makes
  // missingness indistinguishable from a true zero. The missing list is tagged
  // onto every output row (n_missing_feats / missing_feats) so it can be audited.
  var expected = ee.List(feat_select);
  var missing = expected.removeAll(final_data.bandNames());
  var zeroImgs = ee.Image(ee.Algorithms.If(
    missing.size().gt(0),
    ee.ImageCollection(missing.map(function (bn) {
      return ee.Image.constant(0).rename(ee.String(bn));
    })).toBands().rename(missing),
    ee.Image(0).rename("tmp").select([])
  ));

  var final_for_model = final_data.addBands(zeroImgs).select(expected);
  return {image: final_for_model, missing: missing};
}

// ------------------------------------------------------------- export
function queueExport(targetId, targetName) {
  var polygons = allPolygons.filter(ee.Filter.eq("Id", targetId));
  print("Export id:", targetId, "name:", targetName, "matched:", polygons.size());
  var geom = polygons.geometry().bounds().buffer(5000);
  var built = buildExportImage(geom);

  var sampled = built.image.sampleRegions({
    collection: polygons,
    scale: 10,            // CAVEAT: not all sensors are natively 10 m
    geometries: true,
    tileScale: 4
  }).map(function (f) {
    return f.set("target_id", targetId)
            .set("target_name", targetName)
            .set("source_asset", COMBINED_ASSET_ID)
            .set("obs_year", yearData)
            .set("n_missing_feats", built.missing.size())
            .set("missing_feats", built.missing.join(","));
  });

  Export.table.toDrive({
    collection: sampled,
    description: "kz_features_" + yearData + "_" + targetName.toUpperCase() + "_ALL",
    folder: DRIVE_FOLDER,
    fileFormat: "CSV"
  });
}

// DEBUG_COUNT (declared in the config block at the top): debug one field without
// exporting — prints matched polygons, S2/S1 collection sizes, and the final sampled
// PIXEL COUNT. Pixel count > 0 but empty CSV => Drive/download problem, not data.
if (DEBUG_COUNT) {
  var dp = allPolygons.filter(ee.Filter.eq("Id", TARGET_ID));
  var dgeom = dp.geometry().bounds().buffer(5000);
  var ds2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    .filterDate(yearData + "-01-01", yearData + "-12-31")
    .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 50)).filterBounds(dgeom);
  var ds1 = ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(dgeom)
    .filterDate(yearData + "-01-01", yearData + "-12-31");
  var dbuilt = buildExportImage(dgeom);
  var dsamp = dbuilt.image.sampleRegions({collection: dp, scale: 10, geometries: true, tileScale: 4});
  print("=== DEBUG field", TARGET_ID, "===");
  print("matched polygons:", dp.size());
  print("S2 scenes (<50% cloud):", ds2.size());
  print("S1 scenes:", ds1.size());
  print("image band count:", dbuilt.image.bandNames().size());
  print("SAMPLED PIXEL COUNT:", dsamp.size());   // 0 => GEE problem; >0 => download problem
  Map.centerObject(dp, 12); Map.addLayer(dp, {color:"red"}, "field " + TARGET_ID);
} else if (!DUMP_FEATURE_LIST_ONLY) {
  if (EXPORT_MODE === "single") {
    var probe = allPolygons.filter(ee.Filter.eq("Id", TARGET_ID));
    Map.addLayer(probe, {}, TARGET_NAME + " polygon");
    Map.centerObject(probe.geometry().bounds().buffer(5000), 11);
    queueExport(TARGET_ID, TARGET_NAME);
  } else {
    var excludeSet = {};
    EXCLUDE_IDS.forEach(function (x) { excludeSet[x] = true; });
    var ids = allPolygons.aggregate_array("Id").getInfo();
    ids.sort(function (a, b) { return a - b; });
    var queued = [];
    for (var k = 0; k < ids.length && queued.length < RUN_COUNT; k++) {
      var id = ids[k];
      if (id < START_ID || excludeSet[id]) { continue; }
      queueExport(id, "id_" + id);
      queued.push(id);
    }
    print("Queued " + queued.length + " exports this run:", queued);
    if (queued.length) {
      print("Next run: set START_ID =", queued[queued.length - 1] + 1);
    } else {
      print("Nothing to queue — START_ID is past the last field.");
    }
  }
}
