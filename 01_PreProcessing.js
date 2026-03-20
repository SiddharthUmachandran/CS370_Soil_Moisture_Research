/**
 * GSM-BS Pre-Processing Module
 * Creates a "cleaned" ee.ImageCollection for the overlap period.
 *
 * Output image bands (per paired date):
 *  - sm_surface        (SMAP target)
 *  - Rainf_tavg         (GLDAS predictor, raw daily)
 *  - Rainf_7day_avg    (GLDAS engineered 7-day moving average)
 *  - Tair_f_inst        (GLDAS predictor, engineered 3-day "memory")
 *  - RootMoist_inst    (GLDAS predictor)
 *
 * Notes:
 *  - This script is written for the Google Earth Engine (GEE) JavaScript API.
 *  - It builds an inner join between SMAP and GLDAS using a ±24 hour window.
 *  - GLDAS is resampled with bilinear interpolation and reprojected to match
 *    the SMAP grid exactly.
 *  - Land-only masking is applied using a static water occurrence mask.
 */

// -----------------------------
// 1) Global configuration
// -----------------------------

var config = {
  // Overlap period for model training.
  startDate: ee.Date('2015-01-01'),
  // Use "present" (when run in the GEE Code Editor).
  endDate: ee.Date(Date.now()),

  // Inner join window (±24h).
  maxJoinTimeDiffMs: 24 * 60 * 60 * 1000,

  // Engineering windows (relative to SMAP image time_start).
  rainMovingAvgDays: 7, // 7-day moving average (precipitation)
  tairMemoryDays: 3,    // 3-day memory (temperature)

  // Quality control: filter out images that cover too little land.
  coverageQC: {
    enable: true,
    minLandCoverageFraction: 0.80, // fraction of land pixels with valid sm_surface
    // Coarse sampling scale (multiplier of SMAP nominalScale) for faster QC.
    // Using a multiplier avoids unit confusion in EPSG:4326 (degrees).
    sampleScaleFactor: 5,
    tileScale: 4,
    maxPixels: 1e8
  },

  // Land mask: treat pixels as "land" if surface water occurrence is low.
  // JRC GSW "occurrence" is in percent [0..100].
  landMask: {
    dataset: 'JRC/GSW1_4/GlobalSurfaceWater',
    band: 'occurrence',
    waterOccurrenceMaxForLand: 10 // occurrence < 10% => land
  }
};

// Two raw collections (per PRD)
var COLLECTION_GLDAS = 'NASA/GLDAS/V022/CLSM/G025/DA1D';
var COLLECTION_SMAP = 'NASA/SMAP/SPL4SMGP/008';

// GLDAS bands (as required by the PRD / dataset naming).
var GLDAS_IN_BANDS = ['Rainf_f_tavg', 'Tair_f_inst', 'RootMoist_inst'];
var GLDAS_OUT_BANDS = ['Rainf_tavg', 'Tair_f_inst', 'RootMoist_inst'];

// SMAP band (PRD target).
var SMAP_BAND = 'sm_surface';

// Global geometry for coverage QC.
var WORLD_ROI = ee.Geometry.Rectangle([-180, -90, 180, 90], null, false);

// -----------------------------
// 2) Helper functions
// -----------------------------

function getSmapTargetProjection_(smapCol) {
  // Probe projection/scale from the first image.
  var probe = ee.Image(smapCol.first()).select(SMAP_BAND);
  return {
    crs: probe.projection().crs(),
    scale: probe.projection().nominalScale()
  };
}

function buildLandMask_(targetProj) {
  var gsw = ee.Image(config.landMask.dataset).select(config.landMask.band);
  // "Land" where water occurrence is below threshold.
  var landMask = gsw.lt(config.landMask.waterOccurrenceMaxForLand).rename('landMask');

  // Nearest-neighbor to keep mask crisp.
  return landMask
    .resample('nearest')
    .reproject({ crs: targetProj.crs, scale: targetProj.scale });
}

function reprojectToSmapGrid_(image, targetProj, resampleMode) {
  // Enforce SMAP-compatible grid (CRS+scale).
  return image
    .resample(resampleMode || 'bilinear')
    .reproject({ crs: targetProj.crs, scale: targetProj.scale });
}

function addRainf7DayMovingAvg_(outImg, gldasAlignedCol, targetDate) {
  // 7-day moving average over [t-6d, t] (inclusive of the SMAP day's timestamp).
  var end = targetDate.advance(1, 'day');
  var start = targetDate.advance(-(config.rainMovingAvgDays - 1), 'day');

  var rain7 = gldasAlignedCol
    .filterDate(start, end)
    .select('Rainf_tavg')
    .mean()
    .rename('Rainf_7day_avg');

  // Mask should already be land-only, but keep it explicit.
  return outImg.addBands(rain7, null, true);
}

function addTair3DayMemory_(outImg, gldasAlignedCol, targetDate) {
  // 3-day "memory" as the mean over [t-2d, t].
  var end = targetDate.advance(1, 'day');
  var start = targetDate.advance(-(config.tairMemoryDays - 1), 'day');

  var tairMem = gldasAlignedCol
    .filterDate(start, end)
    .select('Tair_f_inst')
    .mean()
    // Keep the required output band name.
    .rename('Tair_f_inst');

  // Overwrite any existing Tair_f_inst band in outImg (if present).
  return outImg.addBands(tairMem, null, true);
}

function estimateLandCoverageFraction_(img, landMaskAligned, targetProj) {
  // Fraction = validArea / totalLandArea.
  // ValidArea is where sm_surface is unmasked (land-only masking already applied).
  var validMask = img.select(SMAP_BAND).mask();

  var pixelArea = ee.Image.pixelArea().reproject({
    crs: targetProj.crs,
    scale: targetProj.nominalScale().multiply(config.coverageQC.sampleScaleFactor)
  });

  var totalLandArea = pixelArea
    .updateMask(landMaskAligned)
    .reduceRegion({
      reducer: ee.Reducer.sum(),
      geometry: WORLD_ROI,
      scale: targetProj.nominalScale().multiply(config.coverageQC.sampleScaleFactor),
      maxPixels: config.coverageQC.maxPixels,
      tileScale: config.coverageQC.tileScale,
      bestEffort: true
    })
    .get('area');

  var validArea = pixelArea
    .updateMask(validMask)
    .reduceRegion({
      reducer: ee.Reducer.sum(),
      geometry: WORLD_ROI,
      scale: targetProj.nominalScale().multiply(config.coverageQC.sampleScaleFactor),
      maxPixels: config.coverageQC.maxPixels,
      tileScale: config.coverageQC.tileScale,
      bestEffort: true
    })
    .get('area');

  // Guard against divide-by-zero.
  return ee.Number(validArea).divide(ee.Number(totalLandArea));
}

// -----------------------------
// 3) Main: Build cleaned collection
// -----------------------------

function buildCleanedCollection_(startDate, endDate) {
  // The lag windows mean we need GLDAS data prior to the SMAP start time.
  var maxLagDays = Math.max(config.rainMovingAvgDays, config.tairMemoryDays);
  var gldasStart = startDate.advance(-maxLagDays, 'day');
  var gldasEnd = endDate;

  // Load collections.
  var smapCol = ee.ImageCollection(COLLECTION_SMAP)
    .filterDate(startDate, endDate)
    .select(SMAP_BAND);

  var gldasCol = ee.ImageCollection(COLLECTION_GLDAS)
    .filterDate(gldasStart, gldasEnd)
    .select(GLDAS_IN_BANDS, GLDAS_OUT_BANDS);

  // Determine SMAP target projection/scale.
  var targetProj = getSmapTargetProjection_(smapCol);

  // Land-only mask in the SMAP grid.
  var landMaskAligned = buildLandMask_(targetProj);

  // Harmonize GLDAS to SMAP grid (bilinear + reproject) and apply land mask.
  var gldasAlignedCol = gldasCol
    .map(function(img) {
      var aligned = reprojectToSmapGrid_(img, targetProj, 'bilinear');
      return aligned.updateMask(landMaskAligned);
    });

  // Apply land mask to SMAP and force it onto the SMAP grid.
  var smapAlignedCol = smapCol
    .map(function(img) {
      var smapOnGrid = reprojectToSmapGrid_(img, targetProj, 'bilinear');
      return smapOnGrid.updateMask(landMaskAligned);
    });

  // Inner join (time window match within ±24h).
  // Output is a FeatureCollection; each feature carries {primary, secondary}.
  var timeJoinFilter = ee.Filter.maxDifference({
    difference: config.maxJoinTimeDiffMs,
    leftField: 'system:time_start',
    rightField: 'system:time_start'
  });

  var innerJoin = ee.Join.inner();
  var joinedPairs = innerJoin.apply(smapAlignedCol, gldasAlignedCol, timeJoinFilter);

  // Convert join output into an ImageCollection of cleaned training pairs.
  var cleanedCol = ee.ImageCollection(
    joinedPairs.map(function(feature) {
      var smapImg = ee.Image(feature.get('primary'));
      var gldasImg = ee.Image(feature.get('secondary'));

      // Use SMAP time as the reference for feature engineering lags.
      var t = ee.Date(smapImg.get('system:time_start'));

      // Base: target + aligned daily predictors.
      var base = ee.Image.cat([
        smapImg.select(SMAP_BAND).rename('sm_surface'),
        gldasImg.select('Rainf_tavg').rename('Rainf_tavg'),
        // Root moisture stays as the aligned daily predictor.
        gldasImg.select('RootMoist_inst').rename('RootMoist_inst')
      ]);

      // Engineered predictors.
      base = addRainf7DayMovingAvg_(base, gldasAlignedCol, t);
      base = addTair3DayMemory_(base, gldasAlignedCol, t);

      // Ensure all bands live on the SMAP grid (safety).
      base = reprojectToSmapGrid_(base, targetProj, 'bilinear');

      // Preserve SMAP timestamp for downstream sampling/export.
      return base
        .copyProperties(smapImg, ['system:time_start'])
        .set('system:time_start', smapImg.get('system:time_start'));
    })
  );

  // Optional QC: remove images with incomplete global land coverage.
  if (config.coverageQC.enable) {
    cleanedCol = cleanedCol
      .map(function(img) {
        var frac = estimateLandCoverageFraction_(img, landMaskAligned, targetProj);
        return img.set('land_coverage_fraction', frac);
      })
      .filter(ee.Filter.gte('land_coverage_fraction', config.coverageQC.minLandCoverageFraction));
  }

  // Required output bands (explicit ordering can help later code).
  cleanedCol = cleanedCol.map(function(img) {
    return img.select([
      'sm_surface',
      'Rainf_tavg',
      'Rainf_7day_avg',
      'Tair_f_inst',
      'RootMoist_inst'
    ]);
  });

  return cleanedCol;
}

// -----------------------------
// 4) Run and expose outputs
// -----------------------------

var cleanedCollection = buildCleanedCollection_(config.startDate, config.endDate);

print('Cleaned GSM-BS ImageCollection (SMAP+GLDAS, inner join ±24h):', cleanedCollection);
print('Band list (first image):', ee.Image(cleanedCollection.first()).bandNames());

// Quick visual sanity check for the first image (optional in the Code Editor).
// Map.centerObject(ee.Geometry.Point(0, 0), 2);
// Map.addLayer(ee.Image(cleanedCollection.first()).select('sm_surface'), {min: 0, max: 0.6}, 'sm_surface');

// Downstream use (future components):
//   - Component 2: stratified sampling across biomes -> ee.FeatureCollection
//   - Component 3: Random Forest regression (smileRandomForest)
//   - Component 4: RMSE and R^2 validation on held-out test set

