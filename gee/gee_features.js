// Google Earth Engine Code Editor script (https://code.earthengine.google.com)
// 1) Shows a recent Sentinel-2 RGB image of Silivri and prints its date (annotate it in the report).
// 2) Exports the 8 feature rasters (30 m, EPSG:32635) to Google Drive. Download them into data/rasters/.
// Run once; the hosted app never calls GEE.

var aoi = ee.Geometry.Rectangle([27.90, 40.95, 28.50, 41.30]);          // Silivri + margin
var TODAY = ee.Date(Date.now());
var START = TODAY.advance(-5, 'month'), END = TODAY;                       // recent, cloud-filtered window

function maskS2(img) {
  var scl = img.select('SCL');
  var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  return img.updateMask(ok);
}
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(aoi)
  .filterDate(START, END).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)).map(maskS2);
print('Sentinel-2 scenes used:', s2.size());
var comp = s2.median().clip(aoi);

// ---- (1) RGB visualisation + date annotation ----
var latest = ee.Image(s2.sort('system:time_start', false).first());
print('Latest scene date (annotate on the figure):',
      ee.Date(latest.get('system:time_start')).format('YYYY-MM-dd'));
print('Composite window:', START.format('YYYY-MM-dd'), 'to', END.format('YYYY-MM-dd'));
Map.centerObject(aoi, 10);
Map.addLayer(comp, {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'Sentinel-2 RGB composite');

// ---- (2) Feature rasters ----
var ndvi  = comp.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi  = comp.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = comp.normalizedDifference(['B3', 'B11']).rename('mndwi');

var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate(TODAY.advance(-12, 'month'), TODAY).select('avg_rad').mean().rename('viirs_ntl');

var srtm = ee.Image('USGS/SRTMGL1_003');
var elevation = srtm.rename('elevation');
var slope = ee.Terrain.slope(srtm).rename('slope');

// built-up share: ESA WorldCover 2021 class 50, mean in a 100 m radius
var wc = ee.ImageCollection('ESA/WorldCover/v200').first();
var builtup = wc.eq(50).reduceNeighborhood({reducer: ee.Reducer.mean(), kernel: ee.Kernel.circle(100, 'meters')})
  .rename('builtup_share');

// built-up change proxy: NDBI(recent) - NDBI(2019 same season), 100 m mean
function ndbiFor(start, end) {
  var c = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(aoi).filterDate(start, end)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)).map(maskS2).median();
  return c.normalizedDifference(['B11', 'B8']);
}
var ndbiOld = ndbiFor('2019-05-01', '2019-10-31');
var change = ndbi.subtract(ndbiOld).reduceNeighborhood({reducer: ee.Reducer.mean(),
  kernel: ee.Kernel.circle(100, 'meters')}).rename('builtup_change');

var out = {ndvi: ndvi, ndbi: ndbi, mndwi: mndwi, viirs_ntl: viirs, elevation: elevation, slope: slope,
           builtup_share: builtup, builtup_change: change};
Object.keys(out).forEach(function (k) {
  Export.image.toDrive({image: out[k].toFloat().clip(aoi), description: k, fileNamePrefix: k,
    folder: 'silivri_features', region: aoi, scale: 30, crs: 'EPSG:32635', maxPixels: 1e9});
});
// Then open the "Tasks" tab and click RUN on each of the 8 exports.
