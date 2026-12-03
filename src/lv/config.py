"""Central configuration for the Silivri land-valuation project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PRIVATE = DATA / "private"      # git-ignored: raw listings, URLs, ilan_no
PUBLIC = DATA / "public"        # safe to publish: coordinates, price, m2, imar, date
RASTERS = DATA / "rasters"      # GEE exports (GeoTIFF), stored in the backend
VECTORS = DATA / "vectors"      # OSM layers (GPKG), stored in the backend
GRID = DATA / "grid"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

# ---- Project identity (shown on every page of the app, README, report) ----
PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support (Silivri, İstanbul)"
COURSE = "CME434 Geographic Information Systems, Karabük University"
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
GROUP_MEMBERS = [
    ("Zin Ko Ko Latt", "2210205513"),
    ("Theint Chue San", "2210205535"),
]

# ---- Study area / CRS ----
STUDY_AREA = "Silivri, İstanbul"
CRS_GEO = "EPSG:4326"
CRS_PROJ = "EPSG:32635"                       # WGS84 / UTM 35N (metres)
BBOX = (27.9, 40.95, 28.5, 41.3)               # lon_min, lat_min, lon_max, lat_max
CENTRE_FALLBACK = (28.2478, 41.0736)           # lon, lat of Silivri centre (used if OSM centre layer missing)

# ---- Listing filters ----
MIN_LISTING_DATE = "2026-06-01"                # keep listings created on/after this date (short window)
MIN_UNIT_PRICE = 300                           # TL/m2, below = likely data-entry error
MIN_PRICE = 50_000                             # TL

# ---- Imar classes ----
IMAR_MAP = {
    "Tarla": "tarla", "Bağ": "tarla", "Bahçe": "tarla",
    "İmarlı Konut": "konut", "İmarlı Villa": "konut", "Konut+Ticaret": "konut",
    "Toplu Konut Tahsis": "konut",
    "İmarlı Ticari": "ticari_sanayi", "İmarlı Sanayi": "ticari_sanayi",
    "Muhtelif Arsa": "diger", "Özel Kullanım": "diger",
}
IMAR_CLASSES = ["tarla", "konut", "ticari_sanayi", "diger"]
IMAR_OPTIONS = list(IMAR_MAP.keys())

# ---- Feature layers stored in the backend ----
# raster feature name -> GeoTIFF file in data/rasters (single band)
RASTER_FEATURES = {
    "ndvi": "ndvi.tif", "ndbi": "ndbi.tif", "mndwi": "mndwi.tif",
    "viirs_ntl": "viirs_ntl.tif", "elevation": "elevation.tif", "slope": "slope.tif",
    "builtup_share": "builtup_share.tif", "builtup_change": "builtup_change.tif",
}
# distance feature name -> GPKG layer in data/vectors
VECTOR_FEATURES = {
    "dist_main_road": "roads_main", "dist_transit": "transit", "dist_school": "schools",
    "dist_hospital": "hospitals", "dist_park": "parks", "dist_coast": "coast", "dist_water": "water",
}
SPATIAL_FEATURES = ["dist_centre"] + list(VECTOR_FEATURES) + list(RASTER_FEATURES)
PARCEL_FEATURES = ["log_m2"] + [f"imar_{c}" for c in IMAR_CLASSES]
FEATURE_CANDIDATES = PARCEL_FEATURES + ["x", "y"] + SPATIAL_FEATURES

# ---- Modelling ----
BLOCK_M = 3000            # spatial CV block size (metres)
N_FOLDS = 5
SEED = 42
FAIR_TOLERANCE = 0.15     # +-15 % around predicted value = "fair"
REFERENCE_M2 = 1000       # reference parcel size for value maps
GRID_RES = 100            # grid resolution (m) used by the hosted app (use --res 30 offline)
GRID_BUFFER_M = 1500      # study-area mask = convex hull of listings + buffer (if no OSM boundary)

DISCLAIMER = ("Results are guidance only and are NOT an official appraisal by a licensed valuation expert.")
