"""Step 3: join all features to the listing points -> regression dataset + data dictionary.
Reads private layer if present (adds ilan_no/URL to the private copy); public copy never contains them.
"""
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402
from lv import features as F  # noqa: E402

priv = C.PRIVATE / "value_points.csv"
df = pd.read_csv(priv if priv.exists() else C.PUBLIC / "value_points_public.csv", encoding="utf-8-sig")
df = df.rename(columns={"lat": "latitude", "lon": "longitude"}) if "lat" in df else df
lat = df["latitude"] if "latitude" in df else None
lon = df["longitude"]
FM = F.feature_matrix(df["x"], df["y"], df["m2"], df["imar_class"])
FM = FM.drop(columns=["x", "y"])
base_cols = [c for c in ["pid", "ilan_no", "ilan_tarihi", "url", "mahalle", "latitude", "longitude", "x", "y",
                         "imar_durumu", "imar_class", "m2", "fiyat_tl", "kaks", "gabari", "tapu_durumu", "kimden",
                         "unit_tl_m2"] if c in df.columns]
out = pd.concat([df[base_cols].reset_index(drop=True), FM], axis=1)

miss = F.missing_layers()
n_feat = len([c for c in C.FEATURE_CANDIDATES if c in out.columns])
print(f"features available: {n_feat} (need >= 15)")
if miss:
    print("MISSING feature layers (run GEE script / OSM script):", miss)

C.PUBLIC.mkdir(exist_ok=True)
C.PRIVATE.mkdir(exist_ok=True)
private_cols = {"ilan_no", "url", "mahalle", "kimden", "kaks", "gabari", "tapu_durumu"}
pub = out[[c for c in out.columns if c not in private_cols]]
pub.to_csv(C.PUBLIC / "regression_dataset.csv", index=False)
out.to_csv(C.PRIVATE / "regression_dataset.csv", index=False, encoding="utf-8-sig")
gpd.GeoDataFrame(pub, geometry=gpd.points_from_xy(pub.longitude, pub.latitude), crs=C.CRS_GEO).to_file(
    C.PUBLIC / "value_points.gpkg", driver="GPKG")
if priv.exists():
    gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out.longitude, out.latitude), crs=C.CRS_GEO).to_file(
        C.PRIVATE / "value_points_features.gpkg", driver="GPKG")

# ---------------- data dictionary ----------------
D = {
    "pid": ("-", "Anonymous sequential parcel id", "Project"),
    "ilan_no": ("-", "Listing number (PRIVATE appendix only)", "Hepsiemlak listing page"),
    "ilan_tarihi": ("date", "Listing creation date", "Hepsiemlak listing"),
    "url": ("-", "Listing URL (PRIVATE appendix only)", "Hepsiemlak listing"),
    "latitude": ("deg", "Parcel point latitude (WGS84), taken from the listing map location", "Listing map pin"),
    "longitude": ("deg", "Parcel point longitude (WGS84)", "Listing map pin"),
    "x": ("m", "Easting, EPSG:32635 (UTM 35N)", "Derived from lat/lon"),
    "y": ("m", "Northing, EPSG:32635 (UTM 35N)", "Derived from lat/lon"),
    "imar_durumu": ("category", "Zoning status as written in the listing", "Listing"),
    "imar_class": ("category", "Grouped zoning: tarla / konut / ticari_sanayi / diger", "Derived (config.IMAR_MAP)"),
    "m2": ("m²", "Parcel area", "Listing"),
    "fiyat_tl": ("TL", "Asking price", "Listing"),
    "kaks": ("ratio", "Emsal (KAKS); empty - not provided by the data feed, fill manually from ads if recorded", "Listing"),
    "gabari": ("m", "Gabari; empty, same as above", "Listing"),
    "tapu_durumu": ("category", "Title-deed status; empty, same as above", "Listing"),
    "kimden": ("category", "Advertiser type (Sahibinden / Emlakçıdan / Bankadan); PRIVATE", "Listing"),
    "mahalle": ("text", "Neighbourhood name; PRIVATE", "Listing"),
    "unit_tl_m2": ("TL/m²", "TARGET = fiyat_tl / m2", "Derived"),
    "log_m2": ("log10 m²", "log10 of parcel area", "Derived"),
    "imar_tarla": ("0/1", "Zoning class dummy: tarla (Tarla, Bağ, Bahçe)", "Derived"),
    "imar_konut": ("0/1", "Zoning class dummy: konut (İmarlı Konut/Villa, Konut+Ticaret, Toplu Konut)", "Derived"),
    "imar_ticari_sanayi": ("0/1", "Zoning class dummy: ticari / sanayi", "Derived"),
    "imar_diger": ("0/1", "Zoning class dummy: other (Muhtelif, Özel Kullanım)", "Derived"),
    "dist_centre": ("m", "Euclidean distance to Silivri centre", "OSM place centre (data/vectors/centre.gpkg) or fallback coordinate; vector"),
    "dist_main_road": ("m", "Distance to nearest motorway/trunk/primary/secondary road", "OpenStreetMap; vector; download date in README"),
    "dist_transit": ("m", "Distance to nearest bus stop / station / halt", "OpenStreetMap; vector"),
    "dist_school": ("m", "Distance to nearest school/college/university", "OpenStreetMap; vector"),
    "dist_hospital": ("m", "Distance to nearest hospital/clinic", "OpenStreetMap; vector"),
    "dist_park": ("m", "Distance to nearest park/garden edge", "OpenStreetMap; vector"),
    "dist_coast": ("m", "Distance to Marmara/Black Sea coastline", "OpenStreetMap natural=coastline; vector"),
    "dist_water": ("m", "Distance to nearest river/stream/canal", "OpenStreetMap; vector"),
    "ndvi": ("index", "Vegetation index, 3x3 mean at 30 m", "Sentinel-2 SR Harmonized, median composite (GEE), 10 m -> 30 m"),
    "ndbi": ("index", "Built-up index (B11,B8)", "Sentinel-2 SR (GEE), 20 m -> 30 m"),
    "mndwi": ("index", "Water index (B3,B11)", "Sentinel-2 SR (GEE)"),
    "viirs_ntl": ("nW/cm²/sr", "Night-time light, 12-month mean", "NOAA VIIRS DNB monthly (GEE), ~500 m -> 30 m"),
    "elevation": ("m", "Elevation", "SRTM GL1 v3 (GEE), 30 m"),
    "slope": ("deg", "Terrain slope", "Derived from SRTM, 30 m"),
    "builtup_share": ("0-1", "Share of built-up pixels within 100 m", "ESA WorldCover v200 (2021) class 50, 10 m"),
    "builtup_change": ("index", "NDBI(recent) - NDBI(2019) 100 m mean; built-up change proxy", "Sentinel-2 (GEE)"),
}
lines = ["# Data dictionary", "", f"Generated by `scripts/03_build_dataset.py`. CRS of x/y: {C.CRS_PROJ}.", "",
         "| Column | Unit | Description | Source | In public file |", "|---|---|---|---|---|"]
for c in out.columns:
    u, d, s = D.get(c, ("?", "", ""))
    lines.append(f"| {c} | {u} | {d} | {s} | {'no' if c in private_cols or c in ('ilan_no', 'url') else 'yes'} |")
if miss:
    lines += ["", "## Features not yet computed (layer files missing)", "",
              ", ".join(miss), "", "Run `gee/gee_features.js` and `scripts/02_osm_download.py`, then re-run steps 3-6."]
lines += ["", "## Notes", "", "- Parcel coordinates are the map pin of each listing (often approximate, sometimes a neighbourhood centroid).",
          "- Raster values are 3x3 pixel means around the point; distances are Euclidean in metres (UTM 35N).",
          "- Feature layer dates/resolutions: fill the final acquisition dates (S2 window, VIIRS 12-month, OSM download) in the report."]
Path(C.ROOT / "data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")
print("rows:", len(out), "| columns:", len(out.columns))
