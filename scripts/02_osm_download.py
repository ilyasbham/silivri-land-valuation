"""Step 2 (run ONCE with internet, e.g. locally or in Colab): download OSM layers into data/vectors/.
The hosted app never calls OSM; it only reads these stored files.

    pip install osmnx
    python scripts/02_osm_download.py
"""
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402

warnings.filterwarnings("ignore")
C.VECTORS.mkdir(parents=True, exist_ok=True)
place = "Silivri, İstanbul, Türkiye"
boundary = ox.geocode_to_gdf(place)
boundary.to_file(C.VECTORS / "boundary.gpkg", driver="GPKG")
poly = boundary.geometry.union_all().buffer(0.03)      # ~3 km margin so roads/coast just outside still count

centre = ox.geocode(place)                              # (lat, lon)
gpd.GeoDataFrame(geometry=gpd.points_from_xy([centre[1]], [centre[0]]), crs=C.CRS_GEO).to_file(
    C.VECTORS / "centre.gpkg", driver="GPKG")

LAYERS = {
    "roads_main": {"highway": ["motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link"]},
    "transit": {"highway": "bus_stop", "railway": ["station", "halt", "tram_stop"], "public_transport": ["station", "stop_position"]},
    "schools": {"amenity": ["school", "college", "university"]},
    "hospitals": {"amenity": ["hospital", "clinic"], "healthcare": "hospital"},
    "parks": {"leisure": ["park", "garden", "playground"]},
    "coast": {"natural": "coastline"},
    "water": {"waterway": ["river", "stream", "canal"]},
}
for name, tags in LAYERS.items():
    try:
        g = ox.features_from_polygon(poly, tags).reset_index(drop=True)
        g = g[["geometry"]].copy()
        g.to_file(C.VECTORS / f"{name}.gpkg", driver="GPKG")
        print(name, len(g))
    except Exception as e:  # empty result etc.
        print(name, "FAILED:", e)

# mahalle polygons (check admin_level in your output; Turkish neighbourhoods are usually admin_level 8-9)
try:
    adm = ox.features_from_polygon(boundary.geometry.union_all(), {"boundary": "administrative"}).reset_index()
    adm = adm[adm.geometry.type.isin(["Polygon", "MultiPolygon"])]
    adm["admin_level"] = pd.to_numeric(adm.get("admin_level"), errors="coerce")
    mah = adm[adm.admin_level >= 8][["name", "admin_level", "geometry"]]
    mah.to_file(C.VECTORS / "mahalle.gpkg", driver="GPKG")
    print("mahalle", len(mah), sorted(mah.admin_level.unique()))
except Exception as e:
    print("mahalle FAILED:", e)
print("OSM download date:", pd.Timestamp.today().date(), "(record it in data_dictionary.md)")
