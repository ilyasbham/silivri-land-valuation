"""Step 1: clean listings -> private (with URL / ilan_no) and public (publishable) point layers.

Usage:  python scripts/01_prepare_listings.py data/private/hepsiemlak_silivri.json
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402
from lv import features as F  # noqa: E402

TR = {"Field": "Tarla", "Zoned - Residential": "İmarlı Konut", "Garden": "Bahçe", "İmarlı Villa": "İmarlı Villa",
      "Miscellaneous Land": "Muhtelif Arsa", "Residential+Commercial": "Konut+Ticaret",
      "Zoned - Industry": "İmarlı Sanayi", "Special Use": "Özel Kullanım", "Vineyard": "Bağ",
      "Zoned - Commercial": "İmarlı Ticari", "Allocation for Housing Estate": "Toplu Konut Tahsis"}

src = Path(sys.argv[1] if len(sys.argv) > 1 else C.PRIVATE / "hepsiemlak_silivri.json")
raw = json.load(open(src, encoding="utf-8"))
rows = []
for r in raw:
    loc = r.get("mapLocation") or {}
    rows.append(dict(
        ilan_no=r["listingId"], ilan_tarihi=r["createDate"][:10],
        url="https://www.hepsiemlak.com/" + r["detailUrl"], mahalle=r.get("district"),
        imar_durumu=TR.get(r["subCategory"], r["subCategory"]), m2=(r.get("grossSqm") or [None])[0],
        fiyat_tl=r.get("price"), kaks=None, gabari=None, tapu_durumu=None,   # fill manually from ad pages if recorded
        kimden=r.get("advertiseOwner"), lat=loc.get("lat"), lon=loc.get("lon")))
df = pd.DataFrame(rows)
log = {"raw": len(df)}
df = df.dropna(subset=["m2", "fiyat_tl", "lat", "lon"])
df = df[(df.m2 > 0) & (df.fiyat_tl > 0)]
log["valid"] = len(df)
df = df.drop_duplicates(subset=["lat", "lon", "m2", "fiyat_tl"])
log["dedup"] = len(df)
b = C.BBOX
df = df[df.lon.between(b[0], b[2]) & df.lat.between(b[1], b[3])]
log["in_bbox"] = len(df)
df = df[df.ilan_tarihi >= C.MIN_LISTING_DATE]
log[f"since_{C.MIN_LISTING_DATE}"] = len(df)
df["unit_tl_m2"] = (df.fiyat_tl / df.m2).round(2)
df = df[(df.unit_tl_m2 >= C.MIN_UNIT_PRICE) & (df.fiyat_tl >= C.MIN_PRICE)]
log["after_price_sanity"] = len(df)
df = df.sort_values("ilan_tarihi").reset_index(drop=True)
df.insert(0, "pid", range(1, len(df) + 1))
df["imar_class"] = F.imar_to_class(df.imar_durumu).values
df["x"], df["y"] = F.lonlat_to_xy(df.lon, df.lat)
print(json.dumps(log, indent=1))
print(df.imar_durumu.value_counts().to_string())
print(df.unit_tl_m2.describe().round(1).to_string())
print("listing dates:", df.ilan_tarihi.min(), "->", df.ilan_tarihi.max())

C.PRIVATE.mkdir(parents=True, exist_ok=True)
C.PUBLIC.mkdir(parents=True, exist_ok=True)
# ---- private (course submission appendix): everything incl. URL + ilan_no ----
df.to_csv(C.PRIVATE / "value_points.csv", index=False, encoding="utf-8-sig")
g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=C.CRS_GEO)
g.to_file(C.PRIVATE / "value_points.gpkg", driver="GPKG")
g.drop(columns=["lat", "lon", "url"]).rename(columns={"imar_durumu": "imar", "tapu_durumu": "tapu", "unit_tl_m2": "unit_tl",
        "ilan_tarihi": "tarih", "imar_class": "imar_cls", "fiyat_tl": "fiyat", "mahalle": "mah", "kimden": "kimden"}
        ).to_file(C.PRIVATE / "value_points.shp", encoding="utf-8")
# ---- public (GitHub / Zenodo): only coordinates, price, m2, imar, date ----
pub = df[["pid", "ilan_tarihi", "lat", "lon", "x", "y", "imar_durumu", "imar_class", "m2", "fiyat_tl", "unit_tl_m2"]]
pub.to_csv(C.PUBLIC / "value_points_public.csv", index=False)
gpd.GeoDataFrame(pub, geometry=gpd.points_from_xy(pub.lon, pub.lat), crs=C.CRS_GEO).to_file(
    C.PUBLIC / "value_points_public.gpkg", driver="GPKG")
print("saved private + public layers:", len(df), "points")
