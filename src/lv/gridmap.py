"""Regular prediction grid (UTM), feature cache, and map overlays for the web app."""
import io
import json

import numpy as np
import pandas as pd
import rasterio
import matplotlib
from matplotlib import colors
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from . import config as C
from . import features as F
from . import modeling as M


def build_grid(points_xy, res=C.GRID_RES, boundary=None):
    """Grid cells (centres) inside the study-area mask. Mask = OSM boundary if given, else hull+buffer of listings."""
    import geopandas as gpd
    import shapely
    if boundary is not None:
        poly = boundary.to_crs(C.CRS_PROJ).union_all()
    else:
        poly = shapely.MultiPoint(points_xy).convex_hull.buffer(C.GRID_BUFFER_M)
    xmin, ymin, xmax, ymax = poly.bounds
    xmin, ymax = np.floor(xmin / res) * res, np.ceil(ymax / res) * res
    nx, ny = int(np.ceil((xmax - xmin) / res)), int(np.ceil((ymax - ymin) / res))
    xs = xmin + (np.arange(nx) + 0.5) * res
    ys = ymax - (np.arange(ny) + 0.5) * res
    XX, YY = np.meshgrid(xs, ys)
    shapely.prepare(poly)
    inside = shapely.contains_xy(poly, XX.ravel(), YY.ravel())
    iy, ix = np.divmod(np.flatnonzero(inside), nx)
    meta = dict(res=res, xmin=float(xmin), ymax=float(ymax), nx=nx, ny=ny)
    g = pd.DataFrame({"ix": ix, "iy": iy, "x": xs[ix], "y": ys[iy]})
    return g, meta


def to_array(meta, g, values):
    a = np.full((meta["ny"], meta["nx"]), np.nan, dtype="float32")
    a[g["iy"].values, g["ix"].values] = values
    return a


def save_geotiff(path, arr, meta):
    tf = from_origin(meta["xmin"], meta["ymax"], meta["res"], meta["res"])
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=C.CRS_PROJ, transform=tf, nodata=np.nan, compress="deflate") as dst:
        dst.write(arr, 1)


def render_overlay(arr, meta, cmap="turbo", vmin=None, vmax=None, alpha=0.75):
    """Warp UTM array to a lon/lat raster and return (PNG bytes, [[south, west], [north, east]]) for folium."""
    tf = from_origin(meta["xmin"], meta["ymax"], meta["res"], meta["res"])
    left, bottom, right, top = rasterio.transform.array_bounds(arr.shape[0], arr.shape[1], tf)
    lon0, lat0 = F.xy_to_lonlat([left], [bottom])
    lon1, lat1 = F.xy_to_lonlat([right], [top])
    w = arr.shape[1]
    h = max(2, int(round(w * (lat1[0] - lat0[0]) / (lon1[0] - lon0[0]) * np.cos(np.radians(41)))))
    dst_tf = from_origin(lon0[0], lat1[0], (lon1[0] - lon0[0]) / w, (lat1[0] - lat0[0]) / h)
    out = np.full((h, w), np.nan, dtype="float32")
    reproject(arr, out, src_transform=tf, src_crs=C.CRS_PROJ, dst_transform=dst_tf, dst_crs=C.CRS_GEO,
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
    vmin = np.nanpercentile(arr, 2) if vmin is None else vmin
    vmax = np.nanpercentile(arr, 98) if vmax is None else vmax
    rgba = matplotlib.colormaps[cmap](colors.Normalize(vmin, vmax, clip=True)(out))
    rgba[..., 3] = np.where(np.isfinite(out), alpha, 0.0)
    buf = io.BytesIO()
    Image.fromarray((rgba * 255).astype("uint8")).save(buf, format="PNG")
    return buf.getvalue(), [[float(lat0[0]), float(lon0[0])], [float(lat1[0]), float(lon1[0])]], (vmin, vmax)


def grid_cache_paths(res=C.GRID_RES):
    return C.GRID / f"grid_features_{res}m.parquet", C.GRID / f"grid_meta_{res}m.json"


def build_grid_features(points_xy, res=C.GRID_RES, boundary=None):
    g, meta = build_grid(points_xy, res, boundary)
    feats = F.spatial_features(g["x"].values, g["y"].values)
    G = pd.concat([g, feats], axis=1)
    p, pm = grid_cache_paths(res)
    C.GRID.mkdir(exist_ok=True)
    G.to_parquet(p)
    pm.write_text(json.dumps(meta))
    return G, meta


def load_grid(res=C.GRID_RES):
    p, pm = grid_cache_paths(res)
    return pd.read_parquet(p), json.loads(pm.read_text())


def predict_grid(bundle, G, imar_class="konut", m2=C.REFERENCE_M2, overrides=None):
    X = G.copy()
    X["log_m2"] = np.log10(m2)
    for c in C.IMAR_CLASSES:
        X[f"imar_{c}"] = int(c == imar_class)
    if overrides:
        for k, v in overrides.items():
            X[k] = v
    return M.predict_matrix(bundle, X)
