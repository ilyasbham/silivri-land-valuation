"""Feature computation. Everything runs locally from layers stored in data/rasters and data/vectors,
so the same code serves the training script, the grid prediction and the web app (no GEE / OSM calls)."""
from functools import lru_cache

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

from . import config as C

_to_utm = Transformer.from_crs(C.CRS_GEO, C.CRS_PROJ, always_xy=True)
_to_wgs = Transformer.from_crs(C.CRS_PROJ, C.CRS_GEO, always_xy=True)


def lonlat_to_xy(lon, lat):
    x, y = _to_utm.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def xy_to_lonlat(x, y):
    lon, lat = _to_wgs.transform(np.asarray(x, float), np.asarray(y, float))
    return np.asarray(lon), np.asarray(lat)


def clear_cache():
    _load_raster.cache_clear()
    _load_tree.cache_clear()


# ------------------------------------------------------------------ rasters
@lru_cache(maxsize=None)
def _load_raster(name):
    path = C.RASTERS / C.RASTER_FEATURES[name]
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        tf, crs = src.transform, src.crs
    ok = np.isfinite(arr)
    num = uniform_filter(np.where(ok, arr, 0.0), size=3, mode="nearest")   # 3x3 mean around the pixel
    den = uniform_filter(ok.astype("float32"), size=3, mode="nearest")
    sm = np.where(den > 0, num / np.maximum(den, 1e-6), np.nan).astype("float32")
    tr = Transformer.from_crs(C.CRS_PROJ, crs, always_xy=True)
    return sm, tf, tr


def sample_raster(name, x, y):
    r = _load_raster(name)
    if r is None:
        return None
    arr, tf, tr = r
    rx, ry = tr.transform(np.asarray(x, float), np.asarray(y, float))
    col = np.floor((rx - tf.c) / tf.a).astype(int)
    row = np.floor((ry - tf.f) / tf.e).astype(int)
    ok = (row >= 0) & (row < arr.shape[0]) & (col >= 0) & (col < arr.shape[1])
    out = np.full(len(rx), np.nan, dtype="float32")
    out[ok] = arr[row[ok], col[ok]]
    return out


# ------------------------------------------------------------------ vectors
@lru_cache(maxsize=None)
def _load_tree(layer):
    import geopandas as gpd
    path = C.VECTORS / f"{layer}.gpkg"
    if not path.exists():
        return None
    g = gpd.read_file(path).to_crs(C.CRS_PROJ)
    geoms = g.geometry[g.geometry.notna() & ~g.geometry.is_empty].values
    if len(geoms) == 0:
        return None
    coords = shapely.get_coordinates(shapely.segmentize(geoms, 25.0))   # vertices every <=25 m
    return cKDTree(coords)


def centre_xy():
    t = _load_tree("centre")
    if t is not None:
        return t.data[0]
    return np.array(lonlat_to_xy(*C.CENTRE_FALLBACK)).ravel()


def dist_to_layer(layer, x, y):
    t = _load_tree(layer)
    if t is None:
        return None
    return t.query(np.c_[x, y])[0].astype("float32")


# ------------------------------------------------------------------ public API
def spatial_features(x, y):
    """GIS + remote-sensing features at projected coordinates (UTM 35N, metres)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = {}
    cx, cy = centre_xy()
    out["dist_centre"] = np.hypot(x - cx, y - cy).astype("float32")
    for feat, layer in C.VECTOR_FEATURES.items():
        v = dist_to_layer(layer, x, y)
        if v is not None:
            out[feat] = v
    for feat in C.RASTER_FEATURES:
        v = sample_raster(feat, x, y)
        if v is not None:
            out[feat] = v
    return pd.DataFrame(out)


def missing_layers():
    miss = [f for f, l in C.VECTOR_FEATURES.items() if _load_tree(l) is None]
    miss += [f for f in C.RASTER_FEATURES if _load_raster(f) is None]
    return miss


def parcel_features(m2, imar_class):
    m2 = np.asarray(m2, float)
    d = {"log_m2": np.log10(np.clip(m2, 1, None))}
    cls = pd.Series(imar_class).reset_index(drop=True)
    for c in C.IMAR_CLASSES:
        d[f"imar_{c}"] = (cls == c).astype(int).values
    return pd.DataFrame(d)


def feature_matrix(x, y, m2, imar_class):
    """Full model input: parcel attributes + coordinates + spatial features."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    P = parcel_features(m2, imar_class)
    S = spatial_features(x, y)
    XY = pd.DataFrame({"x": x, "y": y})
    return pd.concat([P, XY, S], axis=1)


def imar_to_class(imar_durumu):
    return pd.Series(imar_durumu).map(C.IMAR_MAP).fillna("diger")
