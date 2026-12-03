"""Run: pytest -q   (uses synthetic layers in a temp dir, no real data needed)"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402
from lv import features as F  # noqa: E402


@pytest.fixture()
def layers(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RASTERS", tmp_path / "r")
    monkeypatch.setattr(C, "VECTORS", tmp_path / "v")
    C.RASTERS.mkdir(); C.VECTORS.mkdir()
    F.clear_cache()
    x0, y0 = 600000.0, 4560000.0                       # inside UTM 35N near Silivri
    arr = np.tile(np.arange(100, dtype="float32"), (100, 1))      # value == column index
    with rasterio.open(C.RASTERS / "ndvi.tif", "w", driver="GTiff", height=100, width=100, count=1, dtype="float32",
                       crs=C.CRS_PROJ, transform=from_origin(x0, y0, 30, 30)) as d:
        d.write(arr, 1)
    line = LineString([(x0, y0 - 1000), (x0 + 3000, y0 - 1000)])
    gpd.GeoDataFrame(geometry=[line], crs=C.CRS_PROJ).to_file(C.VECTORS / "roads_main.gpkg", driver="GPKG")
    yield x0, y0
    F.clear_cache()


def test_raster_sampling(layers):
    x0, y0 = layers
    v = F.sample_raster("ndvi", [x0 + 30 * 50 + 15], [y0 - 30 * 10 - 15])
    assert abs(v[0] - 50) < 1e-4                       # 3x3 mean of a column ramp = centre value
    assert np.isnan(F.sample_raster("ndvi", [x0 - 5000], [y0])[0])   # outside raster


def test_distance(layers):
    x0, y0 = layers
    d = F.dist_to_layer("roads_main", [x0 + 1500], [y0 - 1300])
    assert abs(d[0] - 300) < 15                         # vertices every <=25 m -> small error
    assert "dist_main_road" in F.spatial_features([x0 + 10], [y0 - 10]).columns


def test_missing_layers_skipped(layers):
    cols = F.spatial_features([600000.0], [4559000.0]).columns
    assert "dist_school" not in cols and "dist_centre" in cols
