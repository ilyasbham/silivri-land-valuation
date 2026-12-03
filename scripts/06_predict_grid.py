"""Step 6: predict land value (TL/m2) on a regular grid over the study area and write maps.
Usage: python scripts/06_predict_grid.py [--res 100]      (use --res 30 offline for the 30 m deliverable)
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402
from lv import gridmap as G  # noqa: E402
from lv import modeling as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=int, default=C.GRID_RES)
args = ap.parse_args()

b = M.load_latest()
df = pd.read_csv(C.PUBLIC / "regression_dataset.csv")
bfile = C.VECTORS / "boundary.gpkg"
boundary = gpd.read_file(bfile) if bfile.exists() else None
grid, meta = G.build_grid_features(df[["x", "y"]].values, res=args.res, boundary=boundary)
print(f"grid {meta['nx']}x{meta['ny']} @ {args.res} m, {len(grid)} cells inside study area")

C.OUTPUTS.mkdir(exist_ok=True)
fig, axs = plt.subplots(1, 2, figsize=(15, 6))
for ax, cls in zip(axs, ["tarla", "konut"]):
    pred = G.predict_grid(b, grid, imar_class=cls)
    arr = G.to_array(meta, grid, pred)
    G.save_geotiff(C.OUTPUTS / f"land_value_{cls}_{args.res}m.tif", arr, meta)
    idx = G.to_array(meta, grid, 100 * pred / np.median(pred))
    G.save_geotiff(C.OUTPUTS / f"price_index_{cls}_{args.res}m.tif", idx, meta)
    im = ax.imshow(arr, cmap="turbo", vmin=np.nanpercentile(arr, 2), vmax=np.nanpercentile(arr, 98))
    ax.set_title(f"Predicted TL/m² - {cls}, {C.REFERENCE_M2} m² reference parcel")
    ax.axis("off")
    plt.colorbar(im, ax=ax, shrink=0.7, label="TL/m²")
    print(cls, "median %.0f TL/m², p5-p95 %.0f-%.0f" % (np.median(pred), *np.percentile(pred, [5, 95])))
plt.tight_layout()
plt.savefig(C.OUTPUTS / f"land_value_map_{args.res}m.png", dpi=150)
print("saved GeoTIFFs + heat map in outputs/")
