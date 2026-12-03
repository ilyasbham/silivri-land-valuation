"""Silivri land-valuation package."""
import os
import site
import sys
from pathlib import Path

# Ignore external PROJ_LIB/PROJ_DATA (e.g. system PostGIS) so rasterio/pyproj use their bundled proj.db.
for _var in ("PROJ_LIB", "PROJ_DATA"):
    _val = os.environ.get(_var)
    if _val:
        _p = Path(_val).resolve()
        _roots = [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), Path(site.getuserbase()).resolve()]
        if not any(_p.is_relative_to(r) for r in _roots):
            os.environ.pop(_var, None)
