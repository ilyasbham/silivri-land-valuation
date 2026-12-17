# A GIS and ML-Based Land Parcel Valuation System for Decision Support (Silivri, İstanbul)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)  <!-- TODO: add real DOI -->

**Course:** CME434 Geographic Information Systems, Karabük University
**Group:** Zin Ko Ko Latt (2210205513), Theint Chue San (2210205535)
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
**Hosted system:** https://silivri-land-valuation-m8pg6gidsakcxnk2d7fohp.streamlit.app/

> Results are guidance only and are not an official appraisal by a licensed valuation expert.

## What it does
Estimates land value (TL/m²) for Silivri from ~370 "Satılık Arsa/Tarla" listings plus GIS and remote-sensing features,
compares Random Forest / XGBoost / LightGBM with spatial block cross-validation, explains the best model with SHAP,
maps predicted values on a grid, and serves a Streamlit web GIS (fair-price check, search, scenarios, price index map,
upload + retrain, download). The backend is standalone: features come from rasters/vectors stored in `data/`, no GEE/OSM/Google calls at run time.

## Pipeline
| Step | Command | Output |
|---|---|---|
| 1 Clean listings | `python scripts/01_prepare_listings.py data/private/hepsiemlak_silivri.json` | `data/private/value_points.*` (URL, ilan_no), `data/public/value_points_public.*` |
| 2a GEE rasters (once) | run `gee/gee_features.js` in the GEE Code Editor, download the 8 GeoTIFFs into `data/rasters/` | NDVI, NDBI, MNDWI, VIIRS, elevation, slope, built-up share, built-up change |
| 2b OSM vectors (once) | `python scripts/02_osm_download.py` | `data/vectors/*.gpkg` |
| 3 Dataset | `python scripts/03_build_dataset.py` | `data/public/regression_dataset.csv`, `value_points.gpkg`, `data_dictionary.md` |
| 4 Spatial autocorrelation | `python scripts/04_spatial_stats.py` | Moran's I, LISA map |
| 5 Models | `python scripts/05_train_models.py` | comparison table, SHAP, `models/model_v002.joblib` |
| 6 Value map | `python scripts/06_predict_grid.py [--res 30]` | GeoTIFFs + heat map |
| App | `streamlit run app/app.py` | web GIS |

Tests: `pytest -q`.

## Data protection
`data/private/` is git-ignored (raw listings, URLs, ilan_no). Only coordinates, price, m², imar and date are published.
Keep URLs / ilan_no in the private report appendix. Listing dates span 2026-06-01 to 2026-12-01.

## Current results (all 23 features: parcel + coordinates + GEE + OSM, OSM downloaded 2026-12-03)
Moran's I of ln(TL/m²) = 0.5236 (k=8, z=21.21, p=0.001) → strong spatial clustering.

Spatial block CV (3 km blocks, 77 blocks, 5 folds; tuned = nested):

| model | setting | R² | RMSE TL/m² | R² (log) | RMSE (log) |
|---|---|---|---|---|---|
| Baseline (median by imar class) | - | 0.335 | 5575 | 0.493 | 0.650 |
| RandomForest | default / tuned | 0.565 / 0.582 | 4508 / 4421 | 0.677 / **0.682** | 0.519 / **0.515** |
| XGBoost | default / tuned | 0.592 / 0.577 | 4370 / 4449 | 0.675 / 0.682 | 0.521 / 0.515 |
| LightGBM | default / tuned | **0.596** / 0.595 | **4345** / 4352 | 0.674 / 0.669 | 0.522 / 0.526 |

Best model selected by lowest tuned `RMSE_log`: **RandomForest** (`models/model_v002.joblib`). Top SHAP drivers: `imar_tarla`, `imar_konut`, `viirs_ntl`, `log_m2`, `dist_coast`.

## Deploy (Streamlit Community Cloud)
Main file `app/app.py`, `requirements.txt` at the repo root. Commit `models/`, `data/grid/`, `data/rasters/`, `data/vectors/`, `data/public/`.
The map library (Leaflet) is loaded by the browser from a CDN; the online basemap is optional.
