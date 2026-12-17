# A GIS and ML-Based Land Parcel Valuation System for Decision Support (Silivri, İstanbul)

**Course:** CME434 Geographic Information Systems, Karabük University  
**Group Members:** Zin Ko Ko Latt (`2210205513`), Theint Chue San (`2210205535`)  
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  
**GitHub Repository:** https://github.com/ilyasbham/silivri-land-valuation  
**Zenodo DOI:** [10.5281/zenodo.25332502](https://doi.org/10.5281/zenodo.25332502)  
**Hosted Web GIS (Streamlit):** https://silivri-land-valuation-m8pg6gidsakcxnk2d7fohp.streamlit.app/  

> **Disclaimer:** Results are guidance only and are NOT an official appraisal by a licensed valuation expert.

---

## 1. Study Area

The study area covers **Silivri District, İstanbul, Türkiye**, bounded in geographic coordinates by `27.90°E–28.50°E` and `40.95°N–41.30°N` (`gee/gee_features.js`, `src/lv/config.py`). All spatial feature extraction, distance calculations, spatial cross-validation blocking, and grid predictions are performed in projected metric coordinates **WGS 84 / UTM Zone 35N (`EPSG:32635`)**. The district boundary (`data/vectors/boundary.gpkg`) was retrieved from OpenStreetMap on `2026-12-03` via `scripts/02_osm_download.py`.

Satellite optical context and spectral predictors were derived in Google Earth Engine (`gee/gee_features.js`) from `COPERNICUS/S2_SR_HARMONIZED` scenes filtered to `< 20%` `CLOUDY_PIXEL_PERCENTAGE`, cloud/shadow/snow-masked using the Scene Classification Layer (`SCL` excluding classes `3, 8, 9, 10, 11`), and reduced by median over a five-month window (**`2026-07-03` to `2026-12-03`**, end exclusive). The true-color composite uses bands `B4, B3, B2` (`min: 0, max: 3000`).

> **[Insert GEE Sentinel-2 RGB Figure Here]**  
> *Capture the Sentinel-2 RGB composite screenshot with the Silivri boundary overlay and record the printed `Latest scene date` from the Google Earth Engine Code Editor console after running `gee/gee_features.js`.*

---

## 2. Data Collection & Preprocessing

Land parcel listings for Silivri (*"Satılık Arsa / Tarla"*) were collected manually from Hepsiemlak and processed reproducibly via `scripts/01_prepare_listings.py`:

- **Listing date span:** `2026-06-01` to `2026-12-01`
- **Filtering pipeline:** `509` raw rows (`value_points.csv` raw input) → **`372` final valid listings** after:
  1. Dropping records missing `m2`, `fiyat_tl`, `lat`, or `lon`, or with non-positive area/price;
  2. Deduplicating on `(lat, lon, m2, fiyat_tl)`;
  3. Clipping to the Silivri bounding box (`27.90–28.50°E`, `40.95–41.30°N`);
  4. Retaining recent listings with `ilan_tarihi >= 2026-06-01`;
  5. Enforcing price-sanity thresholds: `unit_tl_m2 >= 300` TL/m² and `fiyat_tl >= 50,000` TL.

### Final Dataset Summary (`n = 372`)

- **Target (`unit_tl_m2`):** min `484.54` TL/m², median `3,533.57` TL/m², max `59,701.49` TL/m²
- **Parcel Area (`m2`):** min `45` m², median `592` m², max `100,000` m²
- **Asking Price (`fiyat_tl`):** min `97,000` TL, median `3,650,000` TL, max `270,000,000` TL
- **Zoning (`imar_class` / `imar_durumu`):**
  - `tarla` (`227`): `Tarla` (205), `Bahçe` (20), `Bağ` (2)
  - `konut` (`132`): `İmarlı Konut` (111), `İmarlı Villa` (16), `Konut+Ticaret` (4), `Toplu Konut Tahsis` (1)
  - `diger` (`10`): `Muhtelif Arsa` (6), `Özel Kullanım` (4)
  - `ticari_sanayi` (`3`): `İmarlı Sanayi` (2), `İmarlı Ticari` (1)

### Privacy Rules & Empty Feed Fields

- **Privacy rules:** Advertiser names/types (`kimden`), phone numbers, neighbourhood text (`mahalle`), listing IDs (`ilan_no`), and listing URLs (`url`) are **never published** on GitHub or Zenodo. `data/private/` is excluded via `.gitignore`, while `data/public/value_points_public.csv` and `data/public/regression_dataset.csv` retain only anonymous sequential `pid`, dates, coordinates, zoning, area, asking price, and computed features.
- **Empty `kaks`, `gabari`, and `tapu_durumu`:** The source feed does not populate floor-area ratio (`kaks`), building height limit (`gabari`), or title-deed status (`tapu_durumu`), so these columns are `None`/empty in `scripts/01_prepare_listings.py` and excluded from public files and model training.

---

## 3. Feature Engineering

`scripts/03_build_dataset.py` and `src/lv/features.py` construct **23 model features** from local raster and vector layers (`5` parcel attributes, `2` UTM 35N coordinates, `8` OpenStreetMap Euclidean distances, and `8` Google Earth Engine remote-sensing rasters). Raster predictors are sampled as `3×3` pixel means around each point; vector distances are Euclidean distances in metres (`EPSG:32635`) using `cKDTree` over geometries segmentized at `<= 25 m`.

**Layer acquisition dates & resolutions:**
- **Sentinel-2 SR Harmonized (`ndvi`, `ndbi`, `mndwi`, `builtup_change`):** `2026-07-03` to `2026-12-03` median composite (`10–20 m` native → exported at `30 m`; `builtup_change` compares recent NDBI against `2019-05-01` to `2019-10-31` in a `100 m` neighborhood mean).
- **NOAA VIIRS DNB Monthly (`viirs_ntl`):** `2025-12-03` to `2026-12-03` 12-month mean (`~500 m` native → exported at `30 m`).
- **USGS SRTM GL1 v3 (`elevation`, `slope`):** `30 m` native resolution.
- **ESA WorldCover v200 (`builtup_share`):** 2021 class `50` (`10 m` native), `100 m` radius neighborhood mean → exported at `30 m`.
- **OpenStreetMap Vectors (`dist_*`):** Downloaded on `2026-12-03`.

### Model Feature Table (`data_dictionary.md`, 23 Features)

| # | Feature | Group | Unit | Description | Source & Resolution |
|---:|---|---|---|---|---|
| 1 | `log_m2` | Parcel | `log10 m²` | `log10` of parcel area | Listing (derived) |
| 2 | `imar_tarla` | Parcel | `0/1` | Zoning dummy: `Tarla`, `Bağ`, `Bahçe` | Listing (derived) |
| 3 | `imar_konut` | Parcel | `0/1` | Zoning dummy: `İmarlı Konut/Villa`, `Konut+Ticaret`, `Toplu Konut Tahsis` | Listing (derived) |
| 4 | `imar_ticari_sanayi` | Parcel | `0/1` | Zoning dummy: `İmarlı Ticari`, `İmarlı Sanayi` | Listing (derived) |
| 5 | `imar_diger` | Parcel | `0/1` | Zoning dummy: `Muhtelif Arsa`, `Özel Kullanım` | Listing (derived) |
| 6 | `x` | Coordinate | `m` | Easting (`EPSG:32635`, UTM 35N) | Listing map pin |
| 7 | `y` | Coordinate | `m` | Northing (`EPSG:32635`, UTM 35N) | Listing map pin |
| 8 | `dist_centre` | OSM Distance | `m` | Euclidean distance to Silivri centre | OSM `centre.gpkg` (`2026-12-03`) |
| 9 | `dist_main_road` | OSM Distance | `m` | Distance to motorway/trunk/primary/secondary road | OSM `roads_main.gpkg` (`2026-12-03`) |
| 10 | `dist_transit` | OSM Distance | `m` | Distance to nearest bus stop / station / halt | OSM `transit.gpkg` (`2026-12-03`) |
| 11 | `dist_school` | OSM Distance | `m` | Distance to nearest school/college/university | OSM `schools.gpkg` (`2026-12-03`) |
| 12 | `dist_hospital` | OSM Distance | `m` | Distance to nearest hospital/clinic | OSM `hospitals.gpkg` (`2026-12-03`) |
| 13 | `dist_park` | OSM Distance | `m` | Distance to nearest park/garden/playground | OSM `parks.gpkg` (`2026-12-03`) |
| 14 | `dist_coast` | OSM Distance | `m` | Distance to coastline (`natural=coastline`) | OSM `coast.gpkg` (`2026-12-03`) |
| 15 | `dist_water` | OSM Distance | `m` | Distance to nearest river/stream/canal | OSM `water.gpkg` (`2026-12-03`) |
| 16 | `ndvi` | GEE Raster | `index` | Vegetation index `(B8 - B4)/(B8 + B4)`, `3×3` mean | Sentinel-2 SR (`10 m → 30 m`) |
| 17 | `ndbi` | GEE Raster | `index` | Built-up index `(B11 - B8)/(B11 + B8)`, `3×3` mean | Sentinel-2 SR (`20 m → 30 m`) |
| 18 | `mndwi` | GEE Raster | `index` | Water index `(B3 - B11)/(B3 + B11)`, `3×3` mean | Sentinel-2 SR (`20 m → 30 m`) |
| 19 | `viirs_ntl` | GEE Raster | `nW/cm²/sr` | Night-time light radiance, 12-month mean | NOAA VIIRS DNB (`~500 m → 30 m`) |
| 20 | `elevation` | GEE Raster | `m` | Terrain elevation | USGS SRTM GL1 v3 (`30 m`) |
| 21 | `slope` | GEE Raster | `deg` | Terrain slope derived from SRTM | USGS SRTM GL1 v3 (`30 m`) |
| 22 | `builtup_share` | GEE Raster | `0–1` | Share of built-up pixels within `100 m` | ESA WorldCover v200 2021 (`10 m → 30 m`) |
| 23 | `builtup_change` | GEE Raster | `index` | `NDBI(recent) - NDBI(2019)` `100 m` mean | Sentinel-2 SR (`30 m`) |

---

## 4. Spatial Autocorrelation Analysis

`scripts/04_spatial_stats.py` evaluates spatial clustering of `ln(unit_tl_m2)` across the `372` listings using row-standardized `k`-nearest-neighbor (`KNN`) weights and `999` random permutations.

### Global Moran's I (`outputs/morans_i.csv`)

| $k$ (Neighbors) | Moran's $I$ | Expected $I$ | $z$-score | $p_{\text{sim}}$ |
|---:|---:|---:|---:|---:|
| 5 | 0.5868 | -0.0027 | 19.1333 | 0.001 |
| 8 | 0.5236 | -0.0027 | 21.2141 | 0.001 |
| 12 | 0.4745 | -0.0027 | 23.8445 | 0.001 |

At `k = 8`, Global Moran's $I = 0.5236$ ($z = 21.21$, $p = 0.001$) confirms strong positive spatial autocorrelation in Silivri land values, motivating **spatial block cross-validation** in modeling rather than random splitting.

### Local Indicators of Spatial Association (LISA, `k = 8`, `p < 0.05`)

From `outputs/lisa_clusters.csv`:
- **High-High:** `91` listings (clustered along the southern Marmara coastal belt and urban centres)
- **Low-Low:** `70` listings (inland western and northern agricultural zones)
- **Low-High:** `10` listings
- **High-Low:** `8` listings
- **Not significant:** `193` listings

![Log Land Value and LISA Clusters](outputs/lisa_map.png)

---

## 5. Modeling, Tuning & SHAP Explainability

`scripts/05_train_models.py` trains `RandomForest`, `XGBoost`, and `LightGBM` to predict `ln(1 + unit_tl_m2)` and compares them against a zoning-class median baseline using **5-fold spatial block cross-validation** (`3 km × 3 km` grid blocks, `77` unique spatial blocks, `GroupKFold`). Hyperparameter tuning uses nested spatial CV (`n_iter = 15`, 3 inner folds) for honest out-of-fold evaluation, followed by 5-fold spatial-CV random search (`n_iter = 25`) for final deployment parameters.

### Model Comparison (`outputs/model_comparison.md`)

| Model | Setting | $R^2$ | RMSE (`TL/m²`) | MAE (`TL/m²`) | $R^2_{\log}$ | RMSE$_{\log}$ |
|:---|:---|---:|---:|---:|---:|---:|
| RandomForest | default | 0.565 | 4508.46 | 2235.97 | 0.677 | 0.519 |
| **RandomForest** | **tuned (nested spatial CV)** | **0.582** | **4420.87** | **2206.09** | **0.682** | **0.515** |
| XGBoost | default | 0.592 | 4369.58 | 2272.06 | 0.675 | 0.521 |
| XGBoost | tuned (nested spatial CV) | 0.577 | 4449.07 | 2316.49 | 0.682 | 0.515 |
| LightGBM | default | 0.596 | 4344.62 | 2251.71 | 0.674 | 0.522 |
| LightGBM | tuned (nested spatial CV) | 0.595 | 4352.14 | 2314.73 | 0.669 | 0.526 |
| Baseline (median by imar class) | - | 0.335 | 5575.11 | 2880.05 | 0.493 | 0.650 |

**Selected Deployment Model:** `RandomForest` (`models/model_v002.joblib`, `models/latest.json`, `scikit-learn 1.9.1`, trained `2026-12-03T20:47:20`). It ties `XGBoost` for the lowest nested-CV $\text{RMSE}_{\log} = 0.515$ ($R^2_{\log} = 0.682$) while achieving better linear-scale accuracy (`RMSE = 4,420.87 TL/m²`, `MAE = 2,206.09 TL/m²`, `R² = 0.582`), and improves markedly over the zoning-median baseline ($R^2_{\log} = 0.493$, `RMSE = 5,575.11 TL/m²`). Full-dataset 5-fold spatial CV metrics recorded in `models/latest.json` for `model_v002` are `R² = 0.587`, `RMSE = 4,392.97 TL/m²`, `MAE = 2,194.91 TL/m²`, `R²_log = 0.688`, `RMSE_log = 0.510`.

### Tuned Hyperparameters (`outputs/best_params.json`)

- **RandomForest (deployed):** `n_estimators = 515`, `max_depth = 10`, `max_features = 0.3093`, `min_samples_leaf = 1`
- **XGBoost:** `n_estimators = 526`, `max_depth = 2`, `learning_rate = 0.0454`, `subsample = 0.6002`, `colsample_bytree = 0.5610`, `min_child_weight = 1`, `reg_lambda = 5.4527`
- **LightGBM:** `n_estimators = 265`, `num_leaves = 16`, `learning_rate = 0.0374`, `min_child_samples = 29`, `subsample = 0.6028`, `colsample_bytree = 0.9534`, `reg_lambda = 11.9650`

### SHAP Feature Importance (`outputs/shap_importance.csv`)

TreeSHAP values computed on the deployed RandomForest (`outputs/shap_bar.png`, `outputs/shap_summary.png`) show that **zoning class, night-time light intensity, parcel size, and coastal proximity** dominate predictions:

| Rank | Feature | Mean `|SHAP|` | Direction / Effect |
|---:|---|---:|---|
| 1 | `imar_tarla` | 0.2277 | Agricultural zoning strongly lowers predicted log TL/m² |
| 2 | `imar_konut` | 0.1622 | Residential zoning strongly raises predicted log TL/m² |
| 3 | `viirs_ntl` | 0.1559 | Higher night-time radiance (urban intensity) raises value |
| 4 | `log_m2` | 0.1107 | Larger parcels have lower unit price per m² (size discount) |
| 5 | `dist_coast` | 0.0994 | Closer to the Marmara Sea coast yields higher unit values |
| 6 | `y` | 0.0538 | Southern northing locations command higher prices |
| 7 | `dist_hospital` | 0.0380 | Proximity to hospitals/clinics increases value |
| 8 | `dist_centre` | 0.0290 | Proximity to Silivri centre increases value |
| 9 | `dist_transit` | 0.0282 | Proximity to public transit stops increases value |
| 10 | `x` | 0.0248 | Eastern longitudes (closer to central İstanbul) carry higher prices |

![SHAP Mean Absolute Importance](outputs/shap_bar.png)

![SHAP Summary Beeswarm Plot](outputs/shap_summary.png)

---

## 6. Land Value & Price Index Maps

`scripts/06_predict_grid.py` evaluates the deployed RandomForest across every grid cell inside the Silivri administrative boundary (`data/vectors/boundary.gpkg`) for a standardized **`1,000 m²` reference parcel** under both `tarla` and `konut` zoning, producing GeoTIFF value surfaces (`land_value_*`), normalized price index rasters (`price_index_*`, median = `100`), and heat maps:

- **100 m Grid (`357 × 370` bounding grid in `data/grid/grid_meta_100m.json`, used by the hosted Streamlit app):** `outputs/land_value_map_100m.png`, `outputs/land_value_tarla_100m.tif`, `outputs/land_value_konut_100m.tif`, `outputs/price_index_tarla_100m.tif`, `outputs/price_index_konut_100m.tif`.
- **30 m Grid (high-resolution deliverable generated via `--res 30`):** `outputs/land_value_map_30m.png`, `outputs/land_value_tarla_30m.tif`, `outputs/land_value_konut_30m.tif`, `outputs/price_index_tarla_30m.tif`, `outputs/price_index_konut_30m.tif`.

Both maps exhibit a clear **north–south and coastal gradient**: southern coastal zones reach `~9,000+ TL/m²` for `tarla` and `~18,000+ TL/m²` for `konut`, whereas western and northern inland agricultural areas generally fall around `~2,000–3,000 TL/m²` (`tarla`) and `~3,500–6,000 TL/m²` (`konut`). Note the horizontal band at the northern tip (`lat > 41.30°N`) caused by GEE raster bounding-box clipping (discussed in Section 8).

![100 m Land Value Map (Tarla vs Konut)](outputs/land_value_map_100m.png)

![30 m Land Value Map (Tarla vs Konut)](outputs/land_value_map_30m.png)

---

## 7. Decision-Support Web GIS (`app/app.py`)

**Live Application:** https://silivri-land-valuation-m8pg6gidsakcxnk2d7fohp.streamlit.app/

### Standalone Backend Architecture & Disclaimer

- **Standalone local backend:** The Streamlit app makes **zero external API calls** to GEE, OSM, or Google at runtime. It reads precomputed `100 m` grid features (`data/grid/grid_features_100m.parquet`), local GeoTIFFs (`data/rasters/*.tif`), local OSM GeoPackages (`data/vectors/*.gpkg`), and the model bundle (`models/model_v002.joblib`, with an automatic metadata rebuild fallback in `src/lv/modeling.py` if `scikit-learn` versions differ). An optional *"Online basemap (optional)"* toggle is disabled by default so maps render offline.
- **Persistent disclaimer:** Every page displays the header banner and footer: *"Results are guidance only and are NOT an official appraisal by a licensed valuation expert."*
- **Scenario capability note:** **Emsal (`kaks`) / `gabari` scenarios are disabled** because the training data contains no KAKS/Gabari values; **rezoning (`tarla` → `konut`) and infrastructure scenarios (new metro/transit station modifying `dist_transit`, new park modifying `dist_park`) are active.**

### Implemented Pages (1–9)

| Page | Purpose & Features |
|---|---|
| **1 · Map & predict** | Interactive Folium map of predicted `konut`/`tarla` surface and listing pins; click anywhere or select a `pid` to predict `TL/m²`, total parcel value, and nearest-listing distance warning. |
| **2 · Fair-price check** | Evaluates an existing listing or manual coordinates/area/zoning/asking price against model prediction with an adjustable `±5%–30%` fair band (default `±15%`). Across the 372 scored listings (`outputs/listings_scored.csv`): `144` `underpriced`, `103` `fair`, `125` `overpriced` (median `pred_oof = 3,278.09 TL/m²`, median `ratio = 0.98`). |
| **3 · Search best value** | Filters listings by max budget, parcel area slider, and `imar_durumu`, returning top `N` parcels sorted by lowest out-of-fold `asking / predicted` ratio on a color-coded map and table. |
| **4 · Filter listings** | Multi-select filtering by `imar_durumu` and value class (`underpriced` green, `fair` blue, `overpriced` red), with bar chart and per-zoning median asking vs. predicted summary table. |
| **5 · Scenarios** | Simulates rezoning (`tarla` ↔ `konut`) and adding a new transit station (`dist_transit`) and/or park (`dist_park`) at a chosen coordinate within a `1–10 km` impact radius, reporting `%` value change map and median shift. Emsal/gabari is disabled. |
| **6 · Price index map** | Normalized spatial land price index (`study-area median = 100`, scale `50–200`) for `konut` and `tarla`, plus top 15 `2×2 km` grid cells. |
| **7 · Upload data** | Provides a downloadable CSV template and validates uploaded CSV/GeoJSON files (schema, numeric fields, Silivri bounding box, valid `imar_durumu`, `>= 300 TL/m²`), then computes all spatial features locally. |
| **8 · Retrain model** | Appends validated uploaded rows, recomputes all 23 features, retrains and versions the model bundle, displays before/after `konut` maps, median index shift, and model history table. |
| **9 · Download** | Exports versioned CSVs of scored listings (`listings_scored_v{version}.csv`) and full `100 m` grid predictions + price index (`grid_predictions_v{version}.csv`). |

> **[Insert Live Streamlit App Screenshots (Pages 1–9) Here]**  
> *Capture screenshots from `https://silivri-land-valuation-m8pg6gidsakcxnk2d7fohp.streamlit.app/` for Pages 1 through 9 and place them here.*

---

## 8. Findings, Limitations & Conclusion

### Key Findings
- Land values in Silivri are strongly spatially clustered (Global Moran's $I = 0.5236$ at $k = 8$, $p = 0.001$), with `High-High` hotspots (`91` listings) concentrated along the southern Marmara coast and `Low-Low` clusters (`70` listings) in rural inland/northern areas.
- Under strict `3 km` spatial block cross-validation (`77` blocks), tree ensembles substantially outperform the zoning-class median baseline ($R^2_{\log} = 0.682$ vs. `0.493`), with tuned `RandomForest` selected for deployment.
- TreeSHAP confirms interpretable valuation drivers: zoning (`imar_tarla`, `imar_konut`), night-time urban intensity (`viirs_ntl`), parcel size (`log_m2`), and coastal proximity (`dist_coast`).

### Limitations
1. **Asking prices vs. closed sales:** Listings reflect seller asking prices on Hepsiemlak rather than official Tapu/notarized transaction prices, which may carry asking markups or negotiation spread.
2. **Approximate map pins:** Listing coordinates come from portal map pins, which are frequently approximate or snapped to neighbourhood centroids rather than exact parcel centroids.
3. **Spatial extrapolation:** Predictions far from observed training listings (especially sparse inland/northern areas) have higher uncertainty; Page 1 explicitly warns users by showing distance to the nearest listing.
4. **Northern Silivri tip (`lat > 41.30°N`):** The GEE export rectangle (`[27.90, 40.95, 28.50, 41.30]`) clips just south of Silivri's northernmost tip, leaving **`6,617` grid cells** outside raster coverage filled with training-set median raster values (`predict_matrix` median imputation), visible as a horizontal edge at the top of the value maps.
5. **Missing planning/deed attributes (`kaks`, `gabari`, `tapu_durumu`):** Empty in the source feed, preventing modeling of floor-area ratio / building-height premiums and disabling emsal/gabari what-if scenarios.

### Conclusion
This project delivers an end-to-end, reproducible GIS and machine learning land valuation workflow and standalone web decision-support system for Silivri, combining open Earth observation (Sentinel-2, VIIRS, SRTM, WorldCover), OpenStreetMap accessibility layers, spatial statistics, spatial block cross-validation, SHAP explainability, and interactive planning scenarios. Future improvements include extending the GEE export box above `41.30°N`, integrating cadastral parcel polygons and verified closing sale prices, and populating `kaks`/`gabari`/`tapu_durumu` attributes.

---

## Private Appendix (Supervisor Submission Only — NOT on GitHub)

To comply with data-protection rules, listing identifiers (`ilan_no`) and source URLs (`url`) for all **372 listings** are stored exclusively in the git-ignored local file `data/private/value_points.csv` (and `data/private/value_points.gpkg`) and are **not** committed to GitHub or Zenodo. Submit `ilan_no` and `url` from `data/private/value_points.csv` privately to **Dr. Öğr. Üyesi Sohaib K. M. Abujayyab**.
